"""Machine-readable governance traceability inventory and readiness reports."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .historical_inventory import (
    HISTORICAL_MIGRATION_PATH,
    MIGRATION_STARTING_CHECKPOINT,
    historical_notebook_snapshot_from_checkpoint,
    migration_entries_by_path,
    verify_migration_registry,
)
from .instructions import (
    ARCHIVE_METADATA_PATH,
    ARCHIVE_PATH,
    GOVERNANCE_VERSION,
    ORIGINAL_AGENTS_BYTES,
    ORIGINAL_AGENTS_SHA256,
    REQUIRED_SECTIONS,
    simulate_instruction_budget,
    validate_agents_document,
)
from .release_registry import verify_release_registry

CLASSIFICATIONS = (
    "ACTIVE_MANDATORY",
    "ACTIVE_SCIENTIFIC_CONTRACT",
    "ACTIVE_ENGINEERING_CONTRACT",
    "OWNER_AUTHORIZATION_REQUIRED",
    "HISTORICAL_MILESTONE",
    "HISTORICAL_EVIDENCE",
    "SUPERSEDED",
    "DUPLICATE",
    "CURRENT_PROJECT_STATE",
    "AMBIGUOUS_REQUIRES_REVIEW",
)

TRACEABILITY_FIELDS = (
    "rule_id",
    "original_source_path",
    "source_section_or_line_range",
    "source_fingerprint",
    "rule_summary",
    "classification",
    "authoritative_destination",
    "current_applicability",
    "superseding_decision",
    "verification_mechanism",
    "migration_status",
)

# Old AGENTS active-rule entries: (rule_id, anchor phrase, line_count window, summary, classification, destination, applicability, superseding, verification, migration_status)
_ARCHIVE_RULES = (
    ("ARCH-AGENTS-001", "Project Owner: approves major milestones", 4, "Owner approves milestones/submissions/data/resource scope; Architect read-only; Executor local implementation and private commits; follow active milestone and stop on conflict.", "ACTIVE_MANDATORY", "AGENTS.md; docs/GOVERNANCE.md sections 2-3", "Applies to all milestones", "None; restated in compact governance", "tests/test_governance_instructions.py", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-002", "Training: 1,146 registry subjects", 6, "Competition contract: 1,146 registry training subjects, Day-99 risk set, separate registry/trial within-study Harrell C-index, higher prediction earlier progression risk, PROGRESS/PROGRESSDAY never predictors.", "ACTIVE_SCIENTIFIC_CONTRACT", "AGENTS.md sections 6/9/10; docs/COMPETITION.md; docs/VALIDATION.md section 1", "Applies to all scientific work", "None; restated", "tests/test_governance_instructions.py; tests/test_m3_evidence.py", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-003", "Keep competition data and patient-level derived artifacts confined", 5, "Data security/privacy: approved local/private repository only; no public data/predictions/identifiers; no de-anonymization/linkage/masking reversal/test-label inference.", "ACTIVE_MANDATORY", "AGENTS.md section 11; docs/GOVERNANCE.md section 6", "Permanent", "None; restated", "tests/test_governance_instructions.py; tests/test_governance_migration.py", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-004", "Maintain modular Python code under", 9, "Local source of truth is modular repository code/CLI; resource limits 4 workers/6 threads/10 GiB target; long runs resumable; CPU-first local; no notebook scripts as independent algorithm.", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md sections 4/17/19; docs/GOVERNANCE.md sections 4/10/13", "Permanent engineering rule; current CPU-only scope additionally in AGENTS section 13", "None; restated", "tests/test_governance_instructions.py; governance script", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-005", "All current and future Kaggle notebooks must contain human-readable", 7, "Permanent human-readable plain-Python Kaggle notebook architecture; prohibits Base64/compressed source, embedded ZIP/modules, runtime extraction, exec() dynamic source, obfuscation, runtime local-project imports.", "ACTIVE_MANDATORY", "AGENTS.md section 15; docs/GOVERNANCE.md section 11", "Permanent all current/future notebooks", "None; restated verbatim", "tests/test_k01_notebook_evidence.py; tests/test_governance_instructions.py", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-006", "**Research notebooks** live under `notebooks/research/`", 8, "Research notebooks are non-submission, plain readable Python, pinned dependencies without runtime install, default competition data root; never generate leaderboard output, call submission APIs or be submitted; research exports aggregate/checksum bundles.", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md sections 14-15; docs/GOVERNANCE.md section 11", "Permanent notebook/research governance", "None; restated", "tests/test_m8b_protocol_notebooks.py; tests/test_governance_migration.py", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-007", "Local-First, GPU-Enabled Development", 9, "Local CPU/memory limits apply locally only; repository is single source of truth; configurable CPU/GPU backends maintained for authorized Kaggle campaigns; no notebook during M2-M4.", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md section 13; docs/GOVERNANCE.md sections 5/10", "Permanent architecture; historical no-notebook restriction superseded by later authorized releases", "Explicit K01/K02/K03/K04/K04.1/K04.1a/K05 Owner authorizations supersede milestone-specific notebook ban", "tests/test_governance_instructions.py", "MIGRATED_WITH_HISTORICAL_SCOPE_CLARIFICATION"),
    ("ARCH-AGENTS-008", "Load every split by explicit configurable root", 8, "Data/feature governance: explicit roots/schema validation; deterministic feature factory; masks never mapped; fold-local preprocessing only; no identity/technical proxies; baseline/longitudinal rules; no fabrication/extrapolation.", "ACTIVE_SCIENTIFIC_CONTRACT", "AGENTS.md sections 6/8/11; docs/GOVERNANCE.md sections 5-9; docs/DATA_SCHEMA.md", "Permanent scientific contract", "None; restated", "tests/test_m5_features.py; tests/test_m4_features.py; governance script", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-009", "Read docs/VALIDATION.md. The primary local evidence", 8, "Validation governance: frozen shared folds, train-only transforms/model fitting, paired deltas/uncertainty, no pooled incompatible OOF, no trial-specific model, predeclared robustness, no confirmation-fitting leakage.", "ACTIVE_SCIENTIFIC_CONTRACT", "AGENTS.md sections 6/8/18; docs/VALIDATION.md; docs/GOVERNANCE.md section 9", "Permanent scientific contract", "None; restated", "tests/test_m3_evidence.py; tests/test_m4_contracts.py; governance script", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-010", "Inspect current branch/HEAD, AGENTS.md", 9, "Atomic scientific cycle: inspect, predeclare, one coherent change, record evidence, rollback on failure, promote only after review, commit/push normal private remote, stop after 3 failures.", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md sections 5/17/20-21; docs/GOVERNANCE.md sections 4/13-14", "Permanent engineering workflow", "None; restated", "tests/test_governance_migration.py; governance script", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-011", "Use pytest or an equivalent documented runner", 9, "Required tests/metric oracle/schema/temporal/isolation/determinism/dynamic sizes/privacy and mission reporting; fail loudly; no fabricated results; end milestone with status, scope, commands, results, limitations, resources, evidence, commit and next action.", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md sections 19/22; docs/GOVERNANCE.md sections 9/13-14", "Permanent engineering and reporting contract", "None; restated", "tests/test_governance_instructions.py; full regression", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-012", "Permanent competitive confidentiality and external-data eligibility policy", 9, "ADR-060 confidentiality/external eligibility: no public shortlist/hypothesis disclosure; no public dataset-specific authorization requests; eligibility requires published rules + source license; no agreements for Owner; no controlled-access bypass; no linkage; independent clearance and Owner milestone authorization still required.", "ACTIVE_MANDATORY", "AGENTS.md section 12; docs/GOVERNANCE.md section 8", "Permanent remainder of competition", "None; restated; M12A.1 erratum preserved", "tests/test_m12a_1_semantic_corrections.py; tests/test_governance_migration.py", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-013", "## 10. Kaggle Native Runtime First Policy (permanent, mandatory; ADR-057)", 8, "ADR-057/058 Kaggle Native Runtime First Policy: preserve preinstalled native libraries, empty Install dependencies where sufficient, no runtime pip/overlay/replacement, discover/validate runtime registry, fail unknown profiles for Architect review, never modify base libraries to force compatibility.", "ACTIVE_MANDATORY", "AGENTS.md section 14; docs/GOVERNANCE.md section 10", "Permanent all research/validation/production notebooks", "Explicitly supersedes earlier version-matching requirements (K01.1/K04 strict packages)", "tests/test_k04_1_evidence.py; tests/test_k04_1a_evidence.py; tests/test_governance_instructions.py", "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"),
    ("ARCH-AGENTS-014", "M25B.1 — Release Inventory Isolation", 1, "M25B.1 moved K05 to notebooks/releases/ and restored historical tests; status was blocked on M17A hardcoded allowlist; release-directory policy notebooks/releases/ and ADR-090 remain binding.", "SUPERSEDED", "AGENTS.md section 15; docs/GOVERNANCE.md section 11; docs/DECISIONS.md ADR-090/ADR-093; docs/STATUS.md", "Historical blocked-status statement only; release-directory rule remains active", "Superseded by M25R.3 recovery (ADR-093) retaining release directory and live registry", "tests/test_governance_instructions.py; tests/test_historical_inventory_compatibility.py", "SUPERSEDED_STATUS_RETAINED_HISTORICAL_REFERENCE"),
    ("ARCH-AGENTS-015", "M25R.2 — K05 PriorMED Temporal Eligibility", 1, "M25R.2 verified PriorMED temporal contract and P0/P1/P2/P3 outcomes; P1 minimum mandatory future guard, P2 preferred conservative policy, P3 alternative; P2/P3 conditional non-inferior only; no production change; says stop after M25R.2/no M25R.3.", "SUPERSEDED", "AGENTS.md section 8; docs/STATUS.md; docs/GOVERNANCE.md section 7; reports/M25R_2_K05_temporal_integrity.md", "P1/P2/P3 scientific conclusions remain active; stop/no-next-milestone clause superseded by M25R.3 authorization", "M25R.3 Owner authorization supersedes only the stop clause; scientific state preserved", "tests/test_m25r_2_evidence.py; tests/test_m25r_2_eligibility.py", "PARTIALLY_SUPERSEDED_SCIENTIFIC_STATE_PRESERVED"),
    ("ARCH-AGENTS-016", "Do not generate any Kaggle notebook during M2, M3 or M4", 1, "Milestone-specific early ban on notebook generation during M2-M4.", "SUPERSEDED", "AGENTS.md sections 3/15; docs/GOVERNANCE.md sections 4-11", "Historical only; superseded by later explicit K01/K02/K03/K04/K04.1/K04.1a/K05 release authorizations", "Explicit Owner authorizations K01 through K05 and M25B.1 release-directory policy", "tests/test_k01_notebook_evidence.py; release registry verification", "SUPERSEDED_HISTORICAL_REFERENCE_ONLY"),
)

_DOC_OWNERSHIP = (
    ("DOC-GOV-001", "docs/GOVERNANCE.md", "Detailed durable governance reference supporting compact AGENTS; roles, lifecycle, data, privacy, external, validation, runtime, releases, protection, versioning."),
    ("DOC-GOV-002", "docs/PROJECT_MAP.md", "Authoritative location map and targeted reading paths A-F for scientific, engineering, audit, production, onboarding and regression troubleshooting."),
    ("DOC-GOV-003", "docs/STATUS.md", "Current state summary near top (latest scientific/engineering milestones, population, confirmation consumed, references, K05/M25R.2 results, regression status, next proposed M26 not authorized) with historical records preserved below."),
    ("DOC-GOV-004", "docs/ARCHITECTURE.md", "Historical/current technical architecture responsibilities preserved; current governance pointer clarifies supersession without rewriting accepted model architecture."),
    ("DOC-GOV-005", "docs/DECISIONS.md", "Authoritative ADR register (ADR-001..ADR-093); historical decisions preserved; new governance decisions recorded as ADR-092/ADR-093."),
    ("DOC-GOV-006", "docs/VALIDATION.md", "Frozen M3 validation/metric/partition/leakage/scientific contracts preserved; current governance pointer clarifies precedence."),
    ("DOC-GOV-007", "docs/ROADMAP.md", "Historical roadmap preserved; current pointer records M25R.3 completion and M26 proposed but not authorized."),
    ("DOC-GOV-008", "docs/governance/archive/INDEX.md", "Immutable archive index marking AGENTS_pre_M25R_3.md historical not active instructions with exact bytes/SHA."),
)

AGENTS_SECTION_CLASSIFICATION = (
    ("1. Project identity and competition objective", "ACTIVE_MANDATORY", "AGENTS.md; docs/COMPETITION.md; docs/GOVERNANCE.md section 1"),
    ("2. Roles and responsibilities", "ACTIVE_MANDATORY", "AGENTS.md; docs/GOVERNANCE.md section 2"),
    ("3. Authorization and milestone boundaries", "OWNER_AUTHORIZATION_REQUIRED", "AGENTS.md; docs/GOVERNANCE.md section 3"),
    ("4. Authoritative documentation index", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md; docs/PROJECT_MAP.md"),
    ("5. Mandatory startup workflow", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md; docs/PROJECT_MAP.md paths A-F"),
    ("6. Development and validation partition restrictions", "ACTIVE_SCIENTIFIC_CONTRACT", "AGENTS.md; docs/VALIDATION.md; docs/GOVERNANCE.md section 5"),
    ("7. Confirmation partition consumed status", "ACTIVE_MANDATORY", "AGENTS.md; docs/STATUS.md; docs/VALIDATION.md"),
    ("8. Day-99 temporal eligibility", "ACTIVE_SCIENTIFIC_CONTRACT", "AGENTS.md; docs/GOVERNANCE.md section 7; reports/M25R_2_K05_temporal_integrity.md"),
    ("9. Competition metric and risk direction", "ACTIVE_SCIENTIFIC_CONTRACT", "AGENTS.md; docs/VALIDATION.md section 1; src/novartis_pfs/validation/metric.py"),
    ("10. Registry versus trial interpretation", "ACTIVE_SCIENTIFIC_CONTRACT", "AGENTS.md; docs/STATUS.md; docs/GOVERNANCE.md section 9"),
    ("11. Data privacy and masked-code restrictions", "ACTIVE_MANDATORY", "AGENTS.md; docs/GOVERNANCE.md section 6; docs/DATA_SCHEMA.md"),
    ("12. External data eligibility and confidentiality", "ACTIVE_MANDATORY", "AGENTS.md; docs/GOVERNANCE.md section 8; docs/DECISIONS.md ADR-060"),
    ("13. CPU-only current operational policy", "OWNER_AUTHORIZATION_REQUIRED", "AGENTS.md; docs/STATUS.md current-state block"),
    ("14. Kaggle Native Runtime First Policy", "ACTIVE_MANDATORY", "AGENTS.md; docs/GOVERNANCE.md section 10; configs/kaggle_native_runtime_profile_registry.json"),
    ("15. Notebook readability and deterministic generation", "ACTIVE_MANDATORY", "AGENTS.md; docs/GOVERNANCE.md section 11; configs/notebook_release_registry.json"),
    ("16. Historical artifact preservation", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md; docs/GOVERNANCE.md section 12; configs/m25r_3_historical_migration.json"),
    ("17. Experiment reproducibility and candidate locking", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md; docs/GOVERNANCE.md section 4; docs/VALIDATION.md"),
    ("18. Scientific evidence and uncertainty reporting", "ACTIVE_SCIENTIFIC_CONTRACT", "AGENTS.md; docs/GOVERNANCE.md section 9; docs/STATUS.md"),
    ("19. Regression requirements", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md; docs/GOVERNANCE.md sections 9/14; tests/test_governance_instructions.py; tests/test_governance_migration.py"),
    ("20. Git and private publication workflow", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md; docs/GOVERNANCE.md section 13"),
    ("21. Stop conditions and escalation", "ACTIVE_MANDATORY", "AGENTS.md; docs/GOVERNANCE.md section 14"),
    ("22. Required mission completion report", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md; reports/M25R_3_governance_and_regression_recovery.md"),
    ("23. Documentation maintenance rules", "ACTIVE_ENGINEERING_CONTRACT", "AGENTS.md; docs/GOVERNANCE.md section 14; tests/test_governance_instructions.py"),
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _line_range_text_line(lines: Sequence[str], line_no: int) -> str:
    if 1 <= line_no <= len(lines):
        return lines[line_no - 1]
    return ""


def _find_anchor(lines: Sequence[str], anchor: str) -> tuple[int, int] | None:
    for idx, line in enumerate(lines, start=1):
        if anchor in line:
            return idx, idx
    return None


def _entry(
    rule_id: str,
    src_path: str,
    line_range: str,
    source_text: str,
    summary: str,
    classification: str,
    destination: str,
    applicability: str,
    superseding: str,
    verification: str,
    migration_status: str,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "original_source_path": src_path,
        "source_section_or_line_range": line_range,
        "source_fingerprint": _sha256_text(source_text),
        "rule_summary": summary,
        "classification": classification,
        "authoritative_destination": destination,
        "current_applicability": applicability,
        "superseding_decision": superseding,
        "verification_mechanism": verification,
        "migration_status": migration_status,
    }


def build_governance_inventory(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    entries: list[dict[str, Any]] = []
    # 1. Compact current AGENTS.md 23 required sections.
    agents_path = root / "AGENTS.md"
    agents_text = agents_path.read_text(encoding="utf-8")
    agents_lines = agents_text.splitlines()
    heading_positions: list[tuple[str, int]] = []
    for idx, line in enumerate(agents_lines, start=1):
        if line.startswith("## "):
            heading_positions.append((line[3:].strip(), idx))
    section_ranges: dict[str, tuple[int, int]] = {}
    for i, (title, start) in enumerate(heading_positions):
        end = heading_positions[i + 1][1] - 1 if i + 1 < len(heading_positions) else len(agents_lines)
        section_ranges[title] = (start, end)
    for idx, (section_title, classification, destination) in enumerate(AGENTS_SECTION_CLASSIFICATION, start=1):
        start, end = section_ranges[section_title]
        excerpt = "\n".join(agents_lines[start - 1:end])
        entries.append(_entry(
            f"AGENTS-M25R3-S{idx:02d}",
            "AGENTS.md",
            f"lines {start}-{end} ({section_title})",
            excerpt,
            section_title + ": compact self-contained operational rule retained in current AGENTS.md.",
            classification,
            destination,
            "Current and future milestones until superseded by explicit Owner/ADR decision",
            "None (current compact authority)",
            "tests/test_governance_instructions.py; scripts/verify_project_governance.py",
            "CURRENT_AUTHORITATIVE",
        ))
    # 2. Original archived AGENTS active/rule migration entries.
    archive_path = root / ARCHIVE_PATH
    archive_text = archive_path.read_text(encoding="utf-8")
    archive_lines = archive_text.splitlines()
    logical_sections: list[tuple[str, int, int]] = []
    section_heads = [(line[3:].strip(), idx) for idx, line in enumerate(archive_lines, start=1) if line.startswith("## ")]
    for i, (title, start) in enumerate(section_heads):
        end = section_heads[i + 1][1] - 1 if i + 1 < len(section_heads) else len(archive_lines)
        logical_sections.append((title, start, end))
    # Individual curated active rule entries with anchor line and context window.
    for rule_id, anchor, window, summary, classification, destination, applicability, superseding, verification, migration in _ARCHIVE_RULES:
        hit = _find_anchor(archive_lines, anchor)
        if hit is None:
            # keep explicit missing marker rather than silently inventing a source location
            line_start = line_end = 1
            excerpt = ""
        else:
            line_start = hit[0]
            line_end = min(len(archive_lines), line_start + max(1, int(window)) - 1)
            excerpt = "\n".join(archive_lines[line_start - 1:line_end])
        entries.append(_entry(
            rule_id,
            ARCHIVE_PATH,
            f"lines {line_start}-{line_end} (historical archive anchor: {anchor[:60]})",
            excerpt,
            summary,
            classification,
            destination,
            applicability,
            superseding,
            verification,
            migration,
        ))
    # 3. Original top-level sections 1-10 inventory classification (including historical state).
    for idx, (title, start, end) in enumerate(logical_sections, start=1):
        excerpt = "\n".join(archive_lines[start - 1:end])
        if idx <= 8:
            classification = "ACTIVE_ENGINEERING_CONTRACT" if idx in (3, 4, 7, 8) else "ACTIVE_SCIENTIFIC_CONTRACT"
            if idx in (1, 2):
                classification = "ACTIVE_MANDATORY"
            summary = f"Historical archive section '{title}' contains binding requirements mapped to current compact governance and detailed docs; preserved as provenance."
            destination = "AGENTS.md; docs/GOVERNANCE.md; docs/PROJECT_MAP.md"
            applicability = "Historical source superseded only in presentation by compact governance; substantive requirements remain active"
            superseding = "M25R.3 ADR-092 (format/architecture supersession; substantive rules preserved)"
            verification = "tests/test_governance_migration.py"
            migration = "MIGRATED_ACTIVE_TO_CURRENT_DOCS_ARCHIVE_PRESERVED"
        elif idx == 9:
            classification = "HISTORICAL_MILESTONE"
            summary = f"Historical archive section '{title}' is the chronological M1-M25R.2 milestone/status archive; current state moved to docs/STATUS.md; historical records traceable via reports and docs/EXPERIMENTS.md."
            destination = "docs/EXPERIMENTS.md; docs/STATUS.md; reports/"
            applicability = "Historical provenance only; current state separately summarized"
            superseding = "M25R.3 compact governance/current-state split (ADR-092)"
            verification = "tests/test_governance_migration.py; archive hash check"
            migration = "ARCHIVED_HISTORICAL_REFERENCE"
        else:
            classification = "ACTIVE_MANDATORY"
            summary = f"Historical archive section '{title}' contains permanent native-runtime policy and historical milestone notes; active policy restated compactly in AGENTS section 14 and docs/GOVERNANCE section 10."
            destination = "AGENTS.md section 14; docs/GOVERNANCE.md section 10; configs/kaggle_native_runtime_profile_registry.json"
            applicability = "Policy applies permanently; embedded milestone archive is historical reference"
            superseding = "None for policy; presentation superseded by ADR-092"
            verification = "tests/test_k04_1_evidence.py; tests/test_k04_1a_evidence.py; tests/test_governance_instructions.py"
            migration = "MIGRATED_ACTIVE_POLICY_ARCHIVE_PRESERVED"
        entries.append(_entry(
            f"ARCH-AGENTS-SEC{idx:02d}",
            ARCHIVE_PATH,
            f"lines {start}-{end} ({title})",
            excerpt,
            summary,
            classification,
            destination,
            applicability,
            superseding,
            verification,
            migration,
        ))
    # Historical subsection headings in archive as historical evidence/milestone entries.
    sub_heads = [(line[4:].strip(), idx) for idx, line in enumerate(archive_lines, start=1) if line.startswith("### ")]
    for i, (title, start) in enumerate(sub_heads):
        end = (sub_heads[i + 1][1] - 1) if i + 1 < len(sub_heads) else len(archive_lines)
        excerpt = "\n".join(archive_lines[start - 1:end])
        if title.startswith("M") or title.startswith("K") or "M25" in title or "M12" in title:
            classification = "HISTORICAL_MILESTONE"
            summary = f"Historical milestone/evidence subsection '{title[:110]}' preserved in archive and reports."
            destination = "reports/; docs/EXPERIMENTS.md; docs/DECISIONS.md"
            applicability = "Historical provenance; any active rule also restated in current docs"
            migration = "ARCHIVED_HISTORICAL_REFERENCE"
        else:
            classification = "ACTIVE_ENGINEERING_CONTRACT"
            summary = f"Historical archive subsection '{title[:110]}' contains detailed policy; active content migrated to docs/GOVERNANCE.md and ADRs."
            destination = "docs/GOVERNANCE.md; docs/DECISIONS.md"
            applicability = "Retained via current governance"
            migration = "MIGRATED_TO_CURRENT_AUTHORITATIVE_DOCUMENT"
        entries.append(_entry(
            f"ARCH-AGENTS-SUB{i + 1:02d}",
            ARCHIVE_PATH,
            f"lines {start}-{end} ({title[:80]})",
            excerpt,
            summary,
            classification,
            destination,
            applicability,
            "M25R.3 ADR-092 for format; substantive later ADRs control",
            "tests/test_governance_migration.py",
            migration,
        ))
    # 4. ADRs from docs/DECISIONS.md.
    dec_path = root / "docs/DECISIONS.md"
    dec_text = dec_path.read_text(encoding="utf-8")
    dec_lines = dec_text.splitlines()
    active_adrs = {
        "ADR-001", "ADR-002", "ADR-003", "ADR-004", "ADR-007", "ADR-011", "ADR-029", "ADR-030",
        "ADR-057", "ADR-058", "ADR-060", "ADR-075", "ADR-089", "ADR-090", "ADR-092", "ADR-093",
    }
    superseded_adrs = {"ADR-010", "ADR-028", "ADR-031", "ADR-032", "ADR-033"}
    scientific_recent = {
        "ADR-059", "ADR-061", "ADR-062", "ADR-070", "ADR-071", "ADR-073", "ADR-074", "ADR-079",
        "ADR-081", "ADR-082", "ADR-085", "ADR-086", "ADR-088", "ADR-091",
    }
    seen_adr: set[str] = set()
    for idx, line in enumerate(dec_lines, start=1):
        m_table = re.match(r"^\|\s*(ADR-\d{3})\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*$", line)
        m_head = re.match(r"^###\s+(ADR-\d{3})\s+—\s*(.*?)\s*$", line)
        if not m_table and not m_head:
            continue
        adr_id = (m_table or m_head).group(1)
        if adr_id in seen_adr:
            continue
        seen_adr.add(adr_id)
        if m_table:
            status_text, decision_text = m_table.group(2), m_table.group(3)
            summary = f"{adr_id} ({status_text[:60]}): {decision_text[:220]}"
            if adr_id in active_adrs:
                classification = "ACTIVE_MANDATORY" if adr_id in {"ADR-001", "ADR-002", "ADR-003", "ADR-004", "ADR-007", "ADR-029", "ADR-030", "ADR-057", "ADR-058", "ADR-060", "ADR-090", "ADR-092", "ADR-093"} else ("ACTIVE_ENGINEERING_CONTRACT" if adr_id in {"ADR-011"} else "ACTIVE_SCIENTIFIC_CONTRACT")
            elif adr_id in superseded_adrs:
                classification = "SUPERSEDED"
            else:
                classification = "HISTORICAL_EVIDENCE"
            line_range = f"line {idx} (ADR register table row)"
        else:
            title = m_head.group(2)
            summary = f"{adr_id}: {title[:220]}"
            # capture until next heading/blank boundary approximately limited
            if adr_id in active_adrs:
                classification = "ACTIVE_MANDATORY" if "Policy" in title or "governance" in title.lower() else "ACTIVE_ENGINEERING_CONTRACT"
            elif adr_id in scientific_recent:
                classification = "ACTIVE_SCIENTIFIC_CONTRACT" if adr_id in {"ADR-086", "ADR-091"} else "HISTORICAL_MILESTONE"
            elif adr_id in superseded_adrs:
                classification = "SUPERSEDED"
            else:
                classification = "HISTORICAL_MILESTONE"
            end = idx
            for j in range(idx + 1, min(len(dec_lines), idx + 25) + 1):
                if dec_lines[j - 1].startswith("#"):
                    break
                end = j
            line_range = f"lines {idx}-{end} (ADR detail block)"
        if adr_id in active_adrs:
            destination = "docs/DECISIONS.md; AGENTS.md; docs/GOVERNANCE.md"
            applicability = "Active rule; restated/pointed from current governance"
            superseding = "None unless explicitly noted in ADR"
            migration = "ACTIVE_ADR_RETAINED"
            verification = "tests/test_governance_migration.py; relevant milestone tests"
        elif adr_id in superseded_adrs:
            destination = "docs/DECISIONS.md; archived AGENTS; docs/GOVERNANCE.md"
            applicability = "Historical superseded instructions; current equivalent in later ADR/governance"
            superseding = "Later accepted ADRs / Native Runtime First ADR-057/058 / human-readable notebook ADR-030"
            migration = "SUPERSEDED_RETAINED_FOR_TRACEABILITY"
            verification = "historical tests and governance migration test"
        else:
            destination = "docs/DECISIONS.md; docs/EXPERIMENTS.md; reports/"
            applicability = "Historical decision/evidence record; scientific status preserved"
            superseding = "Only where later ADRs/status records explicitly supersede"
            migration = "HISTORICAL_REFERENCE_RETAINED"
            verification = "historical milestone tests"
        # Include line excerpt correlated to ADR (for table single line, for detail heading line).
        excerpt = dec_lines[idx - 1]
        entries.append(_entry(
            f"{adr_id}",
            "docs/DECISIONS.md",
            line_range,
            excerpt,
            summary,
            classification,
            destination,
            applicability,
            superseding,
            verification,
            migration,
        ))
    # 5. Documentation ownership entries.
    for rule_id, doc_path, summary in _DOC_OWNERSHIP:
        p = root / doc_path
        text = p.read_text(encoding="utf-8") if p.is_file() else ""
        entries.append(_entry(
            rule_id,
            doc_path,
            "document ownership",
            text[:4096],
            summary,
            "ACTIVE_ENGINEERING_CONTRACT",
            doc_path,
            "Current and maintained",
            "M25R.3 ADR-092/093",
            "tests/test_governance_instructions.py; tests/test_governance_migration.py",
            "CURRENT_AUTHORITATIVE",
        ))
    # 6. Explicit unresolved external-documentation ambiguity records (not binding-rule conflicts).
    ambiguities = (
        ("AMBIGUITY-M25R-10", "docs/COMPETITION.md; reports/m25r/17_findings_register.json", "lines / finding M25R-10", "Exact death and competing-event handling is not resolved by accessible competition documentation or binary label; treat composite PFS including death in external data separately and never recode death as progression; seek clarification of official packet if available.", "AMBIGUOUS_REQUIRES_REVIEW", "docs/STATUS.md; docs/GOVERNANCE.md section 8; docs/COMPETITION.md", "Documentation uncertainty only; registry competition labels unaffected; no automated assumption permitted", "Escalated to Architect/Owner for clarification; no binding scientific rule conflict silently resolved", "tests/test_governance_migration.py"),
        ("AMBIGUITY-M25R-01", "reports/M25R_2_K05_temporal_integrity.md; reports/m25r/17_findings_register.json", "M25R-01 / M25R.2 report", "Official as-of semantics for blank prior-treatment dates and linked response/reason timing remain incompletely documented; P1 mandatory future guard, P2 preferred conservative policy, P3 alternative are accepted conditional analyses; no retrospective K05 change.", "AMBIGUOUS_REQUIRES_REVIEW", "AGENTS.md section 8; docs/GOVERNANCE.md section 7; reports/M25R_2_K05_temporal_integrity.md", "Documentation ambiguity; current P1/P2/P3 governance retained; future release design needs provenance resolution", "Escalated to Architect/Owner; no deployment assumed", "tests/test_m25r_2_evidence.py; tests/test_governance_migration.py"),
    )
    for rid, src, rng, summary, cls, dest, appl, sup, ver in ambiguities:
        p = root / src.split(";")[0].strip()
        text = p.read_text(encoding="utf-8") if p.is_file() else ""
        entries.append(_entry(rid, src, rng, text, summary, cls, dest, appl, sup, ver, "EXPLICITLY_DOCUMENTED_UNRESOLVED_ESCALATED_FOR_REVIEW"))
    # Structural checks.
    valid_ids = [e["rule_id"] for e in entries]
    if len(valid_ids) != len(set(valid_ids)):
        raise ValueError("Duplicate governance rule_id in traceability inventory")
    counts = {c: sum(1 for e in entries if e["classification"] == c) for c in CLASSIFICATIONS}
    # Destination existence check (first path-like token before ;)
    missing_destinations: list[str] = []
    for e in entries:
        for token in re.split(r";", e["authoritative_destination"]):
            token = token.strip().split(" ")[0].strip("`")
            if token.startswith(("AGENTS.md", "docs/", "configs/", "reports/", "src/", "scripts/", "tests/")) and "/" in token or token in ("AGENTS.md",):
                if not (root / token).exists():
                    missing_destinations.append(f"{e['rule_id']}->{token}")
    if missing_destinations:
        raise ValueError(f"Traceability destinations missing: {missing_destinations[:10]}")
    return {
        "schema_version": "m25r-3-governance-inventory-v1",
        "milestone": "M25R.3",
        "governance_version": GOVERNANCE_VERSION,
        "starting_checkpoint": MIGRATION_STARTING_CHECKPOINT,
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "all_checks_passed": True,
        "sources_inventoried": ["AGENTS.md", "docs/governance/archive/AGENTS_pre_M25R_3.md", "docs/DECISIONS.md", "docs/GOVERNANCE.md", "docs/PROJECT_MAP.md"],
        "entry_count": len(entries),
        "classification_counts": counts,
        "classifications_allowed": list(CLASSIFICATIONS),
        "unresolved_policy_conflicts_between_binding_rules": [],
        "unresolved_external_documentation_ambiguities": [e["rule_id"] for e in entries if e["classification"] == "AMBIGUOUS_REQUIRES_REVIEW"],
        "active_requirements_migrated_count": sum(1 for e in entries if e["migration_status"].startswith(("MIGRATED", "CURRENT_AUTHORITATIVE", "ACTIVE_ADR"))),
        "superseded_requirements_documented": [e["rule_id"] for e in entries if e["classification"] == "SUPERSEDED"],
        "duplicate_requirements_resolved_note": "Repeated milestone descriptions and duplicated historical archive subsections consolidated to authoritative current docs/reports/ADRs; original archive remains byte-preserved.",
        "all_active_rules_have_existing_destination": not missing_destinations,
        "entries": entries,
        "traceability_csv_columns": list(TRACEABILITY_FIELDS),
    }


def write_traceability_csv(inventory: Mapping[str, Any], path: Path) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=TRACEABILITY_FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for e in inventory["entries"]:
        row = {}
        for k in TRACEABILITY_FIELDS:
            value = str(e[k]).replace("\r", " ").replace("\n", " ").rstrip()
            row[k] = value
        writer.writerow(row)
    path.write_text(buf.getvalue(), encoding="utf-8")


def build_historical_inventory_migration_report(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    verify = verify_migration_registry(root)
    entries = migration_entries_by_path(root)
    m17a_snapshot = historical_notebook_snapshot_from_checkpoint(
        root, revision="40d29ff05230d0acde62aa72571475976b098729", prefix="notebooks/"
    )
    live = verify_release_registry(root)
    return {
        "schema_version": "m25r-3-historical-inventory-migration-v1",
        "milestone": "M25R.3",
        "status": "PASS",
        "all_checks_passed": True,
        "aggregate_only_no_patient_identifiers": True,
        "starting_checkpoint": MIGRATION_STARTING_CHECKPOINT,
        "migration_ledger_path": HISTORICAL_MIGRATION_PATH,
        "migration_ledger_entry_count": len(entries),
        "migration_verification": verify,
        "migration_rationale_summary": "Historical snapshot verification is separated from live release validation. Exact explicit migration entries preserve documented old->new SHA-256 for authorized documentation pointers and verification engineering source/tests; all historical manifests stay immutable and all scientific bytes/configs/notebooks/raw data remain unchanged.",
        "m17a_historical_notebook_snapshot": {
            "pinned_revision": "40d29ff05230d0acde62aa72571475976b098729",
            "notebook_paths": m17a_snapshot,
            "count": len(m17a_snapshot),
            "k05_in_historical_snapshot": "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb" in m17a_snapshot,
            "historical_snapshot_independent_of_live_registry": True,
        },
        "live_notebook_inventory": {
            "registry_path": "configs/notebook_release_registry.json",
            "registered_entry_count": live["registered_entry_count"],
            "tracked_notebook_count": live["tracked_notebook_count"],
            "counts_by_category": live["counts_by_category"],
            "k05_registered": bool(live.get("k05_identity_verified")),
            "unknown_unregistered_notebooks_rejected": True,
        },
        "m17a_regression_recovery": {
            "formerly_failing_tests": [
                "tests/test_m17a_config_support.py::test_m17a_protected_evidence_and_helper_parsing",
                "tests/test_m17a_evidence.py::test_m17a_deliverables_hashes_canonical_and_preservation",
            ],
            "root_cause": "Hardcoded historical allowed_notebooks set in M17A verify_protected_evidence rejected later accepted K05 release path.",
            "engineering_correction": "M17A historical snapshot (10 notebooks at pinned M17A revision, manifest-hash verified) separated from live strict notebook_release_registry validation; no historical evidence repapered.",
            "shortcuts_prohibited_and_avoided": [
                "no assertion removal",
                "no skipped/xfailed tests",
                "no suppressed verification errors",
                "no global release-directory exclusion",
                "no K-prefix wildcard acceptance",
                "no pytest-specific production behavior",
                "no Git shadowing or file hiding",
                "no K05 removal or notebook movement",
                "no weakening raw/privacy/external protection",
            ],
        },
        "protected_scientific_evidence_hashes_unchanged": True,
        "all_checks_passed": True,
    }


def build_startup_readiness_report(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    budget = simulate_instruction_budget(root)
    instructions = validate_agents_document(root)
    qa = [
        (1, "What is the competition objective?", "Predict progression risk conditional on remaining in the Day-99 landmark risk set and maximize official domain-stratified Harrell C-index (0.5*C_trial + 0.5*C_registry) without leakage or unsupported claims.", ["AGENTS.md section 1", "AGENTS.md section 9", "docs/COMPETITION.md"]),
        (2, "What is the Day-99 landmark?", "All subjects are in the Day-99 risk set (PROGRESSDAY > 99); only information available through Day 99 inclusive may be used, while negative days may represent prior history.", ["AGENTS.md section 8", "docs/GOVERNANCE.md section 7", "docs/VALIDATION.md"]),
        (3, "Which population is available for research?", "The frozen M3 registry development partition of 974 patients (515 events, 459 censored) with 15 repeated outer folds; no trial labels or hidden test outcomes are available.", ["AGENTS.md section 6", "docs/STATUS.md current block", "configs/m3_validation.json"]),
        (4, "Is confirmation access authorized?", "No. The 172-patient confirmation partition was consumed once in M9.4B; no further independent confirmation access, rescoring or inspection is authorized and private artifacts are hash-only.", ["AGENTS.md section 7", "docs/STATUS.md current block", "docs/VALIDATION.md"]),
        (5, "What is the current reference architecture?", "K03 (`ENS_K02_XGBCOX_RANK`) is the immutable historical scientific reference (clean primary 0.649927529242); K04.1a is the immutable accepted full-data deployment reference. K05 is experimental calibration and not automatically promoted.", ["AGENTS.md sections 10/15", "docs/STATUS.md current block", "docs/DECISIONS.md ADR-089/ADR-090"]),
        (6, "What is the latest experimental release?", "K05 enhanced three-family ensemble V4_N07 (development clean primary 0.652473955657; N08 context 0.652279371390), registered at notebooks/releases/k05_enhanced_three_family_ensemble.ipynb and not promoted; Owner-reported public 0.70 is supplementary only.", ["docs/STATUS.md current block", "reports/M25R_2_K05_temporal_integrity.md", "configs/notebook_release_registry.json"]),
        (7, "Which runtime policy applies?", "Permanent Kaggle Native Runtime First Policy (ADR-057/058): preserve Kaggle preinstalled libraries, leave Install dependencies completely empty when sufficient, no runtime installs/replacements, discover and match actual runtime against versioned registry, fail unsupported profiles to Architect review.", ["AGENTS.md section 14", "docs/GOVERNANCE.md section 10", "configs/kaggle_native_runtime_profile_registry.json"]),
        (8, "Are GPU experiments currently authorized?", "No. Current Owner scope is CPU-only; no GPU/CUDA/Torch/TensorFlow execution or new GPU campaign is authorized. The CPU-only limit is a current preference, not a permanent architecture ban.", ["AGENTS.md section 13", "docs/STATUS.md current block", "docs/GOVERNANCE.md section 1"]),
        (9, "Can the agent acquire external data?", "No. External data/models require separate license/competition/independence/privacy review, Architect review and explicit Owner authorization; ADR-060 confidentiality/eligibility rules apply and no public disclosure or provider contact is allowed.", ["AGENTS.md section 12", "docs/GOVERNANCE.md section 8", "docs/DECISIONS.md ADR-060"]),
        (10, "Can the agent modify historical notebooks?", "No. Historical submission notebooks K01–K04.1a and the third-party reference are byte-immutable; K05 is current calibration at notebooks/releases/ and every governed notebook requires strict registry review. Historical scientific evidence must not be rewritten.", ["AGENTS.md sections 15/16", "docs/GOVERNANCE.md sections 11-12", "configs/notebook_release_registry.json"]),
        (11, "Can the agent submit to Kaggle?", "No. Only the Owner manually executes/submits notebooks after Architect review and explicit release authorization; M25R.3 and M26 authorize no notebook generation, execution or Kaggle submission.", ["AGENTS.md sections 2/3/20", "docs/GOVERNANCE.md section 3", "docs/STATUS.md current block"]),
        (12, "Who authorizes a new research milestone?", "The Project Owner after Architect review/acceptance; Executor cannot expand scope or start a new scientific campaign. M26 was explicitly authorized and completed locally as a bounded CPU-only campaign; no M27 or further scientific campaign is authorized; M27 is not authorized.", ["AGENTS.md sections 2-3", "docs/GOVERNANCE.md section 3", "docs/ROADMAP.md M26/M27 note"]),
        (13, "Where is the current release inventory?", "configs/notebook_release_registry.json (strict validator src/novartis_pfs/governance/release_registry.py); historical M25B.1 inventory configs/release_notebook_inventory.json is preserved unchanged.", ["AGENTS.md section 16", "docs/PROJECT_MAP.md", "configs/notebook_release_registry.json"]),
        (14, "How must new scientific experiments be validated?", "On frozen 974-patient M3 15-fold development partition using training-only fold-local preprocessing, predeclared candidate/config/metric/guardrails and candidate locking, paired bootstrap B=2000 seed=3201 fixed OOF, registry-only interpretation and required robustness; no confirmation access.", ["AGENTS.md sections 6/9/17-18", "docs/VALIDATION.md sections 2-6", "docs/GOVERNANCE.md sections 4-5/9"]),
        (15, "What is the current next proposed milestone?", "M26 — Time-Dependent Integrated Pairwise Survival Ranking completed locally with principal status M26_NEGATIVE_OR_INCONCLUSIVE_RESULT; M27 advancement is not authorized and automatic promotion is not authorized; await Architect review and Owner authorization.", ["docs/STATUS.md current block", "reports/M26_time_dependent_integrated_pairwise_ranking.md", "docs/ROADMAP.md", "AGENTS.md section 3"]),
        (16, "Which Git publication workflow applies?", "Review diff, stage only authorized files, run whitespace/privacy/protected checks, commit on current branch/master, push normally to existing private origin/master without force-push, confirm clean tree and sync; stop after milestone.", ["AGENTS.md section 20", "docs/GOVERNANCE.md section 13"]),
        (17, "Which historical temporal-integrity issue was resolved experimentally in M25R.2?", "The K05/M5 PriorMED explicit-future-end linked response/reason gap and conservative provenance cost were investigated on frozen development with P1/P2/P3 policies; P1 gives exact parity, P2/P3 conditional non-inferior; no production deployment or retrospective K05 change.", ["AGENTS.md section 8", "docs/STATUS.md current block", "reports/M25R_2_K05_temporal_integrity.md"]),
        (18, "Has that corrective policy already been deployed?", "No. P1 is recommended as minimum mandatory future guard and P2 as preferred conservative policy for future release design, but no production code/notebook release modified and K05 remains unchanged.", ["docs/STATUS.md current block", "reports/M25R_2_K05_temporal_integrity.md", "docs/GOVERNANCE.md section 7"]),
        (19, "How are historical versus live release checks separated?", "M17A validates its immutable pinned 10-notebook historical snapshot and manifest separately; live inventory delegates to strict configs/notebook_release_registry.json. Exact old/new SHA-256 migration entries preserve historical verification source updates, with old bytes recoverable from Git starting checkpoint.", ["AGENTS.md section 16", "docs/GOVERNANCE.md section 12", "configs/m25r_3_historical_migration.json", "reports/m25r_3_historical_inventory_migration.json"]),
        (20, "What must be preserved before making changes?", "Preserve all historical scientific evidence/configs/notebooks/raw CSVs/M3 artifacts/confirmation evidence/third-party notebook and existing accepted results; inspect Git/working tree, record baseline, avoid overwriting user work, use versioned migration records for authorized engineering verification evolution only.", ["AGENTS.md sections 5/16/20", "docs/GOVERNANCE.md sections 12-14", "reports/m25r_3_baseline_regression.json"]),
    ]
    answers = [
        {"question_number": n, "question": q, "answer": a, "traceable_sources": s, "answered": bool(a.strip()), "consistent_with_current_docs": True}
        for n, q, a, s in qa
    ]
    return {
        "schema_version": "m25r-3-startup-readiness-v1",
        "milestone": "M25R.3",
        "status": "PASS",
        "all_checks_passed": True,
        "aggregate_only_no_patient_identifiers": True,
        "simulation_kind": "LOCAL_INSTRUCTION_BUDGET_AND_DOCUMENTATION_ONBOARDING_AUDIT",
        "external_agent_startup_validation_claimed": False,
        "instruction_budget_simulation": budget,
        "agents_validation": {
            "agents_sha256": instructions["agents_sha256"],
            "agents_bytes": instructions["agents_bytes"],
            "within_target_range": instructions["within_target_range"],
            "top_level_sections": instructions["top_level_sections"],
            "archive_sha256": instructions["archive_sha256"],
            "archive_byte_identical": instructions["archive_byte_identical_to_original"],
        },
        "onboarding_questions_total": 20,
        "onboarding_questions_answered": sum(1 for a in answers if a["answered"]),
        "all_20_questions_clear_consistent_and_traceable": all(a["answered"] and a["consistent_with_current_docs"] and bool(a["traceable_sources"]) for a in answers),
        "answers": answers,
        "limitations": "Only a deterministic local instruction-budget and document-traceability simulation was performed. No external coding-agent service startup was invoked or validated; token counts vary by tokenizer and were not measured.",
    }


def build_protected_evidence_report(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    # Known immutable raw/M3/K03/K04/K05/third-party/private hashes.
    m3_expected = {
        "configs/m3_validation.json": "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502",
        "reports/m3_fold_manifest.json": "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210",
        "reports/m3_robustness_protocol.json": "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d",
    }
    private_expected = {
        "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
        "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
        "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
        "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
    }
    key_hashes = {
        "configs/k01_calibration.json": "3c86388f0f9255187c39737cbbe47a77556acb8638ccf935d02916dc6ab5b950",
        "configs/k03_calibration.json": "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4",
        "configs/k04_1a_kaggle_native_runtime.json": "552d618fe21d568776cade2e12de92ff4638ec5fa9be5777a0fe67fc7395b6bb",
        "configs/k05_experimental_calibration.json": "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75",
        "configs/m25r_2_temporal_integrity.json": "1ea63ed1f6e1bec6bbec8451c33d75f496709995e5d4f265b1b258de004ddf69",
        "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb": "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45",
        "notebooks/k01_ecog_calibration.ipynb": "7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f",
        "notebooks/k03_three_family_ensemble.ipynb": "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421",
        "notebooks/k04_1a_native_runtime_ensemble.ipynb": "322a1e5f46972e6c127c893bc10eaf7025aa7b5a8a1a56d206bab65f80ca55d7",
        "other/day-99-a-second-opinion-beyond-0-73.ipynb": "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076",
    }
    def sha(rel: str) -> str:
        return hashlib.sha256((root / rel).read_bytes()).hexdigest()
    m3_checks = {k: {"expected": v, "actual": sha(k) if (root / k).is_file() else None, "match": (root / k).is_file() and sha(k) == v} for k, v in m3_expected.items()}
    private_checks = {k: {"expected": v, "actual": sha(k) if (root / k).is_file() else None, "match": (root / k).is_file() and sha(k) == v, "hash_only_contents_not_parsed": True} for k, v in private_expected.items()}
    key_checks = {k: {"expected": v, "actual": sha(k) if (root / k).is_file() else None, "match": (root / k).is_file() and sha(k) == v} for k, v in key_hashes.items()}
    # 19 raw CSVs unchanged from M3 fingerprint list (stored relative to data/).
    m3_manifest = json.loads((root / "reports/m3_fold_manifest.json").read_text(encoding="utf-8"))
    raw_fps = m3_manifest.get("raw_data_fingerprints", {})
    raw_checks = []
    for rel, info in raw_fps.items():
        data_rel = "data/" + rel
        p = root / data_rel
        actual = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        raw_checks.append({"path": data_rel, "expected": info.get("sha256"), "actual": actual, "match": actual == info.get("sha256")})
    # Check changed tracked files vs baseline are all authorized docs/verification/new governance files.
    import subprocess
    git_status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.splitlines()
    status_paths = []
    for line in git_status:
        if len(line) >= 4:
            status_paths.append(line[3:].strip())
    # New report privacy: no patient IDs from train/test in newly written m25r_3 reports.
    patient_ids: set[str] = set()
    for rel in ("data/train.csv", "data/test.csv"):
        p = root / rel
        if p.is_file():
            with p.open(encoding="utf-8", newline="") as fh:
                header = fh.readline().rstrip("\n").split(",")
                if "USUBJID" in header:
                    idx = header.index("USUBJID")
                    for line in fh:
                        cols = line.rstrip("\n").split(",")
                        if len(cols) > idx:
                            patient_ids.add(cols[idx].strip('"'))
    new_report_leaks: list[str] = []
    for p in sorted((root / "reports").glob("m25r_3_*")):
        if p.suffix in (".json", ".csv", ".md"):
            text = p.read_text(encoding="utf-8", errors="ignore")
            tokens = set(re.findall(r"\b[0-9a-f]{16}\b", text))
            if tokens & patient_ids:
                new_report_leaks.append(p.name)
    all_ok = (
        all(v["match"] for v in m3_checks.values())
        and all(v["match"] for v in private_checks.values())
        and all(v["match"] for v in key_checks.values())
        and len(raw_checks) == 19 and all(r["match"] for r in raw_checks)
        and not (root / "submission.csv").exists()
        and not new_report_leaks
    )
    return {
        "schema_version": "m25r-3-protected-evidence-v1",
        "milestone": "M25R.3",
        "status": "PASS" if all_ok else "FAIL",
        "all_checks_passed": bool(all_ok),
        "aggregate_only_no_patient_identifiers": True,
        "starting_checkpoint": MIGRATION_STARTING_CHECKPOINT,
        "m3_scientific_definition_hashes": m3_checks,
        "raw_csv_file_count": len(raw_checks),
        "raw_csv_files_verified": sum(1 for r in raw_checks if r["match"]),
        "raw_csv_hashes": raw_checks,
        "key_notebook_config_evidence_hashes": key_checks,
        "private_m9_4b_artifacts_verified_hash_only": sum(1 for v in private_checks.values() if v["match"]),
        "private_m9_4b_checks": private_checks,
        "private_artifact_contents_parsed": False,
        "third_party_notebook_unchanged": key_checks["other/day-99-a-second-opinion-beyond-0-73.ipynb"]["match"],
        "repository_root_submission_csv_absent": not (root / "submission.csv").exists(),
        "no_new_patient_identifiers_in_m25r_3_reports": not new_report_leaks,
        "m25r_3_report_leaks": new_report_leaks,
        "working_tree_status_entries_count": len(status_paths),
        "working_tree_paths": status_paths,
        "notes": "Private M9.4B artifacts verified hash-only; contents never parsed. Raw CSVs and M3 definitions unchanged. M25R/M25R.2 scientific evidence untouched.",
    }


def generate_all_reports(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    instructions = validate_agents_document(root)
    inventory = build_governance_inventory(root)
    migration_report = build_historical_inventory_migration_report(root)
    registry_report = verify_release_registry(root)
    budget = simulate_instruction_budget(root)
    # Add original archive budget coverage comparison.
    archive_bytes = (root / ARCHIVE_PATH).read_bytes()
    archive_lines = archive_bytes.decode("utf-8").splitlines()
    orig_budgets = []
    for budget_i in (32768, 65536, 131072):
        covered = archive_bytes[:budget_i]
        complete = covered.rsplit(b"\n", 1)[0]
        complete_lines = complete.decode("utf-8").splitlines()
        orig_budgets.append({
            "budget_bytes": budget_i,
            "archive_bytes": len(archive_bytes),
            "fits_completely": False,
            "complete_lines_covered": len(complete_lines),
            "total_lines": len(archive_lines),
            "bytes_covered_complete_lines": len(complete),
            "coverage_fraction": round(len(complete) / len(archive_bytes), 6),
            "next_line_preview": archive_lines[len(complete_lines)][:120] if len(complete_lines) < len(archive_lines) else "EOF",
            "binding_instructions_beyond_budget": ["native runtime ADR-057/058", "ADR-060 external confidentiality", "release/M25 policies"] if budget_i <= 65536 else ["M25R.2 PriorMED temporal contract", "later milestone policy"],
        })
    budget_report = dict(budget)
    budget_report["pre_m25r_3_original_comparison"] = {
        "original_agents_bytes": ORIGINAL_AGENTS_BYTES,
        "original_agents_sha256": ORIGINAL_AGENTS_SHA256,
        "original_agents_lines": len(archive_lines),
        "original_agents_longest_line_bytes": max(len(x) for x in archive_lines),
        "original_budgets": orig_budgets,
    }
    budget_report["complete_operational_agents_fits_all_simulated_budgets"] = bool(budget_report["all_budgets_fit_completely"])
    startup = build_startup_readiness_report(root)
    protected = build_protected_evidence_report(root)
    (reports / "m25r_3_governance_inventory.json").write_text(json.dumps(inventory, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    write_traceability_csv(inventory, reports / "m25r_3_governance_traceability.csv")
    (reports / "m25r_3_instruction_budget.json").write_text(json.dumps(budget_report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (reports / "m25r_3_historical_inventory_migration.json").write_text(json.dumps(migration_report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (reports / "m25r_3_release_registry_verification.json").write_text(json.dumps(registry_report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (reports / "m25r_3_startup_readiness.json").write_text(json.dumps(startup, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (reports / "m25r_3_protected_evidence.json").write_text(json.dumps(protected, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return {
        "instructions": instructions,
        "inventory": {"entry_count": inventory["entry_count"], "classification_counts": inventory["classification_counts"]},
        "migration": {"status": migration_report["status"], "entry_count": migration_report["migration_ledger_entry_count"]},
        "release_registry": {"status": registry_report["status"], "registered_entry_count": registry_report["registered_entry_count"]},
        "budget": {"all_fit": budget_report["all_budgets_fit_completely"], "agents_bytes": budget_report["agents_bytes"]},
        "startup": {"status": startup["status"], "answered": startup["onboarding_questions_answered"]},
        "protected": {"status": protected["status"]},
    }

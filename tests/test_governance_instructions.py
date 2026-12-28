from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from novartis_pfs.governance.instructions import (
    ARCHIVE_INDEX_PATH,
    ARCHIVE_METADATA_PATH,
    ARCHIVE_PATH,
    GOVERNANCE_VERSION,
    HARD_MAX_BYTES,
    ORIGINAL_AGENTS_BYTES,
    ORIGINAL_AGENTS_SHA256,
    REQUIRED_SECTIONS,
    TARGET_MAX_BYTES,
    TARGET_MIN_BYTES,
    WARNING_THRESHOLD_BYTES,
    InstructionGovernanceError,
    evaluate_size_limits,
    simulate_instruction_budget,
    validate_agents_document,
)

ROOT = Path(__file__).resolve().parents[1]


def test_agents_compact_size_sections_and_links() -> None:
    raw = (ROOT / "AGENTS.md").read_bytes()
    assert len(raw) <= HARD_MAX_BYTES == 25000
    assert len(raw) <= WARNING_THRESHOLD_BYTES == 20000
    assert TARGET_MIN_BYTES <= len(raw) <= TARGET_MAX_BYTES == 20000
    text = raw.decode("utf-8")
    assert f"Governance-Version: `{GOVERNANCE_VERSION}`" in text
    # All 23 required operational sections present with no missing required section.
    headings = re.findall(r"^## (.+)$", text, flags=re.M)
    assert len(headings) == len(REQUIRED_SECTIONS) == 23
    for section in REQUIRED_SECTIONS:
        assert f"## {section}" in text, section
    # No placeholder/unfinished mandatory content.
    assert not re.search(r"\b(TODO|TBD|FIXME|PLACEHOLDER|XXX)\b", text, flags=re.I)
    # Size policy helper: warning threshold at >20,000, hard max >25,000.
    at_limit = evaluate_size_limits(20000)
    assert at_limit["warning_triggered"] is False and at_limit["within_hard_max"] is True
    warned = evaluate_size_limits(20001)
    assert warned["warning_triggered"] is True and warned["within_hard_max"] is True and warned["warnings"]
    hard = evaluate_size_limits(25001)
    assert hard["hard_max_exceeded"] is True and hard["within_hard_max"] is False
    with pytest.raises(InstructionGovernanceError):
        evaluate_size_limits(0)


def test_governance_validation_pass_internal_links_and_safety_rules() -> None:
    res = validate_agents_document(ROOT)
    assert res["status"] == "PASS" and res["all_checks_passed"] is True
    assert res["within_target_range"] is True and res["within_hard_max"] is True
    assert res["warnings"] == []
    assert res["top_level_sections"] == 23
    assert res["required_sections_present"] == 23
    assert res["broken_internal_links"] == []
    assert len(res["internal_documentation_links"]) >= 10
    assert res["no_placeholders"] is True
    assert res["essential_safety_tokens_present"] >= 30
    assert res["governance_version"] == GOVERNANCE_VERSION
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    # Critical authority, privacy, temporal, metric, runtime and release safety rules.
    for token in (
        "Project Owner",
        "confirmation partition was consumed once in authorized M9.4B",
        "No further",
        "Day 99",
        "0.5 * C_trial + 0.5 * C_registry",
        "Higher prediction means earlier progression risk",
        "Never commit",
        "no patient IDs",
        "External data/models require",
        "current Owner authorization is CPU-only",
        "Kaggle Native Runtime First Policy",
        "Leave Kaggle Install dependencies completely empty",
        "never use runtime pip",
        "All current and future Kaggle notebooks must contain human-readable Python source code organized into ordinary executable notebook cells",
        "Base64-encoded source code",
        "Compressed source-code payloads",
        "Embedded ZIP archives",
        "Runtime extraction or reconstruction of project modules",
        "Dynamic execution of source-code strings through exec()",
        "Obfuscated Python code",
        "Runtime imports from the local project repository",
        "no patient IDs",
        "zero failures",
        "zero unauthorized skips",
        "push normally",
        "M25R.3",
    ):
        assert token.lower() in text.lower(), token
    # Governance archive is not an automatically discoverable AGENTS.md.
    assert (ROOT / ARCHIVE_PATH).name != "AGENTS.md"
    assert not (ROOT / "docs/governance/archive/AGENTS.md").exists()
    # All explicit docs referenced by the contract exist.
    for rel in (
        "docs/GOVERNANCE.md",
        "docs/PROJECT_MAP.md",
        "docs/STATUS.md",
        "docs/ARCHITECTURE.md",
        "docs/DECISIONS.md",
        "docs/VALIDATION.md",
        "docs/ROADMAP.md",
        "configs/notebook_release_registry.json",
        "configs/m25r_3_historical_migration.json",
    ):
        assert (ROOT / rel).is_file(), rel


def test_historical_archive_exact_checksum_metadata_and_non_active_label() -> None:
    src_sha = "5ed919c072f6536ce83a431bc2daa8e3552d6318fcd29d60316ae92c05fe4e0e"
    assert ORIGINAL_AGENTS_SHA256 == src_sha
    assert ORIGINAL_AGENTS_BYTES == 295468
    archived = (ROOT / ARCHIVE_PATH).read_bytes()
    import hashlib
    assert len(archived) == ORIGINAL_AGENTS_BYTES
    assert hashlib.sha256(archived).hexdigest() == ORIGINAL_AGENTS_SHA256
    meta = json.loads((ROOT / ARCHIVE_METADATA_PATH).read_text(encoding="utf-8"))
    assert meta["source_sha256"] == meta["archive_sha256"] == ORIGINAL_AGENTS_SHA256
    assert meta["byte_count"] == ORIGINAL_AGENTS_BYTES
    assert "NOT_ACTIVE" in meta["status"]
    assert "historical" in meta["automatic_discovery_warning"].lower()
    idx = (ROOT / ARCHIVE_INDEX_PATH).read_text(encoding="utf-8")
    assert "NOT ACTIVE INSTRUCTIONS" in idx
    assert ORIGINAL_AGENTS_SHA256 in idx
    assert "AGENTS_pre_M25R_3.md" in idx
    # The archive preserves original multi-section structure as historical reference only.
    assert archived.decode("utf-8").startswith("# AGENTS.md — Novartis Breast Cancer Progression Prediction")


def test_instruction_budget_simulation_all_budgets_fit_completely() -> None:
    sim = simulate_instruction_budget(ROOT)
    assert sim["status"] == "PASS" and sim["all_budgets_fit_completely"] is True
    assert sim["simulation_kind"] == "LOCAL_INSTRUCTION_BUDGET_SIMULATION_ONLY_NOT_EXTERNAL_AGENT_STARTUP_VALIDATION"
    budgets = {b["budget_bytes"]: b for b in sim["budgets"]}
    assert sorted(budgets) == [32768, 65536, 131072]
    for b in budgets.values():
        assert b["fits_completely"] is True
        assert b["agents_bytes"] <= b["budget_bytes"]
        assert b["coverage_fraction"] == 1.0
        assert b["binding_instructions_beyond_budget"] == []
        assert b["remaining_bytes"] == b["budget_bytes"] - b["agents_bytes"]
    # Pre-M25R.3 comparison is recorded in the report and must show incomplete coverage there.
    budget_report = json.loads((ROOT / "reports/m25r_3_instruction_budget.json").read_text(encoding="utf-8"))
    orig = budget_report["pre_m25r_3_original_comparison"]
    assert orig["original_agents_bytes"] == ORIGINAL_AGENTS_BYTES
    orig_by_budget = {b["budget_bytes"]: b for b in orig["original_budgets"]}
    assert all(not b["fits_completely"] for b in orig_by_budget.values())
    assert orig_by_budget[32768]["complete_lines_covered"] == 106
    assert orig_by_budget[65536]["complete_lines_covered"] == 137
    assert orig_by_budget[131072]["complete_lines_covered"] == 225

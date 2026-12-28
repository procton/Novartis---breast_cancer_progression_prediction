"""Compact operational instruction contract validation and startup-budget simulation."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

GOVERNANCE_VERSION = "m25r3-1"
AGENTS_PATH = "AGENTS.md"
ARCHIVE_PATH = "docs/governance/archive/AGENTS_pre_M25R_3.md"
ARCHIVE_INDEX_PATH = "docs/governance/archive/INDEX.md"
ARCHIVE_METADATA_PATH = "docs/governance/archive/archive_metadata.json"
ORIGINAL_AGENTS_SHA256 = "5ed919c072f6536ce83a431bc2daa8e3552d6318fcd29d60316ae92c05fe4e0e"
ORIGINAL_AGENTS_BYTES = 295468
TARGET_MIN_BYTES = 12000
TARGET_MAX_BYTES = 20000
WARNING_THRESHOLD_BYTES = 20000
HARD_MAX_BYTES = 25000
REQUIRED_SECTIONS = (
    "1. Project identity and competition objective",
    "2. Roles and responsibilities",
    "3. Authorization and milestone boundaries",
    "4. Authoritative documentation index",
    "5. Mandatory startup workflow",
    "6. Development and validation partition restrictions",
    "7. Confirmation partition consumed status",
    "8. Day-99 temporal eligibility",
    "9. Competition metric and risk direction",
    "10. Registry versus trial interpretation",
    "11. Data privacy and masked-code restrictions",
    "12. External data eligibility and confidentiality",
    "13. CPU-only current operational policy",
    "14. Kaggle Native Runtime First Policy",
    "15. Notebook readability and deterministic generation",
    "16. Historical artifact preservation",
    "17. Experiment reproducibility and candidate locking",
    "18. Scientific evidence and uncertainty reporting",
    "19. Regression requirements",
    "20. Git and private publication workflow",
    "21. Stop conditions and escalation",
    "22. Required mission completion report",
    "23. Documentation maintenance rules",
)
REQUIRED_DOC_PATHS = (
    "docs/GOVERNANCE.md",
    "docs/PROJECT_MAP.md",
    "docs/STATUS.md",
    "docs/ARCHITECTURE.md",
    "docs/DECISIONS.md",
    "docs/VALIDATION.md",
    "docs/EXPERIMENTS.md",
    "docs/ROADMAP.md",
    "docs/DATA_SCHEMA.md",
    "docs/COMPETITION.md",
    "docs/governance/archive/INDEX.md",
    "docs/governance/archive/archive_metadata.json",
    ARCHIVE_PATH,
    "configs/notebook_release_registry.json",
    "configs/m25r_3_historical_migration.json",
)
REQUIRED_SAFETY_TOKENS = (
    "/kaggle/input/competitions/novartis-breastcancer",
    "Internet access is prohibited",
    "Install dependencies",
    "custom wheelhouses and offline wheel bundles are unnecessary",
    "no runtime pip installation commands",
    "import required third-party libraries directly",
    "All current and future Kaggle notebooks must contain human-readable Python source code organized into ordinary executable notebook cells",
    "Base64-encoded source code",
    "Compressed source-code payloads",
    "Embedded ZIP archives",
    "Runtime extraction or reconstruction of project modules",
    "Dynamic execution of source-code strings through exec()",
    "Obfuscated Python code",
    "Runtime imports from the local project repository",
    "Kaggle Native Runtime First Policy",
    "preinstalled",
    "supersedes",
    "ADR-057",
    "ADR-058",
    "never replace or reinstall native",
    "no runtime pip",
    "registry-based",
    "Discover the actual native runtime",
    "independently validated",
    "Never modify Kaggle base libraries to force compatibility",
    "unsupported profiles",
    "request Architect review",
    "Leave Kaggle Install dependencies completely empty",
    "974 patients (515 events, 459",
    "172-patient confirmation partition",
    "M9.4B",
    "Day 99",
    "0.5 * C_trial + 0.5 * C_registry",
    "Higher prediction means earlier progression risk",
    "registry-to-trial transportability",
    "ADR-060",
    "M12A.1",
    "P1",
    "P2",
    "P3",
    "notebooks/releases/",
    "notebooks/research/",
    "M25B.1",
    "ADR-090",
    "M19",
    "M25R.3",
    "Historical artifact preservation",
    "no patient IDs",
)
PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|FIXME|PLACEHOLDER|XXX|INSERT HERE|\[insert[^\]]*\])\b", re.I)
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
SECTION_HEADING_RE = re.compile(r"^## (.+)$", re.M)


class InstructionGovernanceError(ValueError):
    """Compact governance instructions or historical archive fail validation."""


def evaluate_size_limits(byte_count: int) -> dict[str, Any]:
    """Evaluate compact AGENTS size policy (warning at >20,000, hard max 25,000)."""
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 1:
        raise InstructionGovernanceError("byte_count must be a positive integer")
    warnings: list[str] = []
    if byte_count > WARNING_THRESHOLD_BYTES:
        warnings.append(f"AGENTS.md exceeds 20,000-byte warning threshold: {byte_count}")
    if byte_count < TARGET_MIN_BYTES:
        warnings.append(f"AGENTS.md below 12,000-byte target: {byte_count}")
    return {
        "byte_count": byte_count,
        "target_min_bytes": TARGET_MIN_BYTES,
        "target_max_bytes": TARGET_MAX_BYTES,
        "warning_threshold_bytes": WARNING_THRESHOLD_BYTES,
        "hard_max_bytes": HARD_MAX_BYTES,
        "within_target_range": TARGET_MIN_BYTES <= byte_count <= TARGET_MAX_BYTES,
        "warning_triggered": byte_count > WARNING_THRESHOLD_BYTES,
        "within_hard_max": byte_count <= HARD_MAX_BYTES,
        "hard_max_exceeded": byte_count > HARD_MAX_BYTES,
        "warnings": warnings,
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_links(root: Path, text: str) -> tuple[list[str], list[str]]:
    links: list[str] = []
    broken: list[str] = []
    for raw in LINK_RE.findall(text):
        target = raw.strip().split("#", 1)[0].strip("` ")
        if not target or target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        links.append(target)
        p = (root / target).resolve()
        try:
            p.relative_to(root.resolve())
        except ValueError:
            broken.append(f"{raw} (escapes repository)")
            continue
        if not p.exists():
            broken.append(raw)
    return sorted(set(links)), sorted(set(broken))


def validate_agents_document(
    repo_root: str | Path = ".",
    *,
    agents_path: str | Path = AGENTS_PATH,
    archive_path: str | Path = ARCHIVE_PATH,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    ap = Path(agents_path)
    if not ap.is_absolute():
        ap = root / ap
    arcp = Path(archive_path)
    if not arcp.is_absolute():
        arcp = root / arcp
    if not ap.is_file():
        raise InstructionGovernanceError(f"Compact AGENTS instruction file missing: {ap}")
    raw = ap.read_bytes()
    size = len(raw)
    if size > HARD_MAX_BYTES:
        raise InstructionGovernanceError(
            f"AGENTS.md exceeds hard maximum {HARD_MAX_BYTES} bytes: {size}"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InstructionGovernanceError(f"AGENTS.md is not valid UTF-8: {exc}") from exc
    sha = _sha256_bytes(raw)
    lines = text.splitlines()
    longest_len = max((len(line) for line in lines), default=0)
    longest_line_no = (max(range(len(lines)), key=lambda i: len(lines[i])) + 1) if lines else 0
    size_policy = evaluate_size_limits(size)
    warnings = list(size_policy["warnings"])
    if not re.search(rf"^Governance-Version: `{re.escape(GOVERNANCE_VERSION)}`", text, flags=re.M):
        raise InstructionGovernanceError("Recognized governance version marker missing in AGENTS.md")
    headings = [m.group(1).strip() for m in re.finditer(r"^## (.+)$", text, flags=re.M)]
    missing_sections = [s for s in REQUIRED_SECTIONS if s not in headings]
    if missing_sections:
        raise InstructionGovernanceError(f"AGENTS.md missing required operational sections: {missing_sections}")
    extra_unnumbered = [h for h in headings if not re.match(r"^\d+\.\s", h)]
    if extra_unnumbered:
        raise InstructionGovernanceError(f"AGENTS.md has unexpected extra top-level sections: {extra_unnumbered}")
    placeholders = sorted(set(m.group(0) for m in PLACEHOLDER_RE.finditer(text)))
    if placeholders:
        raise InstructionGovernanceError(f"AGENTS.md contains placeholder/unfinished markers: {placeholders}")
    missing_tokens = [t for t in REQUIRED_SAFETY_TOKENS if t not in text]
    if missing_tokens:
        raise InstructionGovernanceError(f"AGENTS.md missing essential safety/operational tokens: {missing_tokens[:8]}")
    links, broken_links = _check_links(root, text)
    if broken_links:
        raise InstructionGovernanceError(f"AGENTS.md has broken internal documentation links: {broken_links}")
    missing_docs = [rel for rel in REQUIRED_DOC_PATHS if not (root / rel).is_file()]
    if missing_docs:
        raise InstructionGovernanceError(f"Required governance documents missing: {missing_docs}")
    # Historical archive must be an exact immutable copy of the pre-M25R.3 file.
    if not arcp.is_file():
        raise InstructionGovernanceError(f"Historical AGENTS archive missing: {arcp}")
    arc_bytes = arcp.read_bytes()
    arc_sha = _sha256_bytes(arc_bytes)
    if len(arc_bytes) != ORIGINAL_AGENTS_BYTES or arc_sha != ORIGINAL_AGENTS_SHA256:
        raise InstructionGovernanceError("Historical AGENTS archive is not byte-identical to original")
    if arcp.name == "AGENTS.md":
        raise InstructionGovernanceError("Archived instructions must not be named AGENTS.md")
    # No automatically discoverable archived copy may exist under governance docs.
    gov_dir = root / "docs/governance"
    if gov_dir.is_dir():
        for p in gov_dir.rglob("AGENTS.md"):
            raise InstructionGovernanceError(f"Automatically discoverable archived AGENTS.md present: {p}")
    meta_path = root / ARCHIVE_METADATA_PATH
    if not meta_path.is_file():
        raise InstructionGovernanceError("Archive metadata missing")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise InstructionGovernanceError(f"Invalid archive metadata JSON: {exc}") from exc
    if (
        meta.get("source_sha256") != ORIGINAL_AGENTS_SHA256
        or meta.get("archive_sha256") != ORIGINAL_AGENTS_SHA256
        or meta.get("byte_count") != ORIGINAL_AGENTS_BYTES
        or arc_sha != meta.get("archive_sha256")
        or "NOT_ACTIVE" not in str(meta.get("status", ""))
    ):
        raise InstructionGovernanceError("Archive metadata does not match immutable archived bytes")
    idx_path = root / ARCHIVE_INDEX_PATH
    if not idx_path.is_file():
        raise InstructionGovernanceError("Archive index missing")
    idx_text = idx_path.read_text(encoding="utf-8")
    if "NOT ACTIVE INSTRUCTIONS" not in idx_text or ORIGINAL_AGENTS_SHA256 not in idx_text:
        raise InstructionGovernanceError("Archive index does not mark archive historical/not-active with exact SHA")
    return {
        "schema_version": "m25r-3-instruction-governance-v1",
        "status": "PASS",
        "all_checks_passed": True,
        "governance_version": GOVERNANCE_VERSION,
        "agents_path": AGENTS_PATH,
        "agents_sha256": sha,
        "agents_bytes": size,
        "agents_lines": len(lines),
        "target_min_bytes": TARGET_MIN_BYTES,
        "target_max_bytes": TARGET_MAX_BYTES,
        "warning_threshold_bytes": WARNING_THRESHOLD_BYTES,
        "hard_max_bytes": HARD_MAX_BYTES,
        "within_target_range": TARGET_MIN_BYTES <= size <= TARGET_MAX_BYTES,
        "within_hard_max": size <= HARD_MAX_BYTES,
        "warnings": warnings,
        "top_level_sections": len(headings),
        "required_sections_present": len(REQUIRED_SECTIONS),
        "missing_required_sections": [],
        "no_placeholders": True,
        "internal_documentation_links": links,
        "broken_internal_links": [],
        "essential_safety_tokens_present": len(REQUIRED_SAFETY_TOKENS),
        "longest_line_bytes": longest_len,
        "longest_line_number": longest_line_no,
        "archive_path": ARCHIVE_PATH,
        "archive_sha256": arc_sha,
        "archive_bytes": len(arc_bytes),
        "archive_byte_identical_to_original": True,
        "archive_marked_historical_not_active": True,
        "archive_auto_discovery_safe": True,
        "original_agents_sha256": ORIGINAL_AGENTS_SHA256,
        "original_agents_bytes": ORIGINAL_AGENTS_BYTES,
        "size_reduction_bytes": ORIGINAL_AGENTS_BYTES - size,
        "size_reduction_percent": round(100.0 * (ORIGINAL_AGENTS_BYTES - size) / ORIGINAL_AGENTS_BYTES, 4),
        "placeholder_scan_clean": True,
        "documentation_present": True,
    }


def simulate_instruction_budget(
    repo_root: str | Path = ".",
    budgets: Sequence[int] = (32768, 65536, 131072),
    *,
    agents_path: str | Path = AGENTS_PATH,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    ap = Path(agents_path)
    if not ap.is_absolute():
        ap = root / ap
    raw = ap.read_bytes()
    text = raw.decode("utf-8")
    lines = text.splitlines()
    results = []
    for budget in budgets:
        budget_i = int(budget)
        covered = raw[:budget_i]
        complete = covered.rsplit(b"\n", 1)[0] if len(covered) < len(raw) else raw
        complete_lines = complete.decode("utf-8").splitlines() if complete else []
        fits = len(raw) <= budget_i
        results.append({
            "budget_bytes": budget_i,
            "agents_bytes": len(raw),
            "fits_completely": fits,
            "remaining_bytes": budget_i - len(raw) if fits else 0,
            "overage_bytes": 0 if fits else len(raw) - budget_i,
            "complete_lines_covered": len(complete_lines) if fits else len(complete_lines),
            "total_lines": len(lines),
            "coverage_fraction": 1.0 if fits else round(len(complete) / len(raw), 6),
            "binding_instructions_beyond_budget": [] if fits else ["INCOMPLETE_LOAD"],
        })
    return {
        "schema_version": "m25r-3-instruction-budget-v1",
        "status": "PASS" if all(r["fits_completely"] for r in results) else "FAIL",
        "all_budgets_fit_completely": all(r["fits_completely"] for r in results),
        "agents_bytes": len(raw),
        "agents_sha256": _sha256_bytes(raw),
        "simulation_kind": "LOCAL_INSTRUCTION_BUDGET_SIMULATION_ONLY_NOT_EXTERNAL_AGENT_STARTUP_VALIDATION",
        "budgets": results,
    }

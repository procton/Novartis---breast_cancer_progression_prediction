"""Scoped versioned M33A temporal-information audit deliverable verification."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

M33A_AUDIT_IDENTIFIER = "M33A"
M33A_STARTING_GIT_SHA = "c40331487b8e5da2ebea7dd1e2706b1341b941e6"
M33A_CONFIG_PATH = "configs/m33a_temporal_information.json"
M33A_SCRIPT_PATH = "scripts/run_m33a_temporal_audit.py"
M33A_TEST_PREFIX = "tests/test_m33a_"
M33A_REPORT_MD = "reports/M33A_temporal_information_discovery.md"
M33A_COVERAGE_CSV = "reports/m33a_temporal_coverage.csv"
M33A_DIAGNOSTICS_JSON = "reports/m33a_information_diagnostics.json"
M33A_SHORTLIST_JSON = "reports/m33a_shortlist.json"
M33A_AUTHORIZED_REPORT_PATHS = (
    M33A_REPORT_MD,
    M33A_COVERAGE_CSV,
    M33A_DIAGNOSTICS_JSON,
    M33A_SHORTLIST_JSON,
)
M33A_AUTHORIZED_EXACT = (
    M33A_CONFIG_PATH,
    M33A_SCRIPT_PATH,
    *M33A_AUTHORIZED_REPORT_PATHS,
)
M33A_AUTHORIZED_NEW_PREFIXES = (M33A_TEST_PREFIX,)
M33A_ALLOWED_NEW_CSV = frozenset({M33A_COVERAGE_CSV})
ALLOWED_FINAL_STATUSES = frozenset({
    "M33A_DISTINCT_TEMPORAL_INFORMATION_IDENTIFIED",
    "M33A_LIMITED_TEMPORAL_INFORMATION_IDENTIFIED",
    "M33A_TEMPORAL_INFORMATION_ALREADY_REPRESENTED",
    "M33A_INSUFFICIENT_LONGITUDINAL_SUPPORT",
    "M33A_BLOCKED_INTEGRITY_OR_BUDGET",
})
PROHIBITED_SUFFIXES = (
    ".ipynb", ".xlsx", ".xls", ".joblib", ".pkl", ".pickle", ".parquet",
    ".feather", ".zip", ".gz", ".tar", ".bin", ".so", ".dll", ".exe",
    ".pyc", ".npz", ".npy", ".onnx", ".pt", ".pth", ".safetensors",
)
_PATIENT_ID_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
_PROTECTED_MARKERS = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")
_REQUIRED_HEADINGS = (
    "Executive conclusion",
    "Historical novelty assessment",
    "Pairwise coverage matrix",
    "Three-modality coverage",
    "Joint-change support",
    "Redundancy diagnostics",
    "Temporal destruction results",
    "Documentation dependence",
    "Ranked shortlist",
    "Explicit recommendation",
)


class M33AAuthorizationError(ValueError):
    """Invalid or unauthorized M33A deliverable layout."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _has_symlink_component(root: Path, rel: str) -> bool:
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def authorize_new_path(rel: str) -> bool:
    if not isinstance(rel, str) or not rel:
        return False
    if "\\\\" in rel or rel.startswith("/") or ".." in rel.split("/"):
        return False
    if any(rel.startswith(pref) for pref in ("data/", "notebooks/", "artifacts/", "experiments/", "kaggle_datasets/", "other/", ".git/", ".venv/", "submissions/")):
        return False
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M33A_ALLOWED_NEW_CSV:
        return False
    if rel in M33A_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M33A_AUTHORIZED_NEW_PREFIXES)


def verify_m33a_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in M33A_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m33a_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m33a_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})
    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            name = p.name
            if name.startswith("m33a_") or name.startswith("M33A_"):
                rel = p.relative_to(root).as_posix()
                if rel not in M33A_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m33a_report_path:{rel}")
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        for p in sorted(tests_dir.glob("test_m33a_*")):
            if "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                failures.append(f"symlink_rejected:{rel}")
            if p.suffix.lower() in PROHIBITED_SUFFIXES:
                failures.append(f"prohibited_suffix:{rel}")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M33A_AUTHORIZED_REPORT_PATHS:
        p = root / rel
        if not p.is_file() or p.is_symlink():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            failures.append(f"unreadable_report:{rel}")
            continue
        if _PATIENT_ID_RE.search(text):
            privacy_hits.append(rel)
        if _PROTECTED_MARKERS.search(text):
            marker_hits.append(rel)
        if '"USUBJID"' in text or "USUBJID" in text:
            failures.append(f"usubjid_literal_in_m33a_report:{rel}")
        if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in text):
            failures.append(f"non_text_control_character:{rel}")
    for rel in privacy_hits:
        failures.append(f"patient_identifier_pattern_in_m33a_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m33a_report:{rel}")

    def _json(rel: str) -> dict[str, Any] | None:
        p = root / rel
        if not p.is_file() or p.is_symlink():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    diag = _json(M33A_DIAGNOSTICS_JSON)
    short = _json(M33A_SHORTLIST_JSON)
    if diag is None:
        if require_complete:
            failures.append("m33a_diagnostics_missing_or_unreadable")
    else:
        status = diag.get("final_status")
        if status not in ALLOWED_FINAL_STATUSES:
            failures.append("m33a_final_status_invalid")
        if diag.get("status_token") != status:
            failures.append("m33a_status_token_mismatch")
        if diag.get("outcome_blind") is not True or diag.get("outcomes_loaded") is not False:
            failures.append("m33a_outcome_blind_contract_failed")
        if diag.get("no_patient_identifiers") is not True:
            failures.append("m33a_no_patient_identifier_contract_failed")
        if diag.get("privacy_scan", {}).get("clean") is not True:
            failures.append("m33a_privacy_scan_failed")
        runtime = diag.get("runtime", {})
        if runtime.get("within_wall_budget") is not True:
            failures.append("m33a_wall_budget_failed")
        if runtime.get("within_hard_rss_limit") is not True:
            failures.append("m33a_memory_budget_failed")
        if diag.get("historical_novelty", {}).get("requested_features") is None:
            failures.append("m33a_historical_novelty_missing")
        # Required key empirical sections present.
        for key in (
            "timeline_support", "primary_pair_coverage_7d", "triple_coverage",
            "joint_change_support", "redundancy_diagnostics", "temporal_destruction",
            "schedule_sensitivity", "shortlist",
        ):
            if key not in diag:
                failures.append(f"m33a_diagnostics_missing_section:{key}")
    if short is None:
        if require_complete:
            failures.append("m33a_shortlist_missing_or_unreadable")
    else:
        if short.get("status_token") != (diag or {}).get("final_status"):
            failures.append("m33a_shortlist_status_mismatch")
        if short.get("aggregate_only_no_patient_identifiers") is not True:
            failures.append("m33a_shortlist_privacy_contract_failed")
        recs = short.get("recommended_concepts", [])
        if not isinstance(recs, list) or len(recs) > 5:
            failures.append("m33a_shortlist_max_five_violation")
        elif len({r.get("concept_id") for r in recs}) != len(recs):
            failures.append("m33a_shortlist_duplicate_concepts")
    md_path = root / M33A_REPORT_MD
    if not md_path.is_file():
        if require_complete:
            failures.append("m33a_markdown_report_missing")
    else:
        try:
            md = md_path.read_text(encoding="utf-8")
            for heading in _REQUIRED_HEADINGS:
                if heading not in md:
                    failures.append(f"m33a_markdown_heading_missing:{heading}")
            if "Final status token" not in md:
                failures.append("m33a_markdown_status_token_missing")
        except Exception:
            failures.append("m33a_markdown_report_unreadable")
    csv_path = root / M33A_COVERAGE_CSV
    if not csv_path.is_file():
        if require_complete:
            failures.append("m33a_coverage_csv_missing")
    else:
        try:
            lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
            if len(lines) - 1 != 280:
                failures.append("m33a_coverage_csv_row_count")
            if not lines or not lines[0].startswith("row_type,row_id,primary_id,modalities,label,tolerance_days,"):
                failures.append("m33a_coverage_csv_header")
        except Exception:
            failures.append("m33a_coverage_csv_unreadable")
    # Config mandatory authorization/predeclaration flags.
    cfg_path = root / M33A_CONFIG_PATH
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg.get("milestone") != "M33A" or cfg.get("starting_checkpoint") != M33A_STARTING_GIT_SHA:
                failures.append("m33a_config_identity_mismatch")
            if cfg.get("scope", {}).get("outcome_blind") is not True:
                failures.append("m33a_config_outcome_blind_false")
            if cfg.get("scope", {}).get("no_model_training") is not True:
                failures.append("m33a_config_no_model_training_false")
        except Exception:
            failures.append("m33a_config_unreadable")
    else:
        if require_complete:
            failures.append("m33a_config_missing")
    passed = not failures
    return {
        "schema_version": "m33a-deliverable-verification-v1",
        "audit_identifier": M33A_AUDIT_IDENTIFIER,
        "starting_git_sha": M33A_STARTING_GIT_SHA,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(set(failures)),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M33A_AUTHORIZED_EXACT),
        "registered_report_count": len(M33A_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M33A_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "final_status": (diag or {}).get("final_status"),
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "files": verified,
    }

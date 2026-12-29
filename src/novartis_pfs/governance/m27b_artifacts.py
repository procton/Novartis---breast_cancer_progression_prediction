"""Scoped versioned M27B deliverable authorization and integrity verification."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

M27B_AUDIT_IDENTIFIER = "M27B"
M27B_STARTING_GIT_SHA = "f7bb112c8dd1964aa1634854a57d0f712cd8da2e"
M27B_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/m27b/",
    "tests/test_m27b_",
)
M27B_AUTHORIZED_REPORT_PATHS = (
    "reports/m27b_reference_verification.json",
    "reports/m27b_ecog_novelty_audit.json",
    "reports/m27b_ecog_support.json",
    "reports/m27b_crossfit_integrity.json",
    "reports/m27b_numerical_verification.json",
    "reports/m27b_coefficient_diagnostics.json",
    "reports/m27b_cv_results.json",
    "reports/m27b_paired_comparisons.json",
    "reports/m27b_partial_likelihood.json",
    "reports/m27b_robustness_results.json",
    "reports/m27b_complementarity.json",
    "reports/m27b_candidate_comparison.csv",
    "reports/m27b_runtime_resources.json",
    "reports/m27b_decision.json",
    "reports/M27B_ecog_incremental_risk_correction.md",
    "reports/m27b_protected_evidence.json",
)
M27B_AUTHORIZED_EXACT = (
    "configs/m27b_ecog_incremental_risk.json",
    "scripts/run_m27b_campaign.py",
) + M27B_AUTHORIZED_REPORT_PATHS
M27B_ALLOWED_NEW_CSV = frozenset({"reports/m27b_candidate_comparison.csv"})
PROHIBITED_SUFFIXES = (
    ".ipynb", ".xlsx", ".xls", ".joblib", ".pkl", ".pickle", ".parquet",
    ".feather", ".zip", ".gz", ".tar", ".bin", ".so", ".dll", ".exe",
    ".pyc", ".npz", ".npy", ".onnx", ".pt", ".pth", ".safetensors",
)
FORBIDDEN_PREFIXES = (
    "data/", "notebooks/", "artifacts/", "experiments/", "kaggle_datasets/",
    "other/", ".git/", ".venv/", "submissions/",
)
_PATIENT_ID_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
_PROTECTED_MARKERS = re.compile(
    r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})"
)


class M27BAuthorizationError(ValueError):
    """Invalid or unauthorized M27B deliverable layout."""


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
    """Return True iff rel is an explicitly authorized M27B new path."""
    if not isinstance(rel, str) or not rel:
        return False
    if "\\" in rel or rel.startswith("/") or ".." in rel.split("/"):
        return False
    if any(rel.startswith(pref) for pref in FORBIDDEN_PREFIXES):
        return False
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M27B_ALLOWED_NEW_CSV:
        return False
    if rel in M27B_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M27B_AUTHORIZED_NEW_PREFIXES)


def verify_m27b_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in M27B_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m27b_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m27b_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})

    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            if p.name.startswith("m27b_") or p.name.startswith("M27B_"):
                rel = p.relative_to(root).as_posix()
                if rel not in M27B_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m27b_report_path:{rel}")

    for base_rel in ("reports", "src/novartis_pfs/m27b", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts:
                continue
            if p.is_symlink():
                rel = p.relative_to(root).as_posix()
                if rel.startswith(("reports/m27b_", "reports/M27B_")) or rel in M27B_AUTHORIZED_EXACT:
                    failures.append(f"symlink_rejected:{rel}")
                continue
            if p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if (rel.startswith("reports/m27b_") or rel.startswith("reports/M27B_")
                    or rel in M27B_AUTHORIZED_EXACT or rel.startswith("tests/test_m27b_")
                    or rel.startswith("src/novartis_pfs/m27b/")):
                if rel.lower().endswith(PROHIBITED_SUFFIXES) and rel not in M27B_ALLOWED_NEW_CSV:
                    failures.append(f"prohibited_suffix:{rel}")

    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M27B_AUTHORIZED_REPORT_PATHS:
        p = root / rel
        if p.is_file() and not p.is_symlink():
            try:
                text = p.read_text(encoding="utf-8")
            except Exception:
                failures.append(f"unreadable_report:{rel}")
                continue
            if _PATIENT_ID_RE.search(text):
                privacy_hits.append(rel)
            if _PROTECTED_MARKERS.search(text):
                marker_hits.append(rel)
            if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in text):
                failures.append(f"non_text_control_character:{rel}")
    for rel in privacy_hits:
        failures.append(f"patient_identifier_pattern_in_m27b_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m27b_report:{rel}")

    passed = not failures
    return {
        "schema_version": "m27b-deliverable-verification-v1",
        "audit_identifier": M27B_AUDIT_IDENTIFIER,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(failures),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M27B_AUTHORIZED_EXACT),
        "registered_report_count": len(M27B_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M27B_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "starting_git_sha": M27B_STARTING_GIT_SHA,
        "files": verified,
    }

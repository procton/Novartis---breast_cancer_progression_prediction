"""Scoped versioned M28 deliverable authorization and integrity verification."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

M28_AUDIT_IDENTIFIER = "M28"
M28_STARTING_GIT_SHA = "5f3321ca55b418a396e32f2ebc1107d14a4458e9"
M28_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/m28/",
    "tests/test_m28_",
)
M28_AUTHORIZED_REPORT_PATHS = (
    "reports/m28_novelty_audit.json",
    "reports/m28_reference_verification.json",
    "reports/m28_teacher_crossfit.json",
    "reports/m28_feature_contract.json",
    "reports/m28_student_fidelity.json",
    "reports/m28_numerical_verification.json",
    "reports/m28_cv_results.json",
    "reports/m28_paired_comparisons.json",
    "reports/m28_robustness_results.json",
    "reports/m28_transfer_proxy_results.json",
    "reports/m28_complementarity.json",
    "reports/m28_candidate_comparison.csv",
    "reports/m28_runtime_resources.json",
    "reports/m28_decision.json",
    "reports/M28_knowledge_distillation_survival.md",
    "reports/m28_protected_evidence.json",
)
M28_AUTHORIZED_EXACT = (
    "configs/m28_knowledge_distillation.json",
    "scripts/run_m28_campaign.py",
) + M28_AUTHORIZED_REPORT_PATHS
M28_ALLOWED_NEW_CSV = frozenset({"reports/m28_candidate_comparison.csv"})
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


class M28AuthorizationError(ValueError):
    """Invalid or unauthorized M28 deliverable layout."""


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
    if "\\" in rel or rel.startswith("/") or ".." in rel.split("/"):
        return False
    if any(rel.startswith(pref) for pref in FORBIDDEN_PREFIXES):
        return False
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M28_ALLOWED_NEW_CSV:
        return False
    if rel in M28_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M28_AUTHORIZED_NEW_PREFIXES)


def verify_m28_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in M28_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m28_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m28_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})

    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            if p.name.startswith("m28_") or p.name.startswith("M28_"):
                rel = p.relative_to(root).as_posix()
                if rel not in M28_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m28_report_path:{rel}")

    for base_rel in ("reports", "src/novartis_pfs/m28", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts:
                continue
            if p.is_symlink():
                rel = p.relative_to(root).as_posix()
                if rel.startswith(("reports/m28_", "reports/M28_")) or rel in M28_AUTHORIZED_EXACT:
                    failures.append(f"symlink_rejected:{rel}")
                continue
            if p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if (rel.startswith("reports/m28_") or rel.startswith("reports/M28_")
                    or rel in M28_AUTHORIZED_EXACT or rel.startswith("tests/test_m28_")
                    or rel.startswith("src/novartis_pfs/m28/")):
                if rel.lower().endswith(PROHIBITED_SUFFIXES) and rel not in M28_ALLOWED_NEW_CSV:
                    failures.append(f"prohibited_suffix:{rel}")

    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M28_AUTHORIZED_REPORT_PATHS:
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
        failures.append(f"patient_identifier_pattern_in_m28_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m28_report:{rel}")

    passed = not failures
    return {
        "schema_version": "m28-deliverable-verification-v1",
        "audit_identifier": M28_AUDIT_IDENTIFIER,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(failures),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M28_AUTHORIZED_EXACT),
        "registered_report_count": len(M28_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M28_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "starting_git_sha": M28_STARTING_GIT_SHA,
        "files": verified,
    }

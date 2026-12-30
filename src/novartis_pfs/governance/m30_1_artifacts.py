"""Scoped versioned M30.1 correction deliverable authorization and verification."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

M30_1_AUDIT_IDENTIFIER = "M30.1"
M30_1_STARTING_GIT_SHA = "23cf0edda8f791a39c4428f4ad7b99473dd4b6b7"
M30_1_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/m30_1/",
    "tests/test_m30_1_",
)
M30_1_AUTHORIZED_REPORT_PATHS = (
    "reports/M30_1_bootstrap_reporting_correction.md",
    "reports/m30_1_defect_inventory.json",
    "reports/m30_1_corrected_paired_comparisons.json",
    "reports/m30_1_corrected_candidate_comparison.csv",
    "reports/m30_1_independent_oracle.json",
    "reports/m30_1_cross_report_consistency.json",
    "reports/m30_1_decision.json",
    "reports/m30_1_historical_reporting_audit.json",
    "reports/m30_1_protected_evidence.json",
    "reports/m30_1_runtime_resources.json",
)
M30_1_AUTHORIZED_EXACT = (
    "configs/m30_1_bootstrap_reporting_correction.json",
    "scripts/run_m30_1_correction.py",
) + M30_1_AUTHORIZED_REPORT_PATHS
M30_1_ALLOWED_NEW_CSV = frozenset({"reports/m30_1_corrected_candidate_comparison.csv"})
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
_PROTECTED_MARKERS = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")


class M301AuthorizationError(ValueError):
    """Invalid or unauthorized M30.1 deliverable layout."""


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
    if any(rel.startswith(pref) for pref in FORBIDDEN_PREFIXES):
        return False
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M30_1_ALLOWED_NEW_CSV:
        return False
    if rel in M30_1_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M30_1_AUTHORIZED_NEW_PREFIXES)


def verify_m30_1_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in M30_1_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m30_1_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m30_1_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})
    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            if p.name.startswith("m30_1_") or p.name.startswith("M30_1_"):
                rel = p.relative_to(root).as_posix()
                if rel not in M30_1_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m30_1_report_path:{rel}")
    for base_rel in ("reports", "src/novartis_pfs/m30_1", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                if rel.startswith(("reports/m30_1_", "reports/M30_1_")) or rel in M30_1_AUTHORIZED_EXACT:
                    failures.append(f"symlink_rejected:{rel}")
                continue
            if rel.startswith(("reports/m30_1_", "reports/M30_1_")) or rel in M30_1_AUTHORIZED_EXACT or rel.startswith("tests/test_m30_1_") or rel.startswith("src/novartis_pfs/m30_1/"):
                if rel.lower().endswith(PROHIBITED_SUFFIXES) and rel not in M30_1_ALLOWED_NEW_CSV:
                    failures.append(f"prohibited_suffix:{rel}")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M30_1_AUTHORIZED_REPORT_PATHS:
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
        failures.append(f"patient_identifier_pattern_in_m30_1_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m30_1_report:{rel}")
    # Permanent cross-report numerical consistency contract: dedicated verifier report must PASS.
    consistency_ok = False
    consistency_status = None
    consistency_path = root / "reports/m30_1_cross_report_consistency.json"
    if consistency_path.is_file() and not consistency_path.is_symlink():
        try:
            payload = json.loads(consistency_path.read_text(encoding="utf-8"))
            consistency_status = payload.get("status")
            consistency_ok = bool(payload.get("status") == "PASS" and payload.get("all_checks_passed") is True and not payload.get("failures"))
        except Exception:
            consistency_ok = False
    if require_complete and not consistency_ok:
        failures.append("m30_1_cross_report_consistency_not_pass")
    passed = not failures
    return {
        "schema_version": "m30_1-deliverable-verification-v1",
        "audit_identifier": M30_1_AUDIT_IDENTIFIER,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(failures),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M30_1_AUTHORIZED_EXACT),
        "registered_report_count": len(M30_1_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M30_1_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "cross_report_consistency_status": consistency_status,
        "cross_report_consistency_contract_enforced": consistency_ok,
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "starting_git_sha": M30_1_STARTING_GIT_SHA,
        "files": verified,
    }

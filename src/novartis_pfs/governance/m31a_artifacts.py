"""Scoped versioned M31A audit deliverable authorization and verification."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

M31A_AUDIT_IDENTIFIER = "M31A"
M31A_STARTING_GIT_SHA = "3c847e34620f2717f53495d53960a1abe10899f5"
M31A_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/m31a/",
    "tests/test_m31a_",
)
M31A_AUTHORIZED_REPORT_PATHS = (
    "reports/M31A_competitive_architecture_audit.md",
    "reports/m31a_notebook_inventory.json",
    "reports/m31a_computational_graph.json",
    "reports/m31a_architecture_diagrams.md",
    "reports/m31a_prediction_branch_inventory.csv",
    "reports/m31a_feature_difference_matrix.csv",
    "reports/m31a_governance_restriction_review.csv",
    "reports/m31a_k05_k06_adversarial_review.md",
    "reports/m31a_study_specific_mathematics.md",
    "reports/m31a_foundation_model_assessment.json",
    "reports/m31a_competitive_score_attribution.md",
    "reports/m31a_historical_coverage_matrix.csv",
    "reports/m31a_ranked_opportunities.json",
    "reports/m31a_candidate_architecture_A.md",
    "reports/m31a_candidate_architecture_B.md",
    "reports/m31a_candidate_architecture_C.md",
    "reports/m31a_recommended_architecture.md",
    "reports/m31b_proposed_protocol.json",
    "reports/m31a_findings_register.json",
    "reports/m31a_audit_coverage.json",
    "reports/m31a_runtime_resources.json",
    "reports/m31a_protected_evidence.json",
)
M31A_AUTHORIZED_EXACT = (
    "configs/m31a_competitive_architecture_audit.json",
    "scripts/run_m31a_audit.py",
) + M31A_AUTHORIZED_REPORT_PATHS
M31A_ALLOWED_NEW_CSV = frozenset({
    "reports/m31a_prediction_branch_inventory.csv",
    "reports/m31a_feature_difference_matrix.csv",
    "reports/m31a_governance_restriction_review.csv",
    "reports/m31a_historical_coverage_matrix.csv",
})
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


class M31AAuthorizationError(ValueError):
    """Invalid or unauthorized M31A deliverable layout."""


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
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M31A_ALLOWED_NEW_CSV:
        return False
    if rel in M31A_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M31A_AUTHORIZED_NEW_PREFIXES)


def verify_m31a_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in M31A_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m31a_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m31a_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})
    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            if p.name.startswith("m31a_") or p.name.startswith("M31A_") or p.name == "m31b_proposed_protocol.json":
                rel = p.relative_to(root).as_posix()
                if rel not in M31A_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m31a_report_path:{rel}")
    for base_rel in ("reports", "src/novartis_pfs/m31a", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                if rel.startswith(("reports/m31a_", "reports/M31A_")) or rel == "reports/m31b_proposed_protocol.json" or rel in M31A_AUTHORIZED_EXACT:
                    failures.append(f"symlink_rejected:{rel}")
                continue
            if (
                rel.startswith(("reports/m31a_", "reports/M31A_"))
                or rel == "reports/m31b_proposed_protocol.json"
                or rel in M31A_AUTHORIZED_EXACT
                or rel.startswith("tests/test_m31a_")
                or rel.startswith("src/novartis_pfs/m31a/")
            ):
                if rel.lower().endswith(PROHIBITED_SUFFIXES) and rel not in M31A_ALLOWED_NEW_CSV:
                    failures.append(f"prohibited_suffix:{rel}")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M31A_AUTHORIZED_REPORT_PATHS:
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
        failures.append(f"patient_identifier_pattern_in_m31a_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m31a_report:{rel}")
    # Internal consistency and protected evidence must be PASS.
    internal_ok = False
    protected_ok = False
    coverage_status = None
    protected_status = None
    cov_path = root / "reports/m31a_audit_coverage.json"
    if cov_path.is_file() and not cov_path.is_symlink():
        try:
            payload = json.loads(cov_path.read_text(encoding="utf-8"))
            ic = payload.get("internal_consistency_final", {})
            coverage_status = ic.get("status")
            internal_ok = bool(ic.get("status") == "PASS" and ic.get("all_checks_passed") is True and not ic.get("failures"))
        except Exception:
            internal_ok = False
    if require_complete and not internal_ok:
        failures.append("m31a_internal_consistency_not_pass")
    prot_path = root / "reports/m31a_protected_evidence.json"
    if prot_path.is_file() and not prot_path.is_symlink():
        try:
            payload = json.loads(prot_path.read_text(encoding="utf-8"))
            protected_status = payload.get("status")
            protected_ok = bool(payload.get("status") == "PASS" and payload.get("all_checks_passed") is True and not payload.get("failures"))
        except Exception:
            protected_ok = False
    if require_complete and not protected_ok:
        failures.append("m31a_protected_evidence_not_pass")
    passed = not failures
    return {
        "schema_version": "m31a-deliverable-verification-v1",
        "audit_identifier": M31A_AUDIT_IDENTIFIER,
        "starting_git_sha": M31A_STARTING_GIT_SHA,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(failures),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M31A_AUTHORIZED_EXACT),
        "registered_report_count": len(M31A_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M31A_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "internal_consistency_status": coverage_status,
        "internal_consistency_enforced": internal_ok,
        "protected_evidence_status": protected_status,
        "protected_evidence_enforced": protected_ok,
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "files": verified,
    }

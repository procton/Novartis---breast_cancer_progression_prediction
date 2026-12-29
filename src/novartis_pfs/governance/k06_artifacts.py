"""Scoped versioned K06 release deliverable authorization and verification."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

K06_AUDIT_IDENTIFIER = "K06"
K06_STARTING_GIT_SHA = "1177057df7ed6352ef1f5fabbfc2031da883ca1d"
K06_AUTHORIZED_NOTEBOOK_PATH = "notebooks/releases/k06_treatment_neutral_ensemble.ipynb"
K06_AUTHORIZED_CONFIG_PATH = "configs/k06_treatment_neutral_ensemble.json"
K06_AUTHORIZED_NEW_PREFIXES = ("tests/test_k06_",)
K06_AUTHORIZED_SOURCE_FILES = (
    "src/novartis_pfs/deployment/k06_pipeline.py",
    "src/novartis_pfs/deployment/k06_source_export.py",
    "src/novartis_pfs/deployment/k06_notebook.py",
    "src/novartis_pfs/deployment/k06_local_worker.py",
    "src/novartis_pfs/deployment/k06_notebook_worker.py",
    "src/novartis_pfs/deployment/k06_parity.py",
    "src/novartis_pfs/deployment/k06_reference.py",
    "src/novartis_pfs/deployment/k06_release.py",
)
K06_AUTHORIZED_SCRIPT_FILES = (
    "scripts/run_k06_refit.py",
    "scripts/generate_k06_notebook.py",
    "scripts/verify_k06_parity.py",
    "scripts/audit_k06_release.py",
)
K06_AUTHORIZED_REPORT_PATHS = (
    "reports/K06_treatment_neutral_release_readiness.md",
    "reports/k06_scientific_contract.json",
    "reports/k06_reference_reconstruction.json",
    "reports/k06_feature_lineage.json",
    "reports/k06_training_manifest.json",
    "reports/k06_treatment_invariance.json",
    "reports/k06_native_runtime_compatibility.json",
    "reports/k06_cross_environment_parity.json",
    "reports/k06_local_notebook_parity.json",
    "reports/k06_notebook_provenance.json",
    "reports/k06_runtime_resources.json",
    "reports/k06_release_decision.json",
)
K06_AUTHORIZED_EXACT = (
    K06_AUTHORIZED_CONFIG_PATH,
    K06_AUTHORIZED_NOTEBOOK_PATH,
    *K06_AUTHORIZED_SCRIPT_FILES,
    *K06_AUTHORIZED_SOURCE_FILES,
    *K06_AUTHORIZED_REPORT_PATHS,
)
K06_ALLOWED_NEW_CSV: frozenset[str] = frozenset()
PROHIBITED_SUFFIXES = (
    ".ipynb", ".xlsx", ".xls", ".joblib", ".pkl", ".pickle", ".parquet",
    ".feather", ".zip", ".gz", ".tar", ".bin", ".so", ".dll", ".exe",
    ".pyc", ".npz", ".npy", ".onnx", ".pt", ".pth", ".safetensors",
)
FORBIDDEN_PREFIXES = (
    "data/", "artifacts/", "experiments/", "kaggle_datasets/",
    "other/", ".git/", ".venv/", "submissions/",
)
_PATIENT_ID_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
_PROTECTED_MARKERS = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")


class K06AuthorizationError(ValueError):
    """Invalid or unauthorized K06 deliverable layout."""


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
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in K06_ALLOWED_NEW_CSV:
        if rel != K06_AUTHORIZED_NOTEBOOK_PATH:
            return False
    if rel in K06_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in K06_AUTHORIZED_NEW_PREFIXES)


def verify_k06_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in K06_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_k06_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_k06_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})
    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            if p.name.startswith("k06_") or p.name.startswith("K06_"):
                rel = p.relative_to(root).as_posix()
                if rel not in K06_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_k06_report_path:{rel}")
    for base_rel in ("reports", "src/novartis_pfs/deployment", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            is_k06 = (
                rel.startswith(("reports/k06_", "reports/K06_"))
                or (base_rel == "src/novartis_pfs/deployment" and p.name.startswith("k06_"))
                or rel.startswith("tests/test_k06_")
                or rel in K06_AUTHORIZED_EXACT
            )
            if not is_k06:
                continue
            if p.is_symlink():
                failures.append(f"symlink_rejected:{rel}")
                continue
            if rel.lower().endswith(PROHIBITED_SUFFIXES) and rel not in K06_ALLOWED_NEW_CSV:
                if rel != K06_AUTHORIZED_NOTEBOOK_PATH:
                    failures.append(f"prohibited_suffix:{rel}")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in K06_AUTHORIZED_REPORT_PATHS:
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
        failures.append(f"patient_identifier_pattern_in_k06_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_k06_report:{rel}")
    passed = not failures
    return {
        "schema_version": "k06-deliverable-verification-v1", "audit_identifier": K06_AUDIT_IDENTIFIER,
        "status": "PASS" if passed else "FAIL", "all_checks_passed": bool(passed),
        "failures": sorted(failures), "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified), "registered_exact_count": len(K06_AUTHORIZED_EXACT),
        "registered_report_count": len(K06_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in K06_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "starting_git_sha": K06_STARTING_GIT_SHA, "files": verified,
    }

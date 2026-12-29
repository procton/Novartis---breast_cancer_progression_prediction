"""Scoped versioned M27A deliverable authorization and integrity verification.

M27A is a synthetic/statistical calibration milestone. This module registers only
the exact M27A source/test namespaces, exact configuration/script paths and exact
aggregate report paths; it never accepts arbitrary future report directories,
notebooks, raw data, artifacts or binary files.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

M27A_AUDIT_IDENTIFIER = "M27A"
M27A_STARTING_GIT_SHA = "fe16d72224d4de3d791a4016d3ff6baf12f00451"
M27A_EXPECTED_M26X_ARTIFACTS = 37
M27A_EXPECTED_M26_RECOMMENDED_SHA256 = "11716046e25e32ca08282a7214836ec1577afb312ecbbeb87929e25ab814ce7a"
M27A_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/m27a/",
    "tests/test_m27a_",
)
M27A_AUTHORIZED_REPORT_PATHS = (
    "reports/m27a_statistical_specification.md",
    "reports/m27a_claude_proposal_reassessment.md",
    "reports/m27a_numerical_verification.json",
    "reports/m27a_simulation_registry.json",
    "reports/m27a_null_calibration.json",
    "reports/m27a_crossfit_calibration.json",
    "reports/m27a_permutation_diagnostics.json",
    "reports/m27a_power_analysis.json",
    "reports/m27a_multiple_testing.json",
    "reports/m27a_equivalence_assessment.json",
    "reports/m27a_likelihood_vs_concordance.json",
    "reports/m27a_method_comparison.csv",
    "reports/m27a_proposed_m27b_protocol.md",
    "reports/m27a_runtime_resources.json",
    "reports/m27a_protected_evidence.json",
    "reports/M27A_statistical_engine_and_calibration.md",
)
M27A_AUTHORIZED_SOURCE_FILES = (
    "src/novartis_pfs/m27a/__init__.py",
    "src/novartis_pfs/m27a/config.py",
    "src/novartis_pfs/m27a/cox.py",
    "src/novartis_pfs/m27a/information.py",
    "src/novartis_pfs/m27a/simulation.py",
    "src/novartis_pfs/m27a/crossfit.py",
    "src/novartis_pfs/m27a/permutation.py",
    "src/novartis_pfs/m27a/power.py",
    "src/novartis_pfs/m27a/multiplicity.py",
    "src/novartis_pfs/m27a/equivalence.py",
    "src/novartis_pfs/m27a/verification.py",
    "src/novartis_pfs/m27a/store.py",
    "src/novartis_pfs/m27a/runner.py",
)
M27A_AUTHORIZED_EXACT = (
    "configs/m27a_birs_statistical_engine.json",
    "scripts/run_m27a_calibration.py",
) + M27A_AUTHORIZED_SOURCE_FILES + M27A_AUTHORIZED_REPORT_PATHS
M27A_ALLOWED_NEW_CSV = frozenset({"reports/m27a_method_comparison.csv"})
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


class M27AAuthorizationError(ValueError):
    """Invalid or unauthorized M27A deliverable layout."""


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
    """Return True iff rel is an explicitly authorized M27A new path."""
    if not isinstance(rel, str) or not rel:
        return False
    if "\\" in rel or rel.startswith("/") or ".." in rel.split("/"):
        return False
    if any(rel.startswith(pref) for pref in FORBIDDEN_PREFIXES):
        return False
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M27A_ALLOWED_NEW_CSV:
        return False
    if rel in M27A_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M27A_AUTHORIZED_NEW_PREFIXES)


def verify_m27a_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in M27A_AUTHORIZED_EXACT:
        p = root / rel
        if _has_symlink_component(root, rel) or p.is_symlink():
            if require_complete or p.exists() or p.is_symlink():
                failures.append(f"symlink_rejected:{rel}")
            continue
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m27a_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m27a_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})

    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            if p.name.startswith("m27a_") or p.name.startswith("M27A_"):
                rel = p.relative_to(root).as_posix()
                if rel not in M27A_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m27a_report_path:{rel}")

    # Reject M27A notebook/data/binary additions anywhere in tracked-like locations.
    for base_rel in ("reports", "src/novartis_pfs/m27a", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_symlink():
                rel = p.relative_to(root).as_posix()
                if rel not in {v["relative_path"] for v in verified}:
                    failures.append(f"symlink_rejected:{rel}")
                continue
            if p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("reports/m27a_") or rel.startswith("reports/M27A_") or rel in M27A_AUTHORIZED_EXACT:
                if rel.lower().endswith(PROHIBITED_SUFFIXES) and rel not in M27A_ALLOWED_NEW_CSV:
                    failures.append(f"prohibited_suffix:{rel}")
    # Privacy scan over M27A aggregate reports for standalone 16-hex identifiers.
    privacy_hits: list[str] = []
    for rel in M27A_AUTHORIZED_REPORT_PATHS:
        p = root / rel
        if p.is_file() and not p.is_symlink():
            try:
                text = p.read_text(encoding="utf-8")
            except Exception:
                failures.append(f"unreadable_report:{rel}")
                continue
            if _PATIENT_ID_RE.search(text):
                privacy_hits.append(rel)
    for rel in privacy_hits:
        failures.append(f"patient_identifier_pattern_in_m27a_report:{rel}")

    passed = not failures
    return {
        "schema_version": "m27a-deliverable-verification-v1",
        "audit_identifier": M27A_AUDIT_IDENTIFIER,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(failures),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M27A_AUTHORIZED_EXACT),
        "registered_report_count": len(M27A_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M27A_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "starting_git_sha": M27A_STARTING_GIT_SHA,
        "expected_m26x_artifact_count": M27A_EXPECTED_M26X_ARTIFACTS,
        "expected_m26_recommended_sha256": M27A_EXPECTED_M26_RECOMMENDED_SHA256,
        "files": verified,
    }

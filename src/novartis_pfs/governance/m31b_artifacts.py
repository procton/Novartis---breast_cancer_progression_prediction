"""Scoped versioned M31B deliverable authorization and verification."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

M31B_AUDIT_IDENTIFIER = "M31B"
M31B_STARTING_GIT_SHA = "bc58c5ddf81552f7700eb711b0caa63cd109ba7c"
M31B_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/m31b/",
    "tests/test_m31b_",
)
M31B_AUTHORIZED_REPORT_PATHS = (
    "reports/M31B_independent_study_ensembles.md",
    "reports/m31b_architecture_manifest.json",
    "reports/m31b_feature_manifest.json",
    "reports/m31b_novelty_audit.json",
    "reports/m31b_reference_verification.json",
    "reports/m31b_numerical_verification.json",
    "reports/m31b_inner_crossfit_integrity.json",
    "reports/m31b_normalization_diagnostics.json",
    "reports/m31b_study_routing_verification.json",
    "reports/m31b_cv_results.json",
    "reports/m31b_candidate_comparison.csv",
    "reports/m31b_paired_comparisons.json",
    "reports/m31b_robustness_results.json",
    "reports/m31b_transfer_proxy_results.json",
    "reports/m31b_complementarity.json",
    "reports/m31b_family_diagnostics.json",
    "reports/m31b_treatment_ablation.json",
    "reports/m31b_portability_assessment.json",
    "reports/m31b_qualification_decision.json",
    "reports/m31b_cross_report_consistency.json",
    "reports/m31b_runtime_resources.json",
    "reports/m31b_protected_evidence.json",
)
M31B_AUTHORIZED_EXACT = (
    "configs/m31b_independent_study_ensembles.json",
    "scripts/run_m31b_campaign.py",
) + M31B_AUTHORIZED_REPORT_PATHS
M31B_ALLOWED_NEW_CSV = frozenset({"reports/m31b_candidate_comparison.csv"})
ALLOWED_FINAL_STATUSES = frozenset({
    "M31B_MULTIPLE_COMPETITIVE_ARCHITECTURES_IDENTIFIED",
    "M31B_REGISTRY_IMPROVEMENT_IDENTIFIED",
    "M31B_PORTABILITY_CANDIDATE_IDENTIFIED",
    "M31B_EXPERIMENTAL_SUBMISSION_REVIEW_RECOMMENDED",
    "M31B_NO_COMPETITIVE_ARCHITECTURE_IDENTIFIED",
    "M31B_PARTIAL_CAMPAIGN_RESUMABLE",
    "M31B_BLOCKED_INTEGRITY_OR_RUNTIME",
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


class M31BAuthorizationError(ValueError):
    """Invalid or unauthorized M31B deliverable layout."""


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
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M31B_ALLOWED_NEW_CSV:
        return False
    if rel in M31B_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M31B_AUTHORIZED_NEW_PREFIXES)


def verify_m31b_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in M31B_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m31b_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m31b_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})
    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            if p.name.startswith("m31b_") or p.name.startswith("M31B_"):
                rel = p.relative_to(root).as_posix()
                if rel == "reports/m31b_proposed_protocol.json":
                    # Historical M31A design-only protocol; preserved unchanged, not an M31B deliverable.
                    continue
                if rel not in M31B_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m31b_report_path:{rel}")
    for base_rel in ("reports", "src/novartis_pfs/m31b", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                if rel.startswith(("reports/m31b_", "reports/M31B_")) or rel in M31B_AUTHORIZED_EXACT:
                    failures.append(f"symlink_rejected:{rel}")
                continue
            if (
                rel.startswith(("reports/m31b_", "reports/M31B_"))
                or rel in M31B_AUTHORIZED_EXACT
                or rel.startswith("tests/test_m31b_")
                or rel.startswith("src/novartis_pfs/m31b/")
            ):
                if rel.lower().endswith(PROHIBITED_SUFFIXES) and rel not in M31B_ALLOWED_NEW_CSV:
                    failures.append(f"prohibited_suffix:{rel}")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M31B_AUTHORIZED_REPORT_PATHS:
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
        failures.append(f"patient_identifier_pattern_in_m31b_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m31b_report:{rel}")
    report_checks: dict[str, Any] = {}

    def _json_status(name: str) -> str | None:
        path = root / name
        if not path.is_file() or path.is_symlink():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if name == "reports/m31b_qualification_decision.json":
            report_checks["final_scientific_status"] = payload.get("final_scientific_status")
            report_checks["status_token_matches"] = payload.get("final_scientific_status") == payload.get("status_token")
            report_checks["status_allowed"] = payload.get("final_scientific_status") in ALLOWED_FINAL_STATUSES
            report_checks["production_routing_implemented"] = payload.get("production_routing_implemented")
            report_checks["automatic_promotion"] = payload.get("automatic_promotion")
            return "PASS" if (
                payload.get("final_scientific_status") in ALLOWED_FINAL_STATUSES
                and payload.get("final_scientific_status") == payload.get("status_token")
                and payload.get("production_routing_implemented") is False
                and payload.get("automatic_promotion") is False
            ) else "FAIL"
        if payload.get("status") == "PASS" and payload.get("all_checks_passed") is True and not payload.get("failures"):
            return "PASS"
        return "FAIL"

    for rel in (
        "reports/m31b_reference_verification.json",
        "reports/m31b_numerical_verification.json",
        "reports/m31b_inner_crossfit_integrity.json",
        "reports/m31b_normalization_diagnostics.json",
        "reports/m31b_study_routing_verification.json",
        "reports/m31b_cross_report_consistency.json",
        "reports/m31b_protected_evidence.json",
    ):
        st = _json_status(rel)
        report_checks[rel] = st
        if require_complete and st != "PASS":
            failures.append(f"m31b_verification_not_pass:{rel}")
    dec_st = _json_status("reports/m31b_qualification_decision.json")
    report_checks["reports/m31b_qualification_decision.json"] = dec_st
    if require_complete and dec_st != "PASS":
        failures.append("m31b_decision_not_valid")
    # Validate runtime resources and protected evidence critical facts.
    rt_path = root / "reports/m31b_runtime_resources.json"
    if rt_path.is_file() and not rt_path.is_symlink():
        try:
            rt = json.loads(rt_path.read_text(encoding="utf-8"))
            if rt.get("cpu_only") is not True or rt.get("no_dependency_installation") is not True:
                failures.append("m31b_runtime_resource_contract_failed")
            if rt.get("main_rss_within_hard_limit") is not True or rt.get("worker_rss_within_hard_limit") is not True:
                failures.append("m31b_hard_rss_limit_failed")
            if rt.get("within_wall_budget") is not True:
                failures.append("m31b_wall_budget_failed")
        except Exception:
            failures.append("m31b_runtime_resources_unreadable")
    prot_path = root / "reports/m31b_protected_evidence.json"
    if prot_path.is_file() and not prot_path.is_symlink():
        try:
            prot = json.loads(prot_path.read_text(encoding="utf-8"))
            for field in (
                "raw_csv_unchanged", "private_m9_4b_artifacts_verified_hash_only",
                "third_party_notebooks_unchanged", "root_submission_csv_absent",
                "privacy_scan_standalone_16hex_clean",
            ):
                if prot.get(field) in (False, None, 0):
                    failures.append(f"m31b_protected_evidence_field:{field}")
            if prot.get("private_m9_4b_artifacts_verified_hash_only") != 4:
                failures.append("m31b_protected_evidence_m9_4b_count")
        except Exception:
            failures.append("m31b_protected_evidence_unreadable")
    # Config locking constant must match live config file hash.
    try:
        from novartis_pfs.m31b.config import M31B_CONFIG_FILE_SHA256

        cfg_path = root / "configs/m31b_independent_study_ensembles.json"
        if cfg_path.is_file() and _sha256_file(cfg_path) != M31B_CONFIG_FILE_SHA256:
            failures.append("m31b_config_file_sha_mismatch")
    except Exception:
        failures.append("m31b_config_constant_unavailable")
    archive_path = root / "reports/m31b_architecture_manifest.json"
    if archive_path.is_file() and not archive_path.is_symlink():
        try:
            arch = json.loads(archive_path.read_text(encoding="utf-8"))
            if int(arch.get("component_count", -1)) != 43:
                failures.append("m31b_architecture_component_count")
            if len(arch.get("panel_rows", [])) != 10:
                failures.append("m31b_architecture_panel_count")
            if arch.get("config_file_sha256") != M31B_CONFIG_FILE_SHA256:
                failures.append("m31b_architecture_config_sha")
        except Exception:
            failures.append("m31b_architecture_unreadable")
    passed = not failures
    return {
        "schema_version": "m31b-deliverable-verification-v1",
        "audit_identifier": M31B_AUDIT_IDENTIFIER,
        "starting_git_sha": M31B_STARTING_GIT_SHA,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(set(failures)),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M31B_AUTHORIZED_EXACT),
        "registered_report_count": len(M31B_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M31B_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "report_checks": report_checks,
        "cross_report_consistency_status": report_checks.get("reports/m31b_cross_report_consistency.json"),
        "protected_evidence_status": report_checks.get("reports/m31b_protected_evidence.json"),
        "final_scientific_status": report_checks.get("final_scientific_status"),
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "files": verified,
    }

"""Scoped versioned M32A audit deliverable authorization and verification."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

M32A_AUDIT_IDENTIFIER = "M32A"
M32A_STARTING_GIT_SHA = "13ef8ab7f1bba74ba7506fb553766807b87f647d"
M32A_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/m32a/",
    "tests/test_m32a_",
)
M32A_AUTHORIZED_REPORT_PATHS = (
    "reports/M32A_foundation_dependency_reassessment.md",
    "reports/m32a_public_component_inventory.json",
    "reports/m32a_tabpfn_assessment.md",
    "reports/m32a_survivalpfn_assessment.md",
    "reports/m32a_tabicl_mitra_reassessment.md",
    "reports/m32a_catboost_assessment.md",
    "reports/m32a_kernel_methodology_comparison.json",
    "reports/m32a_additional_model_shortlist.csv",
    "reports/m32a_survival_target_matrix.csv",
    "reports/m32a_dependency_compatibility_matrix.csv",
    "reports/m32a_dependency_graph.json",
    "reports/m32a_license_and_eligibility_matrix.csv",
    "reports/m32a_cpu_gpu_feasibility.json",
    "reports/m32a_ranked_opportunities.json",
    "reports/m32a_governance_policy_reassessment.md",
    "reports/m32a_kaggle_native_runtime_diagnostic.py",
    "reports/m32b_proposed_protocol.json",
    "reports/m32a_primary_sources.json",
    "reports/m32a_audit_coverage.json",
    "reports/m32a_runtime_resources.json",
    "reports/m32a_protected_evidence.json",
)
M32A_AUTHORIZED_EXACT = (
    "configs/m32a_foundation_dependency_reassessment.json",
    "scripts/run_m32a_audit.py",
) + M32A_AUTHORIZED_REPORT_PATHS
M32A_ALLOWED_NEW_CSV = frozenset({
    "reports/m32a_additional_model_shortlist.csv",
    "reports/m32a_survival_target_matrix.csv",
    "reports/m32a_dependency_compatibility_matrix.csv",
    "reports/m32a_license_and_eligibility_matrix.csv",
})
ALLOWED_FINAL_STATUSES = frozenset({
    "M32A_IMMEDIATELY_EXECUTABLE_OPPORTUNITY_IDENTIFIED",
    "M32A_CONDITIONAL_DEPENDENCY_OPPORTUNITY",
    "M32A_CONDITIONAL_GPU_OPPORTUNITY",
    "M32A_LICENSE_OR_ASSET_CLEARANCE_REQUIRED",
    "M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED",
    "M32A_NO_MATERIAL_NEW_OPPORTUNITY",
    "M32A_PARTIAL_EXTERNAL_VERIFICATION",
    "M32A_BLOCKED",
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


class M32AAuthorizationError(ValueError):
    """Invalid or unauthorized M32A deliverable layout."""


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
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M32A_ALLOWED_NEW_CSV:
        return False
    if rel in M32A_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M32A_AUTHORIZED_NEW_PREFIXES)


def verify_m32a_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in M32A_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m32a_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m32a_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})
    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            name = p.name
            if name.startswith("m32a_") or name.startswith("M32A_") or name == "m32b_proposed_protocol.json":
                rel = p.relative_to(root).as_posix()
                if rel not in M32A_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m32a_report_path:{rel}")
    for base_rel in ("reports", "src/novartis_pfs/m32a", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                if rel.startswith(("reports/m32a_", "reports/M32A_")) or rel == "reports/m32b_proposed_protocol.json" or rel in M32A_AUTHORIZED_EXACT:
                    failures.append(f"symlink_rejected:{rel}")
                continue
            if (
                rel.startswith(("reports/m32a_", "reports/M32A_"))
                or rel == "reports/m32b_proposed_protocol.json"
                or rel in M32A_AUTHORIZED_EXACT
                or rel.startswith("tests/test_m32a_")
                or rel.startswith("src/novartis_pfs/m32a/")
            ):
                if rel.lower().endswith(PROHIBITED_SUFFIXES) and rel not in M32A_ALLOWED_NEW_CSV:
                    failures.append(f"prohibited_suffix:{rel}")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M32A_AUTHORIZED_REPORT_PATHS:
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
        failures.append(f"patient_identifier_pattern_in_m32a_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m32a_report:{rel}")

    report_checks: dict[str, Any] = {}
    coverage_status = None
    protected_status = None
    final_status = None
    cov_path = root / "reports/m32a_audit_coverage.json"
    if cov_path.is_file() and not cov_path.is_symlink():
        try:
            cov = json.loads(cov_path.read_text(encoding="utf-8"))
            ic = cov.get("internal_consistency_final", {})
            coverage_status = ic.get("status")
            final_status = cov.get("final_status")
            report_checks["audit_coverage_internal_consistency"] = coverage_status
            report_checks["audit_coverage_final_status"] = final_status
            if require_complete and not (coverage_status == "PASS" and ic.get("all_checks_passed") is True and not ic.get("failures")):
                failures.append("m32a_internal_consistency_not_pass")
            if cov.get("final_status") not in ALLOWED_FINAL_STATUSES:
                failures.append("m32a_coverage_status_not_allowed")
        except Exception:
            failures.append("m32a_audit_coverage_unreadable")
    elif require_complete:
        failures.append("m32a_audit_coverage_missing")
    prot_path = root / "reports/m32a_protected_evidence.json"
    if prot_path.is_file() and not prot_path.is_symlink():
        try:
            prot = json.loads(prot_path.read_text(encoding="utf-8"))
            protected_status = prot.get("status")
            report_checks["protected_evidence"] = protected_status
            if require_complete and not (protected_status == "PASS" and prot.get("all_checks_passed") is True and not prot.get("failures")):
                failures.append("m32a_protected_evidence_not_pass")
            for field in (
                "raw_csv_files_verified_unchanged_vs_starting_checkpoint",
                "private_m9_4b_artifacts_verified_hash_only",
                "third_party_notebooks_unchanged",
                "local_external_assets_unchanged",
                "root_submission_csv_absent",
                "privacy_scan_standalone_16hex_clean",
            ):
                if prot.get(field) in (False, None, 0):
                    failures.append(f"m32a_protected_evidence_field:{field}")
            if prot.get("raw_csv_files_verified_unchanged_vs_starting_checkpoint") != 19:
                failures.append("m32a_raw_csv_count")
            if prot.get("private_m9_4b_artifacts_verified_hash_only") != 4:
                failures.append("m32a_m9_4b_count")
        except Exception:
            failures.append("m32a_protected_evidence_unreadable")
    elif require_complete:
        failures.append("m32a_protected_evidence_missing")
    ranked_path = root / "reports/m32a_ranked_opportunities.json"
    if ranked_path.is_file() and not ranked_path.is_symlink():
        try:
            ranked = json.loads(ranked_path.read_text(encoding="utf-8"))
            rstatus = ranked.get("status_selection", {}).get("final_status")
            report_checks["ranked_final_status"] = rstatus
            if ranked.get("final_status") not in ALLOWED_FINAL_STATUSES:
                failures.append("m32a_ranked_status_not_allowed")
            if ranked.get("final_status") != rstatus:
                failures.append("m32a_ranked_status_mismatch")
            if final_status is not None and rstatus != final_status:
                failures.append("m32a_status_coverage_mismatch")
            if ranked.get("no_automatic_m32b_execution") is not True or ranked.get("no_automatic_k06_ensemble_or_promotion") is not True:
                failures.append("m32a_automatic_action_guard_failed")
        except Exception:
            failures.append("m32a_ranked_opportunities_unreadable")
    elif require_complete:
        failures.append("m32a_ranked_opportunities_missing")
    protocol_path = root / "reports/m32b_proposed_protocol.json"
    if protocol_path.is_file() and not protocol_path.is_symlink():
        try:
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            if protocol.get("status") != "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED":
                failures.append("m32a_protocol_status_mismatch")
            if not (1 <= int(protocol.get("hypothesis_count", 0)) <= 3):
                failures.append("m32a_protocol_hypothesis_count")
        except Exception:
            failures.append("m32a_protocol_unreadable")
    elif require_complete:
        failures.append("m32b_proposed_protocol_missing")
    rt_path = root / "reports/m32a_runtime_resources.json"
    if rt_path.is_file() and not rt_path.is_symlink():
        try:
            rt = json.loads(rt_path.read_text(encoding="utf-8"))
            env = rt.get("environment", {})
            if env.get("cpu_only") is not True or env.get("gpu_used") is not False or env.get("no_dependency_installation") is not True:
                failures.append("m32a_runtime_environment_contract_failed")
            if env.get("real_patient_training") is not False:
                failures.append("m32a_runtime_real_patient_training")
            if rt.get("within_wall_budget") is not True or rt.get("main_rss_within_hard_limit") is not True:
                failures.append("m32a_runtime_budget_failed")
            if rt.get("status") != "PASS":
                failures.append("m32a_runtime_status_not_pass")
        except Exception:
            failures.append("m32a_runtime_resources_unreadable")
    elif require_complete:
        failures.append("m32a_runtime_resources_missing")
    try:
        from novartis_pfs.m32a.config import M32A_CONFIG_FILE_SHA256

        cfg_path = root / "configs/m32a_foundation_dependency_reassessment.json"
        if cfg_path.is_file() and _sha256_file(cfg_path) != M32A_CONFIG_FILE_SHA256:
            failures.append("m32a_config_file_sha_mismatch")
    except Exception:
        failures.append("m32a_config_constant_unavailable")
    passed = not failures
    return {
        "schema_version": "m32a-deliverable-verification-v1",
        "audit_identifier": M32A_AUDIT_IDENTIFIER,
        "starting_git_sha": M32A_STARTING_GIT_SHA,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(set(failures)),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M32A_AUTHORIZED_EXACT),
        "registered_report_count": len(M32A_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M32A_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "report_checks": report_checks,
        "internal_consistency_status": coverage_status,
        "protected_evidence_status": protected_status,
        "final_status": final_status,
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "files": verified,
    }

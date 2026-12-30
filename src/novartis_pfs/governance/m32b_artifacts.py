"""Scoped versioned M32B campaign deliverable authorization and verification."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

M32B_AUDIT_IDENTIFIER = "M32B"
M32B_STARTING_GIT_SHA = "ee1ec71ba31020c820522ec761c051a6fde02cf9"
M32B_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/m32b/",
    "tests/test_m32b_",
)
M32B_AUTHORIZED_REPORT_PATHS = (
    "reports/M32B_catboost_kernel_competitive.md",
    "reports/m32b_owner_runtime_observation.json",
    "reports/m32b_architecture_manifest.json",
    "reports/m32b_feature_manifest.json",
    "reports/m32b_reference_verification.json",
    "reports/m32b_catboost_objective_verification.json",
    "reports/m32b_kernel_objective_verification.json",
    "reports/m32b_inner_crossfit_integrity.json",
    "reports/m32b_cv_results.json",
    "reports/m32b_candidate_comparison.csv",
    "reports/m32b_paired_comparisons.json",
    "reports/m32b_robustness_results.json",
    "reports/m32b_transfer_proxy_results.json",
    "reports/m32b_complementarity.json",
    "reports/m32b_family_diagnostics.json",
    "reports/m32b_categorical_handling.json",
    "reports/m32b_lightgbm_novelty_review.md",
    "reports/m32b_qualification_decision.json",
    "reports/m32b_cross_report_consistency.json",
    "reports/m32b_runtime_resources.json",
    "reports/m32b_protected_evidence.json",
)
M32B_AUTHORIZED_EXACT = (
    "configs/m32b_catboost_kernel_competitive.json",
    "configs/kaggle_native_runtime_owner_observations.json",
    "scripts/run_m32b_campaign.py",
) + M32B_AUTHORIZED_REPORT_PATHS
M32B_ALLOWED_NEW_CSV = frozenset({"reports/m32b_candidate_comparison.csv"})
ALLOWED_FINAL_STATUSES = frozenset({
    "M32B_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED",
    "M32B_REGISTRY_IMPROVEMENT_IDENTIFIED",
    "M32B_PORTABILITY_CANDIDATE_IDENTIFIED",
    "M32B_EXPERIMENTAL_SUBMISSION_REVIEW_RECOMMENDED",
    "M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED",
    "M32B_PARTIAL_CAMPAIGN_RESUMABLE",
    "M32B_BLOCKED_INTEGRITY_OR_RUNTIME",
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


class M32BAuthorizationError(ValueError):
    """Invalid or unauthorized M32B deliverable layout."""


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
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M32B_ALLOWED_NEW_CSV:
        return False
    if rel in M32B_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M32B_AUTHORIZED_NEW_PREFIXES)


def verify_m32b_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []
    for rel in M32B_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m32b_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m32b_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})
    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            name = p.name
            if name.startswith("m32b_") or name.startswith("M32B_"):
                rel = p.relative_to(root).as_posix()
                if rel == "reports/m32b_proposed_protocol.json":
                    # Historical M32A design-only protocol preserved unchanged, not an M32B deliverable.
                    continue
                if rel not in M32B_AUTHORIZED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m32b_report_path:{rel}")
    for base_rel in ("reports", "src/novartis_pfs/m32b", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                if rel.startswith(("reports/m32b_", "reports/M32B_")) or rel in M32B_AUTHORIZED_EXACT:
                    failures.append(f"symlink_rejected:{rel}")
                continue
            if (
                rel.startswith(("reports/m32b_", "reports/M32B_"))
                or rel in M32B_AUTHORIZED_EXACT
                or rel.startswith("tests/test_m32b_")
                or rel.startswith("src/novartis_pfs/m32b/")
            ):
                if rel == "reports/m32b_proposed_protocol.json":
                    continue
                if rel.lower().endswith(PROHIBITED_SUFFIXES) and rel not in M32B_ALLOWED_NEW_CSV:
                    failures.append(f"prohibited_suffix:{rel}")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M32B_AUTHORIZED_REPORT_PATHS:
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
            if '"USUBJID"' in text:
                failures.append(f"usubjid_column_literal_in_m32b_report:{rel}")
            if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in text):
                failures.append(f"non_text_control_character:{rel}")
    for rel in privacy_hits:
        failures.append(f"patient_identifier_pattern_in_m32b_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m32b_report:{rel}")
    checks: dict[str, Any] = {}

    def _json(rel: str) -> dict[str, Any] | None:
        p = root / rel
        if not p.is_file() or p.is_symlink():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    decision = _json("reports/m32b_qualification_decision.json")
    if decision is None:
        if require_complete:
            failures.append("m32b_decision_missing_or_unreadable")
    else:
        st = decision.get("final_scientific_status")
        checks["final_scientific_status"] = st
        checks["status_token_matches"] = st == decision.get("status_token")
        checks["status_allowed"] = st in ALLOWED_FINAL_STATUSES
        checks["automatic_promotion_false"] = decision.get("automatic_promotion") is False
        checks["production_routing_false"] = decision.get("production_routing_implemented") is False
        if require_complete and not (checks["status_allowed"] and checks["status_token_matches"]):
            failures.append("m32b_decision_status_invalid")
        if decision.get("automatic_promotion") is not False or decision.get("production_routing_implemented") is not False:
            failures.append("m32b_decision_automatic_guard_failed")
        controls_not_route = decision.get("controls_and_references_not_route_eligible")
        if controls_not_route is not True:
            failures.append("m32b_decision_route_eligibility_guard_missing")
    for rel, key in (
        ("reports/m32b_cross_report_consistency.json", "cross_report_consistency"),
        ("reports/m32b_protected_evidence.json", "protected_evidence"),
        ("reports/m32b_reference_verification.json", "reference_verification"),
        ("reports/m32b_catboost_objective_verification.json", "catboost_objective_verification"),
        ("reports/m32b_kernel_objective_verification.json", "kernel_objective_verification"),
        ("reports/m32b_inner_crossfit_integrity.json", "inner_crossfit_integrity"),
        ("reports/m32b_owner_runtime_observation.json", "owner_runtime_observation"),
    ):
        payload = _json(rel)
        if payload is None:
            if require_complete:
                failures.append(f"m32b_report_missing:{rel}")
            checks[key] = None
            continue
        ok = payload.get("status") == "PASS" and payload.get("all_checks_passed") is True and not payload.get("failures")
        checks[key] = "PASS" if ok else "FAIL"
        if require_complete and not ok:
            failures.append(f"m32b_verification_not_pass:{key}")
    inner = _json("reports/m32b_inner_crossfit_integrity.json") or {}
    num = inner.get("independent_numerical_verification", {})
    checks["numerical_oracle_status"] = num.get("status")
    if require_complete and not (num.get("status") == "PASS" and num.get("all_checks_passed") is True and not num.get("failures")):
        failures.append("m32b_numerical_oracle_not_pass")
    owner = _json("reports/m32b_owner_runtime_observation.json") or {}
    if owner.get("compatibility_classification") != "OWNER_OBSERVED_IMPORT_COMPATIBILITY":
        failures.append("m32b_owner_runtime_classification_mismatch")
    if owner.get("deployment_numerical_parity_claimed") is not False:
        failures.append("m32b_owner_runtime_parity_claimed_incorrectly")
    if owner.get("historical_runtime_profile_registry_preserved_byte_identical") is not True:
        failures.append("m32b_historical_runtime_registry_not_preserved")
    runtime = _json("reports/m32b_runtime_resources.json")
    if runtime is None:
        if require_complete:
            failures.append("m32b_runtime_resources_missing")
    else:
        if runtime.get("status") != "PASS":
            failures.append("m32b_runtime_resource_status_not_pass")
        if runtime.get("cpu_only") is not True or runtime.get("no_gpu") is not True:
            failures.append("m32b_runtime_cpu_only_contract_failed")
        if runtime.get("no_dependency_installation") is not True or runtime.get("environment_modified") is not False:
            failures.append("m32b_runtime_dependency_contract_failed")
        if runtime.get("no_lightgbm_training") is not True:
            failures.append("m32b_runtime_lightgbm_training_guard_failed")
        if runtime.get("within_wall_budget") is not True or runtime.get("parent_rss_within_hard_limit") is not True or runtime.get("worker_rss_within_hard_limit") is not True:
            failures.append("m32b_runtime_budget_or_memory_limit_failed")
        checks["runtime_final_scientific_status"] = runtime.get("final_scientific_status")
    protected = _json("reports/m32b_protected_evidence.json") or {}
    for field in (
        "raw_csv_unchanged", "third_party_notebooks_unchanged",
        "local_external_checkpoint_assets_unchanged", "root_submission_csv_absent",
        "privacy_scan_standalone_16hex_clean",
    ):
        if protected.get(field) is not True:
            failures.append(f"m32b_protected_evidence_field:{field}")
    if protected.get("raw_csv_count") != 19:
        failures.append("m32b_raw_csv_count")
    if protected.get("private_m9_4b_artifacts_verified_hash_only") != 4:
        failures.append("m32b_m9_4b_count")
    # CSV row count and header.
    csv_path = root / "reports/m32b_candidate_comparison.csv"
    if csv_path.is_file() and not csv_path.is_symlink():
        lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
        checks["candidate_csv_rows"] = len(lines) - 1
        if len(lines) - 1 != 16:
            failures.append("m32b_candidate_csv_row_count")
        if lines and not lines[0].startswith("Row,Candidate,Role,Available,Clean C,"):
            failures.append("m32b_candidate_csv_header")
    elif require_complete:
        failures.append("m32b_candidate_csv_missing")
    try:
        from novartis_pfs.m32b.config import M32B_CONFIG_FILE_SHA256, M32B_OWNER_RUNTIME_OBSERVATION_CONFIG

        cfg_path = root / "configs/m32b_catboost_kernel_competitive.json"
        if cfg_path.is_file() and _sha256_file(cfg_path) != M32B_CONFIG_FILE_SHA256:
            failures.append("m32b_config_file_sha_mismatch")
        obs_path = root / M32B_OWNER_RUNTIME_OBSERVATION_CONFIG
        if not obs_path.is_file():
            failures.append("m32b_owner_runtime_config_missing")
        from novartis_pfs.m32b.config import HISTORICAL_REGISTRY_PATH, HISTORICAL_REGISTRY_SHA256

        hist_path = root / HISTORICAL_REGISTRY_PATH
        if not hist_path.is_file() or _sha256_file(hist_path) != HISTORICAL_REGISTRY_SHA256:
            failures.append("m32b_historical_runtime_registry_modified")
    except Exception:
        failures.append("m32b_config_constants_unavailable")
    passed = not failures
    return {
        "schema_version": "m32b-deliverable-verification-v1",
        "audit_identifier": M32B_AUDIT_IDENTIFIER,
        "starting_git_sha": M32B_STARTING_GIT_SHA,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(set(failures)),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M32B_AUTHORIZED_EXACT),
        "registered_report_count": len(M32B_AUTHORIZED_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M32B_AUTHORIZED_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "report_checks": checks,
        "internal_consistency_status": checks.get("cross_report_consistency"),
        "protected_evidence_status": checks.get("protected_evidence"),
        "final_status": checks.get("final_scientific_status"),
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "files": verified,
    }

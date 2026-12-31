"""Scoped versioned M34A.1 runtime enablement deliverable verification."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

M34A_1_AUDIT_IDENTIFIER = "M34A.1"
M34A_1_STARTING_GIT_SHA = "3057ff47178e8ecc506496aa7c566f85584ffe35"
M34A_1_CONFIG_PATH = "configs/m34a_1_runtime_preflight.json"
M34A_1_CONFIG_SHA256 = "c4ccc7d074bedd8dbaec8ce8936bf2184e93a4f0c9ae6f23e5d2ada0311a1003"
M34A_1_NOTEBOOK_PATH = "notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb"
M34A_1_NOTEBOOK_SHA256 = "de97905ae0b49a4f782f5f3f251ef088c9a90869b99ed190816f35e5ac7f7665"
M34A_1_NOTEBOOK_SIZE_BYTES = 149026
M34A_1_PROVENANCE_PATH = "reports/m34a_1_notebook_provenance.json"
M34A_1_SOURCE_PREFIX = "src/novartis_pfs/m34a_1/"
M34A_1_TEST_PREFIX = "tests/test_m34a_1_"
M34A_1_SCRIPT_PATHS = (
    "scripts/generate_m34a_1_notebook.py",
    "scripts/run_m34a_1_local_verification.py",
    "scripts/m34a_1_survivalpfn_probe.py",
)
M34A_1_REPORT_PATHS = (
    "reports/M34A_1_runtime_enablement.md",
    "reports/m34a_1_asset_qualification.json",
    "reports/m34a_1_dependency_resolution.json",
    "reports/m34a_1_license_assessment.json",
    "reports/m34a_1_runtime_exception.json",
    "reports/m34a_1_local_verification.json",
    "reports/m34a_1_manual_kaggle_instructions.md",
    "reports/m34a_1_decision.json",
    "reports/m34a_1_notebook_provenance.json",
)
M34A_1_AUTHORIZED_REPORT_PATHS = M34A_1_REPORT_PATHS
M34A_1_AUTHORIZED_EXACT = (
    M34A_1_CONFIG_PATH,
    M34A_1_NOTEBOOK_PATH,
    *M34A_1_SCRIPT_PATHS,
    *M34A_1_REPORT_PATHS,
)
M34A_1_AUTHORIZED_NEW_PREFIXES = (
    M34A_1_SOURCE_PREFIX,
    M34A_1_TEST_PREFIX,
)
M34A_1_ALLOWED_NEW_CSV = frozenset()
M34A_1_ALLOWED_FINAL_STATUSES = frozenset({
    "M34A_1_READY_FOR_KAGGLE_DISCOVERY",
    "M34A_1_READY_FOR_KAGGLE_VERIFIED_RUNTIME",
    "M34A_1_PRETRAINED_STACK_VERIFIED_LOCALLY",
    "M34A_1_BLOCKED_SECURITY_OR_LICENSE",
    "M34A_1_TECHNICAL_FAILURE",
})
ALLOWED_FINAL_STATUSES = M34A_1_ALLOWED_FINAL_STATUSES
PROHIBITED_SUFFIXES = (
    ".xlsx", ".xls", ".joblib", ".pkl", ".pickle", ".parquet", ".feather",
    ".zip", ".gz", ".tar", ".bin", ".so", ".dll", ".exe", ".pyc", ".npz",
    ".npy", ".onnx", ".pt", ".pth", ".safetensors", ".whl", ".ckpt",
)
FORBIDDEN_PREFIXES = (
    "data/", "artifacts/", "experiments/", "kaggle_datasets/", "other/",
    ".git/", ".venv/", "submissions/",
)
_PATIENT_ID_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
_PROTECTED_MARKERS = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")
_REQUIRED_MD_HEADINGS = (
    "Executive summary",
    "Stage A — Asset and licensing qualification",
    "Stage B — Diagnostic notebook",
    "Stage C — Dependency and asset enablement",
    "Stage D — Local verification results",
    "Stage E — Decision, Owner actions and stop boundary",
)


class M34A1AuthorizationError(ValueError):
    """Invalid or unauthorized M34A.1 deliverable layout."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    if rel in M34A_1_AUTHORIZED_EXACT:
        return True
    if any(rel.startswith(pref) for pref in FORBIDDEN_PREFIXES):
        return False
    if rel.endswith(PROHIBITED_SUFFIXES):
        return False
    return any(rel.startswith(pref) for pref in M34A_1_AUTHORIZED_NEW_PREFIXES)


def verify_m34a_1_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    internal_failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []

    for rel in M34A_1_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m34a_1_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m34a_1_deliverable:{rel}")
            continue
        if rel == M34A_1_NOTEBOOK_PATH and _sha256_file(p) != M34A_1_NOTEBOOK_SHA256:
            failures.append("m34a_1_notebook_sha_mismatch")
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})

    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            name = p.name
            if name.startswith("m34a_1_") or name.startswith("M34A_1_"):
                rel = p.relative_to(root).as_posix()
                if rel not in M34A_1_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m34a_1_report_path:{rel}")

    for base_rel in ("src/novartis_pfs/m34a_1", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if base_rel == "tests" and not p.name.startswith("test_m34a_1_"):
                continue
            if p.is_symlink():
                failures.append(f"symlink_rejected:{rel}")
                continue
            if p.suffix.lower() in PROHIBITED_SUFFIXES:
                failures.append(f"prohibited_suffix:{rel}")

    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    path_hits: list[str] = []
    for rel in M34A_1_REPORT_PATHS:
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
        if "/tmp/" in text or "/home/paogia" in text:
            path_hits.append(rel)
        if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in text):
            failures.append(f"non_text_control_character:{rel}")
    for rel in privacy_hits:
        failures.append(f"patient_identifier_pattern_in_m34a_1_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m34a_1_report:{rel}")
    for rel in path_hits:
        failures.append(f"local_absolute_temp_or_user_path_in_m34a_1_report:{rel}")

    def _json(rel: str) -> dict[str, Any] | None:
        p = root / rel
        if not p.is_file() or p.is_symlink():
            return None
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        return payload if isinstance(payload, dict) else None

    def _fail(code: str) -> None:
        internal_failures.append(code)

    cfg_path = root / M34A_1_CONFIG_PATH
    cfg: dict[str, Any] = {}
    if not cfg_path.is_file() or cfg_path.is_symlink():
        if require_complete:
            failures.append("m34a_1_config_missing")
    else:
        if _sha256_file(cfg_path) != M34A_1_CONFIG_SHA256:
            failures.append("m34a_1_config_sha_mismatch")
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            failures.append("m34a_1_config_unreadable")
        if cfg:
            if cfg.get("milestone") != M34A_1_AUDIT_IDENTIFIER or cfg.get("starting_checkpoint") != M34A_1_STARTING_GIT_SHA:
                _fail("m34a_1_config_identity_mismatch")
            if cfg.get("reference", {}).get("expected_sha256") != "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c":
                _fail("m34a_1_reference_contract_mismatch")
            scope = cfg.get("scope", {})
            for key in (
                "cpu_only", "no_gpu", "no_network", "no_downloads", "no_license_acceptance",
                "no_competition_patient_training", "no_submission_generation",
                "no_hidden_or_confirmation_access", "preserve_native_libraries",
                "install_dependencies_empty", "kaggle_internet_disabled", "no_k07_generation",
                "no_m34b_or_m34c",
            ):
                if scope.get(key) is not True:
                    _fail(f"m34a_1_scope_guard_failed:{key}")
            ex = cfg.get("runtime_exception", {})
            if ex.get("exception_id") != "M34A-EX-01" or ex.get("status") != "AUTHORIZED_RESTRICTED_OFFLINE_EXCEPTION":
                _fail("m34a_1_runtime_exception_contract_mismatch")
            if ex.get("install_dependencies_ui") != "must_remain_empty" or ex.get("no_unrestricted_install") is not True:
                _fail("m34a_1_runtime_exception_install_guard_failed")
            wheels = cfg.get("resources", {}).get("B_tabpfn_offline_wheels", {}).get("expected_wheels", [])
            if len(wheels) != 6 or any(not w.get("sha256") or not w.get("license") for w in wheels):
                _fail("m34a_1_expected_wheels_manifest_incomplete")
            ck = cfg.get("resources", {}).get("C_tabpfn_v2_checkpoints", {}).get("expected_checkpoints", {})
            if set(ck) != {"classifier", "regressor"}:
                _fail("m34a_1_expected_checkpoint_manifest_incomplete")
            if cfg.get("license_assessment", {}).get("summary", {}).get("private_synthetic_inference_qualified") is not True:
                _fail("m34a_1_private_synthetic_license_gate_not_qualified")

    try:
        from novartis_pfs.m34a_1.config import implementation_fingerprint
        from novartis_pfs.m34a_1.notebook import verify_m34a_1_notebook
        impl_actual = implementation_fingerprint(root)
        nb_check = verify_m34a_1_notebook(root)
    except Exception:
        impl_actual = {}
        nb_check = {}
        _fail("m34a_1_notebook_or_implementation_verification_unavailable")

    if nb_check:
        if nb_check.get("all_checks_passed") is not True or nb_check.get("notebook_sha256") != M34A_1_NOTEBOOK_SHA256:
            _fail("m34a_1_notebook_provenance_or_policy_failed")

    prov = _json(M34A_1_PROVENANCE_PATH)
    decision = _json("reports/m34a_1_decision.json")
    local = _json("reports/m34a_1_local_verification.json")
    assets = _json("reports/m34a_1_asset_qualification.json")
    deps = _json("reports/m34a_1_dependency_resolution.json")
    lic = _json("reports/m34a_1_license_assessment.json")
    exrec = _json("reports/m34a_1_runtime_exception.json")
    for label, payload in (
        ("notebook_provenance", prov), ("decision", decision), ("local_verification", local),
        ("asset_qualification", assets), ("dependency_resolution", deps),
        ("license_assessment", lic), ("runtime_exception", exrec),
    ):
        if payload is None:
            if require_complete:
                failures.append(f"m34a_1_report_missing_or_unreadable:{label}")

    if prov is not None:
        if prov.get("notebook_path") != M34A_1_NOTEBOOK_PATH or prov.get("notebook_sha256") != M34A_1_NOTEBOOK_SHA256:
            _fail("m34a_1_provenance_notebook_identity_mismatch")
        if prov.get("size_bytes") != M34A_1_NOTEBOOK_SIZE_BYTES or prov.get("config_sha256") != M34A_1_CONFIG_SHA256:
            _fail("m34a_1_provenance_size_or_config_mismatch")
        if prov.get("policy_scan", {}).get("all_checks_passed") is not True:
            _fail("m34a_1_provenance_policy_scan_failed")
        if prov.get("no_local_project_imports") is not None:
            _fail("m34a_1_provenance_unexpected_flat_field")

    # Release registry entry must exist as RESEARCH and match exact hashes.
    reg_path = root / "configs/notebook_release_registry.json"
    if reg_path.is_file():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            matches = [e for e in reg.get("entries", []) if e.get("notebook_id") == "M34A_1_KAGGLE_RUNTIME_PREFLIGHT"]
            if len(matches) != 1:
                _fail("m34a_1_release_registry_entry_missing_or_duplicate")
            else:
                e = matches[0]
                if e.get("relative_path") != M34A_1_NOTEBOOK_PATH or e.get("category") != "RESEARCH" or e.get("tracked") is not True or e.get("reference_only") is not False:
                    _fail("m34a_1_release_registry_entry_wrong_category_or_path")
                if e.get("notebook_sha256") != M34A_1_NOTEBOOK_SHA256 or e.get("size_bytes") != M34A_1_NOTEBOOK_SIZE_BYTES:
                    _fail("m34a_1_release_registry_notebook_identity_mismatch")
                if e.get("config_path") != M34A_1_CONFIG_PATH or e.get("config_sha256") != M34A_1_CONFIG_SHA256:
                    _fail("m34a_1_release_registry_config_mismatch")
                if prov is not None and (e.get("provenance_path") != M34A_1_PROVENANCE_PATH or e.get("provenance_sha256") != _sha256_file(root / M34A_1_PROVENANCE_PATH)):
                    _fail("m34a_1_release_registry_provenance_mismatch")
        except Exception:
            _fail("m34a_1_release_registry_unreadable")
    else:
        _fail("m34a_1_release_registry_missing")

    if decision is not None:
        status = decision.get("final_principal_status")
        if status not in M34A_1_ALLOWED_FINAL_STATUSES:
            _fail("m34a_1_decision_status_invalid")
        if decision.get("config_sha256") != M34A_1_CONFIG_SHA256:
            _fail("m34a_1_decision_config_sha_mismatch")
        if impl_actual and decision.get("implementation_combined_sha256") != impl_actual.get("combined_sha256"):
            _fail("m34a_1_decision_implementation_sha_mismatch")
        if decision.get("notebook_generated") is not True or decision.get("notebook_sha256") != M34A_1_NOTEBOOK_SHA256 or decision.get("notebook_size_bytes") != M34A_1_NOTEBOOK_SIZE_BYTES:
            _fail("m34a_1_decision_notebook_identity_mismatch")
        for key in ("no_competition_patient_training", "no_submission_csv_generation", "no_k07_generation", "no_m34b_or_m34c", "no_gpu_execution", "no_silent_estimator_substitution"):
            if decision.get(key) is not True:
                _fail(f"m34a_1_decision_guard_failed:{key}")
        if decision.get("final_principal_status") == "M34A_1_BLOCKED_SECURITY_OR_LICENSE":
            if decision.get("license_gate_passed") is not False:
                _fail("m34a_1_decision_blocked_status_inconsistent")
        if decision.get("actual_local_pretrained_verified", {}).get("pretrained_stack_verified_locally") is not False:
            _fail("m34a_1_decision_false_local_stack_verification_claim")
        if decision.get("local_verification_passed") is not True:
            _fail("m34a_1_decision_local_verification_not_pass")

    if local is not None:
        if local.get("all_local_checks_passed") is not True:
            _fail("m34a_1_local_verification_checks_failed")
        if local.get("implementation_combined_sha256") != (impl_actual.get("combined_sha256") if impl_actual else None):
            _fail("m34a_1_local_verification_implementation_sha_mismatch")
        if local.get("actual_local_survivalpfn_result", {}).get("status") != "PASS" or local.get("actual_local_survivalpfn_result", {}).get("mocked") is not False:
            _fail("m34a_1_actual_local_survivalpfn_not_pass")
        if local.get("actual_local_tabpfn_result", {}).get("status") != "NOT_EXECUTED_LOCAL_ASSETS_ABSENT":
            _fail("m34a_1_actual_local_tabpfn_status_mismatch")
        if local.get("verified_runtime_test_double_result", {}).get("mocked_api_test_only") is not True:
            _fail("m34a_1_mocked_test_double_label_missing")
        if local.get("deterministic_regeneration", {}).get("deterministic_byte_exact_regeneration") is not True:
            _fail("m34a_1_deterministic_regeneration_not_pass")

    if assets is not None:
        if assets.get("all_asset_identities_locally_verified") is not False:
            _fail("m34a_1_asset_local_identity_claim_inconsistent")
        if assets.get("kaggle_attachment_identity_status") != "PENDING_OWNER_MANUAL_ATTACHMENT_AND_NOTEBOOK_DISCOVERY":
            _fail("m34a_1_asset_kaggle_pending_status_mismatch")
        if len(assets.get("assets", [])) != 3:
            _fail("m34a_1_asset_count_mismatch")

    if deps is not None:
        if deps.get("no_installation_performed_locally") is not True:
            _fail("m34a_1_dependency_no_local_install_guard_failed")
        if deps.get("native_environment_integrity_policy", {}).get("native_packages_must_not_be_modified") is not True:
            _fail("m34a_1_dependency_native_integrity_policy_missing")

    if lic is not None:
        if lic.get("no_license_or_third_party_agreement_accepted_by_executor") is not True:
            _fail("m34a_1_license_acceptance_guard_failed")
        if lic.get("missing_documentary_evidence") is None:
            _fail("m34a_1_license_missing_evidence_list_missing")
        if lic.get("license_gate_for_private_synthetic_inference_passed") is not True:
            _fail("m34a_1_license_private_inference_gate_failed")

    if exrec is not None:
        if exrec.get("exception_id") != "M34A-EX-01" or exrec.get("status") != "AUTHORIZED_RESTRICTED_OFFLINE_EXCEPTION" or exrec.get("no_user_editable_mode_switch") is not True:
            _fail("m34a_1_runtime_exception_report_mismatch")
        if exrec.get("allowed_wheel_filenames") != [w["filename"] for w in cfg.get("resources", {}).get("B_tabpfn_offline_wheels", {}).get("expected_wheels", [])]:
            _fail("m34a_1_runtime_exception_allowlist_mismatch")

    md_path = root / "reports/M34A_1_runtime_enablement.md"
    if md_path.is_file() and not md_path.is_symlink():
        try:
            md = md_path.read_text(encoding="utf-8")
            for heading in _REQUIRED_MD_HEADINGS:
                if heading not in md:
                    failures.append(f"m34a_1_markdown_heading_missing:{heading}")
            if "**Final principal status:**" not in md:
                failures.append("m34a_1_markdown_status_missing")
        except Exception:
            failures.append("m34a_1_markdown_unreadable")
    elif require_complete:
        failures.append("m34a_1_markdown_missing")

    manual_path = root / "reports/m34a_1_manual_kaggle_instructions.md"
    if manual_path.is_file() and not manual_path.is_symlink():
        try:
            mt = manual_path.read_text(encoding="utf-8")
            for phrase in ("M34A-EX-01", "leoprovorov/survivalpfn-v01-offline", "prvsiyan/tabpfn-offline-wheels", "prior-labsai/tabpfn-v2-models", "Install dependencies", "Internet", "Accelerator", "never creates `submission.csv`"):
                if phrase not in mt:
                    failures.append(f"m34a_1_manual_phrase_missing:{phrase}")
        except Exception:
            failures.append("m34a_1_manual_unreadable")
    elif require_complete:
        failures.append("m34a_1_manual_missing")

    k07 = root / "notebooks/releases/k07_competitive_reference_replication.ipynb"
    if k07.exists():
        _fail("m34a_1_unexpected_k07_notebook_present")
    if (root / "submission.csv").exists():
        _fail("m34a_1_unexpected_submission_csv_present")

    ref_nb = root / "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb"
    if ref_nb.is_file() and _sha256_file(ref_nb) != "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c":
        _fail("m34a_1_third_party_reference_notebook_modified")

    failures.extend(sorted(set(internal_failures)))
    protected_status = "PASS" if not any(k.startswith(("m34a_1_release_registry", "m34a_1_third_party", "m34a_1_unexpected_submission")) for k in internal_failures) else "FAIL"
    internal_status = "PASS" if not internal_failures else "FAIL"
    passed = not failures
    return {
        "schema_version": "m34a-1-deliverable-verification-v1",
        "audit_identifier": M34A_1_AUDIT_IDENTIFIER,
        "starting_git_sha": M34A_1_STARTING_GIT_SHA,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(set(failures)),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M34A_1_AUTHORIZED_EXACT),
        "registered_report_count": len(M34A_1_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M34A_1_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "internal_consistency_status": internal_status,
        "protected_evidence_status": protected_status,
        "final_status": (decision or {}).get("final_principal_status"),
        "notebook_sha256": M34A_1_NOTEBOOK_SHA256,
        "notebook_size_bytes": M34A_1_NOTEBOOK_SIZE_BYTES,
        "execution_modes_supported": ["MODE_DISCOVERY", "MODE_VERIFIED_RUNTIME"],
        "actual_local_pretrained_stack_verified": False,
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "files": verified,
    }

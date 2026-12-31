"""Scoped versioned M34A competitive-reference replication deliverable verification."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

M34A_AUDIT_IDENTIFIER = "M34A"
M34A_STARTING_GIT_SHA = "d4d9dc64b397cf40399ffead9639bbab3266dae5"
M34A_CONFIG_PATH = "configs/m34a_competitive_replication.json"
M34A_CONFIG_SHA256 = "2b36108ddc09daa1b114aa4d4306ce353843b5069571f218b00ba741d1b198c0"
M34A_SCRIPT_PATH = "scripts/run_m34a_audit.py"
M34A_SOURCE_PREFIX = "src/novartis_pfs/m34a/"
M34A_TEST_PREFIX = "tests/test_m34a_"
M34A_REFERENCE_NOTEBOOK_PATH = "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb"
M34A_REFERENCE_SHA256 = "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c"
K07_NOTEBOOK_PATH = "notebooks/releases/k07_competitive_reference_replication.ipynb"
M34A_REPORT_PATHS = (
    "reports/M34A_competitive_reference_replication.md",
    "reports/m34a_reference_identity.json",
    "reports/m34a_source_traceability.csv",
    "reports/m34a_execution_graph.json",
    "reports/m34a_compliance_assessment.json",
    "reports/m34a_dependency_manifest.json",
    "reports/m34a_external_asset_inventory.json",
    "reports/m34a_model_inventory.csv",
    "reports/m34a_scientific_deviations.json",
    "reports/m34a_numerical_parity.json",
    "reports/m34a_runtime_resources.json",
    "reports/m34a_replication_decision.json",
    "reports/m34a_manual_kaggle_instructions.md",
)
M34A_AUTHORIZED_REPORT_PATHS = M34A_REPORT_PATHS
# Exact M34A.1 runtime-preflight reports are owned and exactly verified by
# the versioned M34A.1 verifier; the historical M34A verifier must not
# misclassify these explicitly registered companion reports as unexpected
# M34A report paths, while still rejecting any other `m34a_*`/`M34A_*` path.
M34A_1_RESERVED_REPORT_PATHS = frozenset({
    "reports/M34A_1_runtime_enablement.md",
    "reports/m34a_1_asset_qualification.json",
    "reports/m34a_1_dependency_resolution.json",
    "reports/m34a_1_license_assessment.json",
    "reports/m34a_1_runtime_exception.json",
    "reports/m34a_1_local_verification.json",
    "reports/m34a_1_manual_kaggle_instructions.md",
    "reports/m34a_1_decision.json",
    "reports/m34a_1_notebook_provenance.json",
})
M34A_AUTHORIZED_EXACT = (
    M34A_CONFIG_PATH,
    M34A_SCRIPT_PATH,
    *M34A_REPORT_PATHS,
)
M34A_AUTHORIZED_NEW_PREFIXES = (
    M34A_SOURCE_PREFIX,
    M34A_TEST_PREFIX,
)
M34A_ALLOWED_NEW_CSV = frozenset({
    "reports/m34a_source_traceability.csv",
    "reports/m34a_model_inventory.csv",
})
M34A_ALLOWED_FINAL_STATUSES = frozenset({
    "M34A_EXACT_REPLICATION_READY_FOR_MANUAL_KAGGLE_EXECUTION",
    "M34A_REPLICATION_READY_WITH_DOCUMENTED_DEVIATIONS",
    "M34A_BLOCKED_ASSET_OR_RUNTIME_REQUIREMENT",
    "M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION",
    "M34A_REPLICATION_PARITY_FAILED",
})
ALLOWED_FINAL_STATUSES = M34A_ALLOWED_FINAL_STATUSES
CLASSIFICATIONS = frozenset({
    "EXACT_PRESERVED", "TECHNICAL_ADAPTATION_ONLY", "SCIENTIFIC_DEVIATION",
    "COMPLIANCE_REVIEW_REQUIRED", "UNAVAILABLE_DEPENDENCY",
})
BRANCH_STATUSES = frozenset({
    "EXACT_PARITY", "NUMERICAL_PARITY_WITHIN_DOCUMENTED_TOLERANCE",
    "SOURCE_PRESERVED_EXECUTION_PENDING", "PARITY_FAILED", "BLOCKED",
})
PROHIBITED_SUFFIXES = (
    ".ipynb", ".xlsx", ".xls", ".joblib", ".pkl", ".pickle", ".parquet",
    ".feather", ".zip", ".gz", ".tar", ".bin", ".so", ".dll", ".exe",
    ".pyc", ".npz", ".npy", ".onnx", ".pt", ".pth", ".safetensors", ".whl", ".ckpt",
)
FORBIDDEN_PREFIXES = (
    "data/", "notebooks/", "artifacts/", "experiments/", "kaggle_datasets/",
    "other/", ".git/", ".venv/", "submissions/",
)
_PATIENT_ID_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
_PROTECTED_MARKERS = re.compile(
    r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})"
)
_REQUIRED_HEADINGS = (
    "Executive completion answers",
    "Stage A — Reference identity and complete source audit",
    "Stage B — Compliance and provenance",
    "Stage C — Dependency and external-asset qualification",
    "Stage D — Faithful architecture and verified formulas",
    "Stage E — Numerical parity and execution status",
    "Stage F — K07 reproduction notebook decision",
    "Verification, limitations and next step",
)


class M34AAuthorizationError(ValueError):
    """Invalid or unauthorized M34A deliverable layout."""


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
    if any(rel.startswith(pref) for pref in FORBIDDEN_PREFIXES):
        return False
    if rel.endswith(PROHIBITED_SUFFIXES) and rel not in M34A_ALLOWED_NEW_CSV:
        return False
    if rel in M34A_AUTHORIZED_EXACT:
        return True
    return any(rel.startswith(pref) for pref in M34A_AUTHORIZED_NEW_PREFIXES)


def verify_m34a_deliverables(repo_root: str | Path = ".", *, require_complete: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    internal_failures: list[str] = []
    unexpected: list[str] = []
    verified: list[dict[str, Any]] = []

    for rel in M34A_AUTHORIZED_EXACT:
        if _has_symlink_component(root, rel):
            if require_complete or (root / rel).exists():
                failures.append(f"symlink_rejected:{rel}")
            continue
        p = root / rel
        if not p.is_file():
            if require_complete:
                failures.append(f"missing_m34a_deliverable:{rel}")
            continue
        size = p.stat().st_size
        if size <= 0:
            failures.append(f"empty_m34a_deliverable:{rel}")
            continue
        verified.append({"relative_path": rel, "size_bytes": int(size), "sha256": _sha256_file(p)})

    reports = root / "reports"
    if reports.is_dir():
        for p in sorted(reports.iterdir()):
            name = p.name
            if name.startswith("m34a_") or name.startswith("M34A_"):
                rel = p.relative_to(root).as_posix()
                if rel not in M34A_REPORT_PATHS and rel not in M34A_1_RESERVED_REPORT_PATHS:
                    unexpected.append(rel)
                if p.is_symlink():
                    failures.append(f"symlink_rejected:{rel}")
                if p.is_dir():
                    unexpected.append(rel + "/")
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_m34a_report_path:{rel}")

    for base_rel in ("src/novartis_pfs/m34a", "tests"):
        base = root / base_rel
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*")):
            if "__pycache__" in p.parts or p.is_dir():
                continue
            rel = p.relative_to(root).as_posix()
            if base_rel == "tests" and not p.name.startswith("test_m34a_"):
                continue
            if p.is_symlink():
                failures.append(f"symlink_rejected:{rel}")
                continue
            if p.suffix.lower() in PROHIBITED_SUFFIXES and rel not in M34A_ALLOWED_NEW_CSV:
                failures.append(f"prohibited_suffix:{rel}")

    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in M34A_REPORT_PATHS:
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
        if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in text):
            failures.append(f"non_text_control_character:{rel}")
    for rel in privacy_hits:
        failures.append(f"patient_identifier_pattern_in_m34a_report:{rel}")
    for rel in marker_hits:
        failures.append(f"protected_marker_in_m34a_report:{rel}")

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

    cfg_path = root / M34A_CONFIG_PATH
    cfg: dict[str, Any] = {}
    actual_cfg_sha = None
    if not cfg_path.is_file() or cfg_path.is_symlink():
        if require_complete:
            failures.append("m34a_config_missing")
    else:
        actual_cfg_sha = _sha256_file(cfg_path)
        if actual_cfg_sha != M34A_CONFIG_SHA256:
            failures.append("m34a_config_sha_mismatch")
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            failures.append("m34a_config_unreadable")
        if cfg:
            if cfg.get("milestone") != M34A_AUDIT_IDENTIFIER or cfg.get("starting_checkpoint") != M34A_STARTING_GIT_SHA:
                _fail("m34a_config_identity_mismatch")
            scope = cfg.get("scope", {})
            for key in (
                "cpu_only", "no_gpu", "no_new_dependencies", "no_environment_modification",
                "no_network", "no_downloads", "no_license_acceptance", "no_confirmation_access",
                "no_hidden_test_access", "no_local_full_data_training", "no_kaggle_execution",
                "no_submission", "no_automatic_promotion", "generate_k07_only_if_qualified",
                "preserve_all_historical_artifacts", "aggregate_only_committed_reports",
                "no_third_party_notebook_execution",
            ):
                if scope.get(key) is not True:
                    _fail(f"m34a_scope_guard_failed:{key}")
            if cfg.get("reference", {}).get("expected_sha256") != M34A_REFERENCE_SHA256:
                _fail("m34a_reference_contract_sha_mismatch")
            if cfg.get("reference", {}).get("local_path") != M34A_REFERENCE_NOTEBOOK_PATH:
                _fail("m34a_reference_contract_path_mismatch")

    # Verify current implementation fingerprint matches the one recorded in reports.
    try:
        from novartis_pfs.m34a.config import implementation_fingerprint

        impl_actual = implementation_fingerprint(root)
    except Exception:
        impl_actual = {}
        _fail("m34a_implementation_fingerprint_unavailable")

    identity = _json("reports/m34a_reference_identity.json")
    decision = _json("reports/m34a_replication_decision.json")
    parity = _json("reports/m34a_numerical_parity.json")
    compliance = _json("reports/m34a_compliance_assessment.json")
    deps = _json("reports/m34a_dependency_manifest.json")
    assets = _json("reports/m34a_external_asset_inventory.json")
    graph = _json("reports/m34a_execution_graph.json")
    deviations = _json("reports/m34a_scientific_deviations.json")
    runtime = _json("reports/m34a_runtime_resources.json")
    for label, payload in (
        ("reference_identity", identity), ("replication_decision", decision),
        ("numerical_parity", parity), ("compliance_assessment", compliance),
        ("dependency_manifest", deps), ("external_asset_inventory", assets),
        ("execution_graph", graph), ("scientific_deviations", deviations),
        ("runtime_resources", runtime),
    ):
        if payload is None:
            if require_complete:
                failures.append(f"m34a_report_missing_or_unreadable:{label}")

    if identity is not None:
        if identity.get("sha256") != M34A_REFERENCE_SHA256 or identity.get("sha256_matches_m31a_m32a") is not True:
            _fail("m34a_reference_identity_sha_mismatch")
        if identity.get("size_bytes") != 344015 or identity.get("size_matches_expected") is not True:
            _fail("m34a_reference_identity_size_mismatch")
        if identity.get("cell_count") != 42 or identity.get("code_cell_count") != 30 or identity.get("markdown_cell_count") != 12:
            _fail("m34a_reference_structure_mismatch")
        if identity.get("code_line_count") != 3456 or identity.get("markdown_line_count") != 259:
            _fail("m34a_reference_line_count_mismatch")
        if identity.get("source_executed_or_imported_by_project") is not False or identity.get("source_modified") is not False:
            _fail("m34a_reference_execution_or_modification_contract_failed")
        if identity.get("outputs_aggregate_only") is not True:
            _fail("m34a_reference_outputs_not_aggregate_only")
        if "code_cells" in identity:
            _fail("m34a_third_party_source_embedded_in_identity_report")
        if identity.get("config_sha256") != M34A_CONFIG_SHA256:
            _fail("m34a_identity_config_sha_mismatch")
        if impl_actual and identity.get("implementation_combined_sha256") != impl_actual.get("combined_sha256"):
            _fail("m34a_identity_implementation_sha_mismatch")
        # If untracked local reference exists, verify it is unchanged; absence is allowed in a fresh clone.
        ref_path = root / M34A_REFERENCE_NOTEBOOK_PATH
        if ref_path.is_file() and _sha256_file(ref_path) != M34A_REFERENCE_SHA256:
            _fail("m34a_local_third_party_reference_modified")

    if decision is not None:
        status = decision.get("final_principal_status")
        if status not in M34A_ALLOWED_FINAL_STATUSES:
            _fail("m34a_decision_status_invalid")
        if decision.get("final_scientific_status") != status:
            _fail("m34a_decision_status_alias_mismatch")
        if decision.get("exact_reference_identified") is not True:
            _fail("m34a_decision_exact_reference_not_identified")
        if decision.get("all_mandatory_criteria_met") is not False:
            _fail("m34a_decision_mandatory_criteria_unexpectedly_true")
        if decision.get("k07_generated") is not False or decision.get("k07_ready_for_manual_execution") is not False:
            _fail("m34a_decision_k07_readiness_contract_failed")
        if decision.get("notebook_release_registry_updated") is not False:
            _fail("m34a_decision_registry_update_unexpected")
        if decision.get("scientific_deviations_applied") != []:
            _fail("m34a_decision_scientific_deviations_unexpected")
        if not decision.get("compliance_blockers"):
            _fail("m34a_decision_compliance_blockers_missing")
        if decision.get("k07_path_if_future_authorized") != K07_NOTEBOOK_PATH:
            _fail("m34a_decision_future_k07_path_mismatch")
        if status == "M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION" and not decision.get("compliance_blockers"):
            _fail("m34a_decision_blocked_without_compliance_reason")

    if parity is not None:
        if parity.get("deterministic_math_all_checks_passed") is not True:
            _fail("m34a_parity_deterministic_math_failed")
        if float(parity.get("max_abs_numeric_error", 1e9)) > 1e-10:
            _fail("m34a_parity_error_tolerance_exceeded")
        if parity.get("source_constant_checks", {}).get("all_source_constant_checks_passed") is not True:
            _fail("m34a_parity_source_constant_failed")
        if parity.get("overall_reproduction_parity_status") != "BLOCKED":
            _fail("m34a_parity_overall_status_unexpected")
        branches = parity.get("branch_statuses", [])
        if not branches or any(b.get("status") not in BRANCH_STATUSES for b in branches):
            _fail("m34a_parity_branch_status_invalid")
        if not any(b.get("status") == "EXACT_PARITY" for b in branches):
            _fail("m34a_parity_no_exact_parity_branch")
        cohort = parity.get("cohort_composition_probe", {})
        if cohort.get("order_changed_shared") is not True or float(cohort.get("max_abs_final_rank01_difference_shared", 0.0)) <= 0.0:
            _fail("m34a_cohort_dependence_probe_missing_or_zero")
        if parity.get("failures") != []:
            _fail("m34a_parity_failures_nonempty")

    if compliance is not None:
        if compliance.get("any_material_compliance_blocker") is not True:
            _fail("m34a_compliance_material_blocker_missing")
        if not compliance.get("material_unresolved_finding_ids"):
            _fail("m34a_compliance_material_ids_missing")
        findings = compliance.get("findings", [])
        ids = {f.get("finding_id") for f in findings}
        for required in ("C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C11"):
            if required not in ids:
                _fail(f"m34a_compliance_required_finding_missing:{required}")
        scan = compliance.get("static_scan", {})
        if scan.get("network_imports_detected") != [] or scan.get("direct_network_calls_detected") != []:
            _fail("m34a_compliance_network_detected")
        if scan.get("dynamic_execution_calls_detected") != []:
            _fail("m34a_compliance_dynamic_exec_detected")
        if scan.get("runtime_pip_or_subprocess_install_detected") is not True:
            _fail("m34a_compliance_runtime_pip_not_detected")
        if compliance.get("outputs_aggregate_only") is not True:
            _fail("m34a_compliance_outputs_privacy_flag")

    if deps is not None:
        if deps.get("runtime_pip_install_found") is not True or deps.get("native_base_libraries_must_remain_unchanged") is not True:
            _fail("m34a_dependency_policy_flags_failed")
        dep_rows = {d.get("package"): d for d in deps.get("dependencies", [])}
        for package in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "catboost", "torch", "tabpfn", "survivalpfn"):
            if package not in dep_rows:
                _fail(f"m34a_dependency_row_missing:{package}")
        if not str(dep_rows.get("tabpfn", {}).get("policy_decision", "")).startswith("BLOCKED"):
            _fail("m34a_tabpfn_not_blocked")
        if not str(dep_rows.get("survivalpfn", {}).get("policy_decision", "")).startswith("BLOCKED"):
            _fail("m34a_survivalpfn_not_blocked")

    if assets is not None:
        rows = {a.get("asset_id"): a for a in assets.get("assets", [])}
        if rows.get("competition_data", {}).get("status") != "AUTHORIZED_EXISTING_COMPETITION_DATA":
            _fail("m34a_competition_asset_status")
        if rows.get("competition_data", {}).get("local_raw_csv_count_actual") != 19:
            _fail("m34a_competition_raw_csv_count_mismatch")
        if rows.get("survivalpfn_v0_1_offline", {}).get("local_checkpoint_sha256_matches") is not True:
            _fail("m34a_survivalpfn_checkpoint_hash_mismatch")
        if rows.get("tabpfn_offline_wheels", {}).get("status") != "UNAVAILABLE_AND_RUNTIME_PIP_POLICY_CONFLICT":
            _fail("m34a_tabpfn_wheels_status")
        if rows.get("tabpfn_v2_models", {}).get("status") != "BLOCKED_LICENSE_AND_ASSET_CLEARANCE":
            _fail("m34a_tabpfn_models_status")
        if assets.get("no_assets_downloaded_or_committed") is not True or assets.get("no_third_party_assets_committed") is not True:
            _fail("m34a_asset_acquisition_or_commit_guard_failed")
        if assets.get("proposed_owner_exception", {}).get("status") != "PROPOSED_NOT_GRANTED_NOT_APPLIED":
            _fail("m34a_exception_status_unexpected")

    if graph is not None:
        nodes = {n.get("node_id") for n in graph.get("nodes", [])}
        if "OUT-SUBMISSION" not in nodes or "COMP-P" not in nodes or "CELL-40" not in nodes:
            _fail("m34a_graph_required_nodes_missing")
        dead = set(graph.get("dead_or_unreachable_node_ids", []))
        if not {"CELL-0", "DEAD-H081", "DEAD-PRIOR", "DEAD-STACK"} <= dead:
            _fail("m34a_graph_dead_nodes_missing")
        if graph.get("k07_generation") != "BLOCKED_NOT_GENERATED":
            _fail("m34a_graph_k07_not_blocked")

    if deviations is not None:
        if deviations.get("deviations_applied") != [] or deviations.get("no_clean_room_reimplementation_claimed_as_exact") is not True:
            _fail("m34a_scientific_deviations_contract_failed")
        if deviations.get("scientific_status_fields", {}).get("k07_notebook_generated") is not True:
            _fail("m34a_deviations_k07_flag_missing")

    # CSV traceability and inventory checks.
    trace_path = root / "reports/m34a_source_traceability.csv"
    if trace_path.is_file() and not trace_path.is_symlink():
        try:
            with trace_path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 89:
                _fail("m34a_traceability_row_count_mismatch")
            if {int(r["cell"]) for r in rows if r.get("cell")} != {0, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 26, 28, 30, 31, 32, 33, 34, 36, 38, 39, 40}:
                _fail("m34a_traceability_cell_coverage_mismatch")
            if not all(r.get("classification") in CLASSIFICATIONS for r in rows):
                _fail("m34a_traceability_classification_invalid")
        except Exception:
            _fail("m34a_traceability_csv_unreadable")
    elif require_complete:
        failures.append("m34a_traceability_csv_missing")

    model_path = root / "reports/m34a_model_inventory.csv"
    if model_path.is_file() and not model_path.is_symlink():
        try:
            with model_path.open(encoding="utf-8", newline="") as f:
                mrows = list(csv.DictReader(f))
            if len(mrows) != 43:
                _fail("m34a_model_inventory_row_count_mismatch")
            if not all(r.get("status") in BRANCH_STATUSES for r in mrows):
                _fail("m34a_model_inventory_status_invalid")
        except Exception:
            _fail("m34a_model_inventory_unreadable")
    elif require_complete:
        failures.append("m34a_model_inventory_missing")

    md_path = root / "reports/M34A_competitive_reference_replication.md"
    if md_path.is_file() and not md_path.is_symlink():
        try:
            md_text = md_path.read_text(encoding="utf-8")
            for heading in _REQUIRED_HEADINGS:
                if heading not in md_text:
                    failures.append(f"m34a_markdown_heading_missing:{heading}")
            if "**Final principal status:**" not in md_text:
                failures.append("m34a_markdown_status_missing")
        except Exception:
            failures.append("m34a_markdown_report_unreadable")
    elif require_complete:
        failures.append("m34a_markdown_report_missing")

    manual_path = root / "reports/m34a_manual_kaggle_instructions.md"
    if manual_path.is_file() and not manual_path.is_symlink():
        try:
            mt = manual_path.read_text(encoding="utf-8")
            for phrase in ("BLOCKED", "M34A-EX-01", "Prior Labs License 1.1", "Install dependencies", "CPU"):
                if phrase not in mt:
                    failures.append(f"m34a_manual_kaggle_phrase_missing:{phrase}")
        except Exception:
            failures.append("m34a_manual_kaggle_unreadable")
    elif require_complete:
        failures.append("m34a_manual_kaggle_missing")

    if runtime is not None:
        if runtime.get("privacy_scan", {}).get("clean") is not True or runtime.get("privacy_scan", {}).get("standalone_16hex_identifier_hits") != 0:
            _fail("m34a_runtime_privacy_scan_failed")
        if runtime.get("within_wall_budget") is not True or runtime.get("within_target_rss") is not True or runtime.get("within_hard_rss_limit") is not True:
            _fail("m34a_runtime_budget_or_memory_failed")
        if runtime.get("cpu_only") is not True or runtime.get("no_gpu") is not True or runtime.get("no_new_dependencies") is not True or runtime.get("environment_modified") is not False:
            _fail("m34a_runtime_cpu_dependency_contract_failed")
        if runtime.get("network_used") is not False or runtime.get("third_party_notebook_executed_or_imported") is not False:
            _fail("m34a_runtime_no_network_or_execution_contract_failed")
        if runtime.get("no_local_full_data_training") is not True or runtime.get("no_kaggle_execution_or_submission") is not True:
            _fail("m34a_runtime_scope_contract_failed")
        if runtime.get("config_sha256") != M34A_CONFIG_SHA256:
            _fail("m34a_runtime_config_sha_mismatch")
        if impl_actual and runtime.get("implementation_combined_sha256") != impl_actual.get("combined_sha256"):
            _fail("m34a_runtime_implementation_sha_mismatch")
        for item in runtime.get("report_files", []):
            rel = item.get("relative_path")
            p = root / rel if rel else None
            if not p or not p.is_file() or p.is_symlink() or _sha256_file(p) != item.get("sha256"):
                _fail(f"m34a_runtime_report_hash_mismatch:{rel}")

    # K07 must not exist for M34A; any later authorized release requires explicit historical migration.
    if (root / K07_NOTEBOOK_PATH).exists():
        _fail("m34a_unexpected_k07_notebook_present")

    failures.extend(sorted(set(internal_failures)))
    protected_status = "PASS" if runtime is not None and not any(k.startswith("m34a_runtime") or k.startswith("m34a_local_third_party") for k in internal_failures) else "FAIL"
    internal_status = "PASS" if not internal_failures else "FAIL"
    passed = not failures
    return {
        "schema_version": "m34a-deliverable-verification-v1",
        "audit_identifier": M34A_AUDIT_IDENTIFIER,
        "starting_git_sha": M34A_STARTING_GIT_SHA,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(set(failures)),
        "unexpected_paths": sorted(unexpected),
        "verified_count": len(verified),
        "registered_exact_count": len(M34A_AUTHORIZED_EXACT),
        "registered_report_count": len(M34A_REPORT_PATHS),
        "verified_report_count": sum(1 for v in verified if v["relative_path"] in M34A_REPORT_PATHS),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "internal_consistency_status": internal_status,
        "protected_evidence_status": protected_status,
        "final_status": (decision or {}).get("final_principal_status"),
        "k07_generated": (decision or {}).get("k07_generated"),
        "exact_reference_identified": (decision or {}).get("exact_reference_identified"),
        "exact_paths_only_no_arbitrary_future_report_directory": True,
        "files": verified,
    }

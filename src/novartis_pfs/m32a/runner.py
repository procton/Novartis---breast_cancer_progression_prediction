"""M32A audit runner: deterministic aggregate-only reassessment report generation."""

from __future__ import annotations

import json
import os
import platform
import re
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import data as D
from .config import (
    CSV_REPORT_PATHS,
    EXPECTED_PUBLIC_NOTEBOOKS,
    LOCAL_ASSET_FINGERPRINTS,
    M16_2_FROZEN_REPORT_PREFIXES,
    M31A_FROZEN_REPORT_PREFIXES,
    M31B_FROZEN_REPORT_PREFIXES,
    M32A_CONFIG_FILE_SHA256,
    M32A_CONFIG_PATH,
    M32A_DATE,
    M32A_MILESTONE,
    M32A_STARTING_CHECKPOINT,
    M32A_STATUS,
    PROTECTED_M9_4B_HASHES,
    REPORT_PATHS,
    REPORT_PATH_SET,
    WORKER_CATBOOST_PYTHON,
    implementation_fingerprint,
    jsonable,
    load_m32a_config,
    sha256_file,
)
from .diagnostics import run_synthetic_diagnostics
from .reports import (
    RUBRIC_CANDIDATES,
    RUBRIC_WEIGHTS,
    _compute_candidate_totals,
    _normalized_sensitivity_weights,
    build_additional_shortlist_csv,
    build_audit_coverage,
    build_catboost_markdown,
    build_cpu_gpu_feasibility,
    build_dependency_graph,
    build_dependency_matrix_csv,
    build_governance_policy_markdown,
    build_kernel_comparison,
    build_license_matrix_csv,
    build_m32b_protocol,
    build_main_markdown,
    build_primary_sources,
    build_public_component_inventory,
    build_ranked_opportunities,
    build_survival_target_matrix_csv,
    build_tabicl_mitra_markdown,
    build_tabpfn_markdown,
    build_survivalpfn_markdown,
    select_final_status,
)
from .runtime_diagnostic import RUNTIME_DIAGNOSTIC_SCRIPT


class M32AError(RuntimeError):
    """M32A audit integrity or execution failure."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n")


def _git_changed_under(root: Path, start: str, paths: list[str]) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", start, "--", *paths],
        capture_output=True, text=True, check=False,
    )
    return [x for x in proc.stdout.splitlines() if x.strip()]


def _custom_protected_evidence(root: Path, report_paths: list[str]) -> dict[str, Any]:
    failures: list[str] = []
    raw_csvs = sorted(p.relative_to(root).as_posix() for p in (root / "data").rglob("*.csv"))
    if len(raw_csvs) != 19:
        failures.append(f"raw_csv_count:{len(raw_csvs)}")
    changed_raw = _git_changed_under(root, M32A_STARTING_CHECKPOINT, ["data"])
    if changed_raw:
        failures.append(f"raw_csv_changed:{changed_raw[:5]}")
    frozen_prefixes = [
        *[p.rstrip("_") + "_" for p in M31B_FROZEN_REPORT_PREFIXES],
        *[p.rstrip("_") + "_" for p in M31A_FROZEN_REPORT_PREFIXES],
        *[p.rstrip("_") + "_" for p in M16_2_FROZEN_REPORT_PREFIXES],
    ]
    # Check tracked changes under historical report prefixes (untracked new M32A reports do not match these prefixes).
    changed_hist = _git_changed_under(root, M32A_STARTING_CHECKPOINT, frozen_prefixes)
    if changed_hist:
        failures.append(f"historical_reports_changed:{changed_hist[:5]}")
    frozen_reports = {
        "m31b_proposed_protocol_present": (root / "reports/m31b_proposed_protocol.json").is_file(),
        "m31a_protected_evidence_present": (root / "reports/m31a_protected_evidence.json").is_file(),
        "m31b_protected_evidence_present": (root / "reports/m31b_protected_evidence.json").is_file(),
        "m16_2_public_notebook_methodology_audit_present": (root / "reports/m16_2_public_notebook_methodology_audit.json").is_file(),
        "no_tracked_changes_under_historical_report_prefixes": not changed_hist,
    }
    for k, v in frozen_reports.items():
        if not v:
            failures.append(k)
    private_ok = 0
    private_status = {}
    for rel, expected in sorted(PROTECTED_M9_4B_HASHES.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        private_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok)}
        if ok:
            private_ok += 1
        else:
            failures.append(f"private_m9_4b_hash_mismatch:{rel}")
    third_status = {}
    for rel, expected in sorted(EXPECTED_PUBLIC_NOTEBOOKS.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        third_status[rel] = {
            "expected_sha256": expected, "actual_sha256": actual, "match": bool(ok),
            "executed": False, "committed": False,
        }
        if not ok:
            failures.append(f"third_party_notebook_changed_or_missing:{rel}")
    proc2 = subprocess.run(["git", "-C", str(root), "ls-files", "other"], capture_output=True, text=True, check=False)
    if proc2.stdout.strip():
        failures.append("third_party_tracked_in_git")
    # Existing local external checkpoint asset fingerprints preserved (hash-only; no deserialization).
    asset_status = {}
    for rel, info in sorted(LOCAL_ASSET_FINGERPRINTS.items()):
        p = root / rel
        if not p.is_file():
            asset_status[rel] = {"present": False, "match": False}
            failures.append(f"local_asset_missing:{rel}")
            continue
        actual_sha = sha256_file(p)
        actual_size = p.stat().st_size
        ok = actual_sha == info["sha256"] and actual_size == info["size_bytes"]
        asset_status[rel] = {
            "present": True, "size_bytes": actual_size, "sha256": actual_sha,
            "expected_size_bytes": info["size_bytes"], "expected_sha256": info["sha256"],
            "match": bool(ok), "deserialized": False,
        }
        if not ok:
            failures.append(f"local_asset_fingerprint_mismatch:{rel}")
    submission_exists = (root / "submission.csv").exists()
    if submission_exists:
        failures.append("root_submission_csv_present")
    patient_re = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    protected_marker_re = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    scanned = 0
    for rel in report_paths:
        if rel == "reports/m32a_protected_evidence.json":
            continue
        p = root / rel
        if not p.is_file():
            continue
        scanned += 1
        text = p.read_text(encoding="utf-8")
        if patient_re.search(text):
            privacy_hits.append(rel)
        if protected_marker_re.search(text):
            marker_hits.append(rel)
    if privacy_hits:
        failures.append(f"patient_id_pattern_in_reports:{privacy_hits}")
    if marker_hits:
        failures.append(f"protected_marker_in_reports:{marker_hits}")
    return {
        "schema_version": "m32a-protected-evidence-v1",
        "milestone": M32A_MILESTONE,
        "date": M32A_DATE,
        "starting_checkpoint": M32A_STARTING_CHECKPOINT,
        "aggregate_only_no_patient_identifiers": True,
        "raw_csv_files_present": len(raw_csvs),
        "raw_csv_files_verified_unchanged_vs_starting_checkpoint": len(raw_csvs) if not changed_raw else 0,
        "historical_reports_changed": changed_hist,
        "frozen_historical_reports_byte_identical": not changed_hist,
        "frozen_reports_presence": frozen_reports,
        "private_m9_4b_artifacts_verified_hash_only": private_ok,
        "private_m9_4b_hashes": private_status,
        "private_m9_4b_contents_parsed": False,
        "third_party_notebooks": third_status,
        "third_party_notebooks_unchanged": all(v["match"] for v in third_status.values()),
        "third_party_notebooks_executed_or_committed": False,
        "local_external_asset_fingerprints": asset_status,
        "local_external_assets_unchanged": all(v["match"] for v in asset_status.values()),
        "local_external_assets_deserialized_or_downloaded": False,
        "root_submission_csv_absent": not submission_exists,
        "reports_scanned": scanned,
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "privacy_hits": privacy_hits,
        "protected_marker_hits": marker_hits,
        "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }


def check_m32a_internal_consistency(
    *,
    components: Mapping[str, Any],
    sources: Mapping[str, Any],
    kernels: Mapping[str, Any],
    feasibility: Mapping[str, Any],
    ranked: Mapping[str, Any],
    protocol: Mapping[str, Any],
    audit_coverage: Mapping[str, Any],
    main_markdown: str | None,
    csv_rows: Mapping[str, int],
    diagnostics: Mapping[str, Any],
    current_status: str = M32A_STATUS,
) -> dict[str, Any]:
    failures: list[str] = []
    # Component inventory checks.
    if components.get("component_count") != len(components.get("components", [])):
        failures.append("component_count_mismatch")
    if sum(components.get("family_counts", {}).values()) != len(components.get("components", [])):
        failures.append("component_family_count_mismatch")
    for c in components.get("components", []):
        if not c.get("component_id") or not c.get("family") or not c.get("m32a_disposition"):
            failures.append("component_missing_fields")
    # Sources.
    if sources.get("source_count") != len(sources.get("sources", [])):
        failures.append("source_count_mismatch")
    # Diagnostics checks.
    if not diagnostics.get("synthetic_only_no_real_patient_data"):
        failures.append("diagnostics_not_synthetic_only")
    if not diagnostics.get("objective_gradient_checks", {}).get("gradients_pass_tolerance_1e_5"):
        failures.append("objective_gradient_check_failed")
    for k, v in diagnostics.get("kernels", {}).items():
        if not v.get("psd_tolerance_1e_8") or not v.get("finite") or not v.get("symmetric"):
            failures.append(f"kernel_check_failed:{k}")
    if diagnostics.get("centering_equivalence_max_abs_diff", 1.0) > 1e-12:
        failures.append("centering_equivalence_failed")
    if diagnostics.get("m16_2_poly2_equivalence_max_abs_diff", 1.0) > 1e-12:
        failures.append("poly2_equivalence_failed")
    if diagnostics.get("catboost_synthetic_probe", {}).get("status") != "PASS_SYNTHETIC_ONLY":
        failures.append("catboost_synthetic_probe_failed")
    if diagnostics.get("catboost_synthetic_probe", {}).get("real_patient_data_used") is not False:
        failures.append("catboost_probe_real_data_violation")
    # Rubric arithmetic.
    candidates = {c["candidate_id"]: c for c in ranked.get("candidates", [])}
    if len(candidates) != len(RUBRIC_CANDIDATES):
        failures.append("rubric_candidate_count_mismatch")
    for cid, c in candidates.items():
        recomputed = sum(float(c["scores"][k]) for k in RUBRIC_WEIGHTS)
        if abs(recomputed - float(c["baseline_total"])) > 1e-9:
            failures.append(f"rubric_total_mismatch:{cid}")
        if c.get("hard_blocker") and c.get("hard_blocker_reason") is None:
            failures.append(f"hard_blocker_reason_missing:{cid}")
    # Sensitivity arithmetic.
    for scenario, rec in ranked.get("sensitivity", {}).items():
        weights = rec.get("normalized_weights", {})
        if abs(sum(weights.values()) - 100.0) > 1e-6:
            failures.append(f"sensitivity_weight_sum:{scenario}")
        recomputed_totals = _compute_candidate_totals(scenario)
        for cid, val in rec.get("totals", {}).items():
            if abs(float(val) - float(recomputed_totals[cid])) > 1e-6:
                failures.append(f"sensitivity_total_mismatch:{scenario}:{cid}")
    # Model status token consistency and blocked override.
    allowed_model_statuses = {
        "M32A_MODEL_IMMEDIATELY_CPU_TESTABLE",
        "M32A_MODEL_CONDITIONAL_DEPENDENCY_OWNER_RUNTIME_DIAGNOSTIC",
        "M32A_MODEL_CONDITIONAL_GPU_NOT_JUSTIFIED",
        "M32A_MODEL_BLOCKED_LICENSE_OR_ASSET_CLEARANCE",
        "M32A_MODEL_BLOCKED_DATA_PROVENANCE",
        "M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE",
        "M32A_MODEL_NO_NEW_JUSTIFIED_EXPERIMENT",
        "M32A_MODEL_ALREADY_EVALUATED_NEGATIVE",
        "M32A_MODEL_FRAMEWORK_NOT_NEW_MODEL",
        "M32A_MODEL_CPU_FEASIBLE_DEPENDENCY_UNVERIFIED",
    }
    statuses = ranked.get("model_specific_statuses", {})
    if not statuses:
        failures.append("model_specific_statuses_missing")
    for mid, st in statuses.items():
        if st not in allowed_model_statuses:
            failures.append(f"invalid_model_status:{mid}:{st}")
    if statuses.get("TABPFN_V2") != "M32A_MODEL_BLOCKED_LICENSE_OR_ASSET_CLEARANCE":
        failures.append("tabpfn_not_blocked")
    if statuses.get("TABPFN_V35") != "M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE":
        failures.append("tabpfn35_not_blocked")
    if statuses.get("CATBOOST_1_2_10") != "M32A_MODEL_CONDITIONAL_DEPENDENCY_OWNER_RUNTIME_DIAGNOSTIC":
        failures.append("catboost_status_mismatch")
    if statuses.get("SURVIVALPFN_V01") != "M32A_MODEL_ALREADY_EVALUATED_NEGATIVE":
        failures.append("survivalpfn_status_mismatch")
    if statuses.get("MITRA_V2") != "M32A_MODEL_CONDITIONAL_GPU_NOT_JUSTIFIED":
        failures.append("mitra_status_mismatch")
    # Category answers must not elevate hard-blocked models.
    cat = ranked.get("category_answers", {})
    if cat.get("best_immediately_executable_cpu", {}).get("candidate_id") != "KERNEL_METHODOLOGY_CORRECTION_SAFE":
        failures.append("immediate_cpu_category_mismatch")
    if cat.get("best_conditional_dependency", {}).get("candidate_id") != "CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE":
        failures.append("conditional_dependency_category_mismatch")
    if cat.get("best_conditional_gpu", {}).get("qualified") is not False:
        failures.append("gpu_should_not_qualify")
    if cat.get("scientifically_interesting_but_blocked", {}).get("candidate_id") != "TABPFN_V2":
        failures.append("blocked_category_mismatch")
    # Status selection recomputation and determinism.
    sel_inputs = []
    for c in ranked.get("candidates", []):
        item = {
            "candidate_id": c["candidate_id"], "total": c["baseline_total"],
            "hard_blocker": c["hard_blocker"],
            "hard_blocker_reason": c.get("hard_blocker_reason"),
            "local_cpu_feasible": c["local_cpu_feasible"], "requires_gpu": c["requires_gpu"],
            "cpu_infeasible": c["cpu_infeasible"],
            "requires_owner_runtime_diagnostic": c["requires_owner_runtime_diagnostic"],
            "requires_new_optional_dependency_authorization": c["requires_new_optional_dependency_authorization"],
            "runtime_known": c["runtime_known"],
        }
        sel_inputs.append(item)
    external_incomplete = bool(ranked.get("status_selection", {}).get("external_verification_incomplete", True))
    selected = select_final_status(sel_inputs, external_verification_incomplete=external_incomplete)
    stored_status = ranked.get("status_selection", {}).get("final_status")
    if stored_status != selected["final_status"]:
        failures.append("status_selection_recompute_mismatch")
    if stored_status != current_status:
        failures.append("status_constant_mismatch")
    if stored_status not in {
        "M32A_IMMEDIATELY_EXECUTABLE_OPPORTUNITY_IDENTIFIED",
        "M32A_CONDITIONAL_DEPENDENCY_OPPORTUNITY",
        "M32A_CONDITIONAL_GPU_OPPORTUNITY",
        "M32A_LICENSE_OR_ASSET_CLEARANCE_REQUIRED",
        "M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED",
        "M32A_NO_MATERIAL_NEW_OPPORTUNITY",
        "M32A_PARTIAL_EXTERNAL_VERIFICATION",
        "M32A_BLOCKED",
    }:
        failures.append("status_not_allowed")
    # Protocol checks.
    if protocol.get("status") != "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED":
        failures.append("protocol_status_mismatch")
    hyps = protocol.get("hypotheses", [])
    if not (1 <= len(hyps) <= 3) or len(hyps) != protocol.get("hypothesis_count"):
        failures.append("protocol_hypothesis_count_mismatch")
    required_protocol_fields = (
        "scientific_hypothesis", "why_materially_distinct", "prerequisite", "exact_model_identity",
        "features", "targets_and_censoring", "preprocessing", "temporal_safeguards",
        "risk_conversion", "ensemble_role", "matched_controls", "validation_design",
        "runtime", "approvals_required", "falsification_criteria", "why_outperform", "why_fail",
    )
    for h in hyps:
        for field in required_protocol_fields:
            if not h.get(field):
                failures.append(f"protocol_hypothesis_missing_field:{h.get('hypothesis_id')}:{field}")
    # Coverage counts.
    expected_cov = {
        "public_components_inventoried": components.get("component_count"),
        "models_assessed": len(D.CORE_MODEL_ORDER),
        "additional_shortlist_rows": csv_rows.get("additional_shortlist"),
        "survival_target_rows": csv_rows.get("survival_target_matrix"),
        "dependency_compatibility_rows": csv_rows.get("dependency_compatibility_matrix"),
        "license_eligibility_rows": csv_rows.get("license_eligibility_matrix"),
        "primary_sources": sources.get("source_count"),
    }
    for k, v in expected_cov.items():
        if audit_coverage.get(k) != v:
            failures.append(f"audit_coverage_mismatch:{k}")
    # Main markdown required content.
    if main_markdown is not None:
        required_phrases = (
            current_status, "Executive answers", "CatBoost", "TabPFN", "SurvivalPFN",
            "M16.2", "GPU", "runtime diagnostic", "M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED",
            "POLICY A", "POLICY B", "POLICY C", "POLICY D",
        )
        for phrase in required_phrases:
            if phrase not in main_markdown:
                failures.append(f"main_markdown_missing_phrase:{phrase}")
        if "def main() -> int:" not in main_markdown or "Read-only runtime diagnostic" not in main_markdown:
            failures.append("main_markdown_runtime_diagnostic_script_missing")
    # CSV row counts positive.
    for k, v in csv_rows.items():
        if int(v) <= 0:
            failures.append(f"empty_csv:{k}")
    return {
        "status": "PASS" if not failures else "FAIL",
        "all_checks_passed": not failures,
        "failures": sorted(set(failures)),
        "checks": [
            "public_component_inventory_counts",
            "primary_source_counts",
            "synthetic_diagnostics_invariants",
            "rubric_baseline_total_arithmetic",
            "rubric_sensitivity_weight_sum_and_totals",
            "model_specific_status_tokens_and_blocker_overrides",
            "category_answer_consistency",
            "deterministic_status_selection_recompute",
            "protocol_schema_and_hypothesis_limit",
            "audit_coverage_counts_match_generated_rows",
            "main_markdown_required_content_and_embedded_runtime_script",
        ],
    }


def _read_csv_data_rows(text: str) -> int:
    return max(0, len(text.strip().splitlines()) - 1)


def run_m32a_audit(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M32A_CONFIG_PATH,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t0 = time.perf_counter()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    config, config_sha = load_m32a_config(root, cfg_path)
    if config_sha != M32A_CONFIG_FILE_SHA256:
        raise M32AError(f"M32A config SHA-256 mismatch: {config_sha}")
    impl_fp = implementation_fingerprint()
    runtime: dict[str, Any] = {
        "milestone": M32A_MILESTONE,
        "date": M32A_DATE,
        "starting_checkpoint": M32A_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "implementation": impl_fp,
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "pandas": str(__import__("pandas").__version__),
            "scipy": str(__import__("scipy").__version__),
        },
        "environment": {
            "cpu_only": True,
            "gpu_used": False,
            "no_dependency_installation": True,
            "environment_modified": False,
            "real_patient_training": False,
            "real_patient_inference": False,
            "checkpoint_download_or_deserialization": False,
            "license_acceptance": False,
            "notebook_execution": False,
            "max_cpu_threads": 4,
        },
        "stage_seconds": {},
        "aggregate_only_no_patient_identifiers": True,
    }
    # Precondition verification before writing any reports.
    for rel, expected in EXPECTED_PUBLIC_NOTEBOOKS.items():
        p = root / rel
        if not p.is_file():
            raise M32AError(f"Missing expected public notebook: {rel}")
        if sha256_file(p) != expected:
            raise M32AError(f"Public notebook SHA-256 mismatch: {rel}")
    if (root / "submission.csv").exists():
        raise M32AError("Root submission.csv must be absent for M32A")

    t = time.perf_counter()
    diagnostics = run_synthetic_diagnostics(repo_root=root, catboost_python=root / WORKER_CATBOOST_PYTHON)
    runtime["stage_seconds"]["synthetic_diagnostics_and_catboost_probe"] = float(time.perf_counter() - t)

    t = time.perf_counter()
    inventory = build_public_component_inventory(config_sha, impl_fp)
    sources = build_primary_sources(config_sha, impl_fp)
    license_csv = build_license_matrix_csv()
    dep_csv = build_dependency_matrix_csv()
    additional_csv = build_additional_shortlist_csv()
    survival_csv = build_survival_target_matrix_csv()
    dependency_graph = build_dependency_graph(config_sha, impl_fp)
    kernel = build_kernel_comparison(diagnostics, config_sha, impl_fp)
    feasibility = build_cpu_gpu_feasibility(diagnostics, config_sha, impl_fp)
    ranked = build_ranked_opportunities(config_sha, impl_fp, external_verification_incomplete=True)
    protocol = build_m32b_protocol(config_sha, impl_fp)
    runtime["stage_seconds"]["report_payload_generation"] = float(time.perf_counter() - t)

    if ranked["status_selection"]["final_status"] != M32A_STATUS:
        raise M32AError(f"Selected status mismatch: {ranked['status_selection']['final_status']} != {M32A_STATUS}")

    csv_rows = {
        "additional_shortlist": _read_csv_data_rows(additional_csv),
        "survival_target_matrix": _read_csv_data_rows(survival_csv),
        "dependency_compatibility_matrix": _read_csv_data_rows(dep_csv),
        "license_eligibility_matrix": _read_csv_data_rows(license_csv),
    }
    pre_coverage = build_audit_coverage(
        config_sha=config_sha, impl_fp=impl_fp, inventory=inventory, sources=sources,
        feasibility=feasibility, ranked=ranked, diagnostics=diagnostics, csv_rows=csv_rows,
        dependency_graph=dependency_graph, internal_consistency_pre=None,
    )
    pre_consistency = check_m32a_internal_consistency(
        components=inventory, sources=sources, kernels=kernel, feasibility=feasibility,
        ranked=ranked, protocol=protocol, audit_coverage=pre_coverage, main_markdown=None,
        csv_rows=csv_rows, diagnostics=diagnostics,
    )
    if pre_consistency["status"] != "PASS":
        raise M32AError(f"M32A pre-write consistency failed: {pre_consistency['failures']}")
    pre_coverage["internal_consistency_pre_write"] = pre_consistency

    # Markdown reports (before main report).
    tabpfn_md = build_tabpfn_markdown(ranked)
    survivalpfn_md = build_survivalpfn_markdown(ranked)
    tabicl_mitra_md = build_tabicl_mitra_markdown(ranked)
    catboost_md = build_catboost_markdown(ranked, feasibility)
    governance_md = build_governance_policy_markdown(ranked)

    # Provisional protected status for main markdown content (full scan occurs after writing).
    provisional_protected = {
        "status": "PASS" if not (root / "submission.csv").exists() else "FAIL",
    }
    # Main markdown uses deterministic values only.
    main_md = build_main_markdown(
        config_sha=config_sha, impl_fp=impl_fp, inventory=inventory, sources=sources,
        kernel=kernel, feasibility=feasibility, ranked=ranked, missing_status="MISSING_LOCALLY",
        runtime=runtime, protected=provisional_protected,
    )
    # Replace exact script content with the canonical script constant (ensure exact).
    if RUNTIME_DIAGNOSTIC_SCRIPT.rstrip() not in main_md:
        raise M32AError("Runtime diagnostic script missing from main markdown")

    # Write all deterministic files.
    atomic = _atomic_write_text
    atomic(root / "reports/m32a_public_component_inventory.json", json.dumps(jsonable(inventory), indent=2, sort_keys=True) + "\n")
    atomic(root / "reports/m32a_tabpfn_assessment.md", tabpfn_md)
    atomic(root / "reports/m32a_survivalpfn_assessment.md", survivalpfn_md)
    atomic(root / "reports/m32a_tabicl_mitra_reassessment.md", tabicl_mitra_md)
    atomic(root / "reports/m32a_catboost_assessment.md", catboost_md)
    atomic(root / "reports/m32a_kernel_methodology_comparison.json", json.dumps(jsonable(kernel), indent=2, sort_keys=True) + "\n")
    atomic(root / "reports/m32a_additional_model_shortlist.csv", additional_csv)
    atomic(root / "reports/m32a_survival_target_matrix.csv", survival_csv)
    atomic(root / "reports/m32a_dependency_compatibility_matrix.csv", dep_csv)
    atomic(root / "reports/m32a_dependency_graph.json", json.dumps(jsonable(dependency_graph), indent=2, sort_keys=True) + "\n")
    atomic(root / "reports/m32a_license_and_eligibility_matrix.csv", license_csv)
    atomic(root / "reports/m32a_cpu_gpu_feasibility.json", json.dumps(jsonable(feasibility), indent=2, sort_keys=True) + "\n")
    atomic(root / "reports/m32a_ranked_opportunities.json", json.dumps(jsonable(ranked), indent=2, sort_keys=True) + "\n")
    atomic(root / "reports/m32a_governance_policy_reassessment.md", governance_md)
    atomic(root / "reports/m32a_kaggle_native_runtime_diagnostic.py", RUNTIME_DIAGNOSTIC_SCRIPT)
    atomic(root / "reports/m32b_proposed_protocol.json", json.dumps(jsonable(protocol), indent=2, sort_keys=True) + "\n")
    atomic(root / "reports/m32a_primary_sources.json", json.dumps(jsonable(sources), indent=2, sort_keys=True) + "\n")
    atomic(root / "reports/M32A_foundation_dependency_reassessment.md", main_md)

    # Final consistency with main markdown.
    post_consistency = check_m32a_internal_consistency(
        components=inventory, sources=sources, kernels=kernel, feasibility=feasibility,
        ranked=ranked, protocol=protocol, audit_coverage=pre_coverage, main_markdown=main_md,
        csv_rows=csv_rows, diagnostics=diagnostics,
    )
    if post_consistency["status"] != "PASS":
        raise M32AError(f"M32A post-markdown consistency failed: {post_consistency['failures']}")
    coverage = build_audit_coverage(
        config_sha=config_sha, impl_fp=impl_fp, inventory=inventory, sources=sources,
        feasibility=feasibility, ranked=ranked, diagnostics=diagnostics, csv_rows=csv_rows,
        dependency_graph=dependency_graph, internal_consistency_pre=pre_consistency,
        internal_consistency_final=post_consistency,
    )
    atomic(root / "reports/m32a_audit_coverage.json", json.dumps(jsonable(coverage), indent=2, sort_keys=True) + "\n")

    # Runtime telemetry finalized and written before protected final scan.
    runtime["campaign_wall_seconds"] = float(time.perf_counter() - t0)
    runtime["peak_rss_kib"] = int(_peak_rss_kib())
    runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
    runtime["wall_budget_seconds"] = 3600
    runtime["within_wall_budget"] = bool(runtime["campaign_wall_seconds"] <= 3600.0)
    runtime["main_rss_within_target_limit"] = bool(runtime["peak_rss_kib"] <= 2 * 1024 * 1024)
    runtime["main_rss_within_hard_limit"] = bool(runtime["peak_rss_kib"] <= 10 * 1024 * 1024)
    runtime["status"] = "PASS" if (runtime["within_wall_budget"] and runtime["main_rss_within_hard_limit"]) else "FAIL"
    runtime_out = {
        "schema_version": "m32a-runtime-resources-v1",
        "milestone": M32A_MILESTONE,
        "date": M32A_DATE,
        "starting_checkpoint": M32A_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "implementation_version": impl_fp["implementation_version"],
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
        **runtime,
    }
    atomic(root / "reports/m32a_runtime_resources.json", json.dumps(jsonable(runtime_out), indent=2, sort_keys=True) + "\n")

    # Final protected scan over all reports present (excluding protected evidence itself).
    protected = _custom_protected_evidence(root, list(REPORT_PATHS))
    protected_out = {
        "schema_version": "m32a-protected-evidence-v1",
        "milestone": M32A_MILESTONE,
        "date": M32A_DATE,
        "starting_checkpoint": M32A_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "implementation_version": impl_fp["implementation_version"],
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
        **protected,
    }
    atomic(root / "reports/m32a_protected_evidence.json", json.dumps(jsonable(protected_out), indent=2, sort_keys=True) + "\n")
    if protected["status"] != "PASS":
        raise M32AError(f"M32A protected evidence failed: {protected['failures']}")

    # Final consistency re-check with final coverage and ensure coverage still PASS.
    coverage_final = check_m32a_internal_consistency(
        components=inventory, sources=sources, kernels=kernel, feasibility=feasibility,
        ranked=ranked, protocol=protocol, audit_coverage=coverage, main_markdown=main_md,
        csv_rows=csv_rows, diagnostics=diagnostics,
    )
    if coverage_final["status"] != "PASS":
        raise M32AError(f"M32A final consistency failed: {coverage_final['failures']}")

    return {
        "status": M32A_STATUS,
        "final_status": M32A_STATUS,
        "config_file_sha256": config_sha,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "component_count": inventory["component_count"],
        "source_count": sources["source_count"],
        "models_assessed": len(D.CORE_MODEL_ORDER),
        "rubric_candidate_count": len(RUBRIC_CANDIDATES),
        "csv_rows": csv_rows,
        "internal_consistency_status": post_consistency["status"],
        "final_consistency_status": coverage_final["status"],
        "protected_evidence_status": protected["status"],
        "runtime": runtime_out,
    }

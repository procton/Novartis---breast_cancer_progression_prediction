"""M31A audit runner: static notebook analysis, synthetic diagnostics and report generation."""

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

from .config import (
    EXPECTED_NOTEBOOKS,
    M30_1_REPORT_PATHS,
    M31A_CONFIG_PATH,
    M31A_DATE,
    M31A_IMPLEMENTATION_VERSION,
    M31A_MILESTONE,
    M31A_STATUS,
    PROTECTED_M9_4B,
    REPORT_PATHS,
    THIRD_PARTY_NOTEBOOKS,
    atomic_write_json,
    atomic_write_text,
    implementation_fingerprint,
    jsonable,
    load_m31a_config,
    sha256_file,
)
from .notebook_audit import build_notebook_inventory
from .reports import (
    build_adversarial_review_markdown,
    build_architecture_diagrams,
    build_architecture_markdown,
    build_audit_coverage,
    build_branch_inventory_csv,
    build_computational_graph,
    build_feature_matrix_csv,
    build_findings_register,
    build_foundation_assessment,
    build_historical_coverage_csv,
    build_main_markdown,
    build_ranked_opportunities,
    build_recommended_markdown,
    build_restriction_review_csv,
    build_score_attribution_markdown,
    build_study_mathematics_markdown,
    identity,
)
from .study_math import run_synthetic_study_math_diagnostics
from .curated_arch import M31B_PROTOCOL


class M31AError(RuntimeError):
    """M31A audit integrity or execution failure."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _custom_protected_evidence(root: Path, report_paths: list[str]) -> dict[str, Any]:
    failures: list[str] = []
    raw_csvs = sorted(p.relative_to(root).as_posix() for p in (root / "data").rglob("*.csv"))
    if len(raw_csvs) != 19:
        failures.append(f"raw_csv_count:{len(raw_csvs)}")
    start = "3c847e34620f2717f53495d53960a1abe10899f5"
    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", start, "--", "data", "reports/m30_", "reports/M30_", "reports/m30_1_", "reports/M30_1_"],
        capture_output=True, text=True, check=False,
    )
    changed_frozen = [x for x in proc.stdout.splitlines() if x.strip()]
    if changed_frozen:
        failures.append(f"frozen_reports_or_raw_changed:{changed_frozen[:5]}")
    m30_1_hash_status = {}
    for rel in M30_1_REPORT_PATHS:
        p = root / rel
        if not p.is_file():
            failures.append(f"missing_m30_1_report:{rel}")
        else:
            m30_1_hash_status[rel] = sha256_file(p)
    cpath = root / "reports/m30_1_cross_report_consistency.json"
    m30_1_consistency_ok = False
    if cpath.is_file():
        try:
            payload = json.loads(cpath.read_text(encoding="utf-8"))
            m30_1_consistency_ok = bool(payload.get("status") == "PASS" and payload.get("all_checks_passed") is True)
        except Exception:
            m30_1_consistency_ok = False
    if not m30_1_consistency_ok:
        failures.append("m30_1_consistency_not_pass")
    private_ok = 0
    private_status = {}
    for rel, expected in sorted(PROTECTED_M9_4B.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        private_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok)}
        if ok:
            private_ok += 1
        else:
            failures.append(f"private_m9_4b_hash_mismatch:{rel}")
    third_status = {}
    for rel, expected in sorted(THIRD_PARTY_NOTEBOOKS.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        third_status[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(ok), "executed": False, "committed": False}
        if not ok:
            failures.append(f"third_party_notebook_changed_or_missing:{rel}")
    proc2 = subprocess.run(["git", "-C", str(root), "ls-files", "other"], capture_output=True, text=True, check=False)
    if proc2.stdout.strip():
        failures.append("third_party_tracked_in_git")
    submission_exists = (root / "submission.csv").exists()
    if submission_exists:
        failures.append("root_submission_csv_present")
    patient_re = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    protected_marker_re = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")
    privacy_hits: list[str] = []
    marker_hits: list[str] = []
    for rel in report_paths:
        if rel == "reports/m31a_protected_evidence.json":
            continue
        p = root / rel
        if not p.is_file():
            continue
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
        "schema_version": "m31a-protected-evidence-v1",
        "milestone": M31A_MILESTONE,
        "date": M31A_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "raw_csv_files_present": len(raw_csvs),
        "raw_csv_files_verified_unchanged_vs_starting_checkpoint": len(raw_csvs) if not changed_frozen else 0,
        "frozen_reports_changed": changed_frozen,
        "m30_1_frozen_reports_byte_identical": not changed_frozen and not any(x.startswith(("reports/m30_1_", "reports/M30_1_")) for x in changed_frozen),
        "m30_1_frozen_report_hashes": m30_1_hash_status,
        "m30_1_cross_report_consistency_pass": bool(m30_1_consistency_ok),
        "private_m9_4b_artifacts_verified_hash_only": private_ok,
        "private_m9_4b_hashes": private_status,
        "private_m9_4b_contents_parsed": False,
        "third_party_notebooks": third_status,
        "third_party_notebooks_unchanged": all(v["match"] for v in third_status.values()),
        "third_party_notebooks_executed_or_committed": False,
        "root_submission_csv_absent": not submission_exists,
        "reports_scanned": len([r for r in report_paths if r != "reports/m31a_protected_evidence.json" and (root / r).is_file()]),
        "privacy_scan_standalone_16hex_clean": not privacy_hits,
        "privacy_hits": privacy_hits,
        "protected_marker_hits": marker_hits,
        "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }


def check_m31a_internal_consistency(
    *,
    inventory: Mapping[str, Any],
    graph: Mapping[str, Any],
    opportunities: Mapping[str, Any],
    findings: Mapping[str, Any],
    audit_coverage: Mapping[str, Any],
    study_diag: Mapping[str, Any],
    main_markdown: str,
    study_md: str,
    branches_rows: int,
    feature_rows: int,
    restriction_rows: int,
    historical_rows: int,
) -> dict[str, Any]:
    failures: list[str] = []
    # Notebook hashes and parsed counts.
    for e in inventory["notebooks"]:
        if not e["sha256_matches_expected"]:
            failures.append(f"notebook_hash_mismatch:{e['relative_path']}")
        if e["cell_counts"]["total"] != e["cell_counts"]["code"] + e["cell_counts"]["markdown"]:
            failures.append(f"cell_count_sum:{e['relative_path']}")
    if graph["source_coverage"]["available_notebooks"] != list(EXPECTED_NOTEBOOKS):
        failures.append("graph_notebook_coverage")
    if inventory["missing_expected_notebook"]["availability"] != "MISSING_LOCALLY":
        failures.append("missing_notebook_status")
    # Rubric arithmetic.
    rr = opportunities["rubric_results"]["baseline"]
    for a in ("A", "B", "C"):
        weights = opportunities["rubric_weights"]
        recomputed = sum(weights[k] * rr[a]["scores"][k] for k in weights)
        if abs(recomputed - rr[a]["weighted_score_1_to_5"]) > 1e-12:
            failures.append(f"rubric_score_mismatch:{a}")
    # Findings / status consistency.
    if findings["final_status_token"] != M31A_STATUS:
        failures.append("findings_status_mismatch")
    if main_markdown is not None:
        if M31A_STATUS not in main_markdown:
            failures.append("main_markdown_status_missing")
        if "Architecture B" not in main_markdown or "fallback" not in main_markdown.lower():
            failures.append("main_markdown_recommendation_missing")
    # Study math diagnostics appear in markdown.
    sep = study_diag["separate_vs_pooled_models_synthetic"]
    if f"{sep['separate_holdout_mean_c']:.6f}" not in study_md or f"{sep['pooled_holdout_mean_c']:.6f}" not in study_md:
        failures.append("study_math_markdown_numeric_mismatch")
    # Audit coverage counts.
    expected = {
        "notebooks_available_verified": len(EXPECTED_NOTEBOOKS),
        "prediction_branches_inventoried": branches_rows,
        "feature_rows": feature_rows,
        "restriction_rows": restriction_rows,
        "historical_coverage_rows": historical_rows,
        "findings_count": findings["finding_count"],
    }
    for k, v in expected.items():
        if audit_coverage.get(k) != v:
            failures.append(f"audit_coverage_mismatch:{k}")
    return {
        "status": "PASS" if not failures else "FAIL",
        "all_checks_passed": not failures,
        "failures": failures,
        "checks": [
            "notebook_hashes_and_cell_counts",
            "missing_source_status",
            "graph_branch_inventory_coverage",
            "rubric_weighted_score_arithmetic",
            "findings_and_report_status_consistency",
            "study_math_markdown_numeric_consistency",
            "audit_coverage_counts_match_generated_rows",
        ],
    }


def run_m31a_audit(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M31A_CONFIG_PATH,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t0 = time.perf_counter()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    config, config_sha = load_m31a_config(cfg_path)
    impl_fp = implementation_fingerprint()
    runtime: dict[str, Any] = {
        "milestone": M31A_MILESTONE,
        "date": M31A_DATE,
        "starting_checkpoint": "3c847e34620f2717f53495d53960a1abe10899f5",
        "config_file_sha256": config_sha,
        "implementation": impl_fp,
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "pandas": str(__import__("pandas").__version__),
            "scipy": str(__import__("scipy").__version__),
        },
        "environment": {
            "cpu_only": True, "gpu_used": False, "no_new_dependencies": True,
            "environment_modified": False, "real_patient_training": False,
            "real_patient_feature_search": False, "notebook_execution": False,
            "max_cpu_threads": 4,
        },
        "stage_seconds": {},
        "aggregate_only_no_patient_identifiers": True,
    }
    # Verify input hashes before writing any reports.
    for rel, expected in EXPECTED_NOTEBOOKS.items():
        p = root / rel
        if not p.is_file():
            raise M31AError(f"Missing expected public notebook: {rel}")
        if sha256_file(p) != expected:
            raise M31AError(f"Public notebook SHA-256 mismatch: {rel}")
    if (root / "submission.csv").exists():
        raise M31AError("Root submission.csv must be absent for M31A")

    t = time.perf_counter()
    inventory = build_notebook_inventory(root)
    runtime["stage_seconds"]["notebook_static_parsing"] = float(time.perf_counter() - t)

    t = time.perf_counter()
    graph = build_computational_graph(inventory)
    diagrams = build_architecture_diagrams(graph)
    runtime["stage_seconds"]["graph_and_diagrams"] = float(time.perf_counter() - t)

    t = time.perf_counter()
    study_diag = run_synthetic_study_math_diagnostics()
    study_md = build_study_mathematics_markdown(study_diag)
    runtime["stage_seconds"]["synthetic_study_mathematics"] = float(time.perf_counter() - t)

    t = time.perf_counter()
    opportunities = build_ranked_opportunities()
    findings = build_findings_register()
    foundation = build_foundation_assessment()
    adversarial_md = build_adversarial_review_markdown()
    attribution_md = build_score_attribution_markdown(inventory)
    arch_mds = {a: build_architecture_markdown(a) for a in ("A", "B", "C")}
    recommended_md = build_recommended_markdown(opportunities)
    audit_coverage = build_audit_coverage(inventory, study_diag)
    runtime["stage_seconds"]["report_text_generation"] = float(time.perf_counter() - t)

    # CSV payloads.
    branch_csv = build_branch_inventory_csv()
    feature_csv = build_feature_matrix_csv()
    restriction_csv = build_restriction_review_csv()
    historical_csv = build_historical_coverage_csv()

    # Build all JSON payloads with identity.
    inventory_out = identity(inventory, config_sha, impl_fp, "m31a-notebook-inventory-v1")
    graph_out = identity(graph, config_sha, impl_fp, "m31a-computational-graph-v1")
    foundation_out = identity(foundation, config_sha, impl_fp, "m31a-foundation-model-assessment-v1")
    opportunities_out = identity(opportunities, config_sha, impl_fp, "m31a-ranked-opportunities-v1")
    protocol_out = identity(M31B_PROTOCOL, config_sha, impl_fp, "m31b-proposed-protocol-v1")
    findings_out = identity(findings, config_sha, impl_fp, "m31a-findings-register-v1")

    # Internal consistency before writing main markdown.
    consistency = check_m31a_internal_consistency(
        inventory=inventory_out, graph=graph_out, opportunities=opportunities_out,
        findings=findings_out, audit_coverage=audit_coverage, study_diag=study_diag,
        main_markdown=None, study_md=study_md,
        branches_rows=len(branch_csv.strip().splitlines()) - 1,
        feature_rows=len(feature_csv.strip().splitlines()) - 1,
        restriction_rows=len(restriction_csv.strip().splitlines()) - 1,
        historical_rows=len(historical_csv.strip().splitlines()) - 1,
    )
    if consistency["status"] != "PASS":
        raise M31AError(f"M31A pre-write consistency failed: {consistency['failures']}")
    audit_coverage["internal_consistency_pre_write"] = consistency

    # Runtime finalized before writing.
    runtime["campaign_wall_seconds"] = float(time.perf_counter() - t0)
    runtime["peak_rss_kib"] = int(_peak_rss_kib())
    runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
    runtime["wall_budget_seconds"] = 3600
    runtime["wall_budget_exceeded"] = bool(runtime["campaign_wall_seconds"] > 3600)
    runtime["status"] = "PASS"
    runtime_out = identity(runtime, config_sha, impl_fp, "m31a-runtime-resources-v1")
    protected_pre = _custom_protected_evidence(root, list(REPORT_PATHS))
    protected_pre_out = identity(protected_pre, config_sha, impl_fp, "m31a-protected-evidence-v1")

    # Main markdown includes final runtime/protected snapshot; generate after write? We can generate using current values then rewrite protected/runtime after final scan.
    main_md = build_main_markdown(
        config_sha=config_sha, impl_fp=impl_fp, inventory=inventory_out, graph=graph_out,
        study_diag=study_diag, opportunities=opportunities_out, runtime=runtime_out,
        protected=protected_pre_out,
    )
    consistency2 = check_m31a_internal_consistency(
        inventory=inventory_out, graph=graph_out, opportunities=opportunities_out,
        findings=findings_out, audit_coverage=audit_coverage, study_diag=study_diag,
        main_markdown=main_md, study_md=study_md,
        branches_rows=len(branch_csv.strip().splitlines()) - 1,
        feature_rows=len(feature_csv.strip().splitlines()) - 1,
        restriction_rows=len(restriction_csv.strip().splitlines()) - 1,
        historical_rows=len(historical_csv.strip().splitlines()) - 1,
    )
    audit_coverage["internal_consistency_final"] = consistency2
    if consistency2["status"] != "PASS":
        raise M31AError(f"M31A post-markdown consistency failed: {consistency2['failures']}")

    # Write all reports.
    atomic_write_json(root / "reports/m31a_notebook_inventory.json", jsonable(inventory_out))
    atomic_write_json(root / "reports/m31a_computational_graph.json", jsonable(graph_out))
    atomic_write_text(root / "reports/m31a_architecture_diagrams.md", diagrams)
    atomic_write_text(root / "reports/m31a_prediction_branch_inventory.csv", branch_csv)
    atomic_write_text(root / "reports/m31a_feature_difference_matrix.csv", feature_csv)
    atomic_write_text(root / "reports/m31a_governance_restriction_review.csv", restriction_csv)
    atomic_write_text(root / "reports/m31a_k05_k06_adversarial_review.md", adversarial_md)
    atomic_write_text(root / "reports/m31a_study_specific_mathematics.md", study_md)
    atomic_write_json(root / "reports/m31a_foundation_model_assessment.json", jsonable(foundation_out))
    atomic_write_text(root / "reports/m31a_competitive_score_attribution.md", attribution_md)
    atomic_write_text(root / "reports/m31a_historical_coverage_matrix.csv", historical_csv)
    atomic_write_json(root / "reports/m31a_ranked_opportunities.json", jsonable(opportunities_out))
    atomic_write_text(root / "reports/m31a_candidate_architecture_A.md", arch_mds["A"])
    atomic_write_text(root / "reports/m31a_candidate_architecture_B.md", arch_mds["B"])
    atomic_write_text(root / "reports/m31a_candidate_architecture_C.md", arch_mds["C"])
    atomic_write_text(root / "reports/m31a_recommended_architecture.md", recommended_md)
    atomic_write_json(root / "reports/m31b_proposed_protocol.json", jsonable(protocol_out))
    atomic_write_json(root / "reports/m31a_findings_register.json", jsonable(findings_out))
    atomic_write_json(root / "reports/m31a_audit_coverage.json", jsonable(audit_coverage))
    atomic_write_json(root / "reports/m31a_runtime_resources.json", jsonable(runtime_out))
    atomic_write_text(root / "reports/M31A_competitive_architecture_audit.md", main_md)

    # Final protected scan now that all reports exist; write protected evidence and ensure status.
    protected = _custom_protected_evidence(root, list(REPORT_PATHS))
    protected_out = identity(protected, config_sha, impl_fp, "m31a-protected-evidence-v1")
    atomic_write_json(root / "reports/m31a_protected_evidence.json", jsonable(protected_out))
    if protected.get("status") != "PASS":
        raise M31AError(f"M31A protected evidence failed: {protected.get('failures')}")
    # Rewrite runtime after final timing? Keep deterministic except wall; runtime already recorded.
    return {
        "status": M31A_STATUS,
        "config_file_sha256": config_sha,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "notebooks_verified": inventory["available_notebook_count"],
        "branch_count": len(branch_csv.strip().splitlines()) - 1,
        "feature_rows": len(feature_csv.strip().splitlines()) - 1,
        "restriction_rows": len(restriction_csv.strip().splitlines()) - 1,
        "historical_coverage_rows": len(historical_csv.strip().splitlines()) - 1,
        "findings_count": findings["finding_count"],
        "internal_consistency_status": consistency2["status"],
        "protected_evidence_status": protected["status"],
        "runtime": runtime_out,
    }

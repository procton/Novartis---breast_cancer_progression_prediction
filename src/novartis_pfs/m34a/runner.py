"""M34A orchestration: static audit, synthetic parity and report generation."""

from __future__ import annotations

import json
import re
import resource
import time
from pathlib import Path
from typing import Any

from .audit import (
    build_compliance_assessment,
    build_decision,
    build_dependency_manifest,
    build_execution_graph,
    build_external_asset_inventory,
    build_model_inventory,
    build_scientific_deviations,
    build_traceability_rows,
    collect_source_audit,
    write_csv_rows,
)
from .config import (
    M34A_CONFIG_PATH,
    M34A_CONFIG_SHA256,
    M34A_REPORT_PATHS,
    M34A_SCHEMA,
    atomic_write_json,
    atomic_write_text,
    implementation_fingerprint,
    load_config,
    sha256_file,
)
from .reporting import build_completion_markdown, build_manual_kaggle_instructions
from .verification import run_numerical_parity

_PATIENT_ID_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
_PROTECTED_MARKERS = re.compile(r"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")


def run_m34a_audit(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M34A_CONFIG_PATH,
    write_reports: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t0 = time.perf_counter()
    config, config_sha = load_config(root, config_path)
    if config_sha != M34A_CONFIG_SHA256:
        raise RuntimeError(f"M34A config SHA mismatch: {config_sha} != {M34A_CONFIG_SHA256}")
    if config.get("schema_version") != M34A_SCHEMA:
        raise RuntimeError("M34A config schema mismatch")
    impl = implementation_fingerprint(root)
    source_audit = collect_source_audit(root, config)
    # Internal code_cells are used for traceability and are intentionally not written to any committed report.
    public_identity = {k: v for k, v in source_audit.items() if k != "code_cells"}
    traceability = build_traceability_rows(source_audit)
    models = build_model_inventory()
    compliance = build_compliance_assessment(source_audit, config)
    deps = build_dependency_manifest(config, source_audit)
    assets = build_external_asset_inventory(root, config)
    graph = build_execution_graph(source_audit)
    deviations = build_scientific_deviations()
    parity = run_numerical_parity(public_identity["constants"], config)
    decision = build_decision(config, public_identity, compliance, deps, assets, parity)
    analysis_seconds = float(time.perf_counter() - t0)

    # Add provenance identity fields to each report payload where helpful.
    base_meta = {
        "config_sha256": config_sha,
        "experiment_identity": "m34a-replication-audit",
        "implementation_combined_sha256": impl["combined_sha256"],
        "starting_checkpoint": config["starting_checkpoint"],
    }
    for payload in (public_identity, compliance, deps, assets, graph, deviations, parity, decision):
        payload.update(base_meta)
    public_identity["status"] = "IDENTIFIED_LOCAL_SNAPSHOT_WITH_VERSION_FIELD_CAVEAT" if public_identity["sha256_matches_m31a_m32a"] else "IDENTITY_FAILED"

    md = build_completion_markdown(
        config=config, config_sha=config_sha, impl=impl, identity=public_identity,
        traceability=traceability, graph=graph, compliance=compliance, deps=deps,
        assets=assets, models=models, deviations=deviations, parity=parity, decision=decision,
    )
    manual = build_manual_kaggle_instructions(
        identity=public_identity, assets=assets, decision=decision, config=config,
    )

    reports_written: list[str] = []
    if write_reports:
        out = root / "reports"
        atomic_write_json(out / "m34a_reference_identity.json", public_identity)
        write_csv_rows(out / "m34a_source_traceability.csv", traceability)
        atomic_write_json(out / "m34a_execution_graph.json", graph)
        atomic_write_json(out / "m34a_compliance_assessment.json", compliance)
        atomic_write_json(out / "m34a_dependency_manifest.json", deps)
        atomic_write_json(out / "m34a_external_asset_inventory.json", assets)
        write_csv_rows(out / "m34a_model_inventory.csv", models)
        atomic_write_json(out / "m34a_scientific_deviations.json", deviations)
        atomic_write_json(out / "m34a_numerical_parity.json", parity)
        atomic_write_json(out / "m34a_replication_decision.json", decision)
        atomic_write_text(out / "M34A_competitive_reference_replication.md", md)
        atomic_write_text(out / "m34a_manual_kaggle_instructions.md", manual)
        reports_written = list(M34A_REPORT_PATHS)
        # Verify aggregate-only privacy of all reports before final runtime write.
        privacy_hits = {}
        marker_hits = {}
        for rel in M34A_REPORT_PATHS:
            if rel == "reports/m34a_runtime_resources.json":
                continue
            p = root / rel
            if not p.is_file() or p.stat().st_size <= 0:
                raise RuntimeError(f"M34A report missing or empty: {rel}")
            text = p.read_text(encoding="utf-8")
            h = _PATIENT_ID_RE.findall(text)
            if h:
                privacy_hits[rel] = len(h)
            if _PROTECTED_MARKERS.search(text):
                marker_hits[rel] = True
        if privacy_hits or marker_hits:
            raise RuntimeError(f"M34A privacy/secret scan failed: {privacy_hits} {marker_hits}")
    else:
        privacy_hits = {}
        marker_hits = {}

    t_before_runtime = time.perf_counter()
    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    wall = float(t_before_runtime - t0)
    runtime = {
        "schema_version": "m34a-runtime-resources-v1",
        "milestone": "M34A",
        "aggregate_only_no_patient_identifiers": True,
        **base_meta,
        "cpu_only": True,
        "no_gpu": True,
        "no_new_dependencies": True,
        "environment_modified": False,
        "network_used": False,
        "third_party_notebook_executed_or_imported": False,
        "no_local_full_data_training": True,
        "no_kaggle_execution_or_submission": True,
        "analysis_wall_seconds": analysis_seconds,
        "wall_seconds_before_runtime_write": wall,
        "wall_budget_seconds": config["resource_limits"]["wall_budget_seconds"],
        "within_wall_budget": bool(wall <= config["resource_limits"]["wall_budget_seconds"]),
        "peak_rss_kib": peak_rss_kib,
        "peak_rss_gib": float(peak_rss_kib / (1024.0 * 1024.0)),
        "target_rss_gib": config["resource_limits"]["target_rss_gib"],
        "hard_rss_gib": config["resource_limits"]["hard_rss_gib"],
        "within_target_rss": bool(peak_rss_kib <= config["resource_limits"]["target_rss_gib"] * 1024 * 1024),
        "within_hard_rss_limit": bool(peak_rss_kib <= config["resource_limits"]["hard_rss_gib"] * 1024 * 1024),
        "max_cpu_threads": config["resource_limits"]["max_cpu_threads"],
        "privacy_scan": {
            "targets": list(M34A_REPORT_PATHS),
            "standalone_16hex_identifier_hits": int(sum(privacy_hits.values())),
            "clean": not bool(privacy_hits),
            "protected_marker_hits": bool(marker_hits),
        },
        "source_notebook_untracked_and_unmodified": True,
        "k07_generated": False,
        "notebook_release_registry_updated": False,
        "report_files": [],
    }
    if write_reports:
        out = root / "reports"
        # Report hashes for all other reports (runtime report excluded because self-referential).
        runtime["report_files"] = [
            {"relative_path": rel, "sha256": sha256_file(out / Path(rel).name), "size_bytes": (out / Path(rel).name).stat().st_size}
            for rel in M34A_REPORT_PATHS if rel != "reports/m34a_runtime_resources.json"
        ]
        atomic_write_json(out / "m34a_runtime_resources.json", runtime)
        # Scan runtime report itself for standalone 16hex.
        rt_text = (out / "m34a_runtime_resources.json").read_text(encoding="utf-8")
        if _PATIENT_ID_RE.search(rt_text):
            raise RuntimeError("M34A runtime report privacy scan failed")
    return {
        "final_status": decision["final_principal_status"],
        "config_file_sha256": config_sha,
        "implementation_combined_sha256": impl["combined_sha256"],
        "reference_sha256": public_identity["sha256"],
        "exact_reference_identified": decision["exact_reference_identified"],
        "compliance_material_blocker_count": len(decision["compliance_blockers"]),
        "traceability_operation_count": len(traceability),
        "model_inventory_row_count": len(models),
        "numerical_parity": {
            "deterministic_math_all_checks_passed": parity["deterministic_math_all_checks_passed"],
            "source_constant_checks_passed": parity["source_constant_checks"]["all_source_constant_checks_passed"],
            "max_abs_numeric_error": parity["max_abs_numeric_error"],
            "overall_status": parity["overall_reproduction_parity_status"],
        },
        "runtime": runtime,
        "decision": decision,
        "reports_written": reports_written,
    }

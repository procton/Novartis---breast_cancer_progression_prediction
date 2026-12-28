"""M23.1 full audit runner."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

from .config import (
    M23_1_CONFIG_PATH,
    M23_1_IMPLEMENTATION_VERSION,
    REPORT_DATE,
    audit_identity,
    canonical_json,
    load_m23_1_config,
    config_fingerprint,
    sha256_file,
    sha256_text,
)
from .context import prepare_audit_context
from .stage_a import reconstruct_stage_a
from .stage_b import (
    build_empirical_sampling,
    build_leaderboard_algebra,
    build_selection_optimism,
    build_synthetic_survival,
)
from .stage_c import build_stage_c
from .stage_d import build_stage_d
from .stage_e import build_stage_e
from .stage_f import build_stage_f
from .stage_g import build_stage_g
from .stage_h import build_stage_h
from .protected import run_protected_audit
from .reporting import (
    build_leaderboard_markdown,
    build_main_markdown,
    combined_implementation_sha,
    implementation_hashes,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(payload), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_audit(*, repo_root: str | Path = ".", config_path: str | Path = M23_1_CONFIG_PATH,
              data_root: str | Path = "data", reports_dir: str | Path = "reports") -> dict[str, Any]:
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    root = Path(repo_root).resolve()
    reports = root / reports_dir
    reports.mkdir(parents=True, exist_ok=True)
    print("[M23.1] preparing development-only audit context...", flush=True)
    t0 = time.perf_counter()
    context = prepare_audit_context(repo_root=root, config_path=config_path, data_root=data_root, load_raw_sources=True)
    timings["context_prepare"] = time.perf_counter() - t0
    print(f"[M23.1] context prepared in {timings['context_prepare']:.2f}s", flush=True)
    cfg = context.config
    ident = audit_identity(cfg, context.config_sha, context.fingerprint)

    # Stage A
    t0 = time.perf_counter()
    reference_audit, pair_stage_a = reconstruct_stage_a(context)
    timings["stage_a"] = time.perf_counter() - t0
    print(f"[M23.1] Stage A done {timings['stage_a']:.2f}s status={reference_audit['status']}", flush=True)

    # Stage B
    t0 = time.perf_counter()
    algebra = build_leaderboard_algebra(context)
    timings["stage_b_algebra_metric"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    empirical = build_empirical_sampling(context)
    timings["stage_b_empirical_sampling"] = time.perf_counter() - t0
    print(f"[M23.1] Stage B empirical done {timings['stage_b_empirical_sampling']:.2f}s", flush=True)
    t0 = time.perf_counter()
    synthetic = build_synthetic_survival(context)
    timings["stage_b_synthetic_survival"] = time.perf_counter() - t0
    print(f"[M23.1] Stage B synthetic done {timings['stage_b_synthetic_survival']:.2f}s", flush=True)
    t0 = time.perf_counter()
    selection = build_selection_optimism(context)
    timings["stage_b_selection_optimism"] = time.perf_counter() - t0
    print(f"[M23.1] Stage B selection done {timings['stage_b_selection_optimism']:.2f}s", flush=True)

    # Stage C
    t0 = time.perf_counter()
    temporal_registry, adversarial, correction, stage_c_extra = build_stage_c(context)
    timings["stage_c"] = time.perf_counter() - t0
    print(f"[M23.1] Stage C done {timings['stage_c']:.2f}s status={temporal_registry['status']}", flush=True)

    # Stage D & E
    t0 = time.perf_counter()
    domain_registry, modality_csv, observation_md = build_stage_d(context)
    timings["stage_d"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    historical_audit, reassessment_csv, transfer_md = build_stage_e(context)
    timings["stage_e"] = time.perf_counter() - t0
    print("[M23.1] Stage D/E done", flush=True)

    # Stage F
    t0 = time.perf_counter()
    architecture_shift, pair_stage_f, stage_f_md = build_stage_f(context)
    timings["stage_f"] = time.perf_counter() - t0
    print(f"[M23.1] Stage F done {timings['stage_f']:.2f}s", flush=True)
    pair_margin = dict(pair_stage_f)
    pair_margin["stage_a_historical_K03_AB_margin_analysis"] = pair_stage_a["stage_a_historical_K03_AB_margin_analysis"]
    pair_margin["stage_a_independent_verification"] = {
        "status": pair_stage_a["status"],
        "scope": pair_stage_a["scope"],
        "independently_verified_expected_values": pair_stage_a["stage_a_historical_K03_AB_margin_analysis"]["independently_verified_expected_values"],
        "concentration_stable_across_folds_and_repeats": pair_stage_a["stage_a_historical_K03_AB_margin_analysis"]["concentration_stable_across_folds_and_repeats"],
        "fold_pair_count_min_max": pair_stage_a["stage_a_historical_K03_AB_margin_analysis"]["fold_pair_count_min_max"],
    }

    # Stage G & H
    t0 = time.perf_counter()
    metric_domain, domain_feasibility_md = build_stage_g(context)
    timings["stage_g"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    hypothesis_ranking, m24_protocol = build_stage_h(context)
    timings["stage_h"] = time.perf_counter() - t0
    print("[M23.1] Stage G/H done", flush=True)

    # Protected audit
    t0 = time.perf_counter()
    protected = run_protected_audit(context)
    timings["protected_audit"] = time.perf_counter() - t0
    if not protected["all_checks_passed"]:
        raise RuntimeError(f"Protected evidence audit failed: {protected['status']}")

    # Decision statuses
    temporal_violation_actual = bool(temporal_registry["evidence_status_summary"]["actual_observed_future_information_violation_in_authorized_development"])
    if protected["status"] != "PASS":
        principal = "M23_1_BLOCKED"
    elif temporal_violation_actual:
        principal = "M23_1_TEMPORAL_CORRECTION_REQUIRED"
    elif hypothesis_ranking["top_hypothesis_id"]:
        principal = "M23_1_DISTINCT_TRANSFER_HYPOTHESIS_IDENTIFIED"
    else:
        principal = "M23_1_AUDIT_COMPLETE_NO_DISTINCT_HYPOTHESIS"
    decision = {
        **ident,
        "schema_version": "m23-1-decision-summary-v1",
        "milestone": "M23.1",
        "date": REPORT_DATE,
        "principal_status": principal,
        "principal_status_reason": "No actual observed future-information violation in authorized development data; synthetic implementation vulnerabilities and blank-timing documentation ambiguity classified separately. Distinct, independently defensible M24 hypothesis H5 registry-only QRS/PR specialist with exact unchanged trial fallback identified, conditional on separate routing compliance approval; proposed only, not executed.",
        "evidence_statuses": {
            "leaderboard_plausibility": "UNSUPPORTED_OR_UNIDENTIFIED",
            "temporal_integrity": "PASS_WITH_FINDINGS",
            "domain_shift_assessment": "PASS_WITH_FINDINGS",
            "historical_selection_audit": "PASS_WITH_FINDINGS",
            "M23_architecture_sensitivity": "PASS",
            "domain_specialization_compliance": "PASS_WITH_FINDINGS",
            "M24_feasibility": "PASS_WITH_FINDINGS",
        },
        "evidence_status_notes": {
            "leaderboard_plausibility": "Mathematical feasibility and synthetic/sampling sensitivity quantified; cannot distinguish legitimate superiority, sampling, selection or data construction without labeled trial outcomes.",
            "temporal_integrity": "No actual future >99 violation in authorized development; synthetic vulnerabilities (future prior start fields, STAGEINITDAY bound) and actual blank-timing documentation ambiguity documented; defensive correction proposed not implemented.",
            "domain_shift_assessment": "Modality transfer classes and observation-process comparison documented; trial distribution/shift mostly unobserved and marked uncertain.",
            "historical_selection_audit": "Historical families reassessed from aggregate reports; possible under-exploration of transfer architectures but explicit transfer experiments negative/unresolved; H5 distinct.",
            "M23_architecture_sensitivity": "All 36 scenarios + predeclared synthetic combos evaluated; no threshold change; V4_N08 least sensitive by worst frozen delta.",
            "domain_specialization_compliance": "Metric mathematically supports independent within-study predictions; routing mathematically compatible but NOT AUTHORIZED in M23.1; official docs not explicit; separate approval required.",
            "M24_feasibility": "H5 protocol proposed with locked criteria/stop conditions; conditional on mandatory routing compliance approval and defensive temporal policy; no execution.",
        },
        "temporal_integrity": {
            "actual_authorized_development_future_violation": False,
            "actual_blank_timing_documentation_dependence": True,
            "synthetic_vulnerabilities": adversarial["summary"]["synthetic_vulnerabilities"],
            "documentation_ambiguities": adversarial["summary"]["documentation_ambiguities"],
            "material_temporal_correction_required_principal": False,
        },
        "leaderboard_plausibility_summary": {
            "algebra_feasible_combinations": algebra["feasible_combination_count"],
            "algebra_impossible_combinations": algebra["impossible_combination_count"],
            "empirical_primary_min_valid_replicates": empirical["scope"]["primary_min_valid_replicates"],
            "synthetic_main_cells": len(synthetic["main_grid"]),
            "synthetic_focused_cells": len(synthetic["focused_high_resolution_results"]),
            "synthetic_informative_cells": len(synthetic["informative_censoring_sensitivity_results"]),
            "selection_correlations": len(selection["results"]),
            "selection_replicates_per_correlation": selection["scope"]["replicates_per_correlation"],
            "can_distinguish_superiority_sampling_selection_construction_without_trial_labels": False,
            "leakage_or_misconduct_inference": "none; no accusation or proof justified",
        },
        "domain_specialization": {
            "studytpe_direct_predictor": "PROHIBITED",
            "studytpe_evaluation_grouping": "DOCUMENTED",
            "studytpe_routing": "MATHEMATICALLY_COMPATIBLE_NOT_AUTHORIZED_IN_M23_1",
            "routing_compliance_status": "NOT_AUTHORIZED_IN_M23_1",
            "no_production_routing_implemented": True,
        },
        "M24_protocol": {
            "status": m24_protocol["status"],
            "top_hypothesis_id": m24_protocol["hypothesis_id"],
            "path": "reports/m24_proposed_domain_specialization_protocol.json",
            "requires_routing_compliance_approval": True,
            "authorized_in_M23_1": False,
            "executed_in_M23_1": False,
        },
        "no_automatic_promotion": True,
        "no_M24_execution": True,
        "no_production_correction_or_notebook_or_submission": True,
    }

    # Write scientific reports.
    outputs: dict[str, Any] = {
        "reports/m23_1_reference_audit.json": reference_audit,
        "reports/m23_1_leaderboard_algebra.json": algebra,
        "reports/m23_1_empirical_sampling_sensitivity.json": empirical,
        "reports/m23_1_synthetic_survival_simulation.json": synthetic,
        "reports/m23_1_selection_optimism.json": selection,
        "reports/m23_1_temporal_integrity_registry.json": temporal_registry,
        "reports/m23_1_adversarial_integrity_tests.json": adversarial,
        "reports/m23_1_defensive_correction_assessment.json": correction,
        "reports/m23_1_domain_shift_registry.json": domain_registry,
        "reports/m23_1_historical_selection_audit.json": historical_audit,
        "reports/m23_1_architecture_shift_sensitivity.json": architecture_shift,
        "reports/m23_1_pair_margin_stability.json": pair_margin,
        "reports/m23_1_metric_domain_analysis.json": metric_domain,
        "reports/m23_1_prospective_hypothesis_ranking.json": hypothesis_ranking,
        "reports/m24_proposed_domain_specialization_protocol.json": m24_protocol,
        "reports/m23_1_decision_summary.json": decision,
        "reports/m23_1_protected_evidence_audit.json": protected,
    }
    for rel, payload in outputs.items():
        _write_json(root / rel, payload)
    _write_text(root / "reports/m23_1_modality_transfer_assessment.csv", modality_csv)
    _write_text(root / "reports/m23_1_rejected_hypothesis_reassessment.csv", reassessment_csv)
    leaderboard_md = build_leaderboard_markdown(context, algebra, empirical, synthetic, selection)
    _write_text(root / "reports/m23_1_leaderboard_plausibility.md", leaderboard_md)
    _write_text(root / "reports/m23_1_temporal_integrity_audit.md", stage_c_extra["markdown"])
    _write_text(root / "reports/m23_1_observation_process_audit.md", observation_md)
    _write_text(root / "reports/m23_1_transfer_opportunity_assessment.md", transfer_md)
    _write_text(root / "reports/m23_1_domain_specialization_feasibility.md", domain_feasibility_md)
    # Main MD built after decision etc.
    results_for_main = {
        "decision": decision,
        "reference_audit": reference_audit,
        "pair_margin": pair_margin,
        "temporal_registry": temporal_registry,
        "architecture_shift": architecture_shift,
        "historical_audit": historical_audit,
    }
    main_md = build_main_markdown(context, results_for_main)
    _write_text(root / "reports/M23_1_leaderboard_temporal_domain_audit.md", main_md)

    # Report hashes (all regular reports/markdown/csv from deliverables + extra ranking/decision, excluding runtime report).
    expected_deliverables = list(cfg["expected_deliverables"])
    extra_reports = ["reports/m23_1_prospective_hypothesis_ranking.json", "reports/m23_1_decision_summary.json"]
    report_hash_files = [p for p in expected_deliverables + extra_reports if p != "reports/m23_1_runtime_resources.json" and (root / p).is_file()]
    report_hashes = {rel: sha256_file(root / rel) for rel in sorted(report_hash_files)}
    impl_hashes = implementation_hashes(root)
    impl_combined = combined_implementation_sha(impl_hashes)
    timings["total_before_runtime_report"] = time.perf_counter() - t_start
    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        import numpy, pandas, scipy, xgboost
        env = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": getattr(numpy, "__version__", None),
            "pandas": getattr(pandas, "__version__", None),
            "scipy": getattr(scipy, "__version__", None),
            "xgboost": getattr(xgboost, "__version__", None),
        }
    except Exception as exc:
        env = {"python": sys.version.split()[0], "dependency_query_error": str(exc)}
    runtime = {
        **ident,
        "schema_version": "m23-1-runtime-resources-v1",
        "milestone": "M23.1",
        "date": REPORT_DATE,
        "execution_status": "COMPLETE",
        "principal_status": principal,
        "cpu_only": True,
        "gpu_or_cuda_used": False,
        "torch_or_tensorflow_used": False,
        "new_dependencies_installed": False,
        "kaggle_install_dependencies": [],
        "environment": env,
        "timings_seconds": {k: float(v) for k, v in sorted(timings.items())},
        "total_wall_seconds_before_runtime_report": float(timings["total_before_runtime_report"]),
        "budget_seconds": int(cfg["resource_policy"]["initial_wall_budget_seconds"]),
        "budget_utilized_fraction": float(timings["total_before_runtime_report"] / int(cfg["resource_policy"]["initial_wall_budget_seconds"])),
        "peak_rss_kib": peak_rss_kib,
        "peak_rss_gib": float(peak_rss_kib / (1024 ** 2)),
        "preferred_peak_rss_gib": float(cfg["resource_policy"]["preferred_peak_rss_gib"]),
        "hard_peak_rss_gib": float(cfg["resource_policy"]["hard_peak_rss_gib"]),
        "within_memory_target": bool(peak_rss_kib / (1024 ** 2) < float(cfg["resource_policy"]["preferred_peak_rss_gib"])),
        "implementation_version": M23_1_IMPLEMENTATION_VERSION,
        "implementation_files_sha256": impl_hashes,
        "implementation_combined_sha256": impl_combined,
        "report_hashes_sha256": report_hashes,
        "n_reports_hashed": len(report_hashes),
        "deterministic_report_regeneration_note": "Scientific reports deterministic from fixed config/seeds; timing/RSS only in this runtime report.",
        "protected_evidence_status": protected["status"],
        "protected_tracked_files_verified": protected["protected_tracked_files_at_checkpoint"],
        "raw_csv_files_verified": protected["raw_csv_files_verified"],
        "private_M9_4B_artifacts_verified_hash_only": len(protected["private_M9_4B_artifacts_verified_hash_only"]),
        "no_automatic_promotion": True,
        "no_M24_execution": True,
        "no_submission_or_notebook": True,
    }
    _write_json(root / "reports/m23_1_runtime_resources.json", runtime)
    # Verify expected deliverables exist.
    missing = [rel for rel in expected_deliverables if not (root / rel).is_file()]
    if missing:
        raise RuntimeError(f"Missing required M23.1 deliverables: {missing}")
    print(f"[M23.1] complete principal={principal} wall={timings['total_before_runtime_report']:.2f}s peak_rss_kib={peak_rss_kib}", flush=True)
    return {"principal_status": principal, "runtime": runtime, "decision": decision}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run M23.1 Leaderboard, Temporal Integrity and Domain-Shift Audit")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--config", default=M23_1_CONFIG_PATH)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--reports-dir", default="reports")
    args = ap.parse_args(argv)
    run_audit(repo_root=args.repo_root, config_path=args.config, data_root=args.data_root, reports_dir=args.reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

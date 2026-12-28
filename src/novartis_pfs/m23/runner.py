"""Deterministic resumable M23 campaign runner."""

from __future__ import annotations

import json
import os
import platform
import resource
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .analysis_basic import (
    build_crossfit_integrity,
    build_geometry_diagnostics,
    build_normalization_specification,
    build_reference_distribution_mismatch,
    build_reference_reconstruction,
    build_score_distribution_audit,
)
from .analysis_decision import build_decision_assessment, candidate_comparison_rows
from .analysis_pairs import compute_pair_diagnostics
from .analysis_performance import (
    build_bootstrap_result,
    build_factorial_interactions,
    build_m23a_cv_results,
    build_m23b_results,
    build_matched_comparisons,
    build_paired_comparisons_report,
    build_robustness_reports,
)
from .collection import clean_primaries, collect_all, primaries_all_scenarios
from .config import (
    ALL_CONFIG_IDS,
    ALL_SCENARIOS,
    M23_CONFIG_PATH,
    M23_IMPLEMENTATION_VERSION,
    M23_PRIVATE_ARTIFACTS_ROOT,
    M23_STARTING_CHECKPOINT,
    canonical_json,
    config_fingerprint,
    load_m23_config,
    sha256_file,
    sha256_text,
)
from .context import prepare_m23_context
from .folds import ensure_m23_fold, validate_cached_m23_fold
from .protected import verify_protected_evidence
from .reporting import build_markdown, _write_json, write_candidate_csv
from .store import M23CheckpointError, M23Store, atomic_write_text, compute_implementation_fingerprint
from .verification import run_synthetic_verification


class M23ExperimentError(RuntimeError):
    """M23 campaign contract or execution failure."""


class M23BudgetError(M23ExperimentError):
    """Wall budget exhausted; completed checksummed checkpoints remain resumable."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _version(dist: str) -> str | None:
    try:
        return str(importlib_metadata.version(dist))
    except Exception:
        return None


def run_m23_campaign(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M23_CONFIG_PATH,
    data_root: str | Path = "data",
    artifacts_root: str | Path = M23_PRIVATE_ARTIFACTS_ROOT,
) -> dict[str, Any]:
    campaign_start = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m23_config(cfg_path)
    fingerprint = config_fingerprint(config_sha, config["starting_checkpoint"])
    impl_fp = compute_implementation_fingerprint(root)
    reports_dir = root / "reports"
    # Context.
    t = time.perf_counter()
    context = prepare_m23_context(
        repo_root=root, config_path=cfg_path, data_root=Path(data_root), artifacts_root=Path(artifacts_root)
    )
    context_seconds = float(time.perf_counter() - t)
    # Pre-survival mandatory verification.
    t = time.perf_counter()
    protected = verify_protected_evidence(root, config, config_sha256=config_sha, experiment_fingerprint=fingerprint)
    protected_sha = _write_json(reports_dir / "m23_protected_evidence_audit.json", protected)
    synthetic = run_synthetic_verification(config)
    synthetic = {
        **synthetic,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
    }
    math_sha = _write_json(reports_dir / "m23_mathematical_verification.json", synthetic)
    if not synthetic.get("all_checks_passed"):
        raise M23ExperimentError(f"M23 synthetic verification failed before survival campaign: {synthetic.get('failed_checks')}")
    if protected.get("status") != "PASS":
        raise M23ExperimentError("M23 protected evidence audit failed")
    # Freeze evidence recorded before folds/performance.
    config_freeze = {
        "schema_version": "m23-config-freeze-v1",
        "date": config["date"],
        "milestone": "M23",
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "starting_checkpoint": config["starting_checkpoint"],
        "config_path": M23_CONFIG_PATH,
        "config_file_sha256": sha256_file(cfg_path),
        "implementation_version": M23_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "implementation_files_sha256": impl_fp["files"],
        "decision_rules_sha256": sha256_text(json.dumps(config["decision_rules"], sort_keys=True, separators=(",", ":"))),
        "comparison_protocol_sha256": sha256_text(json.dumps(config["comparison_protocol"], sort_keys=True, separators=(",", ":"))),
        "normalization_definitions_sha256": sha256_text(json.dumps(config["normalization_definitions"], sort_keys=True, separators=(",", ":"))),
        "panel": config["candidate_panel"],
        "frozen_before_survival_campaign": True,
        "synthetic_verification_passed_before_survival": True,
        "synthetic_check_count": int(synthetic["check_count"]),
        "mathematical_verification_sha256": math_sha,
        "protected_evidence_audit_sha256": protected_sha,
    }
    _write_json(reports_dir / "m23_config_freeze.json", config_freeze)
    pre_survival_seconds = float(time.perf_counter() - t)
    store = M23Store(
        Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root,
        fingerprint, config_sha, impl_fp,
    )
    keys = sorted(context.fold_index)
    probe_key = (2027, 0)
    ordered_keys = [probe_key] + [k for k in keys if k != probe_key]
    budget = int(config["resource_policy"]["initial_campaign_wall_budget_seconds"])
    first_probe = None
    fresh_folds = 0
    cached_folds = 0
    fold_loop_start = time.perf_counter()
    progress_path = store.root / "progress.json"
    try:
        for idx, key in enumerate(ordered_keys):
            elapsed = time.perf_counter() - campaign_start
            if elapsed > budget:
                raise M23BudgetError(f"M23 wall budget exhausted at {elapsed:.1f}s before fold {key}")
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            existing = store.load_fold(key, split_fp)
            fold_start = time.perf_counter()
            if existing is not None:
                validate_cached_m23_fold(existing, key, config=config)
                ckpt = existing
                fresh = False
                cached_folds += 1
            else:
                ckpt = ensure_m23_fold(
                    context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
                    store=store, key=key,
                )
                fresh = True
                fresh_folds += 1
            wall = float(time.perf_counter() - fold_start)
            if key == probe_key and first_probe is None:
                first_probe = {
                    "fold_key": [int(key[0]), int(key[1])],
                    "fresh_fit": bool(fresh),
                    "wall_seconds": wall,
                    "checkpoint_reported_runtime_seconds": float(ckpt.get("runtime_seconds", wall)),
                    "peak_rss_kib_after_probe": _peak_rss_kib(),
                    "estimated_total_campaign_seconds_from_probe_times_15": float(
                        15.0 * (wall if fresh else float(ckpt.get("runtime_seconds", wall)))
                    ),
                }
            progress = {
                "execution_status": "IN_PROGRESS",
                "completed_folds": idx + 1,
                "total_folds": len(ordered_keys),
                "last_fold_key": [int(key[0]), int(key[1])],
                "fresh_folds_completed": fresh_folds,
                "cached_folds_reused": cached_folds,
                "elapsed_seconds": float(time.perf_counter() - campaign_start),
                "wall_seconds_last_fold": wall,
                "first_probe": first_probe,
            }
            atomic_write_text(progress_path, json.dumps(progress, indent=2, sort_keys=True) + "\n")
            print(json.dumps(progress, sort_keys=True), flush=True)
    except M23BudgetError as exc:
        partial = {
            **{k: config_freeze[k] for k in ("config_sha256", "experiment_fingerprint")},
            "date": config["date"],
            "milestone": "M23",
            "aggregate_only_no_patient_identifiers": True,
            "execution_status": "PARTIAL_RESUMABLE_BUDGET_STOP",
            "execution_completeness": "INCOMPLETE_RESUMABLE",
            "principal_status": "NOT_CLASSIFIED_INCOMPLETE_EXECUTION",
            "reason": str(exc),
            "budget_seconds": budget,
            "fresh_folds_completed": fresh_folds,
            "cached_folds_reused": cached_folds,
            "completed_checkpoints_preserved": True,
            "protected_evidence_audit_sha256": protected_sha,
            "mathematical_verification_sha256": math_sha,
        }
        atomic_write_text(progress_path, json.dumps(partial, indent=2, sort_keys=True) + "\n")
        return partial
    fold_loop_seconds = float(time.perf_counter() - fold_loop_start)
    if first_probe is None:
        raise M23ExperimentError("First probe fold missing")
    checkpoints: dict[tuple[int, int], dict[str, Any]] = {}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ck = store.load_fold(key, split_fp)
        if ck is None:
            raise M23ExperimentError(f"Missing checkpoint after fold loop: {key}")
        validate_cached_m23_fold(ck, key, config=config)
        checkpoints[key] = ck
    # Collect verified data and reconstruct normalization states to verify state fingerprints.
    t_reports = time.perf_counter()
    collected = collect_all(context, checkpoints, reconstruct_states=True)
    reference = build_reference_reconstruction(context, config, collected, config_sha=config_sha, fingerprint=fingerprint)
    if reference.get("status") != "PASS":
        raise M23ExperimentError(f"M23 reference reconstruction failed: {reference['checks']}")
    norm_spec = build_normalization_specification(context, config, collected, config_sha=config_sha, fingerprint=fingerprint)
    crossfit = build_crossfit_integrity(context, config, collected, config_sha=config_sha, fingerprint=fingerprint)
    if crossfit.get("status") != "PASS":
        raise M23ExperimentError(f"M23 crossfit integrity failed: {crossfit['checks']}")
    dist_audit = build_score_distribution_audit(context, config, collected, config_sha=config_sha, fingerprint=fingerprint)
    mismatch = build_reference_distribution_mismatch(context, config, collected, config_sha=config_sha, fingerprint=fingerprint)
    geometry = build_geometry_diagnostics(context, config, collected, config_sha=config_sha, fingerprint=fingerprint)
    primaries = primaries_all_scenarios(collected, context.fold_index)
    clean_agg = clean_primaries(collected, context.fold_index)
    bootstrap = build_bootstrap_result(context, config, collected, clean_agg)
    if int(bootstrap["valid_replicates"]) != 2000 or int(bootstrap["skipped_degenerate_replicates"]) != 0:
        raise M23ExperimentError("M23 bootstrap did not complete 2000/2000 valid replicates")
    matched = build_matched_comparisons(
        context, config, collected, primaries, clean_agg, bootstrap,
        config_sha=config_sha, fingerprint=fingerprint,
    )
    m23a = build_m23a_cv_results(
        context, config, collected, primaries, clean_agg, matched, bootstrap,
        config_sha=config_sha, fingerprint=fingerprint,
    )
    m23b = build_m23b_results(
        context, config, collected, primaries, clean_agg, bootstrap,
        config_sha=config_sha, fingerprint=fingerprint,
    )
    factorial = build_factorial_interactions(
        context, config, collected, primaries, clean_agg, matched, bootstrap,
        config_sha=config_sha, fingerprint=fingerprint,
    )
    paired_report = build_paired_comparisons_report(
        context, config, bootstrap, config_sha=config_sha, fingerprint=fingerprint,
        matched=matched, factorial=factorial,
    )
    robustness, schedule, toxicity, _invariance_payload, _per_model = build_robustness_reports(
        context, config, collected, primaries, clean_agg,
        config_sha=config_sha, fingerprint=fingerprint,
    )
    pair_reports = compute_pair_diagnostics(context, config, collected, config_sha=config_sha, fingerprint=fingerprint)
    decision = build_decision_assessment(
        context, config, collected, primaries, clean_agg, matched, bootstrap,
        factorial, mismatch, pair_reports,
        config_sha=config_sha, fingerprint=fingerprint,
        protected=protected, reference=reference, math_verification=synthetic,
        crossfit_integrity=crossfit,
    )
    if decision["principal_status"] == "M23_BLOCKED_INTEGRITY_OR_NUMERICAL_FAILURE":
        raise M23ExperimentError("M23 blocked by integrity or numerical failure")
    candidate_rows = candidate_comparison_rows(
        context, config, clean_agg, matched, decision, config_sha=config_sha, fingerprint=fingerprint,
    )
    reports: dict[str, dict[str, Any]] = {
        "m23_reference_reconstruction.json": reference,
        "m23_score_distribution_audit.json": dist_audit,
        "m23_normalization_specification.json": norm_spec,
        "m23_crossfit_integrity.json": crossfit,
        "m23_reference_distribution_mismatch.json": mismatch,
        "m23_mathematical_verification.json": synthetic,
        "m23a_normalization_cv_results.json": m23a,
        "m23b_component_integration_results.json": m23b,
        "m23_factorial_interactions.json": factorial,
        "m23_matched_comparisons.json": matched,
        "m23_score_geometry_diagnostics.json": geometry,
        "m23_component_influence.json": pair_reports["component_influence"],
        "m23_pair_tie_diagnostics.json": pair_reports["pair_tie_diagnostics"],
        "m23_ab_margin_decomposition.json": pair_reports["ab_margin_decomposition"],
        "m23_complementarity.json": pair_reports["complementarity"],
        "m23_targeted_pair_results.json": pair_reports["targeted_pair_results"],
        "m23_paired_comparisons.json": paired_report,
        "m23_robustness_results.json": robustness,
        "m23_schedule_results.json": schedule,
        "m23_toxicity_sensitivity.json": toxicity,
        "m23_decision_assessment.json": decision,
        "m23_protected_evidence_audit.json": protected,
    }
    written_hashes: dict[str, str] = {}
    for name, payload in reports.items():
        if name == "m23_protected_evidence_audit.json":
            # Already written pre-survival; rewrite deterministically with identical payload.
            pass
        written_hashes[f"reports/{name}"] = _write_json(reports_dir / name, payload)
    # Candidate CSV.
    write_candidate_csv(reports_dir / "m23_candidate_comparison.csv", candidate_rows)
    written_hashes["reports/m23_candidate_comparison.csv"] = sha256_file(reports_dir / "m23_candidate_comparison.csv")
    # Markdown report generated from canonical evidence, without runtime timing values.
    md = build_markdown(
        context, config, reports,
        config_sha=config_sha, fingerprint=fingerprint, candidate_rows=candidate_rows,
    )
    md_path = reports_dir / "M23_score_normalization_and_integration.md"
    md_path.write_text(md, encoding="utf-8")
    written_hashes["reports/M23_score_normalization_and_integration.md"] = sha256_file(md_path)
    # Config freeze hash.
    written_hashes["reports/m23_config_freeze.json"] = sha256_file(reports_dir / "m23_config_freeze.json")
    written_hashes["configs/m23_score_normalization_integration.json"] = sha256_file(cfg_path)
    # Runtime report: preserve original measured snapshot on pure cached reruns for
    # deterministic regeneration; fresh/resumed execution records measured timings.
    runtime_path = reports_dir / "m23_runtime_resources.json"
    if runtime_path.is_file() and fresh_folds == 0:
        try:
            runtime_payload = json.loads(runtime_path.read_text(encoding="utf-8"))
            if (
                runtime_payload.get("config_sha256") != config_sha
                or runtime_payload.get("experiment_fingerprint") != fingerprint
                or runtime_payload.get("implementation_combined_sha256") != impl_fp["combined_sha256"]
            ):
                runtime_payload = None
        except Exception:
            runtime_payload = None
    else:
        runtime_payload = None
    if runtime_payload is None:
        report_hashes = dict(sorted(written_hashes.items()))
        campaign_seconds = float(time.perf_counter() - campaign_start)
        runtime_payload = {
            "schema_version": "m23-runtime-resources-v1",
            "date": config["date"],
            "milestone": "M23",
            "aggregate_only_no_patient_identifiers": True,
            "config_sha256": config_sha,
            "experiment_fingerprint": fingerprint,
            "implementation_version": M23_IMPLEMENTATION_VERSION,
            "implementation_combined_sha256": impl_fp["combined_sha256"],
            "implementation_files_sha256": impl_fp["files"],
            "execution_status": "COMPLETE",
            "principal_status": decision["principal_status"],
            "cpu_only": True,
            "gpu_or_cuda_used": False,
            "torch_or_tensorflow_used": False,
            "new_dependencies_installed": False,
            "kaggle_install_dependencies": [],
            "fresh_folds_completed": int(fresh_folds),
            "cached_folds_reused": int(cached_folds),
            "budget_seconds": int(budget),
            "budget_utilized_fraction": float(campaign_seconds / budget),
            "first_complete_outer_fold_probe": first_probe,
            "timing_seconds": {
                "context_preparation_seconds": float(context_seconds),
                "pre_survival_verification_seconds": float(pre_survival_seconds),
                "fold_loop_seconds": float(fold_loop_seconds),
                "report_build_seconds": float(time.perf_counter() - t_reports),
                "campaign_seconds": float(campaign_seconds),
            },
            "fold_reported_runtime_seconds": {
                f"{k[0]}:{k[1]}": float(checkpoints[k]["runtime_seconds"]) for k in keys
            },
            "fold_reported_runtime_sum_seconds": float(sum(float(checkpoints[k]["runtime_seconds"]) for k in keys)),
            "peak_rss_kib": int(_peak_rss_kib()),
            "peak_rss_gib": float(_peak_rss_kib() / (1024.0 * 1024.0)),
            "resource_policy": config["resource_policy"],
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": _version("numpy"),
                "pandas": _version("pandas"),
                "scipy": _version("scipy"),
                "xgboost": _version("xgboost-cpu") or _version("xgboost"),
            },
            "commands": {
                "campaign": ".venv/bin/python scripts/run_m23_campaign.py",
                "focused_tests": ".venv/bin/python -m pytest -q tests/test_m22_1_*.py tests/test_m23_*.py",
                "full_regression": ".venv/bin/python -m pytest -q",
            },
            "report_hashes_sha256": report_hashes,
            "no_automatic_promotion_or_next_milestone": True,
        }
    _write_json(runtime_path, runtime_payload)
    # Progress completion marker.
    atomic_write_text(progress_path, json.dumps({
        "execution_status": "COMPLETE",
        "principal_status": decision["principal_status"],
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "completed_folds": len(keys),
        "total_folds": len(keys),
        "fresh_folds_completed": int(fresh_folds),
        "cached_folds_reused": int(cached_folds),
    }, indent=2, sort_keys=True) + "\n")
    return {
        "execution_status": "COMPLETE",
        "principal_status": decision["principal_status"],
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "fresh_folds_completed": int(fresh_folds),
        "cached_folds_reused": int(cached_folds),
        "first_probe": first_probe,
        "runtime_report": str(runtime_path),
        "report_hashes": written_hashes,
    }

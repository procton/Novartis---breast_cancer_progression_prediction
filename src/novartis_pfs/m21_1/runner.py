"""Deterministic resumable M21.1 campaign runner."""

from __future__ import annotations

import json
import os
import platform
import resource
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m21.context import prepare_context
from novartis_pfs.m21.reference import load_reference_bundle

from .config import (
    M21_1_CONFIG_PATH,
    M21_1_IMPLEMENTATION_VERSION,
    M21_1_REPORT_SCHEMA,
    REPORT_DATE,
    config_fingerprint,
    load_m21_1_config,
    sha256_file,
    sha256_text,
)
from .folds import ensure_m21_1_fold, validate_cached_m21_1_fold
from .protected import verify_protected_evidence
from .reference import build_reference_core
from .reporting import build_and_write_all_reports, write_json_report
from .store import M21_1Store, atomic_write_text, compute_implementation_fingerprint
from .verification import run_synthetic_verification


class M21_1ExperimentError(RuntimeError):
    """M21.1 campaign contract or execution failure."""


class M21_1BudgetError(M21_1ExperimentError):
    """Campaign wall budget exhausted; completed checkpoints remain resumable."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_m21_1_campaign(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M21_1_CONFIG_PATH,
    data_root: str | Path = "data",
    artifacts_root: str | Path = "artifacts/m21_1",
) -> dict[str, Any]:
    campaign_start = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m21_1_config(cfg_path)
    fingerprint = config_fingerprint(config_sha, config["starting_checkpoint"])
    reports = root / "reports"
    impl_fp = compute_implementation_fingerprint(root)

    # Stage A0/A1: prepared data context (M21 frozen context), reference core and protected audit.
    t = time.perf_counter()
    context = prepare_context(
        repo_root=root,
        config_path=root / config["m21_reference"]["config_path"],
        data_root=data_root,
        artifacts_root=Path(artifacts_root),
    )
    prepare_seconds = float(time.perf_counter() - t)
    reference_bundle = load_reference_bundle(context)
    t = time.perf_counter()
    reference_core = build_reference_core(context, config, reference_bundle["folds"])
    reference_core_sha = write_json_report(reports / "m21_1_reference_core_pre_survival.json", reference_core)
    reference_seconds = float(time.perf_counter() - t)
    t = time.perf_counter()
    protected = verify_protected_evidence(root, config, config_sha256=config_sha)
    protected_sha = write_json_report(reports / "m21_1_protected_evidence_audit.json", protected)
    protected_seconds = float(time.perf_counter() - t)
    # Stage F mandatory synthetic verification before any survival evaluation.
    t = time.perf_counter()
    synthetic_pre = run_synthetic_verification(config)
    if not synthetic_pre.get("all_checks_passed"):
        raise M21_1ExperimentError("M21.1 synthetic verification failed before survival campaign")
    synthetic_sha = write_json_report(reports / "m21_1_synthetic_verification_pre_survival.json", synthetic_pre)
    verification_seconds = float(time.perf_counter() - t)
    config_freeze = {
        "schema_version": "m21-1-config-freeze-v1",
        "date": REPORT_DATE,
        "milestone": "M21.1",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_path": M21_1_CONFIG_PATH,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_version": M21_1_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "implementation_files_sha256": impl_fp["files"],
        "decision_rules_sha256": sha256_text(json.dumps(config["decision_rules"], sort_keys=True, separators=(",", ":"))),
        "panel": config["panel"],
        "tolerances": config["numerical_tolerances"],
        "frozen_before_survival_campaign": True,
        "synthetic_verification_passed_before_survival": True,
        "synthetic_check_count": int(synthetic_pre["check_count"]),
        "reference_core_pre_survival_sha256": reference_core_sha,
        "synthetic_pre_survival_sha256": synthetic_sha,
        "protected_evidence_audit_sha256": protected_sha,
    }
    config_freeze_sha = write_json_report(reports / "m21_1_config_freeze.json", config_freeze)

    store = M21_1Store(
        Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root,
        fingerprint, config_sha, impl_fp,
    )
    budget = int(config["resource_policy"]["initial_campaign_wall_budget_seconds"])
    keys = sorted(context.fold_index)
    probe_key = (2027, 0)
    ordered_keys = [probe_key] + [k for k in keys if k != probe_key]
    first_probe: dict[str, Any] | None = None
    fold_loop_start = time.perf_counter()
    fresh_folds = 0
    cached_folds = 0
    progress_path = store.root / "progress.json"
    try:
        for key in ordered_keys:
            elapsed = time.perf_counter() - campaign_start
            if elapsed > budget:
                raise M21_1BudgetError(f"M21.1 wall budget exhausted at {elapsed:.1f}s before fold {key}")
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            existing = store.load_fold(key, split_fp)
            fold_start = time.perf_counter()
            if existing is not None:
                validate_cached_m21_1_fold(context, existing, key, config=config)
                checkpoint = existing
                fresh = False
                cached_folds += 1
            else:
                checkpoint = ensure_m21_1_fold(
                    context=context, config=config, config_sha=config_sha, store=store,
                    key=key, repo_root=root, reference_folds=reference_bundle["folds"],
                )
                fresh = True
                fresh_folds += 1
            wall = float(time.perf_counter() - fold_start)
            if key == probe_key and first_probe is None:
                first_probe = {
                    "fold_key": [int(key[0]), int(key[1])],
                    "fresh_fit": bool(fresh),
                    "wall_seconds": wall,
                    "checkpoint_reported_runtime_seconds": float(checkpoint.get("runtime_seconds", 0.0)),
                    "peak_rss_kib_after_probe": _peak_rss_kib(),
                    "estimated_total_campaign_seconds_from_probe_times_15": float(
                        15.0 * (wall if fresh else float(checkpoint.get("runtime_seconds", wall)))
                    ),
                }
            progress = {
                "execution_status": "IN_PROGRESS",
                "completed_folds": ordered_keys.index(key) + 1,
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
    except M21_1BudgetError as exc:
        partial = {
            "execution_status": "PARTIAL_RESUMABLE_BUDGET_STOP",
            "execution_completeness": "INCOMPLETE_RESUMABLE",
            "principal_status": "NOT_CLASSIFIED_INCOMPLETE_EXECUTION",
            "reason": str(exc),
            "budget_seconds": budget,
            "fresh_folds_completed": fresh_folds,
            "cached_folds_reused": cached_folds,
            "completed_checkpoints_preserved": True,
            "config_sha256": config_sha,
            "experiment_fingerprint": fingerprint,
            "synthetic_verification_sha256": synthetic_sha,
            "protected_audit_sha256": protected_sha,
        }
        atomic_write_text(progress_path, json.dumps(partial, indent=2, sort_keys=True) + "\n")
        return partial
    fold_loop_seconds = float(time.perf_counter() - fold_loop_start)
    if first_probe is None:
        raise M21_1ExperimentError("First probe fold missing after execution")
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ck = store.load_fold(key, split_fp)
        if ck is None:
            raise M21_1ExperimentError(f"Missing checkpoint after campaign: {key}")
        validate_cached_m21_1_fold(context, ck, key, config=config)
    runtime_context = {
        "prepare_seconds": prepare_seconds,
        "reference_seconds": reference_seconds,
        "protected_seconds": protected_seconds,
        "verification_seconds": verification_seconds,
        "fold_loop_seconds": fold_loop_seconds,
        "first_probe_wall_seconds": float(first_probe["wall_seconds"]),
        "fresh_folds": fresh_folds,
        "cached_folds": cached_folds,
        "campaign_seconds_before_report": float(time.perf_counter() - campaign_start),
    }
    t_report = time.perf_counter()
    summary = build_and_write_all_reports(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        store=store, protected_audit=protected, synthetic_pre=synthetic_pre,
        reference_core=reference_core, runtime_context=runtime_context,
    )
    report_build_seconds = float(time.perf_counter() - t_report)
    campaign_seconds = float(time.perf_counter() - campaign_start)

    def _version(dist: str) -> str | None:
        try:
            return str(importlib_metadata.version(dist))
        except Exception:
            return None

    runtime_payload = {
        "schema_version": "m21-1-runtime-resources-v1",
        "date": REPORT_DATE,
        "milestone": "M21.1",
        "implementation_version": M21_1_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "execution_status": "COMPLETE",
        "execution_completeness": {"status": "COMPLETE", "complete": True},
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "cpu_only": True,
        "gpu_or_cuda_used": False,
        "torch_or_tensorflow_used": False,
        "new_dependencies_installed": False,
        "commands": {
            "campaign": ".venv/bin/python scripts/run_m21_1_campaign.py",
            "focused_tests": ".venv/bin/python -m pytest -q tests/test_m21_1_*.py",
            "full_regression": ".venv/bin/python -m pytest -q",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": _version("numpy"),
            "pandas": _version("pandas"),
            "scipy": _version("scipy"),
            "xgboost": _version("xgboost-cpu") or _version("xgboost"),
            "kaggle_install_dependencies": [],
        },
        "timing_seconds": {
            **runtime_context,
            "report_build_seconds": report_build_seconds,
            "total_campaign_session_seconds": campaign_seconds,
        },
        "first_complete_outer_fold_probe": first_probe,
        "fold_runtime_seconds_sum_from_checkpoints": summary["fold_runtime_seconds_total"],
        "fresh_folds_completed": fresh_folds,
        "cached_folds_reused": cached_folds,
        "peak_rss_kib": _peak_rss_kib(),
        "budget_seconds": budget,
        "budget_utilized_fraction": float(campaign_seconds / budget),
        "resource_targets": {
            "preferred_peak_rss_kib": 2 * 1024 * 1024,
            "hard_peak_rss_kib": 10 * 1024 * 1024,
            "memory_within_preferred": _peak_rss_kib() <= 2 * 1024 * 1024,
            "memory_within_hard_ceiling": _peak_rss_kib() <= 10 * 1024 * 1024,
        },
        "scope": {
            "development_patients": 974, "frozen_outer_folds": 15, "repeat_seeds": [2027, 2028, 2029],
            "confirmation_partition_accessed": False, "hidden_test_accessed": False,
            "full_1146_refit": False, "notebook_generated": False, "submission_created": False,
            "no_gpu_or_new_dependencies": True, "no_penalty_or_weight_search": True,
        },
        "report_hashes_sha256": summary["report_hashes"],
    }
    runtime_sha = write_json_report(reports / "m21_1_runtime_resources.json", runtime_payload)
    progress_final = {
        "execution_status": "COMPLETE",
        "principal_status": summary["principal_status"],
        "completed_folds": len(keys),
        "total_folds": len(keys),
        "fresh_folds_completed": fresh_folds,
        "cached_folds_reused": cached_folds,
        "elapsed_seconds": campaign_seconds,
        "first_probe": first_probe,
    }
    atomic_write_text(progress_path, json.dumps(progress_final, indent=2, sort_keys=True) + "\n")
    final_summary = {
        "schema_version": M21_1_REPORT_SCHEMA,
        "milestone": "M21.1",
        "date": REPORT_DATE,
        "execution_status": "COMPLETE",
        "execution_completeness": {"status": "COMPLETE", "complete": True, "folds": 15},
        "principal_status": summary["principal_status"],
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "starting_checkpoint": config["starting_checkpoint"],
        "implementation_version": M21_1_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "report_hashes": summary["report_hashes"],
        "runtime_report_sha256": runtime_sha,
        "config_freeze_sha256": config_freeze_sha,
        "synthetic_pre_survival_sha256": synthetic_sha,
        "reference_core_pre_survival_sha256": reference_core_sha,
        "synthetic_check_count": int(synthetic_pre["check_count"]),
        "protected_evidence_audit_sha256": protected_sha,
        "campaign_seconds": campaign_seconds,
        "peak_rss_kib": _peak_rss_kib(),
        "no_automatic_deployment_or_next_milestone": True,
        "no_threshold_weakening_after_results": True,
    }
    write_json_report(reports / "m21_1_run_summary.json", final_summary)
    return final_summary


__all__ = ["M21_1BudgetError", "M21_1ExperimentError", "run_m21_1_campaign"]

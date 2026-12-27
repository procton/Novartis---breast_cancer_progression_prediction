"""Deterministic resumable M21.2 explicit complementarity campaign runner."""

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
from novartis_pfs.m21_1.config import M21_1_CONFIG_PATH, load_m21_1_config

from .analysis import build_novelty_assessment
from .config import (
    M21_1_CONFIG_SHA256,
    M21_1_EXPECTED_FINGERPRINT,
    M21_2_CONFIG_PATH,
    M21_2_IMPLEMENTATION_VERSION,
    M21_2_REPORT_SCHEMA,
    REPORT_DATE,
    config_fingerprint,
    load_m21_2_config,
    sha256_file,
    sha256_text,
)
from .crossfit import ensure_inner_ab_crossfit
from .folds import (
    ensure_m21_2_fold,
    load_historical_m21_checkpoints,
    load_verified_m21_1_checkpoints,
    validate_cached_m21_2_fold,
)
from .objective import M21_2ObjectiveError, run_synthetic_verification
from .protected import M21_2ProtectedEvidenceError, verify_protected_evidence
from .reporting import build_and_write_all_reports, write_json_report
from .store import (
    M21_2CheckpointError,
    M21_2Store,
    atomic_write_text,
    compute_implementation_fingerprint,
)


class M21_2ExperimentError(RuntimeError):
    """M21.2 campaign contract or execution failure."""


class M21_2BudgetError(M21_2ExperimentError):
    """Campaign wall budget exhausted; completed checkpoints remain resumable."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_m21_2_campaign(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M21_2_CONFIG_PATH,
    data_root: str | Path = "data",
    artifacts_root: str | Path = "artifacts/m21_2",
) -> dict[str, Any]:
    campaign_start = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m21_2_config(cfg_path)
    fingerprint = config_fingerprint(config_sha, config["starting_checkpoint"])
    reports = root / "reports"
    impl_fp = compute_implementation_fingerprint(root)

    # Prepare historical M21 context (same frozen data/stress context used by M21.1).
    t = time.perf_counter()
    context = prepare_context(
        repo_root=root,
        config_path=root / "configs/m21_anonymous_phenotype_learning.json",
        data_root=Path(data_root),
        artifacts_root=Path(artifacts_root),
    )
    prepare_seconds = float(time.perf_counter() - t)
    # Load M21.1 accepted configuration and checksum-verified checkpoints.
    m21_1_cfg_path = root / M21_1_CONFIG_PATH
    if sha256_file(m21_1_cfg_path) != M21_1_CONFIG_SHA256:
        raise M21_2ExperimentError("M21.1 config hash mismatch")
    m21_1_config, m21_1_sha = load_m21_1_config(m21_1_cfg_path)
    if m21_1_sha != M21_1_CONFIG_SHA256:
        raise M21_2ExperimentError("M21.1 config SHA mismatch")
    t = time.perf_counter()
    m21_1_checkpoints = load_verified_m21_1_checkpoints(root, context, config)
    m21_historical_checkpoints = load_historical_m21_checkpoints(root, context)
    reference_bundle = load_reference_bundle(context)
    reference_prep_seconds = float(time.perf_counter() - t)
    # Protected historical evidence audit pre-survival.
    t = time.perf_counter()
    protected = verify_protected_evidence(
        root, config, config_sha256=config_sha, experiment_fingerprint=fingerprint
    )
    protected_sha = write_json_report(reports / "m21_2_protected_evidence_audit.json", protected)
    protected_seconds = float(time.perf_counter() - t)
    # Stage A novelty assessment pre-survival.
    t = time.perf_counter()
    novelty_core = build_novelty_assessment(root, config)
    if novelty_core.get("equivalent_historical_experiment_found") is not False or novelty_core.get("status") != "PASS":
        raise M21_2ExperimentError("M21.2 novelty gate failed")
    novelty = {
        **novelty_core,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
    }
    novelty_sha = write_json_report(reports / "m21_2_novelty_assessment.json", novelty)
    novelty_seconds = float(time.perf_counter() - t)
    # Stage I mandatory synthetic verification pre-survival.
    t = time.perf_counter()
    objective_core = run_synthetic_verification(config)
    if not objective_core.get("all_checks_passed"):
        raise M21_2ExperimentError("M21.2 synthetic objective verification failed")
    objective_verification = {
        **objective_core,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
    }
    objective_sha = write_json_report(reports / "m21_2_objective_verification.json", objective_verification)
    verification_seconds = float(time.perf_counter() - t)
    # Freeze configuration/implementation/thresholds/evidence identities before survival campaign.
    config_freeze = {
        "schema_version": "m21-2-config-freeze-v1",
        "date": REPORT_DATE,
        "milestone": "M21.2",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_path": M21_2_CONFIG_PATH,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_version": M21_2_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "implementation_files_sha256": impl_fp["files"],
        "decision_rules_sha256": sha256_text(json.dumps(config["decision_rules"], sort_keys=True, separators=(",", ":"), allow_nan=False)),
        "panel": config["panel"],
        "tolerances": config["numerical_tolerances"],
        "frozen_before_survival_campaign": True,
        "synthetic_verification_passed_before_survival": True,
        "synthetic_check_count": int(objective_verification["check_count"]),
        "novelty_gate_passed_before_survival": True,
        "novelty_assessment_sha256": novelty_sha,
        "objective_verification_sha256": objective_sha,
        "protected_evidence_audit_sha256": protected_sha,
        "m21_1_config_sha256": M21_1_CONFIG_SHA256,
        "m21_1_experiment_fingerprint": M21_1_EXPECTED_FINGERPRINT,
        "m21_1a_validation_leakage_detected": False,
    }
    config_freeze_sha = write_json_report(reports / "m21_2_config_freeze.json", config_freeze)

    store = M21_2Store(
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
                raise M21_2BudgetError(f"M21.2 wall budget exhausted at {elapsed:.1f}s before fold {key}")
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            existing = store.load_fold(key, split_fp)
            fold_start = time.perf_counter()
            if existing is not None:
                validate_cached_m21_2_fold(context, existing, key, config=config)
                checkpoint = existing
                fresh = False
                cached_folds += 1
            else:
                # Ensure inner cross-fit exists/resumes before outer fold fit.
                inner_existing = store.load_inner(key, split_fp)
                if inner_existing is None:
                    ensure_inner_ab_crossfit(context=context, key=key, store=store, repo_root=root)
                checkpoint = ensure_m21_2_fold(
                    context=context, config=config, config_sha=config_sha,
                    fingerprint=fingerprint, store=store, key=key, repo_root=root,
                    m21_1_config=m21_1_config, m21_1_checkpoints=m21_1_checkpoints,
                    m21_historical_checkpoints=m21_historical_checkpoints,
                    reference_bundle=reference_bundle,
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
    except M21_2BudgetError as exc:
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
            "novelty_assessment_sha256": novelty_sha,
            "objective_verification_sha256": objective_sha,
            "protected_audit_sha256": protected_sha,
        }
        atomic_write_text(progress_path, json.dumps(partial, indent=2, sort_keys=True) + "\n")
        return partial
    fold_loop_seconds = float(time.perf_counter() - fold_loop_start)
    if first_probe is None:
        raise M21_2ExperimentError("First probe fold missing after execution")
    # Validate complete checkpoints and load inner cross-fit checkpoints for reporting.
    checkpoints: dict[tuple[int, int], dict[str, Any]] = {}
    inner_checkpoints: dict[tuple[int, int], dict[str, Any]] = {}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ck = store.load_fold(key, split_fp)
        if ck is None:
            raise M21_2ExperimentError(f"Missing checkpoint after campaign: {key}")
        validate_cached_m21_2_fold(context, ck, key, config=config)
        checkpoints[key] = ck
        inner = store.load_inner(key, split_fp)
        if inner is None:
            raise M21_2ExperimentError(f"Missing inner cross-fit checkpoint after campaign: {key}")
        inner_checkpoints[key] = inner
    runtime_context = {
        "prepare_seconds": prepare_seconds,
        "reference_seconds": reference_prep_seconds,
        "protected_seconds": protected_seconds,
        "novelty_seconds": novelty_seconds,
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
        store=store, checkpoints=checkpoints, inner_checkpoints=inner_checkpoints,
        m21_1_checkpoints=m21_1_checkpoints, reference_bundle=reference_bundle,
        protected_audit=protected, novelty_assessment=novelty,
        objective_verification=objective_verification, runtime_context=runtime_context,
    )
    report_build_seconds = float(time.perf_counter() - t_report)
    campaign_seconds = float(time.perf_counter() - campaign_start)

    def _version(dist: str) -> str | None:
        try:
            return str(importlib_metadata.version(dist))
        except Exception:
            return None

    runtime_payload = {
        "schema_version": "m21-2-runtime-resources-v1",
        "date": REPORT_DATE,
        "milestone": "M21.2",
        "implementation_version": M21_2_IMPLEMENTATION_VERSION,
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
            "campaign": ".venv/bin/python scripts/run_m21_2_campaign.py",
            "focused_tests": ".venv/bin/python -m pytest -q tests/test_m21_1a_*.py tests/test_m21_2_*.py",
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
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "inner_folds_per_outer": 3,
            "repeat_seeds": [2027, 2028, 2029],
            "confirmation_partition_accessed": False,
            "hidden_test_accessed": False,
            "full_1146_refit": False,
            "notebook_generated": False,
            "submission_created": False,
            "no_gpu_or_new_dependencies": True,
            "no_weight_hyperparameter_seed_temperature_offset_search": True,
        },
        "report_hashes_sha256": summary["report_hashes"],
    }
    runtime_sha = write_json_report(reports / "m21_2_runtime_resources.json", runtime_payload)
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
        "schema_version": M21_2_REPORT_SCHEMA,
        "milestone": "M21.2",
        "date": REPORT_DATE,
        "execution_status": "COMPLETE",
        "execution_completeness": {"status": "COMPLETE", "complete": True, "folds": 15},
        "principal_status": summary["principal_status"],
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "starting_checkpoint": config["starting_checkpoint"],
        "implementation_version": M21_2_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "report_hashes": summary["report_hashes"],
        "runtime_report_sha256": runtime_sha,
        "config_freeze_sha256": config_freeze_sha,
        "novelty_assessment_sha256": novelty_sha,
        "objective_verification_sha256": objective_sha,
        "protected_evidence_audit_sha256": protected_sha,
        "synthetic_check_count": int(objective_verification["check_count"]),
        "campaign_seconds": campaign_seconds,
        "peak_rss_kib": _peak_rss_kib(),
        "no_automatic_deployment_or_next_milestone": True,
        "no_threshold_weakening_after_results": True,
    }
    write_json_report(reports / "m21_2_run_summary.json", final_summary)
    return final_summary


__all__ = ["M21_2BudgetError", "M21_2ExperimentError", "run_m21_2_campaign"]

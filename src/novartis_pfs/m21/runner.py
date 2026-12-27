"""Deterministic resumable M21 campaign runner."""

from __future__ import annotations

import json
import os
import platform
import resource
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping

from .categorical import (
    build_feature_manifest,
    categorical_information_audit,
    fold_local_categorical_support_audit,
)
from .config import (
    ALL_SCENARIOS,
    M21_CONFIG_PATH,
    M21_IMPLEMENTATION_VERSION,
    M21_REPORT_SCHEMA,
    REPORT_DATE,
    config_fingerprint,
    load_m21_config,
    sha256_file,
    sha256_text,
)
from .context import prepare_context
from .fold import ensure_m21_fold, validate_cached_m21_fold
from .protected import verify_protected_evidence
from .reference import build_m20_reporting_erratum, build_reference_report, load_reference_bundle
from .reporting import (
    build_and_write_all_reports,
    write_json_report,
)
from .store import M21Store, atomic_write_text
from .verification import run_representation_verification


class M21ExperimentError(RuntimeError):
    """M21 campaign contract or execution failure."""


class M21BudgetError(M21ExperimentError):
    """Campaign wall budget exhausted; completed checkpoints remain resumable."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_m21_campaign(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M21_CONFIG_PATH,
    data_root: str | Path = "data",
    artifacts_root: str | Path = "artifacts/m21",
    skip_campaign: bool = False,
) -> dict[str, Any]:
    campaign_start = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m21_config(cfg_path)
    fingerprint = config_fingerprint(config_sha, config["starting_checkpoint"])
    reports = root / "reports"

    # Stage A0 versioned M20 erratum (no M20 rerun / historical modification).
    t = time.perf_counter()
    erratum = build_m20_reporting_erratum(root)
    erratum_seconds = float(time.perf_counter() - t)

    # Stage A1 reference + protected audit.
    t = time.perf_counter()
    context = prepare_context(
        repo_root=root, config_path=cfg_path, data_root=data_root, artifacts_root=artifacts_root
    )
    prepare_seconds = float(time.perf_counter() - t)
    t_ref = time.perf_counter()
    reference_bundle = load_reference_bundle(context)
    reference_report = build_reference_report(context, reference_bundle)
    write_json_report(reports / "m21_reference_reconstruction.json", reference_report)
    protected = verify_protected_evidence(root, config)
    write_json_report(reports / "m21_protected_evidence_audit.json", protected)
    reference_seconds = float(time.perf_counter() - t_ref)

    # Stage A2 outcome-independent categorical audits (before any survival evaluation).
    t_audit = time.perf_counter()
    categorical_audit = categorical_information_audit(context.categorical_frame_clean, support_min=20)
    fold_support_audit = fold_local_categorical_support_audit(
        context.categorical_frame_clean,
        dev_ids=context.dev_ids,
        fold_index=context.fold_index,
        support_min=20,
    )
    feature_manifest = build_feature_manifest(categorical_audit, fold_support_audit)
    write_json_report(reports / "m21_categorical_information_audit.json", {**categorical_audit, "fold_local_support_audit": fold_support_audit})
    write_json_report(reports / "m21_feature_manifest.json", feature_manifest)
    write_json_report(
        reports / "m21_joint_pattern_support.json",
        {
            "schema_version": "m21-joint-pattern-support-v1",
            "aggregate_only_no_patient_identifiers": True,
            "milestone": "M21",
            "config_sha256": config_sha,
            "joint_patterns": categorical_audit["joint_patterns"],
            "fold_local_support_audit": fold_support_audit,
            "reconciliation": "M19R reported R=15, M=37, T=9 all-raw distinct patterns; independently verified: R=15 includes 8 incomplete missing-pattern states + 7 complete patterns; M and T are fully complete in development.",
        },
    )
    audit_seconds = float(time.perf_counter() - t_audit)

    # Stage A3/D synthetic representation verification before survival campaign.
    t_ver = time.perf_counter()
    representation_verification = run_representation_verification()
    write_json_report(reports / "m21_representation_verification.json", representation_verification)
    verification_seconds = float(time.perf_counter() - t_ver)
    if not representation_verification.get("all_checks_passed"):
        raise M21ExperimentError("M21 representation verification failed before survival campaign")

    # Config/decision freeze record before survival fitting.
    config_freeze = {
        "schema_version": "m21-config-freeze-v1",
        "date": REPORT_DATE,
        "milestone": "M21",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_path": M21_CONFIG_PATH,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_version": M21_IMPLEMENTATION_VERSION,
        "decision_rules_sha256": sha256_text(json.dumps(config["decision_rules"], sort_keys=True, separators=(",", ":"))),
        "panel": config["panel"],
        "frozen_before_survival_campaign": True,
        "representation_verification_passed_before_survival": True,
        "reference_report_sha256": sha256_file(reports / "m21_reference_reconstruction.json"),
        "protected_evidence_audit_sha256": sha256_file(reports / "m21_protected_evidence_audit.json"),
        "categorical_information_audit_sha256": sha256_file(reports / "m21_categorical_information_audit.json"),
        "feature_manifest_sha256": sha256_file(reports / "m21_feature_manifest.json"),
        "joint_pattern_support_sha256": sha256_file(reports / "m21_joint_pattern_support.json"),
        "representation_verification_sha256": sha256_file(reports / "m21_representation_verification.json"),
        "m20_erratum_markdown_sha256": erratum["markdown_sha256"],
    }
    write_json_report(reports / "m21_config_freeze.json", config_freeze)

    if skip_campaign:
        return {
            "execution_status": "SKIP_CAMPAIGN_REQUESTED",
            "principal_status": "NOT_CLASSIFIED",
            "config_sha256": config_sha,
            "experiment_fingerprint": fingerprint,
        }

    store = M21Store(
        Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root,
        fingerprint,
        config_sha,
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
            if time.perf_counter() - campaign_start > budget:
                raise M21BudgetError(f"M21 wall budget exhausted at {time.perf_counter() - campaign_start:.1f}s before fold {key}")
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            existing = store.load_fold(key, split_fp)
            fold_start = time.perf_counter()
            if existing is not None:
                validate_cached_m21_fold(context, existing, key)
                checkpoint = existing
                fresh = False
                cached_folds += 1
            else:
                checkpoint = ensure_m21_fold(context, store, key, reference_bundle["folds"])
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
    except M21BudgetError as exc:
        partial = {
            "execution_status": "PARTIAL_RESUMABLE_BUDGET_STOP",
            "principal_status": "NOT_CLASSIFIED_INCOMPLETE_EVIDENCE",
            "reason": str(exc),
            "budget_seconds": budget,
            "fresh_folds_completed": fresh_folds,
            "cached_folds_reused": cached_folds,
            "completed_checkpoints_preserved": True,
            "config_sha256": config_sha,
            "experiment_fingerprint": fingerprint,
        }
        atomic_write_text(progress_path, json.dumps(partial, indent=2, sort_keys=True) + "\n")
        return partial
    fold_loop_seconds = float(time.perf_counter() - fold_loop_start)
    if first_probe is None:
        raise M21ExperimentError("First probe fold missing after execution")
    checkpoints = {}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ckpt = store.load_fold(key, split_fp)
        if ckpt is None:
            raise M21ExperimentError(f"Missing checkpoint after execution: {key}")
        validate_cached_m21_fold(context, ckpt, key)
        checkpoints[key] = ckpt

    runtime_context = {
        "erratum_seconds": erratum_seconds,
        "prepare_seconds": prepare_seconds,
        "reference_seconds": reference_seconds,
        "audit_seconds": audit_seconds,
        "verification_seconds": verification_seconds,
        "fold_loop_seconds": fold_loop_seconds,
        "first_probe_wall_seconds": float(first_probe["wall_seconds"]),
        "fresh_folds": fresh_folds,
        "cached_folds": cached_folds,
        "campaign_seconds_before_report": float(time.perf_counter() - campaign_start),
    }
    t_report = time.perf_counter()
    summary = build_and_write_all_reports(
        context, store,
        reference_report=reference_report,
        categorical_audit=categorical_audit,
        fold_support_audit=fold_support_audit,
        feature_manifest=feature_manifest,
        representation_verification=representation_verification,
        runtime_context=runtime_context,
        erratum=erratum,
    )
    report_build_seconds = float(time.perf_counter() - t_report)
    campaign_seconds = float(time.perf_counter() - campaign_start)

    def _version(dist: str) -> str | None:
        try:
            return str(importlib_metadata.version(dist))
        except Exception:
            return None

    runtime_payload = {
        "schema_version": "m21-runtime-resources-v1",
        "date": REPORT_DATE,
        "milestone": "M21",
        "implementation_version": M21_IMPLEMENTATION_VERSION,
        "execution_status": "COMPLETE",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "cpu_only": True,
        "gpu_or_cuda_used": False,
        "torch_or_tensorflow_used": False,
        "new_dependencies_installed": False,
        "commands": {
            "campaign": ".venv/bin/python scripts/run_m21_campaign.py",
            "focused_tests": ".venv/bin/python -m pytest -q tests/test_m21_*.py",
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
        },
        "report_hashes_sha256": summary["report_hashes"],
    }
    write_json_report(reports / "m21_runtime_resources.json", runtime_payload)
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
        "schema_version": M21_REPORT_SCHEMA,
        "principal_status": summary["principal_status"],
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "report_hashes": summary["report_hashes"],
        "runtime_report_sha256": sha256_file(reports / "m21_runtime_resources.json"),
        "reference_report_sha256": sha256_file(reports / "m21_reference_reconstruction.json"),
        "categorical_audit_sha256": sha256_file(reports / "m21_categorical_information_audit.json"),
        "feature_manifest_sha256": sha256_file(reports / "m21_feature_manifest.json"),
        "joint_pattern_support_sha256": sha256_file(reports / "m21_joint_pattern_support.json"),
        "representation_specification_sha256": sha256_file(reports / "m21_representation_specification.json"),
        "representation_verification_sha256": sha256_file(reports / "m21_representation_verification.json"),
        "decision_assessment_sha256": sha256_file(reports / "m21_decision_assessment.json"),
        "protected_evidence_audit_sha256": sha256_file(reports / "m21_protected_evidence_audit.json"),
        "config_freeze_sha256": sha256_file(reports / "m21_config_freeze.json"),
        "m20_erratum_markdown_sha256": erratum["markdown_sha256"],
        "campaign_seconds": campaign_seconds,
        "peak_rss_kib": _peak_rss_kib(),
        "no_automatic_deployment_or_next_milestone": True,
    }
    write_json_report(reports / "m21_run_summary.json", final_summary)
    return final_summary


__all__ = ["M21BudgetError", "M21ExperimentError", "run_m21_campaign"]

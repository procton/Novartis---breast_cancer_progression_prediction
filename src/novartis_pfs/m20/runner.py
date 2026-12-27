"""Deterministic resumable M20 campaign runner and report generation."""

from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import (
    ALL_SCENARIOS,
    M20_CONFIG_PATH,
    M20_IMPLEMENTATION_VERSION,
    M20_REPORT_SCHEMA,
    REPORT_DATE,
    config_fingerprint,
    load_m20_config,
    sha256_file,
    sha256_text,
)
from .context import prepare_context
from .erratum import (
    build_erratum_markdown,
    build_corrected_comparison_matrix,
    write_corrected_comparison_matrix,
)
from .fold import ensure_m20_fold, validate_cached_fold_against_reference
from .pairs import build_pair_strata_audit
from .protected import verify_protected_evidence
from .reference import build_reference_report, load_reference_bundle
from .reporting import (
    build_and_write_all_reports,
    write_json_report,
)
from .store import M20Store, atomic_write_text


class M20ExperimentError(RuntimeError):
    """M20 campaign contract or execution failure."""


class M20BudgetError(M20ExperimentError):
    """Campaign wall budget exhausted; completed checkpoints remain resumable."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    return write_json_report(path, payload)


def _write_text(path: Path, text: str) -> str:
    atomic_write_text(path, text)
    return sha256_text(text)


def run_stage_a_erratum(repo_root: Path) -> dict[str, Any]:
    result = write_corrected_comparison_matrix(
        repo_root, repo_root / "reports/m18_1_corrected_comparison_matrix.csv"
    )
    integrity = result["integrity"]
    _write_json(repo_root / "reports/m18_1_comparison_integrity.json", integrity)
    markdown = build_erratum_markdown(integrity)
    _write_text(repo_root / "reports/M18_1_comparison_matrix_erratum.md", markdown)
    return result


def run_m20_campaign(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M20_CONFIG_PATH,
    data_root: str | Path = "data",
    artifacts_root: str | Path = "artifacts/m20",
    skip_campaign: bool = False,
) -> dict[str, Any]:
    campaign_start = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m20_config(cfg_path)
    fingerprint = config_fingerprint(config_sha, config["starting_checkpoint"])
    reports = root / "reports"

    # Stage A erratum first (independent of M20 training; preserves M18 historical files).
    t = time.perf_counter()
    erratum_result = run_stage_a_erratum(root)
    erratum_seconds = float(time.perf_counter() - t)

    # Stage F synthetic verification before any survival campaign execution.
    from .verification import run_synthetic_objective_verification

    t = time.perf_counter()
    verification = run_synthetic_objective_verification(root)
    verification_seconds = float(time.perf_counter() - t)
    _write_json(reports / "m20_objective_verification.json", verification)
    if not verification.get("all_checks_passed"):
        raise M20ExperimentError("M20 synthetic Stage F verification failed before real-data campaign")

    # Prepare frozen development context and reconstruct accepted references/pair audit.
    t_prepare = time.perf_counter()
    context = prepare_context(
        repo_root=root, config_path=cfg_path, data_root=data_root, artifacts_root=artifacts_root
    )
    prepare_seconds = float(time.perf_counter() - t_prepare)
    t_stage0 = time.perf_counter()
    reference_bundle = load_reference_bundle(context)
    reference_report = build_reference_report(context, reference_bundle)
    _write_json(reports / "m20_reference_reconstruction.json", reference_report)
    pair_audit = build_pair_strata_audit(context, reference_bundle["folds"])
    _write_json(reports / "m20_pair_strata_audit.json", pair_audit)
    protected = verify_protected_evidence(root, config)
    _write_json(reports / "m20_protected_evidence_audit.json", protected)
    stage0_seconds = float(time.perf_counter() - t_stage0)

    store = M20Store(
        Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root,
        fingerprint,
        config_sha,
    )

    config_freeze = {
        "schema_version": "m20-config-freeze-v1",
        "date": REPORT_DATE,
        "milestone": "M20",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_path": M20_CONFIG_PATH,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "decision_rules_frozen": True,
        "decision_rules_sha256": sha256_text(
            json.dumps(config["decision_rules"], sort_keys=True, separators=(",", ":"))
        ),
        "panel_rankers": ["R0_UNIFORM", "R1_SHORT_OBSERVED", "R2_SHORT_EVENT_EVENT", "R3_WITHIN_STAGE", "R4_JOINT_OBSERVED", "R5_JOINT_EVENT_EVENT"],
        "panel_ensembles": ["E0_REF_K03", "E1_K03_SHORT_OBSERVED", "E2_K03_SHORT_EVENT_EVENT", "E3_K03_WITHIN_STAGE", "E4_K03_JOINT_OBSERVED", "E5_K03_JOINT_EVENT_EVENT"],
        "frozen_before_survival_campaign": True,
        "reference_reconstruction_sha256": sha256_file(reports / "m20_reference_reconstruction.json"),
        "pair_strata_audit_sha256": sha256_file(reports / "m20_pair_strata_audit.json"),
        "synthetic_verification_sha256": sha256_file(reports / "m20_objective_verification.json"),
    }
    _write_json(reports / "m20_config_freeze.json", config_freeze)

    if skip_campaign:
        return {
            "execution_status": "SKIP_CAMPAIGN_REQUESTED",
            "principal_status": "NOT_CLASSIFIED",
            "config_sha256": config_sha,
            "experiment_fingerprint": fingerprint,
        }

    budget = int(config["resource_policy"]["initial_campaign_wall_budget_seconds"])
    keys = sorted(context.fold_index)
    probe_key = (2027, 0)
    ordered_keys = [probe_key] + [k for k in keys if k != probe_key]
    first_probe: dict[str, Any] | None = None
    fold_loop_start = time.perf_counter()
    fresh_folds = 0
    cached_folds = 0
    try:
        for key in ordered_keys:
            if time.perf_counter() - campaign_start > budget:
                raise M20BudgetError(
                    f"M20 wall budget exhausted at {time.perf_counter() - campaign_start:.1f}s before fold {key}"
                )
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            existing = store.load_fold(key, split_fp)
            fold_start = time.perf_counter()
            if existing is not None:
                validate_cached_fold_against_reference(context, existing, key)
                checkpoint = existing
                fresh = False
                cached_folds += 1
            else:
                checkpoint = ensure_m20_fold(context, store, key, reference_bundle["folds"])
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
    except M20BudgetError as exc:
        return {
            "execution_status": "PARTIAL_BUDGET_STOP",
            "principal_status": "NOT_CLASSIFIED_INCOMPLETE_EVIDENCE",
            "reason": str(exc),
            "budget_seconds": budget,
            "fresh_folds_completed": fresh_folds,
            "cached_folds_reused": cached_folds,
            "config_sha256": config_sha,
            "experiment_fingerprint": fingerprint,
        }
    fold_loop_seconds = float(time.perf_counter() - fold_loop_start)
    if first_probe is None:
        raise M20ExperimentError("Probe fold missing after execution")

    # Real-fold R0/E0 parity summary appended to objective verification.
    checkpoints = {}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ckpt = store.load_fold(key, split_fp)
        if ckpt is None:
            raise M20ExperimentError(f"Missing checkpoint after execution: {key}")
        validate_cached_fold_against_reference(context, ckpt, key)
        checkpoints[key] = ckpt
    real_parity = {
        "folds": len(checkpoints),
        "all_r0_component_c_parity_passed": all(
            bool(c["parity"]["r0_component_c_parity"]["all_within_tolerance"]) for c in checkpoints.values()
        ),
        "all_e0_k03_parity_passed": all(
            bool(c["parity"]["e0_k03_reference_parity"]["all_within_tolerance"]) for c in checkpoints.values()
        ),
        "all_ab_parity_passed": all(
            bool(c["parity"]["component_a_aft_ecog"]["all_within_tolerance"])
            and bool(c["parity"]["component_b_xgbcox_ecog"]["all_within_tolerance"])
            for c in checkpoints.values()
        ),
        "max_r0_clean_raw_diff_vs_m7": max(
            float(c["parity"]["r0_component_c_parity"]["clean_raw_max_abs_diff_vs_m7"]) for c in checkpoints.values()
        ),
        "max_r0_training_reference_diff_vs_m7": max(
            float(c["parity"]["r0_component_c_parity"]["training_reference_max_abs_diff_vs_m7"]) for c in checkpoints.values()
        ),
        "max_r0_scenario_normalized_diff_vs_m12c_component_c": max(
            float(c["parity"]["r0_component_c_parity"]["all_scenario_normalized_max_abs_diff_vs_m12c_component_c"])
            for c in checkpoints.values()
        ),
        "max_e0_clean_diff_vs_accepted_k03": max(
            float(c["parity"]["e0_k03_reference_parity"]["clean_max_abs_diff_vs_accepted_k03"]) for c in checkpoints.values()
        ),
        "max_e0_scenario_diff_vs_accepted_k03": max(
            float(c["parity"]["e0_k03_reference_parity"]["scenario_max_abs_diff_vs_accepted_k03"]) for c in checkpoints.values()
        ),
        "tolerance": float(config["reference_k03"]["reference_numerical_tolerance"]),
    }
    real_parity["all_passed"] = (
        real_parity["all_r0_component_c_parity_passed"]
        and real_parity["all_e0_k03_parity_passed"]
        and real_parity["all_ab_parity_passed"]
    )
    if not real_parity["all_passed"]:
        raise M20ExperimentError("M20 real outer-fold parity verification failed")
    verification["real_development_outer_fold_parity"] = real_parity
    verification["all_checks_passed"] = bool(verification["all_checks_passed"] and real_parity["all_passed"])
    _write_json(reports / "m20_objective_verification.json", verification)

    # Aggregate reports from all verified checkpoints.
    report_start = time.perf_counter()
    runtime_context = {
        "erratum_seconds": erratum_seconds,
        "prepare_seconds": prepare_seconds,
        "verification_seconds": verification_seconds,
        "stage0_seconds": stage0_seconds,
        "fold_loop_seconds": fold_loop_seconds,
        "first_probe_wall_seconds": float(first_probe["wall_seconds"]),
        "fresh_folds": fresh_folds,
        "cached_folds": cached_folds,
        "campaign_seconds_before_report": float(time.perf_counter() - campaign_start),
    }
    summary = build_and_write_all_reports(
        context,
        store,
        reference_report=reference_report,
        pair_audit=pair_audit,
        objective_verification=verification,
        runtime_context=runtime_context,
    )
    report_build_seconds = float(time.perf_counter() - report_start)
    campaign_seconds = float(time.perf_counter() - campaign_start)

    # Runtime/resource report.
    def _version(dist: str) -> str | None:
        try:
            return str(importlib_metadata.version(dist))
        except Exception:
            return None

    runtime_payload = {
        "schema_version": "m20-runtime-resources-v1",
        "date": REPORT_DATE,
        "milestone": "M20",
        "implementation_version": M20_IMPLEMENTATION_VERSION,
        "execution_status": "COMPLETE",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "cpu_only": True,
        "gpu_or_cuda_used": False,
        "new_dependencies_installed": False,
        "commands": {
            "campaign": ".venv/bin/python scripts/run_m20_campaign.py",
            "focused_tests": ".venv/bin/python -m pytest -q tests/test_m20_*.py",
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
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "confirmation_partition_accessed": False,
            "hidden_test_accessed": False,
            "full_1146_refit": False,
            "notebook_generated": False,
            "submission_created": False,
        },
        "report_hashes_sha256": summary["report_hashes"],
    }
    _write_json(reports / "m20_runtime_resources.json", runtime_payload)

    final_summary = {
        "schema_version": M20_REPORT_SCHEMA,
        "principal_status": summary["principal_status"],
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "report_hashes": summary["report_hashes"],
        "runtime_report_sha256": sha256_file(reports / "m20_runtime_resources.json"),
        "reference_report_sha256": sha256_file(reports / "m20_reference_reconstruction.json"),
        "pair_audit_sha256": sha256_file(reports / "m20_pair_strata_audit.json"),
        "objective_verification_sha256": sha256_file(reports / "m20_objective_verification.json"),
        "protected_evidence_audit_sha256": sha256_file(reports / "m20_protected_evidence_audit.json"),
        "config_freeze_sha256": sha256_file(reports / "m20_config_freeze.json"),
        "erratum_integrity_sha256": sha256_file(reports / "m18_1_comparison_integrity.json"),
        "erratum_markdown_sha256": sha256_file(reports / "M18_1_comparison_matrix_erratum.md"),
        "corrected_matrix_sha256": sha256_file(reports / "m18_1_corrected_comparison_matrix.csv"),
        "decision_assessment_sha256": summary["report_hashes"].get("m20_decision_assessment.json"),
        "campaign_seconds": campaign_seconds,
        "peak_rss_kib": _peak_rss_kib(),
        "no_automatic_deployment_or_next_milestone": True,
    }
    _write_json(reports / "m20_run_summary.json", final_summary)
    return final_summary


__all__ = ["M20BudgetError", "M20ExperimentError", "run_m20_campaign", "run_stage_a_erratum"]

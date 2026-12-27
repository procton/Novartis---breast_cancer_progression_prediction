"""Deterministic resumable M22 prevalence-aware toxicity campaign runner."""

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

from .analysis import (
    all_required_and_descriptive_pairs,
    build_decision_assessment,
    build_feature_manifest,
    build_matched_and_paired_reports,
    build_representation_diagnostics_reports,
    build_representation_verification_report,
    build_targeted_pair_results,
    candidate_comparison_rows,
)
from .audit import (
    build_positive_support_audit,
    build_representation_specification,
    build_toxicity_information_audit,
)
from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    ENSEMBLE_IDS,
    STANDALONE_IDS,
    M22_CONFIG_PATH,
    M22_IMPLEMENTATION_VERSION,
    M22_PRIVATE_ARTIFACTS_ROOT,
    M22_STARTING_CHECKPOINT,
    REPORT_DATE,
    config_fingerprint,
    load_m22_config,
    sha256_file,
)
from .context import prepare_m22_context
from .folds import ensure_m22_fold
from .pair_diagnostics import (
    build_ac_complementarity_and_margin,
    build_clinical_domain_and_documentation,
)
from .protected import verify_protected_evidence
from .reference import build_novelty_assessment, build_reference_reconstruction
from .reporting import _write_json, write_scientific_reports
from .scoring import (
    build_bootstrap_and_pairs,
    build_cv_results,
    build_robustness_reports,
    collect_all,
)
from .store import (
    M22CheckpointError,
    M22Store,
    atomic_write_text,
    compute_implementation_fingerprint,
)
from .verification import run_real_fold_adversarial_isolation, run_synthetic_verification


class M22ExperimentError(RuntimeError):
    """M22 campaign contract or execution failure."""


class M22BudgetError(M22ExperimentError):
    """Wall budget exhausted; completed checksummed checkpoints remain resumable."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _validate_cached_checkpoint(ckpt: Mapping[str, Any], key: tuple[int, int]) -> None:
    if not isinstance(ckpt, Mapping):
        raise M22CheckpointError(f"Invalid cached checkpoint at {key}")
    if set(ckpt.get("clean_scores", {}).keys()) != set(ALL_MODEL_IDS):
        raise M22CheckpointError(f"Cached checkpoint model set mismatch at {key}")
    if set(ckpt.get("clean_arrays_ensemble", {}).keys()) != set(ENSEMBLE_IDS):
        raise M22CheckpointError(f"Cached checkpoint ensemble array set mismatch at {key}")
    if set(ckpt.get("clean_arrays_normalized_standalone", {}).keys()) != set(STANDALONE_IDS):
        raise M22CheckpointError(f"Cached checkpoint standalone normalized array set mismatch at {key}")
    if set(ckpt.get("clean_arrays_raw_standalone", {}).keys()) != set(STANDALONE_IDS):
        raise M22CheckpointError(f"Cached checkpoint standalone raw array set mismatch at {key}")
    for cid in ENSEMBLE_IDS:
        if not isinstance(ckpt["clean_arrays_ensemble"][cid], list) or not ckpt["clean_arrays_ensemble"][cid]:
            raise M22CheckpointError(f"Cached checkpoint invalid ensemble array {cid}:{key}")
    for cid in STANDALONE_IDS:
        if not isinstance(ckpt["clean_arrays_normalized_standalone"][cid], list) or not ckpt["clean_arrays_normalized_standalone"][cid]:
            raise M22CheckpointError(f"Cached checkpoint invalid standalone normalized array {cid}:{key}")
    for mid in ALL_MODEL_IDS:
        sc = ckpt.get("scenario_scores", {}).get(mid, {})
        if set(sc.keys()) != set(ALL_SCENARIOS):
            raise M22CheckpointError(f"Cached checkpoint scenario set mismatch {mid}:{key}")
        inv = ckpt.get("scenario_invariance_max_abs_diff", {}).get(mid, {})
        if set(inv.keys()) != set(ALL_SCENARIOS):
            raise M22CheckpointError(f"Cached checkpoint invariance set mismatch {mid}:{key}")
    if "reference_clean_arrays" not in ckpt or "toxicity_factory_metadata" not in ckpt:
        raise M22CheckpointError(f"Cached checkpoint missing diagnostics at {key}")


def _assert_reference_and_verification(
    novelty: Mapping[str, Any],
    reference: Mapping[str, Any],
    protected: Mapping[str, Any],
    synthetic: Mapping[str, Any],
    real_fold: Mapping[str, Any],
) -> None:
    if novelty.get("status") != "PASS" or novelty.get("novelty_gate_passed") is not True or novelty.get("equivalent_historical_experiment_found") is not False:
        raise M22ExperimentError("M22 novelty gate failed")
    if reference.get("status") != "PASS" or reference.get("all_checks_passed") is not True:
        raise M22ExperimentError("M22 reference reconstruction failed")
    if protected.get("status") != "PASS" or protected.get("all_checks_passed") is not True:
        raise M22ExperimentError("M22 protected evidence audit failed")
    if synthetic.get("all_checks_passed") is not True:
        failed = [c["check"] for c in synthetic["checks"] if not c["passed"]]
        raise M22ExperimentError(f"M22 synthetic verification failed: {failed}")
    if real_fold.get("all_checks_passed") is not True:
        failed = [c["check"] for c in real_fold["checks"] if not c["passed"]]
        raise M22ExperimentError(f"M22 real-fold adversarial isolation failed: {failed}")


def run_m22_campaign(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M22_CONFIG_PATH,
    data_root: str | Path = "data",
    artifacts_root: str | Path = M22_PRIVATE_ARTIFACTS_ROOT,
) -> dict[str, Any]:
    campaign_start = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m22_config(cfg_path)
    fingerprint = config_fingerprint(config_sha, config["starting_checkpoint"])
    impl_fp = compute_implementation_fingerprint(root)
    # Context and frozen M3/frame verification.
    t = time.perf_counter()
    context = prepare_m22_context(
        repo_root=root, config_path=cfg_path, data_root=Path(data_root), artifacts_root=Path(artifacts_root)
    )
    context_seconds = float(time.perf_counter() - t)
    # Pre-survival Stage A/B/C/D verification.
    t = time.perf_counter()
    novelty = build_novelty_assessment(root, config)
    novelty = {**novelty, "config_sha256": config_sha, "experiment_fingerprint": fingerprint}
    reference, ref_folds = build_reference_reconstruction(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint
    )
    info_audit = build_toxicity_information_audit(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint
    )
    support_audit = build_positive_support_audit(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint
    )
    rep_spec = build_representation_specification(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint
    )
    protected = verify_protected_evidence(
        root, config, config_sha256=config_sha, experiment_fingerprint=fingerprint
    )
    synthetic = run_synthetic_verification(config)
    real_fold = run_real_fold_adversarial_isolation(context=context, config=config, key=(2027, 0))
    _assert_reference_and_verification(novelty, reference, protected, synthetic, real_fold)
    pre_survival_seconds = float(time.perf_counter() - t)
    store = M22Store(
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
                raise M22BudgetError(f"M22 wall budget exhausted at {elapsed:.1f}s before fold {key}")
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            existing = store.load_fold(key, split_fp)
            fold_start = time.perf_counter()
            if existing is not None:
                _validate_cached_checkpoint(existing, key)
                ckpt = existing
                fresh = False
                cached_folds += 1
            else:
                ckpt = ensure_m22_fold(
                    context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
                    store=store, key=key, ref_folds=ref_folds,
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
                    "estimated_total_campaign_seconds_from_probe_times_15": float(15.0 * (wall if fresh else float(ckpt.get("runtime_seconds", wall)))),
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
    except M22BudgetError as exc:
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
            "protected_evidence_audit_sha256": _write_json(root / "reports/m22_protected_evidence_audit.json", protected),
            "novelty_assessment_sha256": _write_json(root / "reports/m22_novelty_assessment.json", novelty),
        }
        atomic_write_text(progress_path, json.dumps(partial, indent=2, sort_keys=True) + "\n")
        return partial
    fold_loop_seconds = float(time.perf_counter() - fold_loop_start)
    if first_probe is None:
        raise M22ExperimentError("First probe fold missing after campaign")
    checkpoints: dict[tuple[int, int], dict[str, Any]] = {}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ck = store.load_fold(key, split_fp)
        if ck is None:
            raise M22ExperimentError(f"Missing checkpoint after fold loop: {key}")
        _validate_cached_checkpoint(ck, key)
        checkpoints[key] = ck
    # Final verification report including historical B01/E01 parity from all folds.
    verification = build_representation_verification_report(
        config, config_sha=config_sha, fingerprint=fingerprint,
        synthetic=synthetic, real_fold=real_fold, reference_report=reference, checkpoints=checkpoints,
    )
    if not verification["all_checks_passed"]:
        failed = [c["check"] for c in verification["checks"] if not c["passed"]]
        raise M22ExperimentError(f"M22 final representation/historical verification failed: {failed}")
    integrity_ok = bool(
        novelty.get("status") == "PASS" and reference.get("all_checks_passed") is True
        and protected.get("all_checks_passed") is True and verification.get("all_checks_passed") is True
    )
    if not integrity_ok:
        raise M22ExperimentError("M22 mandatory integrity/numerical verification failed")
    # Scoring and reports.
    t_report = time.perf_counter()
    collected = collect_all(context, checkpoints)
    component_cv, ensemble_cv, scen_primaries = build_cv_results(
        context, collected, config_sha=config_sha, fingerprint=fingerprint
    )
    pair_specs = all_required_and_descriptive_pairs(config)
    bootstrap_result = build_bootstrap_and_pairs(
        context, collected, config_sha=config_sha, fingerprint=fingerprint,
        extra_pairs=[(p["candidate"], p["comparator"]) for p in pair_specs],
    )
    if int(bootstrap_result["valid_replicates"]) != 2000 or int(bootstrap_result["skipped_degenerate_replicates"]) != 0:
        raise M22ExperimentError("M22 bootstrap did not complete 2000/2000 valid replicates")
    matched, paired = build_matched_and_paired_reports(
        context, config, collected, scen_primaries, bootstrap_result,
        config_sha=config_sha, fingerprint=fingerprint,
    )
    robustness, tox_robust, schedule = build_robustness_reports(
        context, collected, scen_primaries, config_sha=config_sha, fingerprint=fingerprint
    )
    clinical, doc_report = build_clinical_domain_and_documentation(
        context, collected, scen_primaries, config_sha=config_sha, fingerprint=fingerprint
    )
    ac_report, margin_report = build_ac_complementarity_and_margin(
        context, collected, config_sha=config_sha, fingerprint=fingerprint
    )
    targeted = build_targeted_pair_results(
        context, collected, clinical, config_sha=config_sha, fingerprint=fingerprint
    )
    feature_manifest = build_feature_manifest(
        context, config, checkpoints, config_sha=config_sha, fingerprint=fingerprint
    )
    diagnostic_reports = build_representation_diagnostics_reports(
        context, config, checkpoints, config_sha=config_sha, fingerprint=fingerprint
    )
    diagnostic_reports = {"feature_manifest": feature_manifest, **diagnostic_reports}
    decision = build_decision_assessment(
        context, config, collected, scen_primaries, matched, doc_report,
        config_sha=config_sha, fingerprint=fingerprint, integrity_ok=integrity_ok,
        integrity_checks={
            "protected_evidence": protected["status"],
            "reference_reconstruction": reference["status"],
            "novelty": novelty["status"],
            "representation_verification": verification["status"],
        },
    )
    candidate_rows = candidate_comparison_rows(
        context, config, component_cv, ensemble_cv, scen_primaries, decision, doc_report,
        config_sha=config_sha, fingerprint=fingerprint,
    )
    report_hashes = write_scientific_reports(
        context, config, config_sha=config_sha, fingerprint=fingerprint,
        payloads={}, matched=matched, paired=paired, decision=decision,
        novel=novelty, reference=reference, info_audit=info_audit,
        support_audit=support_audit, rep_spec=rep_spec, verification=verification,
        component_cv=component_cv, ensemble_cv=ensemble_cv, robustness=robustness,
        tox_robust=tox_robust, schedule=schedule, clinical=clinical,
        doc_report=doc_report, ac_report=ac_report, margin_report=margin_report,
        targeted=targeted, diagnostic_reports=diagnostic_reports,
        candidate_rows=candidate_rows, protected=protected,
    )
    report_build_seconds = float(time.perf_counter() - t_report)
    campaign_seconds = float(time.perf_counter() - campaign_start)
    def _version(dist: str) -> str | None:
        try:
            return str(importlib_metadata.version(dist))
        except Exception:
            return None
    runtime_payload = {
        "schema_version": "m22-runtime-resources-v1",
        "date": REPORT_DATE,
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_version": M22_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "implementation_files_sha256": impl_fp["files"],
        "aggregate_only_no_patient_identifiers": True,
        "execution_status": "COMPLETE",
        "execution_completeness": {"status": "COMPLETE", "complete": True},
        "principal_status": decision["principal_status"],
        "cpu_only": True,
        "gpu_or_cuda_used": False,
        "torch_or_tensorflow_used": False,
        "new_dependencies_installed": False,
        "kaggle_install_dependencies": [],
        "commands": {
            "campaign": ".venv/bin/python scripts/run_m22_campaign.py",
            "focused_tests": ".venv/bin/python -m pytest -q tests/test_m22_*.py",
            "full_regression": ".venv/bin/python -m pytest -q",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": _version("numpy"),
            "pandas": _version("pandas"),
            "scipy": _version("scipy"),
            "xgboost": _version("xgboost-cpu") or _version("xgboost"),
            "platform": platform.platform(),
        },
        "resource_policy": {
            "preferred_peak_rss_gib": 2.0,
            "hard_peak_rss_gib": 10.0,
            "initial_campaign_wall_budget_seconds": budget,
            "thread_environment": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            },
        },
        "timing_seconds": {
            "context_preparation": context_seconds,
            "pre_survival_reference_and_verification": pre_survival_seconds,
            "fold_loop": fold_loop_seconds,
            "scientific_report_build": report_build_seconds,
            "total_campaign_session": campaign_seconds,
            "fold_reported_runtime_sum": float(sum(float(ck["runtime_seconds"]) for ck in checkpoints.values())),
        },
        "first_complete_outer_fold_probe": first_probe,
        "fresh_folds_completed": fresh_folds,
        "cached_folds_reused": cached_folds,
        "peak_rss_kib": _peak_rss_kib(),
        "peak_rss_gib": float(_peak_rss_kib() / (1024.0 ** 2)),
        "budget_seconds": budget,
        "budget_utilized_fraction": float(campaign_seconds / budget),
        "resource_limits_satisfied": bool(_peak_rss_kib() <= 10 * 1024 * 1024 and campaign_seconds <= budget),
        "report_hashes_sha256": report_hashes,
        "protected_evidence_audit_sha256": report_hashes["m22_protected_evidence_audit.json"],
        "no_automatic_promotion_or_next_milestone": True,
    }
    runtime_path = root / "reports/m22_runtime_resources.json"
    runtime_hash = _write_json(runtime_path, runtime_payload)
    # Final progress update.
    final_progress = {
        "execution_status": "COMPLETE",
        "completed_folds": len(keys),
        "total_folds": len(keys),
        "fresh_folds_completed": fresh_folds,
        "cached_folds_reused": cached_folds,
        "elapsed_seconds": campaign_seconds,
        "principal_status": decision["principal_status"],
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
    }
    atomic_write_text(progress_path, json.dumps(final_progress, indent=2, sort_keys=True) + "\n")
    return {
        "execution_status": "COMPLETE",
        "principal_status": decision["principal_status"],
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "starting_checkpoint": M22_STARTING_CHECKPOINT,
        "fresh_folds": fresh_folds,
        "cached_folds": cached_folds,
        "first_probe": first_probe,
        "peak_rss_kib": runtime_payload["peak_rss_kib"],
        "campaign_seconds": campaign_seconds,
        "runtime_report_sha256": runtime_hash,
        "report_hashes": report_hashes,
        "checkpoint_root": str(store.root.relative_to(root)),
        "decision_sha256": report_hashes["m22_decision_assessment.json"],
        "protected_evidence_audit_sha256": report_hashes["m22_protected_evidence_audit.json"],
        "verification_sha256": report_hashes["m22_representation_verification.json"],
    }

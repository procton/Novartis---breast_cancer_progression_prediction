#!/usr/bin/env python3
"""Run M9.2 variance-reduced survival ensemble research (local CPU-first).

Default mode executes the full frozen 15-fold campaign; `--feasibility-fold`
executes the predeclared single fold `(2027,0)` and records measured resource
evidence before scaling to the full campaign.
"""

from __future__ import annotations

import os

# Cap non-XGBoost BLAS/OpenMP threads; XGBoost nthread=2 is fixed in config.
# 3 workers x 2 XGBoost threads = 6 total training threads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import resource
import sys
import time
from pathlib import Path

from novartis_pfs.m9_2.runner import (
    _atomic_write_json,
    _load_fold_artifact,
    _resolve_repo_path,
    load_all_fold_payloads,
    prepare_m9_2_context,
    run_m9_2_all_folds,
    run_m9_2_report_pipeline,
    verify_protected_artifacts,
    verify_stage_a_references,
)


def _usage_snapshot() -> dict[str, float | int]:
    self_u = resource.getrusage(resource.RUSAGE_SELF)
    child_u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "user_seconds_self": float(self_u.ru_utime),
        "system_seconds_self": float(self_u.ru_stime),
        "max_rss_kb_self": int(self_u.ru_maxrss),
        "user_seconds_children": float(child_u.ru_utime),
        "system_seconds_children": float(child_u.ru_stime),
        "max_rss_kb_children": int(child_u.ru_maxrss),
    }


def _collect_fold_metadata_runtime(ctx, folds) -> list[dict]:
    rows = []
    for key in sorted(ctx.contract.expected_folds):
        meta = folds[key]["metadata"]
        rows.append({
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "member_fit_runtime_seconds_sum_recorded": float(meta.get("member_fit_runtime_seconds_sum_this_run", 0.0)),
            "fold_assembly_wall_seconds_recorded": float(meta.get("fold_assembly_wall_seconds_this_run", 0.0)),
            "worker_peak_rss_kb_recorded": int(meta.get("worker_peak_rss_kb_this_process", 0)),
            "members_refit_this_run_recorded": int(meta.get("members_refit_this_run", 0)),
            "members_from_cache_this_run_recorded": int(meta.get("members_from_cache_this_run", 0)),
        })
    return rows


def _run_feasibility(ctx, *, fold_key: tuple[int, int], workers: int) -> dict:
    t0 = time.perf_counter()
    usage_before = _usage_snapshot()
    summaries = run_m9_2_all_folds(
        ctx, keys=[fold_key], workers=int(workers), force_refit_members=True
    )
    wall = time.perf_counter() - t0
    usage_after = _usage_snapshot()
    folded = _load_fold_artifact(ctx, fold_key)
    if folded is None:
        raise SystemExit("M9.2 feasibility fold artifact missing after fold run")
    meta = folded["metadata"]
    measurement = {
        "schema_version": "m9-2-feasibility-fold-measurement-v1",
        "milestone": "M9.2",
        "config_sha256": ctx.config_sha,
        "feasibility_fold": {"repeat_seed": int(fold_key[0]), "outer_fold": int(fold_key[1])},
        "workers_used": int(workers),
        "fold_execution_wall_seconds": float(wall),
        "fold_execution_user_seconds_self_delta": float(usage_after["user_seconds_self"] - usage_before["user_seconds_self"]),
        "fold_execution_system_seconds_self_delta": float(usage_after["system_seconds_self"] - usage_before["system_seconds_self"]),
        "process_peak_rss_kb_after_fold": int(usage_after["max_rss_kb_self"]),
        "fold_task_summaries": summaries,
        "members_refit": int(meta.get("members_refit_this_run", 0)),
        "members_from_cache": int(meta.get("members_from_cache_this_run", 0)),
        "member_fit_runtime_seconds_sum_recorded": float(meta.get("member_fit_runtime_seconds_sum_this_run", 0.0)),
        "fold_assembly_wall_seconds_recorded": float(meta.get("fold_assembly_wall_seconds_this_run", 0.0)),
        "worker_peak_rss_kb_recorded": int(meta.get("worker_peak_rss_kb_this_process", 0)),
        "member_count": int(meta["stress_checks"]["member_count"]),
        "reference_verification_max_diffs": dict(meta["m9_1_reference_stress_verification"]),
        "note": "One frozen outer fold (2027,0) was force-refit member-by-member before scaling to the full 15-fold campaign; member and fold artifacts were persisted and reused by the full campaign.",
    }
    out_path = ctx.artifacts_root / "feasibility_measurement.json"
    _atomic_write_json(out_path, measurement)
    return measurement


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m9_2_variance_reduction.json")
    parser.add_argument("--artifacts-root", default=None)
    parser.add_argument("--workers", type=int, default=1, help="CPU fold workers (1-3; default 1)")
    parser.add_argument("--feasibility-fold", action="store_true", help="Force-refit predeclared feasibility fold and write measurement")
    parser.add_argument("--runtime-report", default="reports/m9_2_runtime_resources.json")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    session_t0 = time.perf_counter()
    ctx = prepare_m9_2_context(
        data_root=args.data_root, config_path=args.config, artifacts_root=args.artifacts_root
    )
    protected = verify_protected_artifacts(ctx)
    stage_a = verify_stage_a_references(ctx)
    if args.feasibility_fold:
        fkey = (
            int(ctx.config["runtime_policy"]["feasibility_fold"]["repeat_seed"]),
            int(ctx.config["runtime_policy"]["feasibility_fold"]["outer_fold"]),
        )
        measurement = _run_feasibility(ctx, fold_key=fkey, workers=1)
        print(json.dumps({
            "status": "PASS",
            "mode": "feasibility_fold",
            "feasibility_fold": measurement["feasibility_fold"],
            "fold_execution_wall_seconds": measurement["fold_execution_wall_seconds"],
            "process_peak_rss_kb_after_fold": measurement["process_peak_rss_kb_after_fold"],
            "worker_peak_rss_kb_recorded": measurement["worker_peak_rss_kb_recorded"],
            "members_refit": measurement["members_refit"],
            "member_fit_runtime_seconds_sum_recorded": measurement["member_fit_runtime_seconds_sum_recorded"],
            "fold_assembly_wall_seconds_recorded": measurement["fold_assembly_wall_seconds_recorded"],
            "measurement_path": str((ctx.artifacts_root / "feasibility_measurement.json").relative_to(ctx.repo_root)),
        }, indent=2, sort_keys=True))
        return 0
    feasibility_path = ctx.artifacts_root / "feasibility_measurement.json"
    if not feasibility_path.is_file():
        raise SystemExit("M9.2 full campaign requires prior feasibility fold measurement; run --feasibility-fold first")
    feasibility_measurement = json.loads(feasibility_path.read_text(encoding="utf-8"))
    if (
        int(feasibility_measurement.get("feasibility_fold", {}).get("repeat_seed", -1)) != int(ctx.config["runtime_policy"]["feasibility_fold"]["repeat_seed"])
        or int(feasibility_measurement.get("feasibility_fold", {}).get("outer_fold", -1)) != int(ctx.config["runtime_policy"]["feasibility_fold"]["outer_fold"])
    ):
        raise SystemExit("M9.2 feasibility measurement does not match configured feasibility fold")
    usage_before_full = _usage_snapshot()
    fold_t0 = time.perf_counter()
    fold_summaries = run_m9_2_all_folds(ctx, workers=int(args.workers), force_refit_members=False)
    fold_wall = time.perf_counter() - fold_t0
    folds = load_all_fold_payloads(ctx)
    payloads, paths = run_m9_2_report_pipeline(
        ctx=ctx, protected_summary=protected, stage_a=stage_a, folds=folds
    )
    session_wall = time.perf_counter() - session_t0
    usage_after = _usage_snapshot()
    fold_runtime_rows = _collect_fold_metadata_runtime(ctx, folds)
    total_member_fit_seconds = float(sum(r["member_fit_runtime_seconds_sum_recorded"] for r in fold_runtime_rows))
    worker_peak_max = max(
        [int(r["worker_peak_rss_kb_recorded"]) for r in fold_runtime_rows]
        + [int(s.get("worker_peak_rss_kb", 0)) for s in fold_summaries]
    )
    runtime_payload = {
        "schema_version": "m9-2-runtime-resources-v1",
        "date": payloads["cv_payload"]["date"],
        "milestone": "M9.2",
        "config_sha256": ctx.config_sha,
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "execution_scope": {
            "local_cpu_only": True,
            "gpu_execution": False,
            "kaggle_execution": False,
            "kaggle_notebook_generated": False,
            "submission_created": False,
            "tabicl_retraining": False,
            "workers_used_full_campaign": int(args.workers),
            "max_parallel_workers_allowed": int(ctx.config["runtime_policy"]["max_parallel_workers"]),
            "xgboost_nthread_fixed": int(ctx.config["runtime_policy"]["xgboost_nthread"]),
            "max_total_compute_threads": int(ctx.config["runtime_policy"]["max_total_compute_threads"]),
            "process_tree_memory_target_gib": float(ctx.config["runtime_policy"]["process_tree_memory_target_gib"]),
            "note": "Local CPU execution with configurable fold-level process parallelism; XGBoost nthread=2 fixed; SciPy/OpenMP/BLAS threads capped to 1 per process by script environment.",
        },
        "feasibility_fold_measurement": feasibility_measurement,
        "full_campaign_session": {
            "wall_seconds": float(session_wall),
            "fold_execution_phase_wall_seconds": float(fold_wall),
            "user_seconds_self": float(usage_after["user_seconds_self"]),
            "system_seconds_self": float(usage_after["system_seconds_self"]),
            "max_rss_kb_self": int(usage_after["max_rss_kb_self"]),
            "user_seconds_children": float(usage_after["user_seconds_children"]),
            "system_seconds_children": float(usage_after["system_seconds_children"]),
            "max_rss_kb_children": int(usage_after["max_rss_kb_children"]),
            "user_seconds_delta_from_script_start": float(usage_after["user_seconds_self"] - usage_before_full["user_seconds_self"]),
            "system_seconds_delta_from_script_start": float(usage_after["system_seconds_self"] - usage_before_full["system_seconds_self"]),
            "fold_summaries": fold_summaries,
            "folds_freshly_fit_this_run": int(sum(1 for s in fold_summaries if not s.get("from_cache"))),
            "folds_reused_from_cache_this_run": int(sum(1 for s in fold_summaries if s.get("from_cache"))),
            "members_refit_total_this_run": int(sum(int(s.get("members_refit_this_run", 0)) for s in fold_summaries)),
            "members_from_cache_total_this_run": int(sum(int(s.get("members_from_cache_this_run", 0)) for s in fold_summaries)),
            "max_worker_peak_rss_kb": int(worker_peak_max),
            "max_worker_peak_rss_mib": float(worker_peak_max / 1024.0),
            "fold_runtime_records": fold_runtime_rows,
            "total_member_fit_runtime_seconds_recorded": total_member_fit_seconds,
            "total_fold_assembly_wall_seconds_recorded": float(sum(r["fold_assembly_wall_seconds_recorded"] for r in fold_runtime_rows)),
            "note": "Runtime report includes feasibility fold plus full campaign measured session and persisted fold/member timings. Re-running from verified caches reuses measured member/fold artifacts; the full campaign session values reflect this invocation.",
        },
        "reference_verification": {
            "protected_artifacts_verified": True,
            "protected_artifact_count": int(protected["protected_artifact_count"]),
            "stage_a_reference_status": stage_a["status"],
            "m9_1_fold_stress_reference_max_abs_diff": max(
                float(folds[k]["metadata"]["m9_1_reference_stress_verification"]["frozen_robustness_m9_1_report_max_abs_diff"])
                for k in ctx.contract.expected_folds
            ),
            "m9_1_fold_schedule_reference_max_abs_diff": max(
                float(folds[k]["metadata"]["m9_1_reference_stress_verification"]["schedule_m9_1_report_max_abs_diff"])
                for k in ctx.contract.expected_folds
            ),
        },
        "candidate_assessment_decision": payloads["assessment_payload"]["decision"],
    }
    runtime_path = Path(args.runtime_report)
    if not runtime_path.is_absolute():
        runtime_path = repo_root / runtime_path
    _atomic_write_json(runtime_path, runtime_payload)
    summary = {
        "status": "PASS",
        "session_wall_seconds": float(session_wall),
        "fold_execution_phase_wall_seconds": float(fold_wall),
        "max_rss_kb_self": int(usage_after["max_rss_kb_self"]),
        "max_worker_peak_rss_kb": int(worker_peak_max),
        "max_worker_peak_rss_mib": float(worker_peak_max / 1024.0),
        "workers_used": int(args.workers),
        "decision": payloads["assessment_payload"]["decision"]["status"],
        "recommended_candidates": payloads["assessment_payload"]["recommended_candidates_for_architect_review"],
        "report_paths": paths,
        "runtime_report": str(runtime_path.relative_to(repo_root)) if runtime_path.is_relative_to(repo_root) else str(runtime_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

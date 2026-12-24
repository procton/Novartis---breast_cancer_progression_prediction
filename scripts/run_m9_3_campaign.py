#!/usr/bin/env python3
"""Run M9.3 complementary native survival research in isolated local CPU env.

`--feasibility-fold` force-refits the predeclared fold (2027,0) for measured
resource feasibility before scaling; default mode runs the full 15-fold campaign.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import resource
import time
from pathlib import Path

from novartis_pfs.m9_3.runner import (
    _atomic_write_json,
    _load_fold_artifact,
    _resolve_repo_path,
    load_all_m93_folds,
    prepare_m9_3_context,
    run_m9_3_fold,
    run_m9_3_report_pipeline,
    verify_environment_and_adapters,
    verify_protected_artifacts,
    verify_stage_a_references,
)


def _usage() -> dict[str, float | int]:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "user_seconds_self": float(s.ru_utime),
        "system_seconds_self": float(s.ru_stime),
        "max_rss_kb_self": int(s.ru_maxrss),
        "user_seconds_children": float(c.ru_utime),
        "system_seconds_children": float(c.ru_stime),
        "max_rss_kb_children": int(c.ru_maxrss),
    }


def _fold_metadata_runtime(ctx, folds) -> list[dict]:
    rows = []
    for key in sorted(ctx.contract.expected_folds):
        meta = folds[key]["metadata"]
        rows.append({
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "fold_assembly_wall_seconds_recorded": float(meta.get("fold_assembly_wall_seconds_this_run", 0.0)),
            "worker_runtime_measurements_recorded": dict(meta.get("worker_runtime_measurements_this_run", {})),
            "component_adapter_call_seconds": {
                cid: float(d.get("adapter_call_seconds", 0.0))
                for cid, d in meta.get("component_details", {}).items()
            },
            "component_worker_peak_rss_kb": {
                cid: int(d.get("worker_peak_rss_kb", 0))
                for cid, d in meta.get("component_details", {}).items()
            },
        })
    return rows


def _summarize_fold_result(res: dict) -> dict:
    meta = res["metadata"]
    return {
        "from_cache": bool(res.get("from_cache", False)),
        "fold_wall_seconds": float(res.get("fold_wall_seconds_this_run", 0.0)),
        "candidate_fit_seconds_sum": float(res.get("candidate_fit_seconds_this_run", 0.0)),
        "worker_runtime": dict(res.get("worker_runtime_this_run", {})),
        "fold_assembly_wall_seconds_recorded": float(meta.get("fold_assembly_wall_seconds_this_run", 0.0)),
        "component_adapter_call_seconds": {
            cid: float(d.get("adapter_call_seconds", 0.0))
            for cid, d in meta.get("component_details", {}).items()
        },
        "component_worker_peak_rss_kb": {
            cid: int(d.get("worker_peak_rss_kb", 0))
            for cid, d in meta.get("component_details", {}).items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m9_3_complementary_survival.json")
    parser.add_argument("--artifacts-root", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--feasibility-fold", action="store_true")
    parser.add_argument("--runtime-report", default="reports/m9_3_runtime_resources.json")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    session_t0 = time.perf_counter()
    ctx = prepare_m9_3_context(
        data_root=args.data_root, config_path=args.config, artifacts_root=args.artifacts_root
    )
    max_workers = int(ctx.config["runtime_policy"]["max_parallel_workers"])
    if not (1 <= int(args.workers) <= max_workers):
        raise SystemExit(f"M9.3 workers must be 1 (config max {max_workers}; bounded by fixed 4-thread model configs)")
    protected = verify_protected_artifacts(ctx)
    env_result = verify_environment_and_adapters(ctx)
    stage_a = verify_stage_a_references(ctx)
    if args.feasibility_fold:
        key = (
            int(ctx.config["runtime_policy"]["feasibility_fold"]["repeat_seed"]),
            int(ctx.config["runtime_policy"]["feasibility_fold"]["outer_fold"]),
        )
        u0 = _usage()
        t0 = time.perf_counter()
        res = run_m9_3_fold(ctx, key, force_refit_candidates=True)
        wall = time.perf_counter() - t0
        u1 = _usage()
        folded = _load_fold_artifact(ctx, key)
        if folded is None:
            raise SystemExit("M9.3 feasibility fold artifact missing after run")
        measurement = {
            "schema_version": "m9-3-feasibility-fold-measurement-v1",
            "milestone": "M9.3",
            "config_sha256": ctx.config_sha,
            "feasibility_fold": {"repeat_seed": key[0], "outer_fold": key[1]},
            "adapter_verification_status": env_result["report_payload"]["status"],
            "stage_a_reference_verification_status": stage_a["status"],
            "fold_execution_wall_seconds": float(wall),
            "fold_execution_user_seconds_self_delta": float(u1["user_seconds_self"] - u0["user_seconds_self"]),
            "fold_execution_system_seconds_self_delta": float(u1["system_seconds_self"] - u0["system_seconds_self"]),
            "process_peak_rss_kb_after_fold": int(u1["max_rss_kb_self"]),
            "fold_result_summary": _summarize_fold_result(res),
            "candidate_count": 8,
            "candidates_refit": 8,
            "reference_verification": dict(folded["metadata"]["reference_verification"]),
            "stress_checks": dict(folded["metadata"]["stress_checks"]),
            "note": "Predeclared folded (2027,0) was force-refitted for all eight accepted M8B CPU candidates before scaling to the complete 15-fold campaign; candidate/fold artifacts were persisted and reused.",
        }
        out = ctx.artifacts_root / "feasibility_measurement.json"
        _atomic_write_json(out, measurement)
        print(json.dumps({
            "status": "PASS",
            "mode": "feasibility_fold",
            "feasibility_fold": measurement["feasibility_fold"],
            "fold_execution_wall_seconds": wall,
            "process_peak_rss_kb_after_fold": u1["max_rss_kb_self"],
            "worker_peak_rss_kb": res["metadata"]["worker_runtime_measurements_this_run"].get("worker_peak_rss_kb", 0),
            "worker_call_wall_seconds": res["metadata"]["worker_runtime_measurements_this_run"].get("worker_call_wall_seconds", 0.0),
            "component_adapter_call_seconds": _summarize_fold_result(res)["component_adapter_call_seconds"],
            "probe_wall_seconds": env_result["probe_wall_seconds"],
            "measurement_path": str(out.relative_to(ctx.repo_root)),
        }, indent=2, sort_keys=True))
        return 0
    feasibility_path = ctx.artifacts_root / "feasibility_measurement.json"
    if not feasibility_path.is_file():
        raise SystemExit("M9.3 full campaign requires prior feasibility fold measurement; run --feasibility-fold first")
    feasibility = json.loads(feasibility_path.read_text(encoding="utf-8"))
    if feasibility.get("feasibility_fold") != ctx.config["runtime_policy"]["feasibility_fold"]:
        raise SystemExit("M9.3 feasibility measurement fold mismatch")
    fold_summaries = []
    fold_t0 = time.perf_counter()
    for key in sorted(ctx.contract.expected_folds):
        t0 = time.perf_counter()
        res = run_m9_3_fold(ctx, key)
        fold_summaries.append({
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "fold_wall_seconds_this_run": float(time.perf_counter() - t0),
            **_summarize_fold_result(res),
        })
    fold_phase_wall = time.perf_counter() - fold_t0
    folds = load_all_m93_folds(ctx)
    payloads, paths = run_m9_3_report_pipeline(
        ctx=ctx, protected_summary=protected, env_result=env_result, stage_a=stage_a, folds=folds
    )
    session_wall = time.perf_counter() - session_t0
    usage = _usage()
    fold_runtime_rows = _fold_metadata_runtime(ctx, folds)
    runtime_payload = {
        "schema_version": "m9-3-runtime-resources-v1",
        "date": payloads["cv_payload"]["date"],
        "milestone": "M9.3",
        "config_sha256": ctx.config_sha,
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "execution_scope": {
            "local_isolated_cpu_only": True,
            "isolated_venv_python": ctx.config["runtime_policy"]["isolated_venv_python"],
            "gpu_execution": False,
            "kaggle_execution": False,
            "kaggle_notebook_generated": False,
            "submission_created": False,
            "tabicl_retraining": False,
            "workers_used_full_campaign": int(args.workers),
            "max_parallel_workers_allowed": max_workers,
            "model_thread_count_fixed": int(ctx.config["runtime_policy"]["model_thread_count_fixed"]),
            "max_total_compute_threads": int(ctx.config["runtime_policy"]["max_total_compute_threads"]),
            "process_tree_memory_target_gib": float(ctx.config["runtime_policy"]["process_tree_memory_target_gib"]),
            "parallelism_note": "Bounded sequential fold worker parallelism: accepted model configs fix thread_count/n_jobs=4, so one isolated worker process is used to keep total training computation threads within <=6.",
        },
        "adapter_probe_seconds": float(env_result["probe_wall_seconds"]),
        "feasibility_fold_measurement": feasibility,
        "full_campaign_session": {
            "wall_seconds": float(session_wall),
            "fold_execution_phase_wall_seconds": float(fold_phase_wall),
            "user_seconds_self": float(usage["user_seconds_self"]),
            "system_seconds_self": float(usage["system_seconds_self"]),
            "max_rss_kb_self": int(usage["max_rss_kb_self"]),
            "user_seconds_children": float(usage["user_seconds_children"]),
            "system_seconds_children": float(usage["system_seconds_children"]),
            "max_rss_kb_children": int(usage["max_rss_kb_children"]),
            "fold_summaries": fold_summaries,
            "folds_freshly_fit_this_run": int(sum(1 for s in fold_summaries if not s.get("from_cache", False))),
            "folds_reused_from_cache_this_run": int(sum(1 for s in fold_summaries if s.get("from_cache", False))),
            "total_candidate_adapter_call_seconds_recorded": float(sum(
                sum(v.values()) for v in (
                    r["component_adapter_call_seconds"] for r in fold_runtime_rows
                )
            )),
            "max_component_worker_peak_rss_kb": int(max(
                max(r["component_worker_peak_rss_kb"].values(), default=0) for r in fold_runtime_rows
            )),
            "fold_runtime_records": fold_runtime_rows,
            "note": "Feasibility fold was measured in a prior invocation and reused by the full campaign. Full campaign session values include all folds and deterministic report generation.",
        },
        "reference_verification": {
            "protected_artifacts_verified": True,
            "protected_artifact_count": int(protected["protected_artifact_count"]),
            "adapter_verification_status": env_result["report_payload"]["status"],
            "stage_a_reference_verification_status": stage_a["status"],
            "m9_2_reference_fold_score_max_abs_diff": max(
                float(folds[k]["metadata"]["reference_verification"]["reference_fold_score_max_abs_diff_vs_m9_2"])
                for k in ctx.contract.expected_folds
            ),
            "m9_1_w10_reconstruction_max_abs_diff": max(
                float(folds[k]["metadata"]["reference_verification"]["w10_component_reconstruction_max_abs_diff"])
                for k in ctx.contract.expected_folds
            ),
        },
        "candidate_assessment_decision": payloads["assessment_payload"]["decision"],
    }
    runtime_path = Path(args.runtime_report)
    if not runtime_path.is_absolute():
        runtime_path = repo_root / runtime_path
    _atomic_write_json(runtime_path, runtime_payload)
    print(json.dumps({
        "status": "PASS",
        "session_wall_seconds": session_wall,
        "fold_execution_phase_wall_seconds": fold_phase_wall,
        "max_rss_kb_self": usage["max_rss_kb_self"],
        "max_rss_kb_children": usage["max_rss_kb_children"],
        "folds_freshly_fit_this_run": runtime_payload["full_campaign_session"]["folds_freshly_fit_this_run"],
        "folds_reused_from_cache_this_run": runtime_payload["full_campaign_session"]["folds_reused_from_cache_this_run"],
        "decision": payloads["assessment_payload"]["decision"]["status"],
        "recommended_candidates": payloads["assessment_payload"]["recommended_candidates_for_architect_review"],
        "report_paths": paths,
        "runtime_report": str(runtime_path.relative_to(repo_root)) if runtime_path.is_relative_to(repo_root) else str(runtime_path),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

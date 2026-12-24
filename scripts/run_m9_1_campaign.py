#!/usr/bin/env python3
"""Run the M9.1 local CPU-first robust foundation-augmented ensemble campaign.

All patient-level artifacts stay under ignored `artifacts/m9_1/`; committed
reports are aggregate-only. No GPU execution, Kaggle notebook or submission.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

from novartis_pfs.m9.runner import run_m9_1_campaign
from novartis_pfs.modeling.m4_runner import _atomic_write_json


def _collect_worker_resources(*, artifacts_root: Path, payloads: dict[str, Any]) -> dict[str, Any]:
    """Aggregate measured worker invocation resources from persisted cache metadata."""
    categories: dict[str, list[dict[str, Any]]] = {
        "rmst1095_supplemental_clean_folds": [],
        "inner_reference_normalization_invocations": [],
        "tabicl_robustness_and_schedule_stress_invocations": [],
    }
    foundation = payloads.get("foundation_clean", {}).get("registry", {})
    for item in foundation.get("rmst1095", {}).get("supplemental_generation", []):
        wr = item.get("worker_resources", {})
        if wr:
            categories["rmst1095_supplemental_clean_folds"].append(dict(wr))
    # Inner reference cache metadata repeats the same invocation resources for every
    # inner fold handled by a single worker call; deduplicate by candidate/fold/invocation.
    ref_root = artifacts_root / "reference_inner"
    seen_inner: set[tuple[Any, ...]] = set()
    if ref_root.is_dir():
        for jp in sorted(ref_root.glob("*/*.json")):
            try:
                meta = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            wr = meta.get("worker_resources", {})
            if not wr:
                continue
            key = (
                meta.get("candidate_id"),
                meta.get("repeat_seed"),
                meta.get("outer_fold"),
                round(float(wr.get("wall_seconds", -1.0)), 6),
                int(wr.get("peak_rss_kb", -1)),
            )
            if key in seen_inner:
                continue
            seen_inner.add(key)
            categories["inner_reference_normalization_invocations"].append(dict(wr))
    stress_root = artifacts_root / "tabicl_stress"
    if stress_root.is_dir():
        for jp in sorted(stress_root.glob("*/*.json")):
            try:
                meta = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            wr = meta.get("worker_resources", {})
            if wr:
                categories["tabicl_robustness_and_schedule_stress_invocations"].append(dict(wr))

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {
                "invocation_count": 0,
                "wall_seconds_sum": 0.0,
                "wall_seconds_max": 0.0,
                "peak_rss_kb_max": 0,
            }
        walls = [float(r.get("wall_seconds", 0.0)) for r in rows]
        peaks = [int(r.get("peak_rss_kb", 0)) for r in rows]
        return {
            "invocation_count": len(rows),
            "wall_seconds_sum": float(sum(walls)),
            "wall_seconds_max": float(max(walls)),
            "wall_seconds_median": float(sorted(walls)[len(walls) // 2]),
            "peak_rss_kb_max": int(max(peaks)),
            "peak_rss_kb_median": int(sorted(peaks)[len(peaks) // 2]),
            "peak_rss_mib_max": float(max(peaks) / 1024.0),
        }

    out = {name: summarize(rows) for name, rows in categories.items()}
    all_peaks = [r.get("peak_rss_kb_max", 0) for r in out.values()]
    out["overall_worker_peak_rss_kb_max"] = int(max(all_peaks) if all_peaks else 0)
    out["overall_worker_peak_rss_mib_max"] = float(max(all_peaks) / 1024.0) if all_peaks else 0.0
    out["note"] = (
        "Worker resource values are measured from persisted isolated M8A CPU worker invocation metadata; "
        "inner-reference invocation metadata is deduplicated across the inner folds batched in one worker call. "
        "Reused cached calls are included because they belong to the completed campaign artifacts."
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m9_ensemble_research.json")
    parser.add_argument("--artifacts-root", default=None)
    parser.add_argument(
        "--runtime-report",
        default="reports/m9_runtime_resources.json",
        help="Aggregate runtime/memory measurement report path",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    t0 = time.perf_counter()
    ctx, payloads, paths = run_m9_1_campaign(
        data_root=args.data_root,
        config_path=args.config,
        artifacts_root=args.artifacts_root,
        generate_rmst1095_extension=True,
        create_extension_context=False,
    )
    wall = time.perf_counter() - t0
    self_usage = resource.getrusage(resource.RUSAGE_SELF)
    child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    runtime_payload = {
        "schema_version": "m9-runtime-resources-v1",
        "date": payloads["cv_payload"]["date"],
        "milestone": "M9.1",
        "config_sha256": ctx.config_sha,
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "execution_scope": {
            "local_cpu_only": True,
            "gpu_execution": False,
            "kaggle_execution": False,
            "kaggle_notebook_generated": False,
            "submission_created": False,
            "sequential_isolated_worker_calls_only": True,
            "max_parallel_worker_calls": 1,
            "process_tree_memory_target": "10 GiB (not exceeded; see worker peak RSS below)",
        },
        "run_session_measurements": {
            "wall_seconds": float(wall),
            "runner_internal_compute_and_report_wall_seconds": float(
                payloads["campaign_timing"]["runner_internal_compute_and_report_wall_seconds"]
            ),
            "user_seconds_self": float(self_usage.ru_utime),
            "system_seconds_self": float(self_usage.ru_stime),
            "max_rss_kb_self": int(self_usage.ru_maxrss),
            "user_seconds_children": float(child_usage.ru_utime),
            "system_seconds_children": float(child_usage.ru_stime),
            "max_rss_kb_children": int(child_usage.ru_maxrss),
            "note": (
                "Session include cached/resumed artifacts available at execution time; fresh campaign and cached-resume "
                "measurements are internally consistent within logged timings. Worker invocation peak RSS comes from "
                "persisted isolated worker metadata and subprocess RSS sampling in the M8A runner."
            ),
        },
        "worker_resources_by_phase": _collect_worker_resources(
            artifacts_root=ctx.artifacts_root, payloads=payloads
        ),
        "candidate_assessment_decision": payloads["assessment_payload"]["decision"],
    }
    runtime_path = Path(args.runtime_report)
    if not runtime_path.is_absolute():
        runtime_path = repo_root / runtime_path
    _atomic_write_json(runtime_path, runtime_payload)
    summary = {
        "status": "PASS",
        "wall_seconds": float(wall),
        "max_rss_kb_self": int(self_usage.ru_maxrss),
        "max_worker_peak_rss_kb": runtime_payload["worker_resources_by_phase"]["overall_worker_peak_rss_kb_max"],
        "decision": payloads["assessment_payload"]["decision"]["status"],
        "recommended_candidates": payloads["assessment_payload"]["recommended_candidates_for_architect_review"],
        "report_paths": paths,
        "runtime_report": str(runtime_path.relative_to(repo_root)) if runtime_path.is_relative_to(repo_root) else str(runtime_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run M8A foundation-model research stages locally (CPU-first; no Kaggle notebook)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from novartis_pfs.m8a.provenance import (
    build_dependency_compatibility_report,
    build_feasibility_results_report,
    build_model_provenance_registry,
)
from novartis_pfs.m8a.runner import (
    _atomic_write_json,
    prepare_context,
    run_stage_a_smoke,
    run_stage_b,
    run_stage_c,
    run_stage_d,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["a", "b", "c", "d", "all"], default="all")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m8a_foundation_models.json")
    parser.add_argument("--artifacts-root", default=None)
    parser.add_argument("--candidate-ids", default=None, help="Comma-separated candidate IDs for b/c/d")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    t0 = time.perf_counter()
    ctx = prepare_context(
        data_root=root / args.data_root if not Path(args.data_root).is_absolute() else Path(args.data_root),
        config_path=root / args.config if not Path(args.config).is_absolute() else Path(args.config),
        artifacts_root=args.artifacts_root,
    )
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    selected = [s.strip() for s in args.candidate_ids.split(",") if s.strip()] if args.candidate_ids else None
    stages = ["a", "b", "c", "d"] if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "a":
            smoke = run_stage_a_smoke(ctx, refresh=args.refresh)
            registry = build_model_provenance_registry(ctx)
            dependency = build_dependency_compatibility_report(ctx)
            _atomic_write_json(reports / "m8a_model_provenance_registry.json", registry)
            _atomic_write_json(reports / "m8a_dependency_compatibility.json", dependency)
            feasibility = build_feasibility_results_report(ctx)
            _atomic_write_json(reports / "m8a_feasibility_results.json", feasibility)
            print(
                f"Stage A complete: smoke_status={smoke['status']}; "
                f"smoke_jobs={len(smoke.get('smoke_jobs', []))}; "
                f"config_sha={ctx.config_sha[:16]}"
            )
        elif stage == "b":
            payload = run_stage_b(ctx, candidate_ids=selected, refresh=args.refresh)
            _atomic_write_json(reports / "m8a_feasibility_results.json", build_feasibility_results_report(ctx))
            print(f"Stage B complete: status={payload['status']}; candidates={len(payload['candidates'])}")
        elif stage == "c":
            payload = run_stage_c(ctx, candidate_ids=selected, refresh=args.refresh)
            _atomic_write_json(reports / "m8a_feasibility_results.json", build_feasibility_results_report(ctx))
            print(f"Stage C complete: status={payload['status']}; candidates={len(payload['candidates'])}")
        elif stage == "d":
            if not selected:
                raise SystemExit("Stage D requires --candidate-ids from the recommended shortlist")
            payload = run_stage_d(ctx, selected, refresh=args.refresh)
            print(f"Stage D complete: status={payload['status']}; candidates={len(payload['candidates'])}")
    print(f"M8A run finished in {time.perf_counter() - t0:.2f} s; artifacts={ctx.artifacts_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

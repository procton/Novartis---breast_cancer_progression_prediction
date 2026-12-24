#!/usr/bin/env python3
"""Run the M8C.3 uncertainty-aware survival ranking campaign locally (CPU-first)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from novartis_pfs.modeling.m4_runner import _atomic_write_json, _canonical_json  # noqa: E402
from novartis_pfs.modeling.m8c3_runner import (  # noqa: E402
    M8C3_RUNNER_VERSION,
    _library_versions_m8c3,
    _prepare_m8c3_context,
    _sha256_text,
    assemble_m8c3_final_reports,
    build_stage_b_payload_m8c3,
    evaluate_optional_mlp_activation,
    load_m8c3_config,
    load_m8c3_references,
    run_m8c3_fold_fitting,
    run_stage_a_verification_m8c3,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m8c3_uncertainty_aware_ranking.json")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--artifacts-root", default=None)
    parser.add_argument("--stage", choices=["all", "stage_b", "stage_c"], default="all")
    parser.add_argument("--observed-fresh-wall-seconds", type=float, default=None)
    parser.add_argument("--observed-fresh-max-rss-kib", type=int, default=None)
    parser.add_argument("--observed-fresh-user-seconds", type=float, default=None)
    parser.add_argument("--observed-fresh-system-seconds", type=float, default=None)
    parser.add_argument("--test-summary", default="See docs/STATUS.md for current local test results.")
    args = parser.parse_args()
    process_start = time.perf_counter()

    config, config_sha, specs = load_m8c3_config(args.config)
    context = _prepare_m8c3_context(
        data_root=Path(args.data_root) if Path(args.data_root).is_absolute() else REPO_ROOT / args.data_root,
        config=config,
    )
    reports_dir = Path(args.reports_dir) if Path(args.reports_dir).is_absolute() else REPO_ROOT / args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_root = Path(args.artifacts_root) if args.artifacts_root else REPO_ROOT / config["local_artifacts_root"]
    if not artifacts_root.is_absolute():
        artifacts_root = REPO_ROOT / artifacts_root

    library_versions = _library_versions_m8c3()
    stage_a = run_stage_a_verification_m8c3()
    refs, ref_provenance = load_m8c3_references(config=config, context=context)
    fingerprint_payload = {
        "config_sha256": config_sha,
        "m3_manifest_sha256": context["contract"].m3_manifest_sha256,
        "m3_configuration_sha256": context["contract"].configuration_file_sha256,
        "m7_reference_experiment_fingerprint": config["m7_reference"]["experiment_fingerprint"],
        "m8c_clinical_reference_config_sha256": config["m8c_clinical_pseudo_domain_reference"]["config_sha256"],
        "library_versions": library_versions,
        "m8c3_runner_version": M8C3_RUNNER_VERSION,
    }
    experiment_fingerprint = _sha256_text(_canonical_json(fingerprint_payload))
    print("M8C.3 config_sha256", config_sha)
    print("M8C.3 experiment_fingerprint", experiment_fingerprint)
    print("Stage A verification status:", stage_a["status"])
    print(
        "Reference verification PASS; K03 clean primary",
        ref_provenance["reference_metrics_verified"]["REF_K03_THREE_FAMILY_ENSEMBLE"]["clean_primary"],
        "M7 rank primary",
        ref_provenance["reference_metrics_verified"]["REF_M7_RANK_TRANSFER_CLEAN"]["clean_primary"],
    )

    stage_b_fit = run_m8c3_fold_fitting(
        config=config,
        context=context,
        specs=specs,
        stage="stage_b",
        store_root=artifacts_root,
        experiment_fingerprint=experiment_fingerprint,
        config_sha=config_sha,
    )
    observed_stage_b = {cid: dict(refs[cid]) for cid in refs}
    for cid, cp in stage_b_fit["checkpoints"].items():
        observed_stage_b[cid] = dict(cp)
    stage_b_payload = build_stage_b_payload_m8c3(
        config=config,
        specs=specs,
        context=context,
        checkpoints=observed_stage_b,
        failures=stage_b_fit["failures"],
        stage_a_verification=stage_a,
        reference_provenance=ref_provenance,
        config_sha=config_sha,
        experiment_fingerprint=experiment_fingerprint,
    )
    _atomic_write_json(reports_dir / "m8c3_stage_b_screening.json", stage_b_payload)
    print(
        "Stage B complete; proceed_to_stage_c=",
        stage_b_payload["proceed_to_stage_c"],
        "qualifying_weighted_candidates=",
        stage_b_payload["qualifying_weighted_candidates"],
    )
    print(
        "Stage B deltas vs K03:",
        {
            cid: round(r.get("delta_vs_k03_same_fold", float("nan")), 6)
            for cid, r in stage_b_payload["candidate_results"].items()
        },
    )
    matched_b = stage_b_payload["matched_weighted_vs_uniform_comparisons"]
    print(
        "Stage B matched clean/timing deltas:",
        {
            w: (
                round(rec.get("clean_delta", float("nan")), 6),
                round(rec.get("timing_stress_mean_delta", float("nan")), 6),
                rec.get("qualifies"),
            )
            for w, rec in matched_b.items()
        },
    )
    mlp_activation = evaluate_optional_mlp_activation(config=config, stage_b_payload=stage_b_payload)
    print("Optional Family C MLP status:", mlp_activation["status"])
    if args.stage == "stage_b":
        return 0
    if not stage_b_payload["proceed_to_stage_c"]:
        print("Stage B did not meet predeclared progression rule; stopping without Stage C per protocol.")
        return 2

    stage_c_fit = run_m8c3_fold_fitting(
        config=config,
        context=context,
        specs=specs,
        stage="stage_c",
        store_root=artifacts_root,
        experiment_fingerprint=experiment_fingerprint,
        config_sha=config_sha,
    )
    observed_fresh = None
    if args.observed_fresh_wall_seconds is not None:
        observed_fresh = {
            "wall_seconds": args.observed_fresh_wall_seconds,
            "max_rss_kib": args.observed_fresh_max_rss_kib,
            "user_seconds": args.observed_fresh_user_seconds,
            "system_seconds": args.observed_fresh_system_seconds,
            "note": "Observed from the initial fresh full local CPU campaign run (/usr/bin/time -v) before cached-checkpoint report regeneration.",
        }
    result = assemble_m8c3_final_reports(
        config=config,
        config_sha=config_sha,
        specs=specs,
        context=context,
        refs=refs,
        reference_provenance=ref_provenance,
        stage_a_verification=stage_a,
        stage_b_payload=stage_b_payload,
        stage_c_fit=stage_c_fit,
        reports_dir=reports_dir,
        experiment_fingerprint=experiment_fingerprint,
        library_versions=library_versions,
        process_start=process_start,
        observed_fresh_run=observed_fresh,
        test_summary=args.test_summary,
        write_reports=True,
    )
    print("M8C.3 complete; candidates:", len(result["complete_ids"]))
    for row in sorted(
        result["comparison_rows"],
        key=lambda r: -float(r["clean_primary_mean_outer_fold_c_index"] or -1),
    )[:8]:
        print(
            " ",
            row["candidate_id"],
            f"clean={row['clean_primary_mean_outer_fold_c_index']:.12f}",
            f"delta_k03={row.get('delta_vs_k03_clean_primary')}",
            f"mean_timing={row.get('mean_timing_stress_c_index')}",
        )
    print("Reports written to", reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

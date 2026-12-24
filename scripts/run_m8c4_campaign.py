#!/usr/bin/env python3
"""Run the M8C.4 temporal feature harmonization campaign locally (CPU-first)."""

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
from novartis_pfs.modeling.m8c4_runner import (  # noqa: E402
    M8C4_RUNNER_VERSION,
    _build_representation_cache,
    _library_versions_m8c4,
    _prepare_m8c4_context,
    _sha256_text,
    assemble_m8c4_final_reports,
    build_m8c4_feature_manifest,
    build_schedule_coverage_diagnostics,
    build_stage_b_payload_m8c4,
    build_temporal_coverage_audit,
    load_m8c4_config,
    run_m8c4_fold_fitting,
    run_stage_a_verification_m8c4,
    verify_b_reference_parity,
)
from novartis_pfs.modeling.m8c_runner import _load_and_verify_reference_checkpoints  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m8c4_temporal_harmonization.json")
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

    config, config_sha, specs = load_m8c4_config(args.config)
    context = _prepare_m8c4_context(
        data_root=Path(args.data_root) if Path(args.data_root).is_absolute() else REPO_ROOT / args.data_root,
        config=config,
    )
    reports_dir = Path(args.reports_dir) if Path(args.reports_dir).is_absolute() else REPO_ROOT / args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_root = Path(args.artifacts_root) if args.artifacts_root else REPO_ROOT / config["local_artifacts_root"]
    if not artifacts_root.is_absolute():
        artifacts_root = REPO_ROOT / artifacts_root

    representation_cache = _build_representation_cache(config=config, context=context)
    coverage_payload = build_temporal_coverage_audit(
        config=config, context=context, representation_cache=representation_cache
    )
    feature_manifest_payload = build_m8c4_feature_manifest(
        config=config, context=context, representation_cache=representation_cache
    )
    schedule_coverage = build_schedule_coverage_diagnostics(
        config=config, context=context, representation_cache=representation_cache
    )
    _atomic_write_json(reports_dir / "m8c4_temporal_coverage.json", coverage_payload)
    _atomic_write_json(reports_dir / "m8c4_feature_manifest.json", feature_manifest_payload)

    library_versions = _library_versions_m8c4()
    stage_a = run_stage_a_verification_m8c4(
        config=config, context=context, representation_cache=representation_cache
    )
    refs, ref_provenance = _load_and_verify_reference_checkpoints(config=config, context=context)
    if set(refs) != {"REF_K01_ECOG_FIXED", "REF_K02_AFT_XGB_ECOG_FIXED", "REF_K03_THREE_FAMILY_ENSEMBLE"}:
        raise RuntimeError(f"Unexpected M8C.4 reference set: {sorted(refs)}")
    fingerprint_payload = {
        "config_sha256": config_sha,
        "m3_manifest_sha256": context["contract"].m3_manifest_sha256,
        "m3_configuration_sha256": context["contract"].configuration_file_sha256,
        "m7_reference_experiment_fingerprint": config["m7_reference"]["experiment_fingerprint"],
        "m8c_clinical_reference_config_sha256": config["m8c_clinical_pseudo_domain_reference"]["config_sha256"],
        "library_versions": library_versions,
        "m8c4_runner_version": M8C4_RUNNER_VERSION,
    }
    experiment_fingerprint = _sha256_text(_canonical_json(fingerprint_payload))
    print("M8C.4 config_sha256", config_sha)
    print("M8C.4 experiment_fingerprint", experiment_fingerprint)
    print("Representations:", {k: v.X.shape[1] for k, v in representation_cache.items()})
    print("Stage A verification status:", stage_a["status"])
    print(
        "Reference verification PASS; K01/K02/K03 clean primaries:",
        ref_provenance["reference_metrics_verified"]["REF_K01_ECOG_FIXED"]["clean_primary"],
        ref_provenance["reference_metrics_verified"]["REF_K02_AFT_XGB_ECOG_FIXED"]["clean_primary"],
        ref_provenance["reference_metrics_verified"]["REF_K03_THREE_FAMILY_ENSEMBLE"]["clean_primary"],
    )

    stage_b_fit = run_m8c4_fold_fitting(
        config=config,
        context=context,
        specs=specs,
        representation_cache=representation_cache,
        stage="stage_b",
        store_root=artifacts_root,
        experiment_fingerprint=experiment_fingerprint,
        config_sha=config_sha,
    )
    observed_stage_b = {cid: dict(refs[cid]) for cid in refs}
    for cid, cp in stage_b_fit["checkpoints"].items():
        observed_stage_b[cid] = dict(cp)
    stage_b_keys = sorted(k for k in context["contract"].expected_folds if k[0] == 2027)
    parity_b = verify_b_reference_parity(
        config=config,
        specs=specs,
        context=context,
        checkpoints=observed_stage_b,
        refs=refs,
        keys=stage_b_keys,
    )
    stage_b_payload = build_stage_b_payload_m8c4(
        config=config,
        specs=specs,
        context=context,
        checkpoints=observed_stage_b,
        failures=stage_b_fit["failures"],
        stage_a_verification=stage_a,
        reference_provenance=ref_provenance,
        representation_parity=parity_b,
        config_sha=config_sha,
        experiment_fingerprint=experiment_fingerprint,
    )
    _atomic_write_json(reports_dir / "m8c4_stage_b_screening.json", stage_b_payload)
    print(
        "Stage B complete; proceed_to_stage_c=",
        stage_b_payload["proceed_to_stage_c"],
        "qualifying_matched_pairs=",
        stage_b_payload["qualifying_matched_pairs"],
    )
    print(
        "Stage B matched clean/schedule deltas:",
        {
            pid: (
                round(rec.get("clean_delta_harmonized_minus_legacy", float("nan")), 6),
                round(rec.get("mean_schedule_stress_delta_harmonized_minus_legacy", float("nan")), 6),
                rec.get("qualifies"),
            )
            for pid, rec in stage_b_payload["matched_representation_comparisons"].items()
        },
    )
    if args.stage == "stage_b":
        return 0
    if not stage_b_payload["proceed_to_stage_c"]:
        print("Stage B did not meet locked practical progression rule; stopping without Stage C per protocol.")
        return 2

    stage_c_fit = run_m8c4_fold_fitting(
        config=config,
        context=context,
        specs=specs,
        representation_cache=representation_cache,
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
    result = assemble_m8c4_final_reports(
        config=config,
        config_sha=config_sha,
        specs=specs,
        context=context,
        refs=refs,
        reference_provenance=ref_provenance,
        representation_cache=representation_cache,
        schedule_coverage_diagnostics=schedule_coverage,
        stage_a_verification=stage_a,
        stage_b_payload=stage_b_payload,
        stage_c_fit=stage_c_fit,
        temporal_coverage_payload=coverage_payload,
        feature_manifest_payload=feature_manifest_payload,
        reports_dir=reports_dir,
        experiment_fingerprint=experiment_fingerprint,
        library_versions=library_versions,
        process_start=process_start,
        observed_fresh_run=observed_fresh,
        test_summary=args.test_summary,
        write_reports=True,
    )
    print("M8C.4 complete; candidates:", len(result["complete_ids"]))
    for row in sorted(
        result["comparison_rows"],
        key=lambda r: -float(r["clean_primary_mean_outer_fold_c_index"] or -1),
    )[:10]:
        print(
            " ",
            row["candidate_id"],
            f"clean={row['clean_primary_mean_outer_fold_c_index']:.12f}",
            f"delta_k03={row.get('delta_vs_k03_clean_primary')}",
            f"schedule={row.get('mean_schedule_stress_c_index')}",
            f"matched_clean={row.get('matched_legacy_clean_delta')}",
        )
    print("Reports written to", reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

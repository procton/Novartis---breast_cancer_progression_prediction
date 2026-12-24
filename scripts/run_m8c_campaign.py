#!/usr/bin/env python3
"""Run the M8C.1-M8C.2 clinical domain-generalization campaign locally (CPU-first)."""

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
from novartis_pfs.modeling.m8c_clinical import (  # noqa: E402
    build_clinical_evidence_registry,
    build_clinical_feature_audit,
    build_pseudo_domain_protocol,
)
from novartis_pfs.modeling.m8c_runner import (  # noqa: E402
    ENSEMBLE_REFERENCE_ID,
    M8C_RUNNER_VERSION,
    _prepare_campaign_context,
    _run_stage_a_solver_parity_check,
    _sha256_text,
    assemble_m8c_final_reports,
    build_stage_b_screening_payload,
    load_m8c_config,
    run_m8c_fold_fitting,
    run_m8c_transfer,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m8c_clinical_domain_generalization.json")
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

    config, config_sha, specs = load_m8c_config(args.config)
    context = _prepare_campaign_context(
        data_root=Path(args.data_root) if Path(args.data_root).is_absolute() else REPO_ROOT / args.data_root,
        config=config,
    )
    reports_dir = Path(args.reports_dir) if Path(args.reports_dir).is_absolute() else REPO_ROOT / args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_root = Path(args.artifacts_root) if args.artifacts_root else REPO_ROOT / config["local_artifacts_root"]
    if not artifacts_root.is_absolute():
        artifacts_root = REPO_ROOT / artifacts_root

    # Deterministic metadata deliverables.
    _atomic_write_json(reports_dir / "m8c_clinical_evidence_registry.json", build_clinical_evidence_registry(config=config))
    _atomic_write_json(reports_dir / "m8c_clinical_feature_audit.json", build_clinical_feature_audit(config=config))
    _atomic_write_json(reports_dir / "m8c_pseudo_domain_protocol.json", build_pseudo_domain_protocol(config=config))

    from novartis_pfs.modeling.m8c_runner import _library_versions, _load_and_verify_reference_checkpoints

    library_versions = _library_versions()
    stage_a_solver = _run_stage_a_solver_parity_check()
    refs, ref_provenance = _load_and_verify_reference_checkpoints(config=config, context=context)
    fingerprint_payload = {
        "config_sha256": config_sha,
        "m3_manifest_sha256": context["contract"].m3_manifest_sha256,
        "m3_configuration_sha256": context["contract"].configuration_file_sha256,
        "m7_reference_experiment_fingerprint": config["m7_reference"]["experiment_fingerprint"],
        "library_versions": library_versions,
        "m8c_runner_version": M8C_RUNNER_VERSION,
    }
    experiment_fingerprint = _sha256_text(_canonical_json(fingerprint_payload))
    print("M8C config_sha256", config_sha)
    print("M8C experiment_fingerprint", experiment_fingerprint)
    print("Stage A solver parity", json.dumps(stage_a_solver, sort_keys=True))
    print("Reference verification PASS; K03 clean primary", ref_provenance["reference_metrics_verified"][ENSEMBLE_REFERENCE_ID]["clean_primary"])

    # Stage B: exploratory repeat-2027 screening.
    stage_b_fit = run_m8c_fold_fitting(
        config=config,
        context=context,
        specs=specs,
        stage="stage_b",
        store_root=artifacts_root,
        experiment_fingerprint=experiment_fingerprint,
        config_sha=config_sha,
    )
    transfer_b = run_m8c_transfer(
        config=config,
        context=context,
        stage="stage_b",
        artifact_root=artifacts_root,
        experiment_fingerprint=experiment_fingerprint,
    )
    _atomic_write_json(
        Path(stage_b_fit["store_root"]) / "stage_b_transfer_results.json",
        transfer_b,
    )
    observed_stage_b = {cid: dict(refs[cid]) for cid in refs}
    for cid, cp in stage_b_fit["checkpoints"].items():
        observed_stage_b[cid] = dict(cp)
    stage_b_payload = build_stage_b_screening_payload(
        config=config,
        specs=specs,
        context=context,
        checkpoints=observed_stage_b,
        failures=stage_b_fit["failures"],
        stage_a_solver_check=stage_a_solver,
        reference_provenance=ref_provenance,
        transfer_stage_b=transfer_b,
        config_sha=config_sha,
        experiment_fingerprint=experiment_fingerprint,
    )
    _atomic_write_json(reports_dir / "m8c_stage_b_screening.json", stage_b_payload)
    print(
        "Stage B complete; proceed_to_stage_c=",
        stage_b_payload["proceed_to_stage_c"],
        "signal_candidates=",
        stage_b_payload["signal_candidates_by_predeclared_rule"],
    )
    print(
        "Stage B candidate deltas vs K03:",
        {cid: round(r.get("delta_vs_k03_same_fold", float("nan")), 6) for cid, r in stage_b_payload["candidate_results"].items()},
    )
    if args.stage == "stage_b":
        return 0
    if not stage_b_payload["proceed_to_stage_c"]:
        print("Stage B did not meet predeclared progression rule; stopping without Stage C per protocol.")
        return 2

    # Stage C: all 15 frozen folds.
    stage_c_fit = run_m8c_fold_fitting(
        config=config,
        context=context,
        specs=specs,
        stage="stage_c",
        store_root=artifacts_root,
        experiment_fingerprint=experiment_fingerprint,
        config_sha=config_sha,
    )
    transfer_c = run_m8c_transfer(
        config=config,
        context=context,
        stage="stage_c",
        artifact_root=artifacts_root,
        experiment_fingerprint=experiment_fingerprint,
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
    result = assemble_m8c_final_reports(
        config=config,
        config_sha=config_sha,
        specs=specs,
        context=context,
        refs=refs,
        reference_provenance=ref_provenance,
        stage_a_solver_check=stage_a_solver,
        stage_b_payload=stage_b_payload,
        transfer_stage_b=transfer_b,
        transfer_stage_c=transfer_c,
        stage_c_fit=stage_c_fit,
        reports_dir=reports_dir,
        experiment_fingerprint=experiment_fingerprint,
        library_versions=library_versions,
        process_start=process_start,
        observed_fresh_run=observed_fresh,
        test_summary=args.test_summary,
        write_reports=True,
    )
    print("M8C complete; candidates:", result["complete_ids"])
    print("Reports written to", reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

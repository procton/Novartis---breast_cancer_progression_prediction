"""Command-line entry point for local data inventory checks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .config import RuntimeLimits, apply_thread_caps
from .data.inventory import build_file_manifest, inventory_dataset


def _format_summary(result: dict[str, Any]) -> str:
    lines = [
        f"Novartis PFS data inventory ({'OK' if result['ok'] else 'FAILED'})",
        (
            f"files: {result['observed_file_count']}/{result['expected_file_count']} "
            f"present; errors={result['error_count']}; warnings={result['warning_count']}"
        ),
    ]
    for split in ("train", "test"):
        info = result["splits"].get(split, {"available": False})
        if not info.get("available"):
            lines.append(f"{split}: unavailable")
            continue
        target_note = ""
        if "progress" in info:
            progress = info["progress"]
            target_note = (
                f" events={progress['events']} censored={progress['censored']}"
                f" invalid_events={progress['invalid']}"
            )
        lines.append(
            f"{split}: patients={info.get('patients')} columns={info['columns']} "
            f"study_types={info.get('study_type_counts', {})}{target_note}"
        )
        for name, table in info.get("supplementary", {}).items():
            if not table.get("available"):
                lines.append(f"  {split}/{name}: unavailable")
                continue
            lines.append(
                f"  {split}/{name}: rows={table['rows']} patients={table.get('patients')} "
                f"columns={table['columns']} header_ok={table['header_ok']}"
            )
    submission = result["sample_submission"]
    if submission.get("available"):
        lines.append(
            "sample_submission: rows="
            f"{submission['rows']} header_ok={submission['header_ok']} "
            f"ids_match_test={submission.get('missing_test_ids') == 0 and submission.get('extra_ids') == 0}"
        )
    for issue in result["errors"]:
        lines.append(f"ERROR [{issue['code']}] {issue['message']}")
    for issue in result["warnings"]:
        lines.append(f"WARNING [{issue['code']}] {issue['message']}")
    return "\n".join(lines)


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="novartis-pfs",
        description="Local-first Novartis breast cancer progression research scaffold.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory_parser = subparsers.add_parser(
        "inventory",
        help="Validate local data tree and report aggregate inventory.",
    )
    inventory_parser.add_argument(
        "--data-root",
        default="data",
        help="Path to the dataset root containing train.csv, test.csv, train/ and test/.",
    )
    inventory_parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the machine-readable inventory JSON.",
    )
    inventory_parser.add_argument(
        "--manifest-output",
        default=None,
        help="Optional path to write the raw-file SHA-256 manifest JSON.",
    )

    audit_parser = subparsers.add_parser(
        "audit-m2",
        help="Run the reproducible M2 data intelligence and feature governance audits.",
    )
    audit_parser.add_argument(
        "--data-root",
        default="data",
        help="Path to the dataset root containing train.csv, test.csv, train/ and test/.",
    )
    audit_parser.add_argument(
        "--reports-dir",
        default="reports",
        help="Directory where M2 audit JSON/CSV/markdown evidence is written.",
    )

    m3_parser = subparsers.add_parser(
        "m3-freeze",
        help="Freeze M3 confirmation/nested-CV splits and generate validation evidence.",
    )
    m3_parser.add_argument("--data-root", default="data")
    m3_parser.add_argument("--reports-dir", default="reports")
    m3_parser.add_argument(
        "--config",
        default="configs/m3_validation.json",
        help="Path to the authoritative M3 validation configuration JSON.",
    )
    m3_parser.add_argument(
        "--m2-manifest",
        default="reports/m2_feature_space_manifest.json",
        help="Path to the accepted M2 feature-space manifest for refinement.",
    )

    m4_parser = subparsers.add_parser(
        "m4-campaign",
        help="Run the M4 frozen nested survival baseline campaign and write aggregate evidence.",
    )
    m4_parser.add_argument("--data-root", default="data")
    m4_parser.add_argument("--reports-dir", default="reports")
    m4_parser.add_argument("--config", default="configs/m4_baselines.json")
    m4_parser.add_argument("--m3-config", default=None)
    m4_parser.add_argument("--m3-manifest", default=None)
    m4_parser.add_argument("--m2-audit", default=None)
    m4_parser.add_argument("--m3-robustness-protocol", default=None)
    m4_parser.add_argument("--artifacts-root", default=None)

    m5_parser = subparsers.add_parser(
        "m5-campaign",
        help="Run the M5 staged feature-engineering campaign and write aggregate evidence.",
    )
    m5_parser.add_argument("--data-root", default="data")
    m5_parser.add_argument("--reports-dir", default="reports")
    m5_parser.add_argument("--config", default="configs/m5_feature_engineering.json")
    m5_parser.add_argument("--m3-config", default=None)
    m5_parser.add_argument("--m3-manifest", default=None)
    m5_parser.add_argument("--m2-audit", default=None)
    m5_parser.add_argument("--m3-robustness-protocol", default=None)
    m5_parser.add_argument("--artifacts-root", default=None)

    m6_parser = subparsers.add_parser(
        "m6-campaign",
        help="Run the M6 advanced survival modeling campaign and write aggregate evidence.",
    )
    m6_parser.add_argument("--data-root", default="data")
    m6_parser.add_argument("--reports-dir", default="reports")
    m6_parser.add_argument("--config", default="configs/m6_advanced_survival_modeling.json")
    m6_parser.add_argument("--m3-config", default=None)
    m6_parser.add_argument("--m3-manifest", default=None)
    m6_parser.add_argument("--m2-audit", default=None)
    m6_parser.add_argument("--m3-robustness-protocol", default=None)
    m6_parser.add_argument("--artifacts-root", default=None)

    k01_parser = subparsers.add_parser(
        "k01-infer",
        help="Fit locked K01 B_ECOG model on development partition and generate validated local inference submission.",
    )
    k01_parser.add_argument("--data-root", default="data")
    k01_parser.add_argument("--inference-root", default=None)
    k01_parser.add_argument("--inference-split", default="test")
    k01_parser.add_argument("--config", default="configs/k01_calibration.json")
    k01_parser.add_argument("--validation-config", default="configs/m3_validation.json")
    k01_parser.add_argument("--output", default="artifacts/k01/local_submission.csv")

    k02_parser = subparsers.add_parser(
        "k02-infer",
        help="Fit locked K02 C1_AFT_XGB_ECOG model on development partition and generate validated local inference submission.",
    )
    k02_parser.add_argument("--data-root", default="data")
    k02_parser.add_argument("--inference-root", default=None)
    k02_parser.add_argument("--inference-split", default="test")
    k02_parser.add_argument("--config", default="configs/k02_calibration.json")
    k02_parser.add_argument("--validation-config", default="configs/m3_validation.json")
    k02_parser.add_argument("--output", default="artifacts/k02/local_submission.csv")

    k03_parser = subparsers.add_parser(
        "k03-infer",
        help="Fit locked K03 three-component ensemble on development partition and generate validated local inference submission.",
    )
    k03_parser.add_argument("--data-root", default="data")
    k03_parser.add_argument("--inference-root", default=None)
    k03_parser.add_argument("--inference-split", default="test")
    k03_parser.add_argument("--config", default="configs/k03_calibration.json")
    k03_parser.add_argument("--validation-config", default="configs/m3_validation.json")
    k03_parser.add_argument("--output", default="artifacts/k03/local_submission.csv")

    m7_parser = subparsers.add_parser(
        "m7-campaign",
        help="Run the M7 domain generalization and robust survival learning campaign.",
    )
    m7_parser.add_argument("--data-root", default="data")
    m7_parser.add_argument("--reports-dir", default="reports")
    m7_parser.add_argument("--config", default="configs/m7_domain_generalization.json")
    m7_parser.add_argument("--artifacts-root", default=None)

    m94_prepare_parser = subparsers.add_parser(
        "m9-4-prepare",
        help="M9.4A PREPARE: verify/lock confirmation protocol, candidate lock and development-only reference normalization.",
    )
    m94_prepare_parser.add_argument("--data-root", default="data")
    m94_prepare_parser.add_argument("--protocol", default="configs/m9_4_confirmation_protocol.json")
    m94_prepare_parser.add_argument("--reports-dir", default="reports")
    m94_prepare_parser.add_argument("--artifacts-root", default=None)
    m94_prepare_parser.add_argument("--force-recompute-reference", action="store_true")

    m94_execute_parser = subparsers.add_parser(
        "m9-4-execute-confirmation",
        help="M9.4B EXECUTE_CONFIRMATION (explicit Owner authorization + locked protocol hash; canonical location; fail-closed access-intent marker; verify-only requires completed receipt).",
    )
    m94_execute_parser.add_argument("--data-root", default="data")
    m94_execute_parser.add_argument("--protocol", default="configs/m9_4_confirmation_protocol.json")
    m94_execute_parser.add_argument("--expected-protocol-sha256", default=None)
    m94_execute_parser.add_argument("--output-root", default=None)
    m94_execute_parser.add_argument("--reports-dir", default="reports")
    m94_execute_parser.add_argument("--verify-only", action="store_true")

    m8b_import_parser = subparsers.add_parser(
        "m8b-import-results",
        help="Checksum-verify and import an M8B research result bundle into ignored local artifacts.",
    )
    m8b_import_parser.add_argument("--bundle", required=True, help="Path to downloaded m8b research result bundle JSON.")
    m8b_import_parser.add_argument("--checksum", default=None, help="Path to .sha256 sidecar (defaults to <bundle>.sha256).")
    m8b_import_parser.add_argument("--destination", default="artifacts/m8b/imported")
    m8b_import_parser.add_argument("--config", default="configs/m8b_gpu_research.json")
    m8b_import_parser.add_argument("--allow-private-oof", action="store_true")
    m8b_import_parser.add_argument("--private-oof-file", default=None)
    m8b_import_parser.add_argument("--private-oof-sha256", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "inventory":
        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        result = inventory_dataset(args.data_root)
        if args.output:
            _write_json(args.output, result)
        if args.manifest_output:
            _write_json(args.manifest_output, build_file_manifest(result))
        print(_format_summary(result))
        return 0 if result["ok"] else 1
    if args.command == "audit-m2":
        from .audit.runner import run_m2_audits

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        summary = run_m2_audits(args.data_root, args.reports_dir)
        print(
            "M2 audit complete: "
            f"columns={summary['feature_columns_audited']}; "
            f"zero_support={summary['zero_only_columns']}; "
            f"duplicate_key_extra_rows={summary['duplicate_key_extra_rows']}; "
            f"events={summary['events']}; censored={summary['censored']}; "
            f"inventory_ok={summary['inventory_ok']}"
        )
        print(f"Artifacts written to {summary['reports_dir']}: {', '.join(summary['artifact_names'])}")
        return 0
    if args.command == "m3-freeze":
        from .validation.m3_runner import run_m3_freeze

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        summary = run_m3_freeze(
            data_root=args.data_root,
            reports_dir=args.reports_dir,
            config_path=args.config,
            m2_manifest_path=args.m2_manifest,
        )
        print(
            "M3 freeze complete: "
            f"confirmation={summary['confirmation_patients']} "
            f"development={summary['development_patients']} "
            f"outer_folds={summary['outer_fold_count']} inner_folds={summary['inner_fold_count']} "
            f"metric_verification={summary['metric_verification_status']} "
            f"({summary['deterministic_cases']} deterministic cases); "
            f"scenarios={','.join(summary['robustness_scenarios'])}"
        )
        print(
            f"Evidence written to {summary['reports_dir']}: "
            f"{', '.join(summary['evidence_files'])}"
        )
        return 0
    if args.command == "m4-campaign":
        from .modeling.m4_runner import run_m4_campaign

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        summary = run_m4_campaign(
            data_root=args.data_root,
            reports_dir=args.reports_dir,
            config_path=args.config,
            m3_config_path=args.m3_config,
            m3_manifest_path=args.m3_manifest,
            m2_audit_path=args.m2_audit,
            m3_robustness_protocol_path=args.m3_robustness_protocol,
            artifacts_root=args.artifacts_root,
        )
        print(
            "M4 campaign complete: "
            f"champion={summary['champion_model_id']}; "
            f"models={','.join(summary['models_evaluated'])}; "
            f"folds_computed={summary['folds_computed']}; folds_reused={summary['folds_reused']}; "
            f"primary={summary['primary_metrics']}; "
            f"local_artifacts={summary['local_artifacts_dir']}"
        )
        return 0
    if args.command == "m5-campaign":
        from .modeling.m5_runner import run_m5_campaign

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        summary = run_m5_campaign(
            data_root=args.data_root,
            reports_dir=args.reports_dir,
            config_path=args.config,
            m3_config_path=args.m3_config,
            m3_manifest_path=args.m3_manifest,
            m2_audit_path=args.m2_audit,
            m3_robustness_protocol_path=args.m3_robustness_protocol,
            artifacts_root=args.artifacts_root,
        )
        print(
            "M5 campaign complete: "
            f"candidates={','.join(summary['candidate_ids'])}; "
            f"folds_computed={summary['folds_computed']}; "
            f"folds_reused_m5={summary['folds_reused_m5']}; "
            f"folds_materialized_m4_reference={summary['folds_materialized_m4_reference']}; "
            f"primary={summary['primary_metrics']}; "
            f"local_artifacts={summary['local_artifacts_dir']}"
        )
        return 0
    if args.command == "m6-campaign":
        from .modeling.m6_runner import run_m6_campaign

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        summary = run_m6_campaign(
            data_root=args.data_root,
            reports_dir=args.reports_dir,
            config_path=args.config,
            m3_config_path=args.m3_config,
            m3_manifest_path=args.m3_manifest,
            m2_audit_path=args.m2_audit,
            m3_robustness_protocol_path=args.m3_robustness_protocol,
            artifacts_root=args.artifacts_root,
        )
        print(
            "M6 campaign complete: "
            f"complete_candidates={','.join(summary['complete_candidate_ids'])}; "
            f"failed_candidates={len(summary['failed_candidates'])}; "
            f"folds_computed={summary['folds_computed']}; "
            f"folds_reused_m5={summary['folds_reused_m5']}; "
            f"folds_reused_m6={summary['folds_reused_m6']}; "
            f"primary={summary['primary_metrics']}; "
            f"local_artifacts={summary['local_artifacts_dir']}"
        )
        return 0
    if args.command == "k01-infer":
        import json
        from pathlib import Path

        from .deployment.k01_pipeline import (
            aggregate_run_summary,
            load_k01_config,
            load_validation_config_text_file,
            run_k01_calibration,
        )

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        k01_config, _ = load_k01_config(args.config)
        _, _, _m3_sha = load_validation_config_text_file(
            args.validation_config,
            expected_sha256=str(k01_config["validation"]["m3_config_sha256"]),
        )
        validation_raw = Path(args.validation_config).read_text(encoding="utf-8")
        result = run_k01_calibration(
            data_root=args.data_root,
            k01_config=k01_config,
            validation_config_raw_text=validation_raw,
            inference_root=args.inference_root or args.data_root,
            inference_split=args.inference_split,
            output_path=args.output,
            return_artifacts=False,
        )
        summary = aggregate_run_summary(result)
        print("K01 local inference complete:")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "k02-infer":
        import json
        from pathlib import Path

        from .deployment.k02_pipeline import (
            aggregate_run_summary,
            load_k02_config,
            load_validation_config_text_file,
            run_k02_calibration,
        )

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        k02_config, _ = load_k02_config(args.config)
        _, _, _m3_sha = load_validation_config_text_file(
            args.validation_config,
            expected_sha256=str(k02_config["validation"]["m3_config_sha256"]),
        )
        validation_raw = Path(args.validation_config).read_text(encoding="utf-8")
        result = run_k02_calibration(
            data_root=args.data_root,
            k02_config=k02_config,
            validation_config_raw_text=validation_raw,
            inference_root=args.inference_root or args.data_root,
            inference_split=args.inference_split,
            output_path=args.output,
        )
        summary = aggregate_run_summary(result)
        print("K02 local inference complete:")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "k03-infer":
        import json
        from pathlib import Path

        from .deployment.k03_pipeline import (
            aggregate_run_summary,
            load_k03_config,
            load_validation_config_text_file,
            run_k03_calibration,
        )

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        k03_config, _ = load_k03_config(args.config)
        _, _, _m3_sha = load_validation_config_text_file(
            args.validation_config,
            expected_sha256=str(k03_config["validation"]["m3_config_sha256"]),
        )
        validation_raw = Path(args.validation_config).read_text(encoding="utf-8")
        result = run_k03_calibration(
            data_root=args.data_root,
            k03_config=k03_config,
            validation_config_raw_text=validation_raw,
            inference_root=args.inference_root or args.data_root,
            inference_split=args.inference_split,
            output_path=args.output,
        )
        summary = aggregate_run_summary(result)
        print("K03 local inference complete:")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "m8b-import-results":
        import json
        from .m8b.results import ResultBundleError, import_result_bundle

        try:
            result = import_result_bundle(
                args.bundle,
                destination=args.destination,
                checksum_path=args.checksum,
                config_path=args.config,
                allow_private_oof=bool(args.allow_private_oof),
                private_oof_file=args.private_oof_file,
                private_oof_sha256=args.private_oof_sha256,
            )
        except ResultBundleError as exc:
            print(f"M8B result import failed: {exc}")
            return 1
        print("M8B research result bundle imported successfully:")
        print(json.dumps(result["summary"], indent=2, sort_keys=True))
        return 0
    if args.command == "m9-4-prepare":
        import json

        from .m9_4.protocol import prepare_m9_4a_reports

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        result = prepare_m9_4a_reports(
            data_root=args.data_root,
            config_path=args.protocol,
            artifacts_root=args.artifacts_root,
            force_recompute_reference=bool(args.force_recompute_reference),
            reports_dir=args.reports_dir,
        )
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "stage": "PREPARE",
                    "protocol_config_sha256": result["readiness"]["protocol_config_sha256"],
                    "panel_lock_sha256": result["candidate_lock"]["panel_lock_sha256"],
                    "candidate_lock_hashes": result["candidate_lock"]["candidate_lock_hashes"],
                    "reference_split_fingerprint": result["reference_manifest"]["reference_split"]["overall_fingerprint"],
                    "confirmation_scoring_executed": False,
                    "deliverables": result["paths"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "m9-4-execute-confirmation":
        import json

        from .m9_4.config import M94ConfigError, load_m9_4_config
        from .m9_4.evaluation import (
            M94AuthorizationError,
            M94ConfirmationAccessError,
            execute_confirmation_evaluation,
            require_confirmation_authorization,
        )
        from .m9_4.pipeline import build_m94_context

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        try:
            _config, config_sha, _specs = load_m9_4_config(args.protocol)
            require_confirmation_authorization(
                config_sha,
                expected_protocol_sha256=args.expected_protocol_sha256,
                env=os.environ,
            )
        except (M94ConfigError, M94AuthorizationError) as exc:
            print(f"M9.4 EXECUTE_CONFIRMATION refused: {exc}")
            return 3
        try:
            ctx = build_m94_context(data_root=args.data_root, config_path=args.protocol, artifacts_root=None)
            result = execute_confirmation_evaluation(
                ctx,
                authorization_env=os.environ,
                expected_protocol_sha256=args.expected_protocol_sha256,
                output_root=args.output_root,
                reports_dir=args.reports_dir,
                verify_only=bool(args.verify_only),
            )
        except M94ConfirmationAccessError as exc:
            print(f"M9.4 EXECUTE_CONFIRMATION failed: {exc}")
            return 4
        scoring = result["scoring"]
        receipt = result.get("receipt") or result.get("receipt_verified")
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "protocol_config_sha256": config_sha,
                    "recommendation": scoring["recommendation"]["recommendation"],
                    "criteria_met": scoring["recommendation"]["criteria_met"],
                    "inconclusive": scoring["recommendation"]["inconclusive"],
                    "clean_delta_challenger_minus_k03": scoring["primary_endpoint"]["delta_challenger_minus_k03"],
                    "receipt_checksum_sha256": receipt.get("receipt_checksum_sha256") if receipt else None,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "m7-campaign":
        from .modeling.m7_runner import run_m7_campaign

        limits = RuntimeLimits.from_env()
        apply_thread_caps(limits)
        summary = run_m7_campaign(
            data_root=args.data_root,
            reports_dir=args.reports_dir,
            config_path=args.config,
            artifacts_root=args.artifacts_root,
        )
        print(
            "M7 campaign complete: "
            f"complete_candidates={len(summary['complete_candidate_ids'])}/{len(summary['candidate_ids'])}; "
            f"failed={len(summary['failed_candidates'])}; "
            f"folds_computed={summary['folds_computed']}; folds_reused={summary['folds_reused']}; "
            f"primary={summary['primary_metrics']}; "
            f"worst_stress={summary['worst_stress']}; "
            f"shortlist={summary['recommended_shortlist']}; "
            f"local_artifacts={summary['local_artifacts_dir']}"
        )
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

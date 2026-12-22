"""Command-line entry point for local data inventory checks."""

from __future__ import annotations

import argparse
import json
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
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

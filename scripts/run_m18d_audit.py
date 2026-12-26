#!/usr/bin/env python3
"""Run the M18D read-only static methodology audit of the local public notebook."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m18d.audit import (  # noqa: E402
    NotebookHashDiscrepancyError,
    NotebookStaticAuditError,
    write_audit_outputs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/m18d_public_notebook_static_audit.json",
        help="Path to locked M18D audit config",
    )
    parser.add_argument(
        "--notebook",
        default=None,
        help="Path to local third-party notebook (default: config expected_local_path)",
    )
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--audit-json", default="reports/m18d_static_methodology_audit.json")
    parser.add_argument(
        "--markdown-report",
        default="reports/M18D_public_notebook_static_methodology_audit.md",
    )
    parser.add_argument("--runtime-json", default="reports/m18d_runtime_resources.json")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    notebook_path = Path(args.notebook) if args.notebook else Path(
        config["third_party_notebook"]["expected_local_path"]
    )
    if not notebook_path.is_absolute():
        notebook_path = ROOT / notebook_path
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    audit_json = Path(args.audit_json)
    if not audit_json.is_absolute():
        audit_json = ROOT / audit_json
    markdown_report = Path(args.markdown_report)
    if not markdown_report.is_absolute():
        markdown_report = ROOT / markdown_report
    runtime_json = Path(args.runtime_json)
    if not runtime_json.is_absolute():
        runtime_json = ROOT / runtime_json

    try:
        result = write_audit_outputs(
            notebook_path=notebook_path,
            config_path=config_path,
            audit_json_path=audit_json,
            markdown_path=markdown_report,
            runtime_path=runtime_json,
            data_root=data_root,
        )
    except NotebookHashDiscrepancyError as exc:
        print(f"HASH DISCREPANCY: {exc}", file=sys.stderr)
        return 2
    except NotebookStaticAuditError as exc:
        print(f"STATIC AUDIT ERROR: {exc}", file=sys.stderr)
        return 1
    audit = result["audit"]
    runtime = result["runtime"]
    print(
        json.dumps(
            {
                "status": audit["status"],
                "notebook_sha256": audit["source_integrity"]["sha256"],
                "matches_previously_recorded_hash": audit["source_integrity"][
                    "matches_previously_recorded_hash"
                ],
                "notebook_unmodified": runtime["third_party_notebook_unmodified"],
                "notebook_git_tracked": runtime["third_party_notebook_git_tracked"],
                "notebook_git_ignored": runtime["third_party_notebook_git_ignored"],
                "audit_json_sha256": runtime["outputs"]["audit_json_sha256"],
                "markdown_sha256": runtime["outputs"]["markdown_report_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

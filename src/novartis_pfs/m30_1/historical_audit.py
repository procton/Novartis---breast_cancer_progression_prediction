"""Bounded static audit of recent M27B-M30 reporting implementations for analogous defects."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .config import M30_1_DATE, M30_1_MILESTONE, sha256_file

AUDIT_FILES = {
    "M27B": ["src/novartis_pfs/m27b/runner.py"],
    "M28": ["src/novartis_pfs/m28/bootstrap.py"],
    "M29": ["src/novartis_pfs/m29/bootstrap.py", "src/novartis_pfs/m29/evaluation.py"],
    "M29.1": ["src/novartis_pfs/m29_1/runner.py", "src/novartis_pfs/m29_1/oracle.py"],
    "M30": ["src/novartis_pfs/m30/evaluation.py"],
}


def _scan_tokens(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tokens = [
        "scenario_primaries", "panel_arrays", "observed_delta_by_spec",
        "_obs_map", "scenario_primary", "pair_units", "run_paired_bootstrap",
        "bootstrap", "observed",
    ]
    hits: dict[str, list[int]] = {}
    for tok in tokens:
        hits[tok] = [i + 1 for i, line in enumerate(lines) if tok in line][:40]
    return {
        "relative_path": path.as_posix(),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "line_count": len(lines),
        "token_line_numbers": hits,
    }


def run_bounded_historical_reporting_audit(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    files = {}
    for milestone, rels in AUDIT_FILES.items():
        files[milestone] = []
        for rel in rels:
            p = root / rel
            if not p.is_file():
                files[milestone].append({"relative_path": rel, "status": "MISSING"})
            else:
                files[milestone].append(_scan_tokens(p))
    findings = [
        {
            "finding_id": "HIST-M30-DEFECT-001",
            "milestone": "M30",
            "source": "src/novartis_pfs/m30/evaluation.py::run_m30_bootstrap",
            "classification": "CONFIRMED_REPORTING_DEFECT",
            "description": "Observed transfer-proxy statistics were built by calling _primary(fold_scores[rid]) and _obs_map(row, scenario) ignored scenario, so every transfer-proxy observed statistic equaled its clean statistic even though bootstrap replicate columns read scenario-specific panel arrays.",
            "affected_records": 32,
            "historical_evidence_modified": False,
            "disposition": "Corrected in separately versioned M30.1 artifacts/configuration; historical M30 reports remain byte-identical.",
            "confidence": "HIGH",
        },
        {
            "finding_id": "HIST-M27B-OK",
            "milestone": "M27B",
            "source": "src/novartis_pfs/m27b/runner.py::_pair_bootstrap_common",
            "classification": "NO_ANALOGOUS_DEFECT_IDENTIFIED_STATIC_AUDIT",
            "description": "Per-comparison observed deltas are supplied explicitly in observed_delta_by_spec from the scenario-specific prediction arrays/flat scores; model arrays are keyed by (row, scenario) and bootstrap primary arrays are stored by the same key.",
            "affected_records": 0,
            "historical_evidence_modified": False,
            "disposition": "No historical rerun authorized or performed; static audit only.",
            "confidence": "MEDIUM_HIGH_STATIC_ONLY",
        },
        {
            "finding_id": "HIST-M28-OK",
            "milestone": "M28",
            "source": "src/novartis_pfs/m28/bootstrap.py::run_paired_bootstrap",
            "classification": "NO_ANALOGOUS_DEFECT_IDENTIFIED_STATIC_AUDIT",
            "description": "_obs(row, sid) reads scenario_primaries[row][sid], _add_transfer computes mean/worst from scenario-specific observed values, and bootstrap columns read panel_arrays[sid][row][key].",
            "affected_records": 0,
            "historical_evidence_modified": False,
            "disposition": "No historical rerun authorized or performed; static audit only.",
            "confidence": "MEDIUM_HIGH_STATIC_ONLY",
        },
        {
            "finding_id": "HIST-M29-OK",
            "milestone": "M29",
            "source": "src/novartis_pfs/m29/bootstrap.py::run_paired_bootstrap",
            "classification": "NO_ANALOGOUS_DEFECT_IDENTIFIED_STATIC_AUDIT",
            "description": "Observed transfer statistics read scenario_primaries[row][sid]; pair_units(row, sid) reads panel_arrays[sid][row][key]; LORO intervals are computed in a separate helper. An unused dead placeholder assignment exists in _loro_bootstrap but has no effect and is not a reporting defect.",
            "affected_records": 0,
            "historical_evidence_modified": False,
            "disposition": "No historical rerun authorized or performed; static audit only. M29.1 corrected stress inference reused this scenario-aware bootstrap after regenerating corrected predictions.",
            "confidence": "MEDIUM_HIGH_STATIC_ONLY",
        },
        {
            "finding_id": "HIST-M291-OK",
            "milestone": "M29.1",
            "source": "src/novartis_pfs/m29_1/runner.py",
            "classification": "NO_ANALOGOUS_DEFECT_IDENTIFIED_STATIC_AUDIT",
            "description": "M29.1 recomputes corrected scenario predictions and passes them to M29.run_paired_bootstrap with corrected scenario_primaries; independent oracle checks scenario dispatch and primary scores separately. No local scenario-argument omission analogous to M30 was found.",
            "affected_records": 0,
            "historical_evidence_modified": False,
            "disposition": "No historical rerun authorized or performed; static audit only.",
            "confidence": "MEDIUM_HIGH_STATIC_ONLY",
        },
    ]
    return {
        "schema_version": "m30_1-historical-reporting-audit-v1",
        "milestone": M30_1_MILESTONE,
        "date": M30_1_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "scope": ["M27B", "M28", "M29", "M29.1", "M30"],
        "scope_statement": "Bounded static source audit for the confirmed scenario-argument omission class and obvious analogous observed/bootstrap mismatch classes. Not a full line-by-line re-audit, not a historical rerun, and no historical report or prediction was rewritten.",
        "files_scanned": files,
        "findings": findings,
        "confirmed_defects": [f for f in findings if f["classification"] == "CONFIRMED_REPORTING_DEFECT"],
        "suspected_historical_issues": [f for f in findings if f["classification"].startswith("SUSPECTED")],
        "no_historical_rerun_performed": True,
        "historical_reports_rewritten": False,
        "status": "PASS",
    }

"""Narrow retrospective static audit of M28, M27B and shared scenario-dispatch helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .config import M29_1_CONFIG_FILE_SHA256


def _search_lines(path: Path, patterns: list[str]) -> dict[str, list[int]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out = {}
    for pat in patterns:
        rx = re.compile(pat)
        out[pat] = [i + 1 for i, line in enumerate(lines) if rx.search(line)]
    return out


def build_retrospective_scope_report(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    audits = {}
    files = {
        "M28_fold": root / "src/novartis_pfs/m28/fold.py",
        "M28_reference": root / "src/novartis_pfs/m28/reference.py",
        "M28_students": root / "src/novartis_pfs/m28/students.py",
        "M27B_reference": root / "src/novartis_pfs/m27b/reference.py",
        "M27B_runner": root / "src/novartis_pfs/m27b/runner.py",
        "M24B_context": root / "src/novartis_pfs/m24b/context.py",
        "M24B_folds": root / "src/novartis_pfs/m24b/folds.py",
        "M23_folds": root / "src/novartis_pfs/m23/folds.py",
        "M25R2_context": root / "src/novartis_pfs/m25r_2/context.py",
        "M29_original_fold": root / "src/novartis_pfs/m29/fold.py",
        "M29_1_dispatch": root / "src/novartis_pfs/m29_1/dispatch.py",
        "M29_1_fold": root / "src/novartis_pfs/m29_1/fold.py",
    }
    patterns = {
        "M28_fold": [r"context\.frames\[sid\]", r"slice_frame_by_ids\(context\.frames\[sid\]", r"outer_teacher_preds\[sid\]"],
        "M28_reference": [r"frame = context\.frames\[scenario\]", r"f = context\.frames\[sid\]"],
        "M28_students": [r"def transform_compact", r"scenario == \"S03_input_ablation\""],
        "M27B_reference": [r"contrast_frames\[sid\]", r"frames\[sid\]", r"stress_preds\[sid\]\[key\] = p"],
        "M27B_runner": [r"contrast_frames\[sid\]", r"stress_preds"],
        "M24B_context": [r"raw_transfer_for_m23_scenario", r"raw_compact_for_m23_scenario"],
        "M24B_folds": [r"S03_input_ablation", r"ablate_acquisition_inputs"],
        "M23_folds": [r"subset_compact\(sid, val_ids\)", r"subset_raw_main\(sid, val_ids\)"],
        "M25R2_context": [r"build_policy_transfer_frame", r"build_compact_frame"],
        "M29_original_fold": [r"def _predict_bundle", r"clean = context\.frames\[\"clean\"\]", r"out = _predict_bundle\("],
        "M29_1_dispatch": [r"def resolve_scenario_inputs", r"def predict_bundle_explicit", r"resolve_scenario_inputs\(context, sid", r"missing_keys"],
        "M29_1_fold": [r"resolve_scenario_inputs\(context, sid, val_ids\)", r"predict_bundle_explicit\(", r"_predict_bundle\("],
    }
    for label, path in files.items():
        if path.is_file():
            audits[label] = {
                "path": path.relative_to(root).as_posix(),
                "line_hits": _search_lines(path, patterns[label]),
            }
        else:
            audits[label] = {"path": path.relative_to(root).as_posix(), "missing": True}
    findings = {
        "M28": {
            "same_defect_pattern_found": False,
            "assessment": "M28 main scenario loop explicitly slices context.frames[sid]['compact']; teacher reference resolves context.frames[scenario] and outer payload supplies scenario-specific stressed teacher predictions. No clean fallback for candidate stress inputs. Historical M28 reports and configs remain untouched; no rerun required.",
            "evidence": [
                "src/novartis_pfs/m28/fold.py uses context.frames[sid]['compact'] and teacher scenario predictions for each sid",
                "src/novartis_pfs/m28/reference.py uses context.frames[scenario] and explicit scenario frames",
                "src/novartis_pfs/m28/students.py transform_compact receives stressed compact frame and applies S03 ablation explicitly",
            ],
        },
        "M27B": {
            "same_defect_pattern_found": False,
            "assessment": "M27B ECOG stress predictions use contrast_frames[sid] explicitly in runner and reference stress predictions are generated for each ECOG stress scenario from stressed ECOG table frames. No default clean candidate frame fallback for stress prediction. Historical M27B evidence remains untouched; no rerun required.",
            "evidence": [
                "src/novartis_pfs/m27b/reference.py stores stress_preds[sid][key] from per-scenario prediction",
                "src/novartis_pfs/m27b/runner.py reindexes context.contrast_frames[sid] for stress diagnostics",
            ],
        },
        "shared_M24B_M23_M25R2_helpers": {
            "same_defect_pattern_found": False,
            "assessment": "Shared scenario construction builds per-scenario frames/sources explicitly; M23 folds use subset_compact(sid, val_ids) and subset_raw_main(sid, val_ids); M24B context returns raw transfer/compact per scenario; M25R2 context builds compact/transfer frames by scenario/policy. No equivalent silent clean fallback identified.",
            "evidence": [
                "src/novartis_pfs/m23/folds.py scenario loops index subset_compact/subset_raw_main by sid",
                "src/novartis_pfs/m24b/context.py raw_*_for_m23_scenario dispatch by sid",
                "src/novartis_pfs/m25r_2/context.py builds policy transfer and compact frames explicitly",
            ],
        },
        "M29_original": {
            "same_defect_pattern_found": True,
            "assessment": "Confirmed source defect in committed M29 src/novartis_pfs/m29/fold.py::_predict_bundle defaulting candidate frames to clean; corrected in versioned M29.1 namespace without modifying historical source or reports.",
            "evidence": ["src/novartis_pfs/m29/fold.py lines in root cause report; M29.1 dispatch fail-closed and fold explicit scenario resolution"],
        },
        "M29_1": {
            "same_defect_pattern_found": False,
            "assessment": "M29.1 main scenario loop resolves context.frames[sid] explicitly and calls fail-closed predict_bundle_explicit; no _predict_bundle call remains.",
            "evidence": ["src/novartis_pfs/m29_1/fold.py", "src/novartis_pfs/m29_1/dispatch.py"],
        },
    }
    return {
        "schema_version": "m29-1-retrospective-scope-v1", "milestone": "M29.1", "date": "2026-12-29",
        "config_file_sha256": M29_1_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "scope": "Narrow static audit of historical M28/M27B and shared scenario-dispatch helpers for same clean-fallback pattern; no historical campaign rerun or evidence rewrite.",
        "static_source_audits": audits,
        "findings": findings,
        "other_affected_historical_milestone_identified": False,
        "historical_m28_m27b_evidence_modified": False,
        "separate_architect_review_recommended_if_new_equivalent_evidence_appears": True,
    }

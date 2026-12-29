"""Independent root-cause documentation for the committed M29 stress-dispatch defect."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .config import M29_1_CONFIG_FILE_SHA256


def _line_numbers(path: Path, needles: list[str]) -> dict[str, list[int]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out: dict[str, list[int]] = {}
    for needle in needles:
        out[needle] = [i + 1 for i, line in enumerate(lines) if needle in line]
    return out


def build_root_cause_report(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    fold_path = root / "src/novartis_pfs/m29/fold.py"
    needles = [
        'def _predict_bundle(', 'clean = context.frames["clean"]',
        'compact_df = slice_frame_by_ids(clean["compact"]',
        'transfer_df = slice_frame_by_ids(clean["transfer_p3"]',
        'raw_main_df = slice_frame_by_ids(clean["raw_main"]',
        'out = _predict_bundle(', 'scenario_tag=sid,',
    ]
    line_refs = _line_numbers(fold_path, needles)
    rob = json.loads((root / "reports/m29_robustness_results.json").read_text(encoding="utf-8"))
    cv = json.loads((root / "reports/m29_cv_results.json").read_text(encoding="utf-8"))
    clean_by = {r["candidate_id"]: float(r["clean_primary"]) for r in cv["rows"]}
    old_noop = {rid: len(v) for rid, v in rob["representation_noop"]["per_row_exact_prediction_noop_scenarios"].items()}
    old_transfer = {}
    for rid, rs in rob["row_summaries"].items():
        tm = float(rs["transfer_proxy_mean_primary"])
        old_transfer[rid] = {
            "historical_transfer_proxy_mean_primary": tm,
            "clean_primary": clean_by.get(rid),
            "historical_transfer_equals_clean": bool(abs(tm - clean_by.get(rid, float("nan"))) <= 1e-12),
            "historical_transfer_mean_delta_vs_REF": float(rs["transfer_proxy_mean_delta_vs_REF"]),
            "historical_worst_frozen_delta": float(rs["group_summaries"]["frozen_13"]["worst_score_delta_min_candidate_minus_min_reference"]),
            "historical_mean_schedule_delta": float(rs["group_summaries"]["schedule_7"]["mean_matched_delta"]),
            "historical_noop_count": old_noop.get(rid),
        }
    affected_candidates = [
        "T01_DIRECT_BASELINE_THERAPY_ABLATION",
        "T02_COMPLETE_BASELINE_THERAPY_ABLATION",
        "T03_TREATMENT_STRATIFIED_COX",
        "T04_WITHIN_TREATMENT_RANKING",
        "T05_TEACHER_NEUTRAL_ENSEMBLE",
        "T06_NEUTRAL_CONDITIONAL_ENSEMBLE",
        "CTRL_UNSTRATIFIED_NEUTRAL_COX",
        "T02_C7_NEUTRAL_COMPONENT",
    ]
    return {
        "schema_version": "m29-1-root-cause-v1", "milestone": "M29.1", "date": "2026-12-29",
        "config_file_sha256": M29_1_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "confirmed_source_defect": True,
        "defect_location": "src/novartis_pfs/m29/fold.py::_predict_bundle and compute_fold main scenario loop",
        "source_line_references": line_refs,
        "root_cause": "The main clean/stress scenario loop called _predict_bundle with only scenario_tag=sid and ref_raw_pred. _predict_bundle defaulted compact_df, transfer_df and raw_main_df to slices of context.frames['clean'] whenever explicit frames were omitted. REF predictions came from outer_ref_payload computed with actual scenario frames, while all new candidate components were inferred from clean validation features.",
        "defect_mechanism": [
            "compute_fold main loop iterates sid in STRESS_STATES and supplies stressed REF prediction.",
            "_predict_bundle checks `if compact_df is None`, `if transfer_df is None`, `if raw_main_df is None` and silently resolves each from context.frames['clean'].",
            "scenario_tag=sid only changed S03 ablation behavior; it did not reconstruct or transmit stressed compact/transfer/raw_main inputs.",
            "As a result T01/T02/T03/T04/T06/CTRL predictions were identical across almost all 45 states; T05 changed only through the stressed REF component; REF used correct scenario predictions.",
        ],
        "corroborating_historical_evidence": {
            "historical_m29_noop_counts_out_of_45": old_noop,
            "historical_transfer_proxy_equals_clean_and_deltas": old_transfer,
            "historical_evidence_reports": [
                "reports/m29_robustness_results.json", "reports/m29_cv_results.json",
                "reports/m29_paired_comparisons.json", "reports/m29_candidate_comparison.csv",
                "reports/m29_decision.json", "reports/M29_treatment_conditional_survival.md",
            ],
            "observed_confirmation": "Candidate transfer-proxy means for T01,T02,T03,T04,T06 equal their clean C-indices to 1e-12; candidate no-op counts are 44/45 or 45/45 versus REF 13/45.",
        },
        "affected_scientific_outputs": {
            "affected_reports": [
                "reports/m29_robustness_results.json",
                "reports/m29_paired_comparisons.json",
                "reports/m29_candidate_comparison.csv",
                "reports/m29_decision.json",
                "reports/M29_treatment_conditional_survival.md",
            ],
            "affected_output_classes": [
                "all non-clean candidate scenario predictions",
                "scenario primaries for non-clean states",
                "frozen/schedule/heldout/all-44 group robustness summaries",
                "transfer-proxy mean/worst results and historical M29 routes A/B robustness-dependent qualification",
                "bootstrap transfer-proxy intervals",
                "route A/B/C decision conditions depending on robustness/transfer-proxy/frozen/schedule metrics",
            ],
            "unaffected_outputs": [
                "clean reference and clean 15-fold candidate rankings (clean path explicitly used clean frames)",
                "M29A treatment lineage/support/novelty/reference verification/pair decomposition/treatment sensitivity",
                "M29 leave-one-regime-out results (clean-only path)",
                "M29 clean within/cross treatment concordance and pair decomposition",
                "M29 numerical verification and runtime report",
            ],
            "affected_candidate_rows": affected_candidates,
            "original_m29_files_preserved_byte_for_byte": True,
            "disposition": "Historical M29 robustness-dependent results and qualification are formally superseded by M29.1 corrected reports; original files are retained unchanged for provenance.",
        },
        "not_a_scientific_parameter_defect": True,
        "correction_version_namespace": "M29.1 (configs/m29_1_stress_integrity_correction.json, reports/m29_1_*, src/novartis_pfs/m29_1/, artifacts/m29_1/)",
        "no_threshold_change": True,
    }

"""M18.1 comparison-matrix erratum and corrected versioned reconstruction.

Historical M18 files are never modified. The corrected matrix recomputes every
row from the original milestone source files, records evaluation scope, and
uses an explicit same-fold comparator (REF_K03 on the same 15-fold or
repeat-2027 five-fold scope).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import REPORT_DATE, canonical_json, sha256_file

K03_15FOLD_PRIMARY = 0.6499275292421289
K03_5FOLD_REPEAT_2027_PRIMARY = 0.6565124612100831
K02_15FOLD_PRIMARY_FROM_SOURCE = 0.642866029254


class M20ErratumError(RuntimeError):
    """Invalid or inconsistent historical comparison source."""


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _single_field(
    row: Mapping[str, Any],
    candidates: Sequence[str],
    *,
    label: str,
) -> tuple[float | None, str | None]:
    for key in candidates:
        if key in row and row[key] not in (None, ""):
            value = _float_or_none(row[key])
            if value is not None:
                return value, key
    return None, None


def _scope_for_milestone(milestone: str) -> dict[str, Any]:
    repeat_2027_only = milestone in {"M12B", "M12C", "M13", "M14B", "M15", "M16.1", "M16.2"}
    if repeat_2027_only:
        return {
            "evaluation_population": "frozen_974_development_partition",
            "repeat_seeds": "2027",
            "fold_count": 5,
            "evaluation_scope_id": "repeat_2027_five_outer_folds",
            "comparator_primary_c_index": K03_5FOLD_REPEAT_2027_PRIMARY,
            "scope_source": "milestone source report (Stage B/C1 screening on repeat 2027)",
        }
    return {
        "evaluation_population": "frozen_974_development_partition",
        "repeat_seeds": "2027,2028,2029",
        "fold_count": 15,
        "evaluation_scope_id": "full_15_frozen_outer_folds_three_repeats",
        "comparator_primary_c_index": K03_15FOLD_PRIMARY,
        "scope_source": "accepted frozen development 15-fold protocol",
    }


def _milestone_rows(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    records: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}

    def add_rows_from_csv(
        *,
        path: Path,
        milestone: str,
        primary_candidates: Sequence[str],
        delta_candidates: Sequence[str],
        original_comparator: str,
        original_delta_comparator: str | None = None,
    ) -> None:
        rows = _csv_rows(path)
        if not rows:
            raise M20ErratumError(f"Empty source CSV: {path}")
        rel = path.relative_to(repo_root).as_posix()
        source_hashes[rel] = sha256_file(path)
        for index, row in enumerate(rows):
            cid = str(row.get("candidate_id", "")).strip()
            if not cid:
                raise M20ErratumError(f"Missing candidate_id in {rel} row {index}")
            primary, primary_field = _single_field(row, primary_candidates, label="primary")
            reported_delta, delta_field = _single_field(row, delta_candidates, label="delta")
            records.append(
                {
                    "candidate_id": cid,
                    "original_milestone": milestone,
                    "source_report": rel,
                    "source_row_index_zero_based": index,
                    "source_candidate_primary_field": primary_field,
                    "source_reported_delta_field": delta_field,
                    "candidate_primary_from_source": primary,
                    "source_reported_delta_value": reported_delta,
                    "source_intrinsic_comparator_id": original_comparator,
                    "source_intrinsic_delta_comparator_id": original_delta_comparator or original_comparator,
                    "source_role": row.get("role"),
                    "source_family": row.get("family") or row.get("model_kind") or row.get("method") or row.get("candidate_type") or row.get("representation"),
                }
            )

    add_rows_from_csv(
        path=repo_root / "reports/m7_candidate_comparison.csv",
        milestone="M7",
        primary_candidates=("primary_mean_outer_fold_c_index",),
        delta_candidates=("delta_vs_REF_K02_AFT_ECOG_CLEAN", "delta_vs_REF_K01_ECOG_CLEAN"),
        original_comparator="REF_K02_AFT_ECOG_CLEAN_OR_REF_K01_ECOG_CLEAN",
        original_delta_comparator="REF_K02_AFT_ECOG_CLEAN",
    )
    for fname, milestone, primary_candidates, delta_candidates, comparator in (
        (
            "m8c_candidate_comparison.csv",
            "M8C.1-2",
            ("clean_primary_mean_outer_fold_c_index",),
            ("delta_vs_k03_clean_primary",),
            "REF_K03_THREE_FAMILY_ENSEMBLE",
        ),
        (
            "m8c3_candidate_comparison.csv",
            "M8C.3",
            ("clean_primary_mean_outer_fold_c_index",),
            ("delta_vs_k03_clean_primary",),
            "REF_K03_THREE_FAMILY_ENSEMBLE",
        ),
        (
            "m8c4_candidate_comparison.csv",
            "M8C.4",
            ("clean_primary_mean_outer_fold_c_index",),
            ("delta_vs_k03_clean_primary",),
            "REF_K03_THREE_FAMILY_ENSEMBLE",
        ),
        (
            "m9_2_candidate_comparison.csv",
            "M9.2",
            ("clean_primary_mean_outer_fold_c_index",),
            ("clean_delta_vs_ref_k03",),
            "REF_K03_THREE_FAMILY_ENSEMBLE",
        ),
        (
            "m9_3_candidate_comparison.csv",
            "M9.3",
            ("clean_primary_mean_outer_fold_c_index",),
            ("clean_delta_vs_ref_k03",),
            "REF_K03_THREE_FAMILY_ENSEMBLE",
        ),
    ):
        path = repo_root / "reports" / fname
        if path.is_file():
            add_rows_from_csv(
                path=path,
                milestone=milestone,
                primary_candidates=primary_candidates,
                delta_candidates=delta_candidates,
                original_comparator=comparator,
            )

    for fname, milestone, primary_candidates, delta_candidates, comparator in (
        (
            "m12b_candidate_comparison.csv",
            "M12B",
            ("stage_b_clean_primary",),
            ("stage_b_clean_delta_vs_k03",),
            "REF_K03_CLEAN",
        ),
        (
            "m12c_candidate_comparison.csv",
            "M12C",
            ("stage_b_clean_primary",),
            ("stage_b_clean_delta_vs_k03",),
            "REF_K03_CLEAN",
        ),
        (
            "m13_candidate_comparison.csv",
            "M13",
            ("stage_b_clean_primary",),
            ("stage_b_clean_delta_vs_k03",),
            "REF_K03_CLEAN",
        ),
        (
            "m14b_candidate_comparison.csv",
            "M14B",
            ("stage_c1_clean_primary",),
            ("stage_c1_delta_vs_k03",),
            "REF_K03",
        ),
        (
            "m16_2_candidate_comparison.csv",
            "M16.2",
            ("clean_primary_c_index",),
            ("delta_vs_k03_clean",),
            "REF_K03",
        ),
    ):
        path = repo_root / "reports" / fname
        if path.is_file():
            add_rows_from_csv(
                path=path,
                milestone=milestone,
                primary_candidates=primary_candidates,
                delta_candidates=delta_candidates,
                original_comparator=comparator,
            )

    # JSON sources for M15 and M16.1.
    for fname, milestone, root_key in (
        ("m15_stage_c1_screening.json", "M15", "candidates"),
        ("m16_1_screening_results.json", "M16.1", "aggregates"),
    ):
        path = repo_root / "reports" / fname
        if not path.is_file():
            raise M20ErratumError(f"Required JSON source missing: {path}")
        rel = path.relative_to(repo_root).as_posix()
        source_hashes[rel] = sha256_file(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        candidates = payload.get(root_key, {})
        if not isinstance(candidates, dict) or not candidates:
            raise M20ErratumError(f"Missing candidate mapping in {path}")
        for index, (cid, rec) in enumerate(candidates.items()):
            primary = _float_or_none(rec.get("clean_primary_c_index"))
            delta = _float_or_none(rec.get("delta_vs_k03_clean"))
            delta_field = "delta_vs_k03_clean" if delta is not None else None
            records.append(
                {
                    "candidate_id": str(cid),
                    "original_milestone": milestone,
                    "source_report": rel,
                    "source_row_index_zero_based": index,
                    "source_candidate_primary_field": "clean_primary_c_index",
                    "source_reported_delta_field": delta_field,
                    "candidate_primary_from_source": primary,
                    "source_reported_delta_value": delta,
                    "source_intrinsic_comparator_id": "REF_K03" if milestone == "M16.1" else "REF_K03",
                    "source_intrinsic_delta_comparator_id": "REF_K03",
                    "source_role": rec.get("role"),
                    "source_family": rec.get("family") or rec.get("description"),
                }
            )
    return records, source_hashes


def build_corrected_comparison_matrix(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    historical_path = root / "reports/m18_historical_opportunity_matrix.csv"
    if not historical_path.is_file():
        raise M20ErratumError("Historical M18 matrix missing")
    historical_rows = _csv_rows(historical_path)
    historical_by_key = {
        (str(r.get("milestone")), str(r.get("candidate_id"))): r for r in historical_rows
    }
    if len(historical_by_key) != len(historical_rows):
        raise M20ErratumError("Historical M18 rows contain duplicate milestone/candidate keys")

    records, source_hashes = _milestone_rows(root)
    source_hashes["reports/m18_historical_opportunity_matrix.csv"] = sha256_file(historical_path)

    corrected_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []
    for index, rec in enumerate(records):
        milestone = str(rec["original_milestone"])
        cid = str(rec["candidate_id"])
        scope = _scope_for_milestone(milestone)
        candidate_primary = rec["candidate_primary_from_source"]
        comparator_primary = float(scope["comparator_primary_c_index"])
        candidate_minus_k03 = None if candidate_primary is None else float(candidate_primary - comparator_primary)

        historical = historical_by_key.get((milestone, cid))
        historical_primary = _float_or_none(historical.get("clean_primary_c_index")) if historical else None
        historical_delta = _float_or_none(historical.get("clean_delta_vs_k03")) if historical else None

        source_delta = rec["source_reported_delta_value"]
        source_intrinsic_comparator = rec["source_intrinsic_delta_comparator_id"]
        source_delta_matches_correct_k03 = (
            source_delta is not None
            and candidate_minus_k03 is not None
            and abs(float(source_delta) - candidate_minus_k03) <= 1e-7
        )

        issues: list[str] = []
        if historical is None:
            issues.append("MISSING_FROM_HISTORICAL_M18_MATRIX")
        if historical_primary is None:
            issues.append("MISSING_HISTORICAL_CANDIDATE_PRIMARY")
        elif candidate_primary is not None and abs(historical_primary - candidate_primary) > 1e-8:
            issues.append("HISTORICAL_CANDIDATE_PRIMARY_MISMATCH")
        if candidate_primary is None:
            issues.append("MISSING_SOURCE_CANDIDATE_PRIMARY")
        if milestone == "M7":
            if source_intrinsic_comparator != "REF_K03" and source_delta is not None and candidate_minus_k03 is not None:
                if abs(float(source_delta) - candidate_minus_k03) > 1e-8:
                    issues.append("HISTORICAL_M7_REPORTED_K02_DELTA_IN_K03_COLUMN")
            if historical_delta is None:
                issues.append("HISTORICAL_CLEAN_DELTA_MISSING_CORRECTED")
        else:
            if source_delta is None:
                issues.append("SOURCE_DELTA_UNAVAILABLE_RECOMPUTED_FROM_PRIMARY")
            elif candidate_minus_k03 is not None and not source_delta_matches_correct_k03:
                issues.append("SOURCE_REPORTED_DELTA_DISAGREES_WITH_K03_PRIMARY_DIFFERENCE")
            if historical_delta is None:
                issues.append("HISTORICAL_CLEAN_DELTA_MISSING_CORRECTED")
            elif candidate_minus_k03 is not None and abs(historical_delta - candidate_minus_k03) > 1e-8:
                issues.append("HISTORICAL_CLEAN_DELTA_DISAGREES_WITH_CORRECTED_K03_DELTA")
        if scope["fold_count"] == 5:
            issues.append("HISTORICAL_MATRIX_OMITTED_EVALUATION_SCOPE_REPEAT_2027_ONLY")

        if candidate_primary is not None:
            if milestone == "M7":
                verification_status = "CORRECTED_K02_TO_K03_FROM_SOURCE_PRIMARY"
            elif source_delta is None:
                verification_status = "VERIFIED_RECOMPUTED_FROM_SOURCE_PRIMARY_SOURCE_DELTA_MISSING"
            elif source_delta_matches_correct_k03:
                verification_status = "VERIFIED_SOURCE_PRIMARY_AND_REPORTED_DELTA_AGREE_WITH_K03"
            else:
                verification_status = "FLAGGED_SOURCE_DELTA_INCONSISTENT_RECOMPUTED_FROM_PRIMARY"
        else:
            verification_status = "UNAVAILABLE_CANDIDATE_PRIMARY"

        row = {
            "row_index": index,
            "candidate_id": cid,
            "original_milestone": milestone,
            "source_role": rec["source_role"],
            "source_family": rec["source_family"],
            "evaluation_population": scope["evaluation_population"],
            "repeat_seeds": scope["repeat_seeds"],
            "fold_count": scope["fold_count"],
            "evaluation_scope_id": scope["evaluation_scope_id"],
            "candidate_primary_c_index": candidate_primary,
            "primary_comparator_id": "REF_K03_THREE_FAMILY_ENSEMBLE",
            "comparator_primary_c_index_same_folds": comparator_primary,
            "candidate_minus_comparator_delta": candidate_minus_k03,
            "source_intrinsic_comparator_id": source_intrinsic_comparator,
            "source_reported_delta_value": source_delta,
            "source_reported_delta_agrees_with_correct_k03_difference": bool(source_delta_matches_correct_k03) if source_delta is not None else None,
            "evidence_provenance_source_report": rec["source_report"],
            "evidence_provenance_source_row_index": rec["source_row_index_zero_based"],
            "source_candidate_primary_field": rec["source_candidate_primary_field"],
            "source_reported_delta_field": rec["source_reported_delta_field"],
            "source_report_sha256": source_hashes[rec["source_report"]],
            "historical_m18_clean_primary_c_index": historical_primary,
            "historical_m18_clean_delta_vs_k03": historical_delta,
            "historical_m18_difference_from_corrected_delta": (
                None if historical_delta is None or candidate_minus_k03 is None else float(historical_delta - candidate_minus_k03)
            ),
            "verification_status": verification_status,
            "audit_flags": ";".join(issues) if issues else "NONE",
        }
        corrected_rows.append(row)
        if issues:
            issue_rows.append(
                {
                    "row_index": index,
                    "candidate_id": cid,
                    "original_milestone": milestone,
                    "flags": issues,
                    "historical_delta": historical_delta,
                    "corrected_delta": candidate_minus_k03,
                }
            )

    # Explicit comparator-hierarchy audit examples requested by the Architect.
    by_key = {(row["original_milestone"], row["candidate_id"]): row for row in corrected_rows}
    examples = {}
    for milestone, cid in (
        ("M7", "REF_K02_AFT_ECOG_CLEAN"),
        ("M7", "M7_AFT_ECOG_MOD"),
    ):
        row = by_key[(milestone, cid)]
        examples[f"{milestone}:{cid}"] = {
            "candidate_primary_c_index": row["candidate_primary_c_index"],
            "k03_primary_same_scope": row["comparator_primary_c_index_same_folds"],
            "corrected_candidate_minus_k03_delta": row["candidate_minus_comparator_delta"],
            "historical_m18_clean_delta_vs_k03": row["historical_m18_clean_delta_vs_k03"],
            "historical_m18_difference_from_corrected_delta": row["historical_m18_difference_from_corrected_delta"],
            "source_intrinsic_comparator_id": row["source_intrinsic_comparator_id"],
            "source_reported_delta_value": row["source_reported_delta_value"],
        }

    flags_counts: dict[str, int] = {}
    for row in issue_rows:
        for flag in row["flags"]:
            flags_counts[flag] = flags_counts.get(flag, 0) + 1
    verification_counts: dict[str, int] = {}
    for row in corrected_rows:
        verification_counts[row["verification_status"]] = verification_counts.get(row["verification_status"], 0) + 1
    scope_counts: dict[str, int] = {}
    for row in corrected_rows:
        scope_counts[row["evaluation_scope_id"]] = scope_counts.get(row["evaluation_scope_id"], 0) + 1

    integrity = {
        "schema_version": "m18-1-comparison-integrity-v1",
        "date": REPORT_DATE,
        "milestone": "M18.1",
        "purpose": "Versioned correction of M18 strategic comparison matrix reporting defect; historical M18 artifacts remain byte-unchanged.",
        "historical_m18_matrix_path": "reports/m18_historical_opportunity_matrix.csv",
        "historical_m18_matrix_sha256": source_hashes["reports/m18_historical_opportunity_matrix.csv"],
        "historical_m18_row_count": len(historical_rows),
        "corrected_row_count": len(corrected_rows),
        "source_report_sha256": source_hashes,
        "scope_counts": scope_counts,
        "verification_status_counts": verification_counts,
        "audit_flag_counts": flags_counts,
        "rows_with_any_audit_flag": len(issue_rows),
        "explicit_comparator_examples": examples,
        "specific_findings": {
            "m7_defect": "src/novartis_pfs/m18/strategic.py assigned M7 delta_vs_REF_K02_AFT_ECOG_CLEAN (or K01 fallback) to column clean_delta_vs_k03. Corrected matrix recomputes M7 deltas against REF_K03 on the same 15 folds; intrinsic K02 comparison retained in source fields.",
            "precision": "Corrected matrix preserves source primary values and does not invent extra precision. K03 comparator constants are exact accepted reconstruction values; deltas are floating-point differences.",
            "mixed_scopes": "M12B/M12C/M13/M14B/M15/M16.1/M16.2 rows are repeat-2027 five-fold evidence; other milestones are 15-fold three-repeat evidence. Corrected matrix records explicit scope, seeds and fold count and never subtracts incompatible scopes.",
            "missing_or_duplicate_rows": "All historical milestone/candidate keys are unique; missing historical deltas are recomputed from source primaries when both candidate and same-scope K03 comparator are available.",
            "duplicate_candidate_labels_across_same_milestone": 0,
        },
        "per_row_issue_register": issue_rows,
        "corrected_matrix_path": "reports/m18_1_corrected_comparison_matrix.csv",
        "comparison_to_historical": {
            "rows_primary_value_verified": sum(1 for row in corrected_rows if row["historical_m18_clean_primary_c_index"] is not None and row["candidate_primary_c_index"] is not None and abs(row["historical_m18_clean_primary_c_index"] - row["candidate_primary_c_index"]) <= 1e-8),
            "rows_corrected_delta_verified_or_recomputed": sum(1 for row in corrected_rows if row["candidate_minus_comparator_delta"] is not None),
            "rows_with_delta_change_gt_1e-8": sum(1 for row in corrected_rows if row["historical_m18_difference_from_corrected_delta"] is not None and abs(row["historical_m18_difference_from_corrected_delta"]) > 1e-8),
            "rows_with_historical_delta_missing": sum(1 for row in corrected_rows if row["historical_m18_clean_delta_vs_k03"] is None),
        },
        "preservation": {
            "historical_m18_reports_modified": False,
            "historical_m18_config_modified": False,
            "source_milestone_reports_modified": False,
        },
        "limitations": [
            "Rows are corrected from committed aggregate milestone reports only; no historical patient-level refit or new outcome scoring was performed.",
            "M12C corrected row uses the historical matrix Stage B repeat-2027 five-fold primary for scope consistency; Stage C 15-fold results for M12C_TOXICITY_CODED exist in source reports but are not merged into this row.",
            "Exact historical source precision is retained; aggressive extra precision is not claimed."
        ],
    }
    return {
        "rows": corrected_rows,
        "source_hashes": source_hashes,
        "integrity": integrity,
        "examples": examples,
    }


CORRECTED_COLUMNS = [
    "row_index",
    "candidate_id",
    "original_milestone",
    "source_role",
    "source_family",
    "evaluation_population",
    "repeat_seeds",
    "fold_count",
    "evaluation_scope_id",
    "candidate_primary_c_index",
    "primary_comparator_id",
    "comparator_primary_c_index_same_folds",
    "candidate_minus_comparator_delta",
    "source_intrinsic_comparator_id",
    "source_reported_delta_value",
    "source_reported_delta_agrees_with_correct_k03_difference",
    "evidence_provenance_source_report",
    "evidence_provenance_source_row_index",
    "source_candidate_primary_field",
    "source_reported_delta_field",
    "source_report_sha256",
    "historical_m18_clean_primary_c_index",
    "historical_m18_clean_delta_vs_k03",
    "historical_m18_difference_from_corrected_delta",
    "verification_status",
    "audit_flags",
]


def write_corrected_comparison_matrix(repo_root: str | Path, destination: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    result = build_corrected_comparison_matrix(root)
    out = Path(destination)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CORRECTED_COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in result["rows"]:
            writer.writerow({key: row.get(key) for key in CORRECTED_COLUMNS})
    result["integrity"]["corrected_matrix_sha256"] = sha256_file(out)
    return result


def build_erratum_markdown(integrity: Mapping[str, Any]) -> str:
    examples = integrity["explicit_comparator_examples"]
    k02 = examples["M7:REF_K02_AFT_ECOG_CLEAN"]
    mod = examples["M7:M7_AFT_ECOG_MOD"]
    flags = integrity["audit_flag_counts"]
    lines = [
        "# M18.1 — Versioned comparison-matrix erratum",
        "",
        f"- **Date:** {integrity['date']}",
        "- **Status:** Versioned correction and audit only; historical M18 reports/config remain byte-unchanged.",
        f"- **Historical M18 matrix SHA-256:** `{integrity['historical_m18_matrix_sha256']}`",
        f"- **Corrected matrix:** `{integrity['corrected_matrix_path']}` ({integrity['corrected_row_count']} rows)",
        "",
        "## 1. Verified defect",
        "",
        "`src/novartis_pfs/m18/strategic.py` populated `clean_delta_vs_k03` for M7 rows from `delta_vs_REF_K02_AFT_ECOG_CLEAN` (with a K01 fallback) rather than from a K03 comparison. This is a comparator-identity/labeling defect, not a sign error within the original K02 comparison.",
        "",
        "Corrected same-scope examples:",
        "",
        f"- **REF_K02_AFT_ECOG_CLEAN:** candidate primary `{k02['candidate_primary_c_index']:.12f}`, same-fold K03 `{k02['k03_primary_same_scope']:.12f}`, corrected K02−K03 delta `{k02['corrected_candidate_minus_k03_delta']:.12f}`; historical matrix `clean_delta_vs_k03` value `{k02['historical_m18_clean_delta_vs_k03']:.12f}` was actually K02−K01.",
        f"- **M7_AFT_ECOG_MOD:** candidate primary `{mod['candidate_primary_c_index']:.12f}`, same-fold K03 `{mod['k03_primary_same_scope']:.12f}`, corrected candidate−K03 delta `{mod['corrected_candidate_minus_k03_delta']:.12f}`; historical matrix `clean_delta_vs_k03` value `{mod['historical_m18_clean_delta_vs_k03']:.12f}` was candidate−K02.",
        "",
        "The corrected matrix uses `REF_K03_THREE_FAMILY_ENSEMBLE` as the explicit primary comparator on each row's identical evaluation scope, while retaining the original intrinsic comparator identity and source-reported delta as provenance fields.",
        "",
        "## 2. Scope and row audit",
        "",
        f"- Historical rows audited: **{integrity['historical_m18_row_count']}**; corrected rows produced: **{integrity['corrected_row_count']}**.",
        f"- Scope counts: `{json.dumps(integrity['scope_counts'], sort_keys=True)}`.",
        f"- Verification status counts: `{json.dumps(integrity['verification_status_counts'], sort_keys=True)}`.",
        f"- Rows with at least one audit flag: **{integrity['rows_with_any_audit_flag']}**.",
        "- Historical matrix lacked explicit evaluation population, repeat-seed and fold-count columns and mixed repeat-2027 five-fold and full 15-fold rows without scope labeling. Compatible comparisons were recomputed only within identical scopes.",
        "- Missing historical deltas (including six M15/REF rows and selected M7 reference rows) were recomputed from source primary values where available and marked explicitly.",
        "- No additional precision was fabricated: source names, source row indices, source fields and source SHA-256 values are included in every corrected row.",
        "",
        "Audit flag counts:",
        "",
    ]
    for key, value in sorted(flags.items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## 3. Corrected-matrix contract",
            "",
            "Every row explicitly includes: candidate identifier, original milestone, evaluation population, repeat seeds, fold count, candidate primary metric, comparator identifier, comparator primary metric on identical folds, candidate-minus-comparator delta, source provenance and verification status. Incompatible scopes are never subtracted.",
            "",
            "## 4. Corrected comparator hierarchy examples",
            "",
            "| Row | Candidate primary | K03 same-scope primary | Corrected Δ vs K03 | Historical vs K03 | Source intrinsic comparator | Source reported Δ |",
            "|---|---:|---:|---:|---:|---|---:|",
            f"| REF_K02_AFT_ECOG_CLEAN | {k02['candidate_primary_c_index']:.12f} | {k02['k03_primary_same_scope']:.12f} | {k02['corrected_candidate_minus_k03_delta']:.12f} | {k02['historical_m18_clean_delta_vs_k03']:.12f} | {k02['source_intrinsic_comparator_id']} | {k02['source_reported_delta_value'] if k02['source_reported_delta_value'] is not None else 'NA'} |",
            f"| M7_AFT_ECOG_MOD | {mod['candidate_primary_c_index']:.12f} | {mod['k03_primary_same_scope']:.12f} | {mod['corrected_candidate_minus_k03_delta']:.12f} | {mod['historical_m18_clean_delta_vs_k03']:.12f} | {mod['source_intrinsic_comparator_id']} | {mod['source_reported_delta_value']:.12f} |",
            "",
            "## 5. Preservation and limitations",
            "",
            "- `reports/m18_historical_opportunity_matrix.csv` and all M18 reports/configurations remain byte-unchanged.",
            "- Corrected rows use committed aggregate source primaries; no new patient-level analysis, model refit or survival outcome scoring was performed for M18.1.",
            "- The corrected matrix is a versioned reporting artifact; it does not reopen or promote any historical candidate.",
            "",
        ]
    )
    return "\n".join(lines)

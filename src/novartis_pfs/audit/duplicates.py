"""Duplicate-candidate-key investigation and deterministic policy proposals."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from novartis_pfs.data.schema import SUPPLEMENTARY_SPECS

from .common import load_split_table, nonblank_mask

TABLES = ("ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR")
CANDIDATE_KEYS = {
    spec.name: list(spec.candidate_key_columns)
    for spec in SUPPLEMENTARY_SPECS
    if spec.name in TABLES
}


def _group_analysis(df: pd.DataFrame, keys: list[str]) -> dict[str, Any]:
    nonkey = [c for c in df.columns if c not in keys]
    groups = [g for _, g in df.groupby(keys, sort=False, dropna=False) if len(g) > 1]
    differing_patterns: Counter[tuple[str, ...]] = Counter()
    differing_counts: Counter[str] = Counter()
    blank_vs_value_counts: Counter[str] = Counter()
    exact_groups = 0
    conflicting_groups = 0
    for group in groups:
        if len(group.drop_duplicates()) == 1:
            exact_groups += 1
            continue
        conflicting_groups += 1
        diff_cols = tuple(
            col for col in nonkey if group[col].nunique(dropna=False) > 1
        )
        differing_patterns[diff_cols] += 1
        for col in diff_cols:
            differing_counts[col] += 1
            if nonblank_mask(group[col]).nunique() > 1:
                blank_vs_value_counts[col] += 1
    group_sizes = Counter(len(g) for g in groups)
    extra_rows = sum(len(g) - 1 for g in groups)
    return {
        "duplicate_key_groups": len(groups),
        "extra_candidate_key_rows": int(extra_rows),
        "exact_full_row_duplicate_groups": int(exact_groups),
        "conflicting_groups": int(conflicting_groups),
        "duplicate_group_size_distribution": {
            str(size): int(count) for size, count in sorted(group_sizes.items())
        },
        "differing_nonkey_column_group_counts": {
            str(col): int(count)
            for col, count in sorted(differing_counts.items())
        },
        "blank_vs_value_group_counts": {
            str(col): int(count)
            for col, count in sorted(blank_vs_value_counts.items())
        },
        "group_differing_column_pattern_counts": {
            "|".join(pattern) if pattern else "<none>": int(count)
            for pattern, count in sorted(
                differing_patterns.items(), key=lambda item: (-item[1], item[0])
            )
        },
    }


def build_duplicate_key_audit(data_root: str | Path) -> dict[str, Any]:
    tables: dict[str, Any] = {}
    for table in TABLES:
        df = load_split_table(data_root, f"train/{table}.csv")
        keys = CANDIDATE_KEYS[table]
        analysis = _group_analysis(df, keys)
        full_extra = int(len(df) - len(df.drop_duplicates()))
        analysis.update(
            {
                "source_table": f"train/{table}.csv",
                "rows": int(len(df)),
                "patients": int(df["USUBJID"].nunique()),
                "candidate_key_columns": keys,
                "exact_full_row_duplicate_extra_rows": full_extra,
                "candidate_key_is_not_assumed_unique": True,
            }
        )
        if table == "ECG":
            analysis["classification"] = {
                "same_day_repeated_conflicting_measurement_groups": analysis[
                    "conflicting_groups"
                ],
                "groups_with_any_measurement_difference": analysis[
                    "duplicate_key_groups"
                ],
                "interpretation": (
                    "All 13 duplicate-key groups share patient and ECGDAY but differ in one or more "
                    "ECG measurements; none are exact full-row duplicates. Treat as same-day repeated "
                    "conflicting measurements, not automatically as duplicate errors or unique visits."
                ),
            }
            analysis["proposed_deterministic_policy"] = {
                "raw_storage": "Preserve all rows unchanged; never silently drop or reorder.",
                "patient_day_measure": (
                    "For continuous ECG measurements, aggregate same patient-day finite values by median; "
                    "for QTINTERCAT, keep a unique valid category or mark patient-day ambiguous/missing "
                    "with a conflict flag when distinct categories conflict."
                ),
                "feature_aspect": (
                    "Emit conflict flags/record counts separately as acquisition-pattern diagnostics; "
                    "baseline/latest/change use deterministic patient-day aggregates on distinct days; "
                    "never choose among conflicting records by row order."
                ),
            }
        elif table == "ECOG":
            analysis["classification"] = {
                "same_day_conflicting_measurement_groups": analysis["conflicting_groups"],
                "interpretation": (
                    "One duplicate-key group shares patient and ECOGDAY but has two different ECOG "
                    "grades; no exact duplicate. Treat as conflicting same-day ordinal measurements."
                ),
            }
            analysis["proposed_deterministic_policy"] = {
                "raw_storage": "Preserve both rows; never silently drop or pick by row order.",
                "patient_day_measure": (
                    "If same patient-day valid grades agree, use that grade; if they conflict, set "
                    "patient-day ECOG to missing/ambiguous and emit a conflict flag. "
                    "A declared max-grade sensitivity analysis may be predeclared later, not chosen post hoc."
                ),
                "feature_aspect": (
                    "Expose conflict flag as a quality/acquisition diagnostic rather than a stable "
                    "clinical predictor; baseline/latest/change handle ambiguity explicitly."
                ),
            }
        elif table == "PriorMED":
            analysis["classification"] = {
                "conflicting_treatment_end_day_groups": analysis["conflicting_groups"],
                "interpretation": (
                    "Both duplicate-key groups share patient, masked PTMEDNAM and PTMEDSTARTDAY but "
                    "have different PTMEDENDDAY values; no exact duplicate. Treated as ambiguous "
                    "treatment-record end-date conflicts rather than unique key violations."
                ),
            }
            analysis["proposed_deterministic_policy"] = {
                "raw_storage": "Preserve both rows unchanged.",
                "ever_exposure": (
                    "Patient-level ever-class / any-prior-systemic-therapy indicators are invariant "
                    "to duplicate rows and may collapse by candidate key presence."
                ),
                "record_counts_and_duration": (
                    "Count distinct candidate-key groups (not physical rows) for course counts; if "
                    "a candidate-key group has conflicting endpoints, mark duration/time-since "
                    "ambiguous/missing for that group and emit a conflict flag; do not choose end date by row order."
                ),
                "response_reason": (
                    "If conflicting response/reason codes occur within a candidate-key group, treat "
                    "as ambiguous; never infer post-landmark values."
                ),
            }
        elif table == "PriorRAD":
            n_loc_diff = analysis["differing_nonkey_column_group_counts"].get("RADIOLOC", 0)
            n_end_diff = analysis["differing_nonkey_column_group_counts"].get("RADIOENDDAY", 0)
            n_set_diff = analysis["differing_nonkey_column_group_counts"].get("RADIOSET", 0)
            n_loc_only = analysis["group_differing_column_pattern_counts"].get("RADIOLOC", 0)
            analysis["classification"] = {
                "groups_with_multiple_locations": int(n_loc_diff),
                "groups_with_locations_and_end_day_difference": int(
                    analysis["group_differing_column_pattern_counts"].get(
                        "RADIOENDDAY|RADIOLOC", 0
                    )
                ),
                "groups_with_location_difference_only": int(n_loc_only),
                "groups_with_setting_difference_only": int(
                    analysis["group_differing_column_pattern_counts"].get("RADIOSET", 0)
                ),
                "groups_with_any_location_difference": int(n_loc_diff),
                "groups_with_any_end_day_difference": int(n_end_diff),
                "groups_with_any_setting_difference": int(n_set_diff),
                "interpretation": (
                    "Most duplicate-key rows share patient and RADIOSTARTDAY but differ in RADIOLOC "
                    "(with or without RADIOENDDAY), consistent with multiple anatomical locations or "
                    "multiple courses on the same start day; one group differs only in RADIOSET "
                    "(including blank) and is ambiguous. No exact full-row duplicates; do not collapse "
                    "multi-location rows into one."
                ),
            }
            analysis["proposed_deterministic_policy"] = {
                "raw_storage": "Preserve all rows; do not deduplicate by start day.",
                "ever_exposure_and_sites": (
                    "Patient-level ever-radiotherapy and site indicators use sets across all rows; "
                    "count distinct candidate-key groups only as a diagnostic, while retaining multiple "
                    "location rows as distinct procedure aspects."
                ),
                "duration_time_since": (
                    "Aggregate only from known start/end endpoints per row; no endpoint imputation. "
                    "Where a same-start group has conflicting RADIOSET, mark setting ambiguous; "
                    "where end dates differ, retain row-level durations and flag conflict; never pick by row order."
                ),
            }
        elif table == "PriorSUR":
            analysis["classification"] = {
                "same_day_conflicting_residual_status_groups": analysis[
                    "conflicting_groups"
                ],
                "interpretation": (
                    "All 8 duplicate-key groups share patient and SURGERYDAY but differ only in "
                    "SURGERYRESIDIS; no exact duplicate. Observed conflicts include binary 0 vs 1, "
                    "binary vs 99 unknown, and blank vs 0; treated as ambiguous same-day residual status."
                ),
            }
            analysis["proposed_deterministic_policy"] = {
                "raw_storage": "Preserve all rows unchanged.",
                "ever_surgery": (
                    "Patient-level any-prior-surgery indicator is invariant to duplicate rows."
                ),
                "residual_status": (
                    "Use residual disease indicators only when all nonblank values in a same-day group "
                    "agree and no blank/unknown conflict exists; otherwise mark patient-day residual "
                    "ambiguous/missing and emit a conflict flag. Never pick by row order; keep 98 and 99 "
                    "distinct from binary 0/1."
                ),
            }
        tables[table] = analysis

    return {
        "schema_version": "m2-duplicate-key-audit-v1",
        "scope": {
            "source_split": "train registry only",
            "tables_investigated": list(TABLES),
            "raw_files_modified": False,
            "records_silently_discarded": False,
            "candidate_keys_are_not_assumed_unique": True,
        },
        "summary": {
            "duplicate_key_groups_total": int(
                sum(t["duplicate_key_groups"] for t in tables.values())
            ),
            "extra_candidate_key_rows_total": int(
                sum(t["extra_candidate_key_rows"] for t in tables.values())
            ),
            "exact_full_row_duplicate_extra_rows_total": int(
                sum(t["exact_full_row_duplicate_extra_rows"] for t in tables.values())
            ),
            "conflicting_groups_total": int(
                sum(t["conflicting_groups"] for t in tables.values())
            ),
        },
        "tables": tables,
    }

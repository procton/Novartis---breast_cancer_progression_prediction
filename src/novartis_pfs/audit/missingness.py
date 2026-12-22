"""Semantic missingness and prior-treatment-history audits (aggregate only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    count_stats,
    load_split_table,
    nonblank_mask,
    nonzero_mask,
    numeric_issues,
    quantile_stats,
    rate,
    to_builtin,
    value_counts_dict,
)


def _parse_numeric(series: pd.Series) -> pd.Series:
    stripped = series.str.strip()
    return pd.to_numeric(stripped.where(stripped.ne(""), None), errors="coerce")


def _cat_summary(df: pd.DataFrame, column: str) -> dict[str, Any]:
    series = df[column]
    stripped = series.str.strip()
    nonblank = nonblank_mask(series)
    observed = sorted(stripped[nonblank].unique().tolist())
    patients_by_value: dict[str, int] = {}
    for value in observed:
        patients_by_value[str(value)] = int(
            df.loc[stripped == value, "USUBJID"].nunique()
        )
    return {
        "rows_by_value_including_blank": value_counts_dict(series),
        "patients_by_nonblank_value": patients_by_value,
        "observed_nonblank_values": [str(value) for value in observed],
        "nonblank_rows": int(nonblank.sum()),
        "blank_rows": int((~nonblank).sum()),
        "nonblank_patients": int(df.loc[nonblank, "USUBJID"].nunique()),
        "blank_only_patients": int(
            df.groupby("USUBJID")[column]
            .apply(lambda s: not bool(nonblank_mask(s).any()))
            .sum()
        ),
    }


def _count_detail_analysis(
    df: pd.DataFrame,
    count_column: str,
    soc_prefix: str,
    hlg_prefix: str | None,
) -> dict[str, Any]:
    counts, finite_count = numeric_issues(df[count_column])
    count_series = _parse_numeric(df[count_column])
    positive = count_series > 0
    zero = count_series == 0
    detail_columns = [
        c
        for c in df.columns
        if c.startswith(soc_prefix) or (hlg_prefix and c.startswith(hlg_prefix))
    ]
    soc_columns = [c for c in detail_columns if c.startswith(soc_prefix)]
    hlg_columns = (
        [c for c in detail_columns if c.startswith(hlg_prefix)] if hlg_prefix else []
    )

    def _nonzero_count(columns: list[str]) -> pd.Series:
        if not columns:
            return pd.Series(0, index=df.index)
        return df[columns].apply(lambda s: nonzero_mask(s).astype(int)).sum(axis=1)

    def _nonblank_count(columns: list[str]) -> pd.Series:
        if not columns:
            return pd.Series(0, index=df.index)
        return df[columns].apply(lambda s: nonblank_mask(s).astype(int)).sum(axis=1)

    nonzero_details = _nonzero_count(detail_columns)
    nonblank_details = _nonblank_count(detail_columns)
    nonzero_soc = _nonzero_count(soc_columns)
    nonzero_hlg = _nonzero_count(hlg_columns)
    positive_series = count_series[positive]
    value_dist = (
        positive_series.astype(int).value_counts().sort_index() if len(positive_series) else pd.Series(dtype=int)
    )
    # Include zero in the count value distribution for readability.
    full_dist = count_series.dropna().astype(int).value_counts().sort_index()
    result: dict[str, Any] = {
        "count_column": count_column,
        "count_nonblank_rows": counts["nonblank"],
        "count_blank_rows": counts["blank"],
        "count_non_numeric_rows": counts["non_numeric"],
        "count_non_finite_rows": counts["non_finite"],
        "count_min": float(count_series.min()) if len(count_series.dropna()) else None,
        "count_max": float(count_series.max()) if len(count_series.dropna()) else None,
        "count_sum": float(count_series.sum()) if len(count_series.dropna()) else None,
        "count_value_distribution_rows": {
            str(int(k)): int(v) for k, v in full_dist.items()
        },
        "count_zero_patients": int(zero.sum()),
        "count_positive_patients": int(positive.sum()),
        "detail_column_count": len(detail_columns),
        "soc_detail_column_count": len(soc_columns),
        "hlg_detail_column_count": len(hlg_columns),
        "all_detail_blank_rows": int((nonblank_details == 0).sum()),
        "all_detail_zero_or_blank_rows": int((nonzero_details == 0).sum()),
        "positive_count_with_all_details_blank": int(
            (positive & (nonblank_details == 0)).sum()
        ),
        "positive_count_with_no_nonzero_detail": int(
            (positive & (nonzero_details == 0)).sum()
        ),
        "positive_count_without_soc_nonzero_detail": int(
            (positive & (nonzero_soc == 0)).sum()
        ),
        "positive_count_without_hlg_nonzero_detail": (
            int((positive & (nonzero_hlg == 0)).sum()) if hlg_prefix else None
        ),
        "zero_count_with_any_nonblank_detail": int(
            (zero & (nonblank_details > 0)).sum()
        ),
        "zero_count_with_any_nonzero_detail": int(
            (zero & (nonzero_details > 0)).sum()
        ),
        "nonzero_detail_slots_per_positive_row": count_stats(
            nonzero_details[positive]
        ),
        "nonzero_detail_slots_per_zero_row": count_stats(nonzero_details[zero]),
    }
    if positive_series is not None and len(positive_series):
        result["positive_count_value_distribution_rows"] = {
            str(int(k)): int(v) for k, v in value_dist.items()
        }
    return result


def _measurement_missingness(data_root: str | Path) -> dict[str, Any]:
    table_specs = {
        "VS": ("VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"]),
        "ECOG": ("ECOGDAY", ["ECOG"]),
        "ECG": (
            "ECGDAY",
            [
                "QTCFTIME",
                "QTINTERV",
                "QTINTERCAT",
                "QRSINTERV",
                "PRINTERV",
                "RRINTERV",
                "EGHEARTRAT",
            ],
        ),
        "QS1": ("QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
        "QS2": ("QSDAY", ["SCORE4", "SCORE5"]),
    }
    output: dict[str, Any] = {}
    for table, (_day_col, measurements) in table_specs.items():
        df = load_split_table(data_root, f"train/{table}.csv")
        table_patients = int(df["USUBJID"].nunique())
        measurement_summary: dict[str, Any] = {}
        for col in measurements:
            nonblank = nonblank_mask(df[col])
            patients_any = int(df.loc[nonblank, "USUBJID"].nunique())
            measurement_summary[col] = {
                "total_table_rows": int(len(df)),
                "nonblank_records": int(nonblank.sum()),
                "blank_records": int((~nonblank).sum()),
                "blank_rate_records": rate(int((~nonblank).sum()), len(df)),
                "patients_with_any_measurement": patients_any,
                "patients_with_table_record_but_no_measurement": table_patients
                - patients_any,
            }
        output[table] = {
            "rows": int(len(df)),
            "patients_with_table_records": table_patients,
            "patients_without_table_records": 1146 - table_patients,
            "measurements": measurement_summary,
        }
    return output


def _patient_unique_count(df: pd.DataFrame, mask: pd.Series) -> int:
    return int(df.loc[mask, "USUBJID"].nunique())


def _rows_per_patient_summary(df: pd.DataFrame) -> dict[str, Any]:
    counts = df.groupby("USUBJID").size()
    return {
        **count_stats(counts),
        "patients_with_single_row": int((counts == 1).sum()),
        "patients_with_multiple_rows": int((counts >= 2).sum()),
    }


def _numeric_day_summary(series: pd.Series) -> dict[str, Any]:
    counts, finite = numeric_issues(series)
    return {
        "nonblank_rows": counts["nonblank"],
        "blank_rows": counts["blank"],
        "non_numeric_rows": counts["non_numeric"],
        "non_finite_rows": counts["non_finite"],
        "gt_99_rows": int((finite > 99).sum()),
        "lt_0_rows": int((finite < 0).sum()),
        "eq_0_rows": int((finite == 0).sum()),
        "gt_0_rows": int((finite > 0).sum()),
        "quantiles": quantile_stats(finite),
    }


def _chronology(
    df: pd.DataFrame,
    start_col: str,
    end_col: str,
) -> tuple[dict[str, Any], pd.Series, pd.Series]:
    start = _parse_numeric(df[start_col])
    end = _parse_numeric(df[end_col])
    both = start.notna() & end.notna()
    duration = end[both] - start[both]
    result = {
        "start_day_summary": _numeric_day_summary(df[start_col]),
        "end_day_summary": _numeric_day_summary(df[end_col]),
        "both_endpoints_known_rows": int(both.sum()),
        "both_endpoints_known_patients": int(df.loc[both, "USUBJID"].nunique()),
        "duration_known_rows": int(len(duration)),
        "duration_known_patients": int(df.loc[both, "USUBJID"].nunique()),
        "duration_negative_rows": int((duration < 0).sum()),
        "duration_zero_rows": int((duration == 0).sum()),
        "duration_positive_rows": int((duration > 0).sum()),
        "duration_quantiles": quantile_stats(duration),
        "end_lt_start_rows": int((both & (end < start)).sum()),
        "end_lt_start_patients": int(
            df.loc[both & (end < start), "USUBJID"].nunique()
        ),
        "end_eq_start_rows": int((both & (end == start)).sum()),
        "end_gt_start_rows": int((both & (end > start)).sum()),
        "start_blank_end_present_rows": int((start.isna() & end.notna()).sum()),
        "start_present_end_blank_rows": int((start.notna() & end.isna()).sum()),
        "both_days_blank_rows": int((start.isna() & end.isna()).sum()),
    }
    return result, start, end


def analyze_prior_history(data_root: str | Path) -> dict[str, Any]:
    train_main = load_split_table(data_root, "train.csv")
    total_patients = int(len(train_main))

    # PriorMED
    med = load_split_table(data_root, "train/PriorMED.csv")
    med_patients = int(med["USUBJID"].nunique())
    med_chronology, med_start, med_end = _chronology(
        med, "PTMEDSTARTDAY", "PTMEDENDDAY"
    )
    med_duration_mask = med_start.notna() & med_end.notna() & (med_end >= med_start)
    med_end_blank = ~nonblank_mask(med["PTMEDENDDAY"])
    med_bresp_blank = ~nonblank_mask(med["PTMEDBRESP"])
    med_reas_blank = ~nonblank_mask(med["PTMEDREAS"])
    med_summary = {
        "source_table": "PriorMED.csv",
        "rows": int(len(med)),
        "patients_with_records": med_patients,
        "patients_without_records": total_patients - med_patients,
        "coverage_patients_of_total": rate(med_patients, total_patients),
        "rows_per_patient": _rows_per_patient_summary(med),
        "PTMEDNAM": _cat_summary(med, "PTMEDNAM"),
        "PTMEDSET": _cat_summary(med, "PTMEDSET"),
        "PTMEDBRESP": _cat_summary(med, "PTMEDBRESP"),
        "PTMEDREAS": _cat_summary(med, "PTMEDREAS"),
        "chronology": {
            **med_chronology,
            "documented_masking_note": (
                "Documentation states PTMEDENDDAY/PTMEDBRESP/PTMEDREAS are masked if treatment end >99. "
                "Observed end days >99 = 0; blank end/response/reason fields cannot be distinguished "
                "between ongoing treatment and post-landmark masking, so they are never imputed."
            ),
            "masked_or_unavailable_field_rows": {
                "end_day_blank_rows": int(med_end_blank.sum()),
                "bresp_blank_rows": int(med_bresp_blank.sum()),
                "reas_blank_rows": int(med_reas_blank.sum()),
                "end_blank_and_bresp_blank_rows": int(
                    (med_end_blank & med_bresp_blank).sum()
                ),
                "end_blank_and_reas_blank_rows": int(
                    (med_end_blank & med_reas_blank).sum()
                ),
                "end_bresp_reas_all_blank_rows": int(
                    (med_end_blank & med_bresp_blank & med_reas_blank).sum()
                ),
                "end_bresp_or_reas_any_blank_rows": int(
                    (med_end_blank | med_bresp_blank | med_reas_blank).sum()
                ),
            },
        },
        "patient_level_support_counts": {
            "patients_with_any_prior_med_record": med_patients,
            "patients_with_known_start_day": int(
                med.loc[med_start.notna(), "USUBJID"].nunique()
            ),
            "patients_with_known_end_day": int(
                med.loc[med_end.notna(), "USUBJID"].nunique()
            ),
            "patients_with_valid_known_duration": int(
                med.loc[med_duration_mask, "USUBJID"].nunique()
            ),
            "patients_with_known_setting": int(
                med.loc[nonblank_mask(med["PTMEDSET"]), "USUBJID"].nunique()
            ),
            "patients_with_known_response": int(
                med.loc[nonblank_mask(med["PTMEDBRESP"]), "USUBJID"].nunique()
            ),
            "patients_with_progression_induced_reason": int(
                med.loc[med["PTMEDREAS"].str.strip() == "1", "USUBJID"].nunique()
            ),
            "patients_with_known_reason": int(
                med.loc[nonblank_mask(med["PTMEDREAS"]), "USUBJID"].nunique()
            ),
            "patients_with_time_since_known_end_day": int(
                med.loc[med_end.notna(), "USUBJID"].nunique()
            ),
        },
        "documented_class_and_discrepancy_notes": [
            "PTMEDNAM is masked classes 1-6; observed training values are 1-5 with class 6 unobserved (no mapping inferred).",
            "PTMEDSET documented as 1=adjuvant, 2=neoadjuvant, 3=other; blank preserved.",
            "PTMEDBRESP documented as 1=CR, 2=PR, 3=stable, 4=progression; blank preserved.",
            "PTMEDREAS documented as 1=progression-induced, 2=other; blank preserved.",
            "Negative durations indicate end<start chronology anomalies; these rows are flagged, not corrected.",
        ],
    }

    # PriorRAD
    rad = load_split_table(data_root, "train/PriorRAD.csv")
    rad_patients = int(rad["USUBJID"].nunique())
    rad_chronology, rad_start, rad_end = _chronology(
        rad, "RADIOSTARTDAY", "RADIOENDDAY"
    )
    rad_distinct_starts = rad.groupby("USUBJID")["RADIOSTARTDAY"].apply(
        lambda s: s[nonblank_mask(s)].nunique()
    )
    rad_distinct_locs = rad.groupby("USUBJID")["RADIOLOC"].apply(
        lambda s: s[nonblank_mask(s)].nunique()
    )
    rad_summary = {
        "source_table": "PriorRAD.csv",
        "rows": int(len(rad)),
        "patients_with_records": rad_patients,
        "patients_without_records": total_patients - rad_patients,
        "coverage_patients_of_total": rate(rad_patients, total_patients),
        "rows_per_patient": _rows_per_patient_summary(rad),
        "distinct_start_days_per_patient": count_stats(rad_distinct_starts),
        "patients_with_multiple_distinct_start_days": int(
            (rad_distinct_starts >= 2).sum()
        ),
        "patients_with_multiple_locations": int((rad_distinct_locs >= 2).sum()),
        "RADIOSET": _cat_summary(rad, "RADIOSET"),
        "RADIOLOC": _cat_summary(rad, "RADIOLOC"),
        "chronology": {
            **rad_chronology,
            "start_blank_end_present_rows": int(
                (rad_start.isna() & rad_end.notna()).sum()
            ),
            "documented_note": (
                "Missing start/end days are preserved; no end day is fabricated. "
                "Two rows have end day earlier than start day and are flagged, not corrected."
            ),
        },
        "patient_level_support_counts": {
            "patients_with_any_prior_radiotherapy_record": rad_patients,
            "patients_with_known_start_day": int(
                rad.loc[rad_start.notna(), "USUBJID"].nunique()
            ),
            "patients_with_known_end_day": int(
                rad.loc[rad_end.notna(), "USUBJID"].nunique()
            ),
            "patients_with_valid_known_duration": int(
                rad.loc[rad_start.notna() & rad_end.notna() & (rad_end >= rad_start), "USUBJID"].nunique()
            ),
            "patients_with_known_setting": int(
                rad.loc[nonblank_mask(rad["RADIOSET"]), "USUBJID"].nunique()
            ),
            "patients_with_known_location": int(
                rad.loc[nonblank_mask(rad["RADIOLOC"]), "USUBJID"].nunique()
            ),
        },
        "documented_class_and_discrepancy_notes": [
            "RADIOSET documented as 1=adjuvant, 2=neoadjuvant, 3=other; blank preserved.",
            "RADIOLOC documented as 1=nodes, 2=breast, 3=brain, 4=thorax, 5=abdomen, 6=other; training observes 1,2,3,4,6 (5 unobserved).",
            "Same-start-day rows can represent multiple anatomical locations or settings; see duplicate-key audit for policy.",
        ],
    }

    # PriorSUR
    sur = load_split_table(data_root, "train/PriorSUR.csv")
    sur_patients = int(sur["USUBJID"].nunique())
    sur_day_summary = _numeric_day_summary(sur["SURGERYDAY"])
    sur_res = sur["SURGERYRESIDIS"].str.strip()
    sur_nonblank = nonblank_mask(sur["SURGERYRESIDIS"])
    sur_summary = {
        "source_table": "PriorSUR.csv",
        "rows": int(len(sur)),
        "patients_with_records": sur_patients,
        "patients_without_records": total_patients - sur_patients,
        "coverage_patients_of_total": rate(sur_patients, total_patients),
        "rows_per_patient": _rows_per_patient_summary(sur),
        "SURGERYDAY": sur_day_summary,
        "SURGERYRESIDIS": {
            **_cat_summary(sur, "SURGERYRESIDIS"),
            "documented_encoding": "0=no residual disease; 1=yes residual disease; 98=not applicable; 99=unknown.",
        },
        "patient_level_support_counts": {
            "patients_with_any_prior_surgery_record": sur_patients,
            "patients_with_known_surgery_day": int(
                sur.loc[nonblank_mask(sur["SURGERYDAY"]), "USUBJID"].nunique()
            ),
            "patients_with_known_residual_binary_0_or_1": int(
                sur.loc[sur_res.isin({"0", "1"}), "USUBJID"].nunique()
            ),
            "patients_with_residual_not_applicable_98": int(
                sur.loc[sur_res == "98", "USUBJID"].nunique()
            ),
            "patients_with_residual_unknown_99": int(
                sur.loc[sur_res == "99", "USUBJID"].nunique()
            ),
            "patients_with_residual_blank": int(
                sur.loc[~sur_nonblank, "USUBJID"].nunique()
            ),
        },
        "documented_note": (
            "Unknown (99) and not-applicable (98) residual codes are distinct from binary 0/1 "
            "and from missing; missing day/residual fields are preserved."
        ),
    }

    return to_builtin(
        {
            "schema_version": "m2-prior-history-audit-v1",
            "scope": {
                "source_split": "train registry",
                "patients": total_patients,
                "test_placeholders_excluded": True,
            },
            "PriorMED": med_summary,
            "PriorRAD": rad_summary,
            "PriorSUR": sur_summary,
        }
    )


def build_missingness_audit(
    data_root: str | Path,
    feature_rows: list[dict[str, Any]],
    feature_summary: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    train = load_split_table(data_root, "train.csv")
    total_patients = int(len(train))

    column_summary = {
        row["column_name"]: {
            "missing_count": row["missing_count"],
            "missing_rate": row["missing_rate"],
            "nonmissing_count": row["nonmissing_count"],
            "zero_count": row["zero_count"],
            "nonzero_count": row["nonzero_count"],
            "missingness_pattern": row["missingness_pattern"],
            "support_status": row["support_status"],
        }
        for row in feature_rows
    }

    table_coverage: dict[str, Any] = {}
    for table in (
        "VS",
        "ECOG",
        "ECG",
        "QS1",
        "QS2",
        "PriorMED",
        "PriorRAD",
        "PriorSUR",
    ):
        df = load_split_table(data_root, f"train/{table}.csv")
        patients = int(df["USUBJID"].nunique())
        table_coverage[table] = {
            "rows": int(len(df)),
            "patients_with_records": patients,
            "patients_without_records": total_patients - patients,
            "coverage_patients_of_total": rate(patients, total_patients),
        }

    unknown_codes = {
        "ETHNIC": {
            "code_97_unknown_rows": int((train["ETHNIC"].str.strip() == "97").sum()),
            "code_98_other_rows": int((train["ETHNIC"].str.strip() == "98").sum()),
            "blank_rows": int((~nonblank_mask(train["ETHNIC"])).sum()),
            "documented_meaning": "1=Caucasian, 2=Black, 3=Asian, 97=unknown, 98=other.",
        },
        "HISTGRAD": {
            "code_99_unknown_rows": int((train["HISTGRAD"].str.strip() == "99").sum()),
            "blank_rows": int((~nonblank_mask(train["HISTGRAD"])).sum()),
            "documented_meaning": "Grades 1-4 ordinal; 99=unknown (not ordinal).",
        },
        "MENOSTAT_blank_rows": int((~nonblank_mask(train["MENOSTAT"])).sum()),
        "STAGEINIT_blank_rows": int((~nonblank_mask(train["STAGEINIT"])).sum()),
        "STAGEBSL_blank_rows": int((~nonblank_mask(train["STAGEBSL"])).sum()),
        "META_blank_rows": int((~nonblank_mask(train["META"])).sum()),
        "LOC_blank_rows": int((~nonblank_mask(train["LOC"])).sum()),
        "PriorSUR_SURGERYRESIDIS": {
            "code_98_not_applicable_rows": None,
            "code_99_unknown_rows": None,
            "blank_rows": None,
            "documented_meaning": "0=no residual disease, 1=yes residual disease, 98=not applicable, 99=unknown.",
        },
        "note": (
            "Only documented unknown/not-applicable codes are assigned semantic meaning. "
            "Masked clinical codes are not mapped or reconstructed."
        ),
    }

    prior = analyze_prior_history(data_root)
    sur_cat = prior["PriorSUR"]["SURGERYRESIDIS"]["rows_by_value_including_blank"]
    unknown_codes["PriorSUR_SURGERYRESIDIS"] = {
        "code_98_not_applicable_rows": int(sur_cat.get("98", 0)),
        "code_99_unknown_rows": int(sur_cat.get("99", 0)),
        "blank_rows": int(sur_cat.get("<blank>", 0)),
        "documented_meaning": "0=no residual disease, 1=yes residual disease, 98=not applicable, 99=unknown.",
    }

    pruned = {
        "SAECOUNT": _count_detail_analysis(train, "SAECOUNT", "SAESOC_", "SAEHLG_"),
        "CTCCOUNT": _count_detail_analysis(train, "CTCCOUNT", "CTCSOC_", "CTCHLG_"),
        "MHCOUNT": _count_detail_analysis(train, "MHCOUNT", "MHSOC_", "MHHLG_"),
        "CMCOUNT": _count_detail_analysis(train, "CMCOUNT", "CMATC_", None),
        "interpretation": (
            "Positive total counts can coexist with unavailable/blank masked code details "
            "(especially SAECOUNT: 18 patients with positive total and no nonzero detail slot; "
            "15 with all detail slots blank). Therefore missing detail slots must not be interpreted "
            "as zero events or absence of disease, and count totals must not be treated as complete "
            "coded detail. Conversely, CTCCOUNT/MHCOUNT detail blankness aligns with zero count, "
            "and CMATC uses literal '0' slots for absent codes. No imputation or reconstruction is performed."
        ),
    }
    # Add exact model-specific flags to make the explanation auditable.
    pruned["SAECOUNT_explanation"] = (
        "SAECOUNT>0 with all SAE detail slots blank or zero is a pruning/unavailable-code signal."
    )

    absent_slots = ["SAEHLG_13", "SAEHLG_22", "CMATC_65"]
    absent_verified = [
        col for col in absent_slots if col not in train.columns
    ]

    structural_absence = {
        "documented_schema_absent_slots": absent_slots,
        "verified_absent_in_train_main": absent_verified,
        "all_missing_columns": feature_summary["all_missing_columns"],
        "zero_only_columns_count": feature_summary["zero_only_count"],
        "constant_zero_complete_columns": feature_summary["constant_zero_complete_columns"],
        "zero_or_missing_columns": feature_summary["zero_or_missing_columns"],
        "zero_only_columns": feature_summary["zero_only_columns"],
        "documented_trial_structural_absence": ["QRSINTERV", "PRINTERV"],
        "documented_trial_structural_absence_note": (
            "QRSINTERV and PRINTERV are documented as structurally absent in the clinical trial domain. "
            "The provided six-row test fixture is synthetic; its schema fixture has nonblank values for "
            "these columns in three rows each and must not be interpreted as trial support or trial distribution."
        ),
        "test_placeholder_scope_note": (
            "Six synthetic test rows are excluded from all missingness/distribution estimates."
        ),
    }

    measurements = _measurement_missingness(data_root)

    med_masked = prior["PriorMED"]["chronology"]["masked_or_unavailable_field_rows"]
    temporally_masked = {
        "PriorMED": med_masked,
        "PriorRAD": {
            "start_blank_rows": prior["PriorRAD"]["chronology"]["start_day_summary"]["blank_rows"],
            "end_blank_rows": prior["PriorRAD"]["chronology"]["end_day_summary"]["blank_rows"],
            "both_days_blank_rows": prior["PriorRAD"]["chronology"]["both_days_blank_rows"],
            "start_present_end_blank_rows": prior["PriorRAD"]["chronology"]["start_present_end_blank_rows"],
        },
        "PriorSUR": {
            "surgery_day_blank_rows": prior["PriorSUR"]["SURGERYDAY"]["blank_rows"],
            "residual_status_blank_rows": prior["PriorSUR"]["SURGERYRESIDIS"]["blank_rows"],
        },
        "policy": (
            "Temporal masks and missing endpoints are preserved as missing; no future end date, "
            "response, or reason is imputed or reconstructed from post-landmark information."
        ),
    }

    documented_discrepancies = [
        "THERAPY5 is documented as GnRH analogue but has zero nonzero training support.",
        "All 60 zero-only columns consist of THERAPY5 + 56 CMATC_* slots + 3 SAEHLG_* slots; none are all-missing columns.",
        "MHCOUNT is present for all 1,146 rows including 228 zero counts; its MHSOC/MHHLG detail slots are blank for those 228 zero-count patients, consistent with documented blank detail behavior.",
        "CMCOUNT==0 occurs for 93 patients; their CMATC_* slots carry literal '0' rather than blank, and CMATC_65 is structurally absent.",
        "SAE detail slots are blank for 989 rows, including 15 rows with SAECOUNT>0; this is reported as pruned/unavailable-code missingness, not zero events.",
        "PriorMED PTMEDNAM class 6 is documented but unobserved; PriorRAD RADIOLOC site 5 is documented but unobserved.",
        "QTINTERCAT alignment with QTcF vs QT interval variables is reported in the longitudinal audit without forcing categories.",
    ]

    missingness = to_builtin(
        {
            "schema_version": "m2-missingness-audit-v1",
            "scope": {
                "source_split": "train registry",
                "patients": total_patients,
                "feature_columns_audited": len(feature_rows),
                "test_placeholders_excluded_from_estimates": True,
                "no_imputation_performed": True,
            },
            "column_missingness_summary": column_summary,
            "pattern_counts": feature_summary["missingness_pattern_counts"],
            "no_recorded_events": {
                "supplementary_table_coverage": table_coverage,
                "interpretation": (
                    "Absence of rows in a supplementary table means no recorded events in that source window; "
                    "it must not be equated automatically with confirmed clinical absence because collection "
                    "schedules and recording practices can differ across subjects and domains."
                ),
            },
            "unknown_and_na_codes": unknown_codes,
            "structural_absence": structural_absence,
            "pruned_or_unavailable_medical_codes": pruned,
            "missing_measurements_within_available_records": measurements,
            "temporally_masked_prior_fields": temporally_masked,
            "documented_discrepancies": documented_discrepancies,
        }
    )
    return missingness, prior

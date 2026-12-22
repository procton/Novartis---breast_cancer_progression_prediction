"""Longitudinal table and measurement audit (train registry only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .common import (
    count_stats,
    load_split_table,
    nonblank_mask,
    numeric_issues,
    quantile_stats,
    rate,
)

TOTAL_PATIENTS = 1146


def _parse_day(series: pd.Series) -> pd.Series:
    stripped = series.str.strip()
    return pd.to_numeric(stripped.where(stripped.ne(""), None), errors="coerce")


TABLE_SPECS: dict[str, dict[str, Any]] = {
    "VS": {
        "day_column": "VSTESTDAY",
        "measurements": {
            "HRTRATE": {"units": "bpm", "kind": "numeric", "direction": "No simple risk direction asserted; raw vital sign."},
            "DIABP": {"units": "mmHg", "kind": "numeric", "direction": "No simple risk direction asserted; raw vital sign."},
            "SYSBP": {"units": "mmHg", "kind": "numeric", "direction": "No simple risk direction asserted; raw vital sign."},
            "WEIGHT": {"units": "kg", "kind": "numeric", "direction": "No simple risk direction asserted; raw vital sign."},
            "HEIGHT": {"units": "cm", "kind": "numeric", "direction": "No simple risk direction asserted; raw vital sign."},
        },
    },
    "ECOG": {
        "day_column": "ECOGDAY",
        "measurements": {
            "ECOG": {
                "units": "grade 0-4",
                "kind": "ordinal_numeric",
                "direction": "Higher worse (0=fully active, 4=worst).",
            }
        },
    },
    "ECG": {
        "day_column": "ECGDAY",
        "measurements": {
            "QTCFTIME": {
                "units": "ms",
                "kind": "numeric",
                "direction": "QTcF interval; extreme high values retained as documented outliers.",
            },
            "QTINTERV": {"units": "ms", "kind": "numeric", "direction": "QT interval."},
            "QTINTERCAT": {
                "units": "category",
                "kind": "categorical",
                "direction": "Documented 1 <480, 2 480-500, 3 >500 ms; categorical, not slope.",
            },
            "QRSINTERV": {
                "units": "ms",
                "kind": "numeric",
                "direction": "QRS interval; documented structurally absent in trial domain.",
                "structural_trial_absent": True,
            },
            "PRINTERV": {
                "units": "ms",
                "kind": "numeric",
                "direction": "PR interval; documented structurally absent in trial domain.",
                "structural_trial_absent": True,
            },
            "RRINTERV": {"units": "ms", "kind": "numeric", "direction": "RR interval."},
            "EGHEARTRAT": {"units": "bpm", "kind": "numeric", "direction": "Heart rate."},
        },
    },
    "QS1": {
        "day_column": "QSDAY",
        "measurements": {
            "SCORE1": {"units": "0-100", "kind": "numeric", "direction": "Global health/QoL; higher better."},
            "SCORE2": {"units": "0-100", "kind": "numeric", "direction": "Function; higher better."},
            "SCORE3": {"units": "0-100", "kind": "numeric", "direction": "Symptom burden; higher worse."},
        },
    },
    "QS2": {
        "day_column": "QSDAY",
        "measurements": {
            "SCORE4": {"units": "0-100", "kind": "numeric", "direction": "Symptoms; higher worse."},
            "SCORE5": {"units": "0-100", "kind": "numeric", "direction": "Function; higher better."},
        },
    },
}


def _patient_day_stats(
    df: pd.DataFrame,
    day: pd.Series,
) -> dict[str, Any]:
    counts = df.groupby("USUBJID").size()
    day_frame = pd.DataFrame({"USUBJID": df["USUBJID"], "day": day})
    per_patient = day_frame.groupby("USUBJID")["day"].agg(["min", "max", "nunique"])
    spans = per_patient["max"] - per_patient["min"]
    distinct_pairs = int(
        day_frame.drop_duplicates(subset=["USUBJID", "day"]).shape[0]
    )
    repeated_patients = int(
        (
            counts.reindex(per_patient.index).fillna(0)
            > per_patient["nunique"]
        ).sum()
    )
    return {
        "rows": int(len(df)),
        "patients": int(df["USUBJID"].nunique()),
        "coverage_patients_of_total": rate(int(df["USUBJID"].nunique()), TOTAL_PATIENTS),
        "distinct_measurement_days": int(day.nunique()),
        "day_summary": quantile_stats(day),
        "records_per_patient": count_stats(counts),
        "distinct_days_per_patient": count_stats(per_patient["nunique"]),
        "patients_with_single_distinct_day": int((per_patient["nunique"] == 1).sum()),
        "patients_with_multiple_distinct_days": int(
            (per_patient["nunique"] >= 2).sum()
        ),
        "same_day_repeated_extra_rows": int(len(df) - distinct_pairs),
        "patients_with_same_day_repeated_records": repeated_patients,
        "patients_with_first_day_le_0": int((per_patient["min"] <= 0).sum()),
        "patients_with_any_day_le_0": int(
            df.loc[day <= 0, "USUBJID"].nunique()
        ),
        "patients_with_any_day_gt_0_le_99": int(
            df.loc[(day > 0) & (day <= 99), "USUBJID"].nunique()
        ),
        "rows_day_lt_0": int((day < 0).sum()),
        "rows_day_eq_0": int((day == 0).sum()),
        "rows_day_lt_or_eq_0": int((day <= 0).sum()),
        "rows_day_0_lt_lt_eq_99": int(((day > 0) & (day <= 99)).sum()),
        "rows_day_gt_99": int((day > 99).sum()),
        "first_observation_day_per_patient": quantile_stats(per_patient["min"]),
        "last_observation_day_per_patient": quantile_stats(per_patient["max"]),
        "observation_span_per_patient": quantile_stats(spans),
    }


def _measurement_audit(
    df: pd.DataFrame,
    day: pd.Series,
    table_patients: int,
    column: str,
    spec: dict[str, Any],
) -> dict[str, Any]:
    raw = df[column]
    valid = nonblank_mask(raw)
    parsed_counts, finite = numeric_issues(raw)
    valid_frame = pd.DataFrame(
        {"USUBJID": df["USUBJID"], "day": day, "valid": valid}
    )
    valid_only = valid_frame[valid_frame["valid"]]
    any_patients = int(valid_only["USUBJID"].nunique())
    base_only = valid_only[valid_only["day"] <= 0]
    fu_only = valid_only[(valid_only["day"] > 0) & (valid_only["day"] <= 99)]
    base_patients = int(base_only["USUBJID"].nunique())
    fu_patients = int(fu_only["USUBJID"].nunique())
    base_ids = set(base_only["USUBJID"].tolist())
    fu_ids = set(fu_only["USUBJID"].tolist())
    both_patients = len(base_ids & fu_ids)

    valid_days_by_patient = valid_only.groupby("USUBJID")["day"].nunique()
    valid_first_last = valid_only.groupby("USUBJID")["day"].agg(["min", "max"])
    valid_span = valid_first_last["max"] - valid_first_last["min"]
    records_by_patient = valid_only.groupby("USUBJID").size()

    is_numeric = spec["kind"] in {"numeric", "ordinal_numeric"}
    kind = spec["kind"]
    out_of_range_checks: dict[str, int | None] = {}
    if is_numeric:
        if table_patients and column == "ECOG":
            out_of_range_checks["outside_0_to_4"] = int(
                ((finite < 0) | (finite > 4)).sum()
            )
        elif table_patients and column in {
            "HRTRATE",
            "DIABP",
            "SYSBP",
            "WEIGHT",
            "HEIGHT",
        }:
            out_of_range_checks["nonpositive"] = int((finite <= 0).sum())
        elif table_patients and column in {
            "QTCFTIME",
            "QTINTERV",
            "QRSINTERV",
            "PRINTERV",
            "RRINTERV",
            "EGHEARTRAT",
        }:
            out_of_range_checks["nonpositive"] = int((finite <= 0).sum())
        elif table_patients and column in {
            "SCORE1",
            "SCORE2",
            "SCORE3",
            "SCORE4",
            "SCORE5",
        }:
            out_of_range_checks["outside_0_to_100"] = int(
                ((finite < 0) | (finite > 100)).sum()
            )
        if column == "QTCFTIME":
            out_of_range_checks["gt_500_ms"] = int((finite > 500).sum())
            out_of_range_checks["gt_600_ms"] = int((finite > 600).sum())
            out_of_range_checks["max_retained"] = float(finite.max()) if len(finite) else None
        if column == "QTINTERV":
            out_of_range_checks["gt_500_ms"] = int((finite > 500).sum())
        if column == "QRSINTERV":
            out_of_range_checks["gt_200_ms"] = int((finite > 200).sum())
        if column == "PRINTERV":
            out_of_range_checks["gt_400_ms"] = int((finite > 400).sum())
        if column == "RRINTERV":
            out_of_range_checks["lt_300_ms"] = int((finite < 300).sum())
        if column == "EGHEARTRAT":
            out_of_range_checks["lt_30_bpm"] = int((finite < 30).sum())
            out_of_range_checks["gt_220_bpm"] = int((finite > 220).sum())
    elif kind == "categorical" and column == "QTINTERCAT":
        cats = pd.to_numeric(raw.str.strip().where(raw.str.strip() != ""), errors="coerce")
        nonblank_cat = valid
        out_of_range_checks["outside_1_to_3"] = int(
            (nonblank_cat & ~cats.isin([1, 2, 3])).sum()
        )

    eligibility: dict[str, bool] = {}
    if any_patients > 0:
        eligibility["baseline_day_le_0"] = base_patients > 0
        eligibility["latest_through_day_99"] = True
        eligibility["change_both_baseline_and_followup"] = (
            is_numeric and both_patients > 0
        )
        eligibility["slope_at_least_2_distinct_days"] = (
            is_numeric and int((valid_days_by_patient >= 2).sum()) > 0
        )
    else:
        eligibility = {
            "baseline_day_le_0": False,
            "latest_through_day_99": False,
            "change_both_baseline_and_followup": False,
            "slope_at_least_2_distinct_days": False,
        }

    # QTINTERCAT alignment checks (computed only when CAT and interval both exist).
    threshold_alignment: dict[str, int] | None = None
    if column == "QTINTERCAT" and {"QTCFTIME", "QTINTERV"}.issubset(df.columns):
        cat = pd.to_numeric(raw.str.strip().where(valid, None), errors="coerce")
        def _expected_cat(values: pd.Series) -> pd.Series:
            return pd.Series(
                pd.NA,
                index=values.index,
                dtype="object",
            ).mask(
                values < 480, "1"
            ).mask((values >= 480) & (values <= 500), "2").mask(values > 500, "3")
        mismatches: dict[str, int] = {}
        for interval_col in ("QTCFTIME", "QTINTERV"):
            interval_counts, interval_vals = numeric_issues(df[interval_col])
            interval = pd.to_numeric(
                df[interval_col].str.strip().where(nonblank_mask(df[interval_col]), None),
                errors="coerce",
            )
            both = valid & interval.notna() & cat.notna()
            expected = _expected_cat(interval[both]).astype(str)
            actual = cat[both].astype(int).astype(str)
            mismatches[f"mismatch_vs_{interval_col}"] = int((expected != actual).sum())
        threshold_alignment = {
            **mismatches,
            "both_nonblank_rows_vs_QTINTERCAT": int(
                (valid & pd.to_numeric(df["QTINTERV"].str.strip().where(nonblank_mask(df["QTINTERV"]), None), errors="coerce").notna()).sum()
            ),
            "note": (
                "Documentation places QTINTERCAT thresholds in ms; counts compare its categories "
                "against QTCFTIME and QTINTERV without altering raw values."
            ),
        }

    structural = bool(spec.get("structural_trial_absent"))
    record: dict[str, Any] = {
        "measurement": column,
        "units_semantics": spec["units"],
        "direction_semantics": spec["direction"],
        "measurement_kind": kind,
        "nonblank_records": int(valid.sum()),
        "blank_records": int((~valid).sum()),
        "blank_rate_records": rate(int((~valid).sum()), len(df)),
        "non_numeric_nonblank_records": parsed_counts["non_numeric"],
        "non_finite_nonblank_records": parsed_counts["non_finite"],
        "patients_with_any_valid_measurement": any_patients,
        "patient_coverage_of_total": rate(any_patients, TOTAL_PATIENTS),
        "patient_coverage_of_table_patients": rate(any_patients, table_patients),
        "patients_with_table_record_but_no_valid_measurement": table_patients
        - any_patients,
        "valid_records_day_le_0": int(len(base_only)),
        "valid_records_day_gt_0_le_99": int(len(fu_only)),
        "patients_with_valid_day_le_0": base_patients,
        "patients_with_valid_day_gt_0_le_99": fu_patients,
        "patients_with_both_day_le_0_and_day_gt_0": both_patients,
        "patients_with_valid_records_on_ge2_distinct_days": int(
            (valid_days_by_patient >= 2).sum()
        ),
        "patients_with_valid_records_on_ge3_distinct_days": int(
            (valid_days_by_patient >= 3).sum()
        ),
        "valid_records_per_patient": count_stats(records_by_patient),
        "valid_days_per_patient": count_stats(valid_days_by_patient),
        "valid_first_day_per_patient": quantile_stats(valid_first_last["min"]),
        "valid_last_day_per_patient": quantile_stats(valid_first_last["max"]),
        "valid_observation_span_per_patient": quantile_stats(valid_span),
        "value_distribution": quantile_stats(finite) if is_numeric else None,
        "out_of_range_or_extreme_checks": out_of_range_checks,
        "candidate_aggregations": eligibility,
        "domain_support": (
            "registry_training_only_documented_trial_absent"
            if structural
            else "schema_present_both_trial_support_unverified"
        ),
    }
    if structural:
        record["structural_domain_note"] = (
            "Documented structurally absent in trial domain; exclude from F_SHARED by default; "
            "registry-only candidate pending explicit domain justification."
        )
    if threshold_alignment is not None:
        record["qtintercat_threshold_alignment"] = threshold_alignment
    return record


def build_longitudinal_audit(data_root: str | Path) -> dict[str, Any]:
    tables: dict[str, Any] = {}
    for table, table_spec in TABLE_SPECS.items():
        df = load_split_table(data_root, f"train/{table}.csv")
        day_column = table_spec["day_column"]
        day = _parse_day(df[day_column])
        if bool(day.isna().any()):
            raise ValueError(f"{table}.{day_column} contains non-numeric or blank day tokens")
        if int((day > 99).sum()) > 0:
            raise ValueError(f"{table}.{day_column} contains day >99")
        table_summary = _patient_day_stats(df, day)
        table_summary["day_column"] = day_column
        measurements: dict[str, Any] = {}
        for column, spec in table_spec["measurements"].items():
            measurements[column] = _measurement_audit(
                df, day, table_summary["patients"], column, spec
            )
        table_summary["measurements"] = measurements

        # Record-level consistency checks.
        consistency: dict[str, int] = {}
        if table == "VS" and {"SYSBP", "DIABP"}.issubset(df.columns):
            sysbp = pd.to_numeric(
                df["SYSBP"].str.strip().where(nonblank_mask(df["SYSBP"]), None),
                errors="coerce",
            )
            diabp = pd.to_numeric(
                df["DIABP"].str.strip().where(nonblank_mask(df["DIABP"]), None),
                errors="coerce",
            )
            both = sysbp.notna() & diabp.notna()
            consistency["records_SYSBP_lt_DIABP"] = int((both & (sysbp < diabp)).sum())
            consistency["records_MISSING_SYSBP_or_DIABP"] = int((~both).sum())
        if table == "ECG":
            valid_cols = {
                c: pd.to_numeric(
                    df[c].str.strip().where(nonblank_mask(df[c]), None),
                    errors="coerce",
                )
                for c in [
                    "QTCFTIME",
                    "QTINTERV",
                    "QTINTERCAT",
                    "QRSINTERV",
                    "PRINTERV",
                    "RRINTERV",
                    "EGHEARTRAT",
                ]
                if c in df.columns
            }
            consistency["records_missing_QTCFTIME"] = int(valid_cols["QTCFTIME"].isna().sum())
            consistency["records_missing_QTINTERCAT"] = int(valid_cols["QTINTERCAT"].isna().sum())
            consistency["records_missing_QRSINTERV"] = int(valid_cols["QRSINTERV"].isna().sum())
            consistency["records_missing_PRINTERV"] = int(valid_cols["PRINTERV"].isna().sum())
            consistency["records_QTCFTIME_gt_500"] = int((valid_cols["QTCFTIME"] > 500).sum())
            consistency["records_QTINTERV_gt_500"] = int((valid_cols["QTINTERV"] > 500).sum())
            consistency["records_QRSINTERV_gt_200"] = int((valid_cols["QRSINTERV"] > 200).sum())
            consistency["records_PRINTERV_gt_400"] = int((valid_cols["PRINTERV"] > 400).sum())
        table_summary["record_level_consistency"] = consistency
        table_summary["proposed_deterministic_policy"] = {
            "patient_day_aggregation": (
                "Aggregate repeated same-day records deterministically: median for continuous numeric "
                "measures; unique valid category for categorical measures, and missing/ambiguous with "
                "conflict flag if categorical values conflict. Never select by row order."
            ),
            "baseline_rule": (
                "Baseline = patient-day aggregate on the latest distinct day <=0 (Day 0 included; negative "
                "days are prior history). Post-Day-0 observations are never labeled baseline."
            ),
            "latest_rule": (
                "Latest = patient-day aggregate on the latest distinct day <=99; timing relative to Day 0 "
                "is retained so early post-start values are not confused with baseline."
            ),
            "change_rule": (
                "Change = latest <=99 minus baseline <=0 only when both endpoints exist and are valid on "
                "distinct days; never impute a missing endpoint and never extrapolate beyond Day 99."
            ),
            "slope_rule": (
                "Slope = ordinary least-squares slope over patient-day aggregates with >=2 distinct valid "
                "days; no slope when fewer than 2 distinct days; flag sparse support."
            ),
            "missingness_rule": (
                "Keep blanks as missing at the data layer; no blanket zero imputation; any later "
                "preprocessing is fit inside training folds only."
            ),
            "duplicate_policy_reference": "See reports/m2_duplicate_key_audit.json.",
        }
        tables[table] = table_summary

    return {
        "schema_version": "m2-longitudinal-audit-v1",
        "scope": {
            "source_split": "train registry only",
            "total_training_patients": TOTAL_PATIENTS,
            "test_placeholders_excluded_from_distribution_estimates": True,
            "no_imputation_or_feature_implementation": True,
        },
        "tables": tables,
    }

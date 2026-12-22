"""Comprehensive 293-column feature audit for the training registry table."""

from __future__ import annotations

import json
import re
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
    value_counts_dict,
)

ID_RE = re.compile(r"^[0-9a-f]{16}$")

FIXED_COLUMNS: dict[str, dict[str, str]] = {
    "USUBJID": {
        "semantics": "Patient identifier (opaque study subject code).",
        "encoding": "16-character lowercase hexadecimal string; never a predictor.",
        "data_type": "identifier",
    },
    "STUDYTYPE": {
        "semantics": "Study type routing metadata (1=trial, 2=registry).",
        "encoding": "1=trial; 2=registry; training is constant 2.",
        "data_type": "routing_metadata",
    },
    "ETHNIC": {
        "semantics": "Self-reported ethnic category.",
        "encoding": "1=Caucasian; 2=Black; 3=Asian; 97=unknown; 98=other (categorical, not ordinal).",
        "data_type": "categorical",
    },
    "MENOSTAT": {
        "semantics": "Menopausal status at baseline.",
        "encoding": "1=pre/peri-menopausal; 2=post-menopausal (categorical).",
        "data_type": "categorical",
    },
    "AGEGROUP": {
        "semantics": "Age group category.",
        "encoding": "1=<50; 2=50-<60; 3=60-<70; 4=70-<80; 5=>=80 years (ordinal category).",
        "data_type": "categorical",
    },
    "STAGEINIT": {
        "semantics": "AJCC disease stage at initial diagnosis.",
        "encoding": "0; 1=IA; 2=IB; 3=IIA; 4=IIB; 5=IIIA; 6=IIIB; 7=IIIC; 8=IV (ordinal 0-8).",
        "data_type": "categorical",
    },
    "STAGEINITDAY": {
        "semantics": "Day of initial disease staging relative to baseline.",
        "encoding": "Numeric day; negative days are pre-baseline history; feature day <=99.",
        "data_type": "feature_day_numeric",
    },
    "STAGEBSL": {
        "semantics": "AJCC disease stage at baseline.",
        "encoding": "0; 1=IA; 2=IB; 3=IIA; 4=IIB; 5=IIIA; 6=IIIB; 7=IIIC; 8=IV (ordinal 0-8).",
        "data_type": "categorical",
    },
    "META": {
        "semantics": "Metastatic disease indicator.",
        "encoding": "Binary 0/1; blank is missing.",
        "data_type": "binary_indicator",
    },
    "LOC": {
        "semantics": "Locoregional disease indicator.",
        "encoding": "Binary 0/1; blank is missing.",
        "data_type": "binary_indicator",
    },
    "HISTGRAD": {
        "semantics": "Histological tumor grade at baseline.",
        "encoding": "1-4 ordinal grade; 99=unknown (not an ordinal grade).",
        "data_type": "categorical",
    },
    "AEACNRIB": {
        "semantics": "Masked adverse-event action-taken category.",
        "encoding": "Masked categorical code 1/2 or blank; no semantic mapping inferred.",
        "data_type": "categorical",
    },
    "SAECOUNT": {
        "semantics": "Reported count of retained coded serious adverse events.",
        "encoding": "Nonnegative integer count; positive totals can coexist with unavailable coded detail slots.",
        "data_type": "count",
    },
    "CTCCOUNT": {
        "semantics": "Reported count of retained coded CTC toxicities.",
        "encoding": "Nonnegative integer count; detail slots are blank when count is zero.",
        "data_type": "count",
    },
    "MHCOUNT": {
        "semantics": "Reported count of retained coded medical-history conditions.",
        "encoding": "Nonnegative integer count; present for all training rows even when zero.",
        "data_type": "count",
    },
    "CMCOUNT": {
        "semantics": "Reported count of concomitant medications.",
        "encoding": "Nonnegative integer count; observed for all training rows.",
        "data_type": "count",
    },
    "THERAPY1": {
        "semantics": "Therapy-class indicator: SERD (Fulvestrant).",
        "encoding": "Binary 0/1.",
        "data_type": "binary_indicator",
    },
    "THERAPY2": {
        "semantics": "Therapy-class indicator: non-steroidal aromatase inhibitor (Anastrozole/Letrozole).",
        "encoding": "Binary 0/1.",
        "data_type": "binary_indicator",
    },
    "THERAPY3": {
        "semantics": "Therapy-class indicator: steroidal aromatase inhibitor (Exemestane).",
        "encoding": "Binary 0/1.",
        "data_type": "binary_indicator",
    },
    "THERAPY4": {
        "semantics": "Therapy-class indicator: chemotherapy.",
        "encoding": "Binary 0/1.",
        "data_type": "binary_indicator",
    },
    "THERAPY5": {
        "semantics": "Therapy-class indicator documented as GnRH analogue (Goserelin).",
        "encoding": "Binary 0/1; documented class has no nonzero training support.",
        "data_type": "binary_indicator",
    },
}

ALLOWED_CATEGORIES: dict[str, set[str]] = {
    "STUDYTYPE": {"1", "2"},
    "ETHNIC": {"1", "2", "3", "97", "98"},
    "MENOSTAT": {"1", "2"},
    "AGEGROUP": {"1", "2", "3", "4", "5"},
    "STAGEINIT": {"0", "1", "2", "3", "4", "5", "6", "7", "8"},
    "STAGEBSL": {"0", "1", "2", "3", "4", "5", "6", "7", "8"},
    "META": {"0", "1"},
    "LOC": {"0", "1"},
    "HISTGRAD": {"1", "2", "3", "4", "99"},
    "AEACNRIB": {"1", "2"},
}

COUNT_COLUMNS = {"SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"}
BINARY_COLUMNS = {"META", "LOC"} | {
    f"METALOC{i}" for i in range(1, 7)
} | {f"THERAPY{i}" for i in range(1, 6)}
SHARED_BASELINE_COLUMNS = {
    "ETHNIC",
    "MENOSTAT",
    "AGEGROUP",
    "STAGEINIT",
    "STAGEINITDAY",
    "STAGEBSL",
    "META",
    "LOC",
    "HISTGRAD",
} | {f"METALOC{i}" for i in range(1, 7)} | {
    f"RECSTATUS{i}" for i in range(1, 4)
}
SHARED_THERAPY_COLUMNS = {f"THERAPY{i}" for i in range(1, 5)}


def _prefix_semantics(column: str) -> tuple[str, str, str] | None:
    if column.startswith("METALOC"):
        slot = column[len("METALOC") :]
        return (
            "Masked metastatic anatomical-site indicator slot.",
            f"Masked site slot {slot}; binary 0/1; no site-code mapping inferred.",
            "binary_indicator",
        )
    if column.startswith("RECSTATUS"):
        slot = column[len("RECSTATUS") :]
        return (
            "Masked receptor-status category slot.",
            f"Masked categorical receptor slot {slot}; no code mapping inferred.",
            "categorical",
        )
    if column.startswith("SAESOC_"):
        slot = column.split("_", 1)[1]
        return (
            "Masked serious-adverse-event system-organ-class code slot.",
            f"Masked categorical code slot {slot}; not ordinal; all 17 SAESOC slots are present in schema.",
            "masked_category_code_slot",
        )
    if column.startswith("SAEHLG_"):
        slot = column.split("_", 1)[1]
        return (
            "Masked serious-adverse-event high-level-group code slot.",
            f"Masked categorical code slot {slot}; not ordinal; slots 13 and 22 are structurally absent from schema.",
            "masked_category_code_slot",
        )
    if column.startswith("CTCSOC_"):
        slot = column.split("_", 1)[1]
        return (
            "Masked CTC toxicity system-organ-class code slot.",
            f"Masked categorical code slot {slot}; not ordinal; blank when CTCCOUNT is zero.",
            "masked_category_code_slot",
        )
    if column.startswith("CTCHLG_"):
        slot = column.split("_", 1)[1]
        return (
            "Masked CTC toxicity high-level-group code slot.",
            f"Masked categorical code slot {slot}; not ordinal; blank when CTCCOUNT is zero.",
            "masked_category_code_slot",
        )
    if column.startswith("MHSOC_"):
        slot = column.split("_", 1)[1]
        return (
            "Masked medical-history system-organ-class code slot.",
            f"Masked categorical code slot {slot}; not ordinal; blank when MHCOUNT is zero.",
            "masked_category_code_slot",
        )
    if column.startswith("MHHLG_"):
        slot = column.split("_", 1)[1]
        return (
            "Masked medical-history high-level-group code slot.",
            f"Masked categorical code slot {slot}; not ordinal; blank when MHCOUNT is zero.",
            "masked_category_code_slot",
        )
    if column.startswith("CMATC_"):
        slot = column.split("_", 1)[1]
        return (
            "Masked concomitant-medication ATC code slot.",
            f"Masked categorical code slot {slot}; not ordinal; slot 65 structurally absent from schema; observed '0' for unused slots.",
            "masked_category_code_slot",
        )
    return None


def _semantics_for(column: str) -> tuple[str, str, str]:
    if column in FIXED_COLUMNS:
        spec = FIXED_COLUMNS[column]
        return spec["semantics"], spec["encoding"], spec["data_type"]
    prefix = _prefix_semantics(column)
    if prefix is None:
        raise ValueError(f"Unclassified main column: {column}")
    return prefix


def _documented_out_of_range(
    column: str,
    stripped: pd.Series,
    nonblank: pd.Series,
    data_type: str,
) -> tuple[str, int | None]:
    if column == "USUBJID":
        valid = stripped.str.fullmatch(ID_RE.pattern).fillna(False)
        return (
            "16-character lowercase hexadecimal string",
            int((nonblank & ~valid).sum()),
        )
    if column in ALLOWED_CATEGORIES:
        allowed = ALLOWED_CATEGORIES[column]
        invalid = int((nonblank & ~stripped.isin(allowed)).sum())
        return f"allowed values: {', '.join(sorted(allowed, key=lambda x: (len(x), x)))}", invalid
    if column in BINARY_COLUMNS:
        invalid = int((nonblank & ~stripped.isin({"0", "1"})).sum())
        return "binary 0/1", invalid
    if column in COUNT_COLUMNS:
        invalid = int(
            (
                nonblank
                & ~stripped.str.fullmatch(r"\d+(?:\.0+)?")
            ).sum()
        )
        return "nonnegative integer count", invalid
    if column == "STAGEINITDAY":
        counts, finite = numeric_issues(stripped)
        invalid = (
            counts["non_numeric"]
            + counts["non_finite"]
            + int((finite > 99).sum())
        )
        return "finite numeric day <=99 (negative allowed)", invalid
    if data_type == "masked_category_code_slot":
        return "not range-checked: masked categorical code, no mapping inferred", None
    if column.startswith("RECSTATUS"):
        return "not range-checked: masked categorical code slot", None
    return "not range-checked", None


def _classification(
    column: str,
    data_type: str,
    nonmissing: int,
    nonzero: int,
) -> dict[str, Any]:
    if column == "USUBJID":
        return {
            "cross_domain_compatibility": "schema_present_both_technical_identifier",
            "acquisition_pattern_proxy": False,
            "preliminary_feature_spaces": "excluded",
            "preliminary_eligibility": "excluded_identifier",
            "rationale_notes": "Identifier only; never a predictor; use only for deterministic joins/split diagnostics.",
        }
    if column == "STUDYTYPE":
        return {
            "cross_domain_compatibility": "schema_present_both_routing_metadata",
            "acquisition_pattern_proxy": False,
            "preliminary_feature_spaces": "excluded",
            "preliminary_eligibility": "excluded_routing_metadata",
            "rationale_notes": "Constant 2 in training; routing and scoring stratum only; do not learn treatment/study effect from it.",
        }
    if column.startswith("CMATC_") and nonzero == 0:
        return {
            "cross_domain_compatibility": "uncertain_trial_support_zero_training_support",
            "acquisition_pattern_proxy": True,
            "preliminary_feature_spaces": "excluded",
            "preliminary_eligibility": "excluded_no_nonzero_training_support",
            "rationale_notes": "Study-specific alias/masked code slot with no nonzero training support; do not infer mapping or include.",
        }
    if column.startswith("SAEHLG_") and nonzero == 0:
        return {
            "cross_domain_compatibility": "uncertain_trial_support_zero_training_support",
            "acquisition_pattern_proxy": True,
            "preliminary_feature_spaces": "excluded",
            "preliminary_eligibility": "excluded_no_nonzero_training_support",
            "rationale_notes": "Zero-or-missing masked code slot with no nonzero training support; do not infer mapping or include.",
        }
    if column == "THERAPY5":
        return {
            "cross_domain_compatibility": "uncertain_trial_support_zero_training_support",
            "acquisition_pattern_proxy": False,
            "preliminary_feature_spaces": "excluded",
            "preliminary_eligibility": "excluded_no_nonzero_training_support",
            "rationale_notes": "Documented GnRH analogue category but documented/all-zero training support; exclude until documentation discrepancy resolved.",
        }
    if column in SHARED_BASELINE_COLUMNS:
        return {
            "cross_domain_compatibility": "schema_present_both_assumed_shared_clinical",
            "acquisition_pattern_proxy": False,
            "preliminary_feature_spaces": "F_SHARED;F_HARMONIZED",
            "preliminary_eligibility": "eligible_primary_candidate",
            "rationale_notes": "Baseline clinical/tumor characteristic; masked code slots retain opaque categorical semantics; unknown/missing handling needed; no outcome-based selection.",
        }
    if column in SHARED_THERAPY_COLUMNS:
        return {
            "cross_domain_compatibility": "schema_present_both_assumed_shared_clinical",
            "acquisition_pattern_proxy": False,
            "preliminary_feature_spaces": "F_SHARED;F_HARMONIZED",
            "preliminary_eligibility": "eligible_primary_candidate",
            "rationale_notes": "Documented binary therapy-class indicator with training support; validate timing/domain semantics in later feature design.",
        }
    if column == "AEACNRIB":
        return {
            "cross_domain_compatibility": "uncertain_trial_semantics",
            "acquisition_pattern_proxy": True,
            "preliminary_feature_spaces": "F_REGISTRY",
            "preliminary_eligibility": "deferred_pending_semantics",
            "rationale_notes": "Masked action category with uncertain collection mechanism; no mapping inferred; registry-only pending semantics.",
        }
    if column in COUNT_COLUMNS:
        return {
            "cross_domain_compatibility": "schema_present_both_collection_dependent",
            "acquisition_pattern_proxy": True,
            "preliminary_feature_spaces": "F_REGISTRY",
            "preliminary_eligibility": "candidate_registry_only_acquisition_proxy",
            "rationale_notes": "Count may reflect reporting/coding intensity and pruned/unavailable codes; never interpret positive total as complete detail or missing as zero.",
        }
    if data_type == "masked_category_code_slot":
        return {
            "cross_domain_compatibility": "uncertain_trial_support_masked_code",
            "acquisition_pattern_proxy": True,
            "preliminary_feature_spaces": "F_REGISTRY",
            "preliminary_eligibility": "candidate_registry_only_sparse_code",
            "rationale_notes": "Masked code slot with training support; no code mapping inferred; sparse/high-dimensional and potentially coding-intensity dependent; registry-only candidate.",
        }
    raise ValueError(f"Unclassified column {column}")


def _structural_missingness_note(
    column: str,
    data_type: str,
    missingness_pattern: str,
    missing_count: int,
    nonzero_count: int,
    total_rows: int,
) -> str:
    if column == "USUBJID":
        return "Complete unique technical identifier; never missing and excluded from modeling."
    if column == "STUDYTYPE":
        return "Complete constant routing metadata (2 in training); not a missingness signal."
    if missingness_pattern == "constant_zero_complete":
        if column == "THERAPY5":
            return (
                "Complete constant literal 0 across all rows: documented class with no nonzero "
                "training support, not a missing column; exclude pending review."
            )
        if column.startswith("CMATC_"):
            return (
                "Complete literal '0' across all rows: masked concomitant-medication slot with "
                "no nonzero training support; not missing and no alias mapping inferred."
            )
    if missingness_pattern == "zero_or_missing":
        return (
            "Zero-or-missing masked SAE code slot: observed blank or literal '0' with no nonzero "
            "training support; blank is unavailable code detail, not proven clinical zero."
        )
    if column in COUNT_COLUMNS:
        return (
            "Count field: positive totals can coexist with blank/zero masked detail slots "
            "(pruned/unavailable codes); preserve count vs detail missingness and never treat "
            "unavailable detail as absence."
        )
    if data_type == "masked_category_code_slot":
        return (
            f"Masked categorical slot: {missing_count}/{total_rows} blank rows reflect "
            "missing/unavailable coded detail (e.g., zero count or pruned/unretained code); "
            "never reconstruct codes or equate blank with clinical absence."
        )
    if column == "AEACNRIB":
        return (
            f"Masked adverse-event action field: {missing_count}/{total_rows} blank rows; "
            "missingness mechanism uncertain and semantic mapping not inferred."
        )
    if column == "SURGERYRESIDIS":
        return (
            "Prior-surgery residual status uses distinct codes for no residual (0), residual (1), "
            "not applicable (98), unknown (99), and blank missing; do not collapse 98/99 into 0."
        )
    if column in {"ETHNIC", "HISTGRAD"}:
        return (
            f"Optional/unknown coding: {missing_count}/{total_rows} blank rows plus documented "
            "unknown/other/99 codes kept as explicit categories, not ordinal measurements."
        )
    if data_type in {"categorical", "binary_indicator", "feature_day_numeric"}:
        return (
            f"Optional baseline blank allowed ({missing_count}/{total_rows} blank rows); "
            "preserve missingness and handle any imputation fold-locally later."
        )
    return (
        f"Observed missingness pattern={missingness_pattern}, blank rows={missing_count}/{total_rows}; "
        "no imputation or repair applied."
    )


def build_feature_audit(data_root: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train = load_split_table(data_root, "train.csv")
    if "PROGRESS" not in train.columns or "PROGRESSDAY" not in train.columns:
        raise ValueError("train.csv is missing required target columns")
    columns = [c for c in train.columns if c not in {"PROGRESS", "PROGRESSDAY"}]
    if len(columns) != 293:
        raise ValueError(
            f"Expected 293 non-target columns in train.csv, found {len(columns)}"
        )

    rows: list[dict[str, Any]] = []
    for index, column in enumerate(columns):
        semantics, encoding, data_type = _semantics_for(column)
        raw = train[column]
        stripped = raw.str.strip()
        nonblank = nonblank_mask(raw)
        nz = nonzero_mask(raw)
        missing_count = int((~nonblank).sum())
        nonmissing_count = int(nonblank.sum())
        zero_count = int((nonblank & ~nz).sum())
        nonzero_count = int(nz.sum())
        values = stripped[nonblank]
        distinct_nonmissing = int(values.nunique())
        distinct_including_missing = int(stripped.nunique())
        value_counts = values.value_counts()
        top_share = (
            float(value_counts.iloc[0]) / nonmissing_count
            if nonmissing_count > 0 and len(value_counts) > 0
            else None
        )
        if nonmissing_count == 0:
            constant_status = "all_missing"
            missingness_pattern = "all_missing"
            support_status = "unsupported_all_missing"
        else:
            if distinct_nonmissing == 1:
                constant_status = "constant"
            elif top_share is not None and top_share >= 0.99:
                constant_status = "near_constant"
            else:
                constant_status = "variable"
            if nonzero_count == 0:
                missingness_pattern = (
                    "zero_or_missing" if missing_count > 0 else "constant_zero_complete"
                )
                support_status = "unsupported_no_nonzero_support"
            else:
                missingness_pattern = (
                    "partial_missing_with_nonzero"
                    if missing_count > 0
                    else "complete_with_nonzero"
                )
                support_status = "supported_nonzero"
        if nonzero_count == 0:
            support_level = "none"
        else:
            nonzero_rate = float(nonzero_count) / len(train)
            if nonzero_rate < 0.01:
                support_level = "very_low"
            elif nonzero_rate < 0.05:
                support_level = "low"
            elif nonzero_rate < 0.20:
                support_level = "moderate"
            else:
                support_level = "high"

        numeric_counts, finite = numeric_issues(raw)
        numeric_like = (
            nonmissing_count > 0
            and numeric_counts["valid_numeric"] == nonmissing_count
        )
        stats = quantile_stats(finite) if numeric_like else {
            "count": 0,
            "min": None,
            "p01": None,
            "p05": None,
            "p25": None,
            "median": None,
            "mean": None,
            "std": None,
            "p75": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
        range_rule, out_of_range = _documented_out_of_range(
            column, stripped, nonblank, data_type
        )
        classification = _classification(
            column, data_type, nonmissing_count, nonzero_count
        )
        low_card_counts: dict[str, int] | None = None
        if column != "USUBJID" and 1 <= distinct_nonmissing <= 15:
            low_card_counts = value_counts_dict(stripped, blank_label="")
            # Remove the blank bucket; missingness is recorded separately.
            low_card_counts.pop("", None)

        row = {
            "column_index": index,
            "column_name": column,
            "source_table": "train.csv",
            "documented_semantics": semantics,
            "data_type": data_type,
            "valid_category_encoding": encoding,
            "missing_count": missing_count,
            "nonmissing_count": nonmissing_count,
            "missing_rate": rate(missing_count, len(train)),
            "distinct_nonmissing": distinct_nonmissing,
            "distinct_including_missing": distinct_including_missing,
            "constant_status": constant_status,
            "zero_status": (
                "all_missing"
                if nonmissing_count == 0
                else "all_zero_nonmissing"
                if nonzero_count == 0
                else "has_nonzero"
            ),
            "missingness_pattern": missingness_pattern,
            "structural_missingness_considerations": _structural_missingness_note(
                column=column,
                data_type=data_type,
                missingness_pattern=missingness_pattern,
                missing_count=missing_count,
                nonzero_count=nonzero_count,
                total_rows=len(train),
            ),
            "support_status": support_status,
            "support_level": support_level,
            "near_constant": constant_status == "near_constant",
            "zero_count": zero_count,
            "nonzero_count": nonzero_count,
            "zero_fraction_nonmissing": rate(zero_count, nonmissing_count),
            "nonzero_fraction_nonmissing": rate(nonzero_count, nonmissing_count),
            "top_value_share": round(top_share, 6) if top_share is not None else None,
            "numeric_like": numeric_like,
            "non_numeric_nonblank_count": numeric_counts["non_numeric"],
            "non_finite_nonblank_count": numeric_counts["non_finite"],
            "min": stats["min"],
            "p01": stats["p01"],
            "p05": stats["p05"],
            "p25": stats["p25"],
            "median": stats["median"],
            "mean": stats["mean"],
            "std": stats["std"],
            "p75": stats["p75"],
            "p95": stats["p95"],
            "p99": stats["p99"],
            "max": stats["max"],
            "documented_range_rule": range_rule,
            "out_of_documented_range_count": out_of_range,
            "low_cardinality_counts_json": (
                json.dumps(low_card_counts, sort_keys=True) if low_card_counts else ""
            ),
            **classification,
        }
        rows.append(row)

    counts = pd.Series([row["missingness_pattern"] for row in rows]).value_counts()
    constants = pd.Series([row["constant_status"] for row in rows]).value_counts()
    support = pd.Series([row["support_status"] for row in rows]).value_counts()
    spaces = pd.Series(
        [row["preliminary_feature_spaces"] for row in rows]
    ).value_counts()
    near_constant_columns = [
        row["column_name"] for row in rows if row["near_constant"]
    ]
    zero_only_columns = [
        row["column_name"] for row in rows if row["nonzero_count"] == 0
    ]
    zero_complete_columns = [
        row["column_name"]
        for row in rows
        if row["missingness_pattern"] == "constant_zero_complete"
    ]
    zero_or_missing_columns = [
        row["column_name"]
        for row in rows
        if row["missingness_pattern"] == "zero_or_missing"
    ]
    discrepancy_notes = [
        "THERAPY5 is documented as a GnRH analogue class indicator but has no nonzero training support.",
        "PTMEDNAM is documented with masked classes 1-6; details are audited in prior history (class 6 unobserved in train).",
        "RADIOLOC is documented with sites 1-6; site 5 unobserved in train.",
        "All 293 non-target columns are numeric/string nonblank in at least some rows; no column is wholly blank.",
        "Sixty columns have no nonzero training support: 56 CMATC_* slots, 3 SAEHLG_* slots (10, 29, 37), and THERAPY5.",
        "QTINTERCAT alignment with QT interval quantities is reported in the longitudinal audit rather than forcing category counts to match documentation.",
    ]
    summary = {
        "scope": {
            "source_table": "train.csv",
            "patients": int(len(train)),
            "non_target_columns": len(columns),
            "columns_including_targets": int(len(train.columns)),
            "test_placeholders_excluded_from_distribution_statistics": True,
        },
        "missingness_pattern_counts": {
            str(k): int(v) for k, v in counts.sort_index().items()
        },
        "constant_status_counts": {
            str(k): int(v) for k, v in constants.sort_index().items()
        },
        "support_status_counts": {
            str(k): int(v) for k, v in support.sort_index().items()
        },
        "preliminary_feature_space_counts": {
            str(k): int(v) for k, v in spaces.sort_index().items()
        },
        "near_constant_columns": near_constant_columns,
        "near_constant_threshold": "top nonmissing value share >= 0.99 and distinct > 1",
        "zero_only_columns": zero_only_columns,
        "zero_only_count": len(zero_only_columns),
        "constant_zero_complete_columns": zero_complete_columns,
        "zero_or_missing_columns": zero_or_missing_columns,
        "all_missing_columns": [
            row["column_name"]
            for row in rows
            if row["missingness_pattern"] == "all_missing"
        ],
        "out_of_range_columns": {
            row["column_name"]: row["out_of_documented_range_count"]
            for row in rows
            if row["out_of_documented_range_count"] not in (None, 0)
        },
        "discrepancy_and_interpretation_notes": discrepancy_notes,
        "acquisition_pattern_proxy_columns": [
            row["column_name"] for row in rows if row["acquisition_pattern_proxy"]
        ],
        "numeric_audit_summary": {
            "numeric_like_columns": int(sum(1 for row in rows if row["numeric_like"])),
            "non_numeric_nonblank_total": int(
                sum(
                    row["non_numeric_nonblank_count"]
                    for row in rows
                    if row["data_type"] != "identifier"
                )
            ),
            "non_finite_nonblank_total": int(
                sum(
                    row["non_finite_nonblank_count"]
                    for row in rows
                    if row["data_type"] != "identifier"
                )
            ),
            "identifier_non_numeric_expected": int(
                sum(
                    row["non_numeric_nonblank_count"]
                    for row in rows
                    if row["data_type"] == "identifier"
                )
            ),
        },
    }
    return rows, summary

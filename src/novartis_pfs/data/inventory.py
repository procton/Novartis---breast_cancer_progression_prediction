"""Aggregate data inventory and contract validation (no model features)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .loader import load_table
from .schema import (
    DEFAULT_EXPECTATIONS,
    MAIN_FEATURE_DAY_COLUMNS,
    MAIN_REQUIRED_COLUMNS,
    SUBMISSION_COLUMNS,
    SUPPLEMENTARY_SPECS,
    TARGET_COLUMNS,
    VALID_STUDY_TYPES,
    DatasetExpectations,
    TableSpec,
)

INVENTORY_SCHEMA_VERSION = "m1-inventory-v1"
USUBJID_PATTERN = re.compile(r"^[0-9a-f]{16}$")


def _invalid_id_format_count(ids: pd.Series, nonblank_ids: pd.Series) -> int:
    """Count nonblank patient IDs that are not 16-char lowercase hex strings."""

    if not bool(nonblank_ids.any()):
        return 0
    valid_format = ids.str.fullmatch(USUBJID_PATTERN.pattern).fillna(False)
    return int((nonblank_ids & ~valid_format).sum())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _numeric_issues(series: pd.Series) -> tuple[dict[str, int], pd.Series]:
    """Summarize blank/non-numeric/non-finite tokens and return finite values."""

    nonblank = series.str.strip().ne("")
    blank = int((~nonblank).sum())
    parsed = pd.to_numeric(series.where(nonblank, ""), errors="coerce")
    parsed_nonblank = parsed[nonblank]
    non_numeric = int(parsed_nonblank.isna().sum())
    candidate = parsed_nonblank.dropna().astype(float)
    finite_mask = np.isfinite(candidate.to_numpy())
    non_finite = int((~finite_mask).sum())
    finite = candidate[finite_mask]
    counts = {
        "blank": blank,
        "non_numeric": non_numeric,
        "non_finite": non_finite,
        "finite": int(len(finite)),
    }
    return counts, finite


def _range_summary(finite: pd.Series) -> dict[str, float | None]:
    if finite.empty:
        return {"min": None, "max": None}
    return {"min": float(finite.min()), "max": float(finite.max())}


def _add_issue(
    target: list[dict[str, str]],
    code: str,
    path: str,
    message: str,
) -> None:
    target.append({"code": code, "path": path, "message": message})


def _display_path(data_root: str | Path, relpath: str) -> str:
    return (Path(data_root) / relpath).as_posix()


def _planned_files() -> list[tuple[str, str]]:
    planned: list[tuple[str, str]] = [
        ("main", "train.csv"),
        ("main", "test.csv"),
        ("main", "sample_submission.csv"),
    ]
    for split in ("train", "test"):
        for spec in SUPPLEMENTARY_SPECS:
            planned.append((split, f"{split}/{spec.filename}"))
    return planned


def _info_path(data_root: str | Path, relpath: str) -> str:
    return _display_path(data_root, relpath)


def _read_file(
    data_root: str | Path,
    relpath: str,
    errors: list[dict[str, str]],
    files: list[dict[str, Any]],
) -> pd.DataFrame | None:
    label = _info_path(data_root, relpath)
    path = Path(data_root) / relpath
    if not path.is_file():
        _add_issue(errors, "missing_file", label, f"{relpath}: file not found")
        return None
    try:
        sha256 = _sha256_file(path)
        size_bytes = path.stat().st_size
    except OSError as exc:
        _add_issue(
            errors,
            "unreadable_file",
            label,
            f"{relpath}: unable to read file ({type(exc).__name__})",
        )
        return None
    files.append({"path": label, "size_bytes": size_bytes, "sha256": sha256})
    try:
        frame = load_table(path)
    except Exception as exc:  # parser/encoding errors must be reported, not hidden
        _add_issue(
            errors,
            "csv_parse_error",
            label,
            f"{relpath}: unable to parse CSV ({type(exc).__name__})",
        )
        return None
    return frame


def _validate_main_table(
    split: str,
    frame: pd.DataFrame,
    data_root: str | Path,
    relpath: str,
    expectations: DatasetExpectations,
    errors: list[dict[str, str]],
) -> tuple[dict[str, Any], set[str]]:
    label = _info_path(data_root, relpath)
    columns = list(frame.columns)
    expected_columns = (
        expectations.train_columns if split == "train" else expectations.test_columns
    )
    summary: dict[str, Any] = {
        "available": True,
        "rows": int(len(frame)),
        "columns": int(len(columns)),
        "expected_columns": expected_columns,
    }
    if expected_columns is not None and len(columns) != expected_columns:
        _add_issue(
            errors,
            "main_column_count_mismatch",
            label,
            f"{relpath}: {len(columns)} columns observed; expected {expected_columns}",
        )

    missing_required = [col for col in MAIN_REQUIRED_COLUMNS if col not in columns]
    if missing_required:
        _add_issue(
            errors,
            "missing_required_columns",
            label,
            f"{relpath}: missing required columns: {', '.join(missing_required)}",
        )

    missing_targets = [col for col in TARGET_COLUMNS if col not in columns]
    if split == "train":
        if missing_targets:
            _add_issue(
                errors,
                "missing_target_columns",
                label,
                f"{relpath}: missing target columns: {', '.join(missing_targets)}",
            )
    else:
        present_targets = [col for col in TARGET_COLUMNS if col in columns]
        if present_targets:
            _add_issue(
                errors,
                "target_column_in_test",
                label,
                f"{relpath}: target columns present in test split: {', '.join(present_targets)}",
            )

    id_set: set[str] = set()
    if "USUBJID" in frame.columns:
        ids = frame["USUBJID"]
        nonblank_ids = ids.str.strip().ne("")
        empty_ids = int((~nonblank_ids).sum())
        unique_ids = int(ids.loc[nonblank_ids].nunique())
        duplicate_rows = int(
            len(ids.loc[nonblank_ids]) - unique_ids
        )
        invalid_id_format = _invalid_id_format_count(ids, nonblank_ids)
        id_set = set(ids.loc[nonblank_ids].tolist())
        summary.update(
            {
                "patients": int(len(frame)),
                "unique_patients": unique_ids,
                "empty_ids": empty_ids,
                "duplicate_id_rows": duplicate_rows,
                "invalid_id_format_rows": invalid_id_format,
            }
        )
        expected_patients = (
            expectations.train_patients
            if split == "train"
            else expectations.test_patients
        )
        summary["expected_patients"] = expected_patients
        if expected_patients is not None and len(frame) != expected_patients:
            _add_issue(
                errors,
                "patient_count_mismatch",
                label,
                f"{relpath}: {len(frame)} patient rows observed; expected {expected_patients}",
            )
        if empty_ids:
            _add_issue(
                errors,
                "empty_patient_id",
                label,
                f"{relpath}: {empty_ids} rows have an empty USUBJID",
            )
        if duplicate_rows:
            _add_issue(
                errors,
                "duplicate_patient_id",
                label,
                f"{relpath}: {duplicate_rows} duplicate USUBJID rows (IDs omitted)",
            )
        if invalid_id_format:
            _add_issue(
                errors,
                "invalid_id_format",
                label,
                (
                    f"{relpath}: {invalid_id_format} nonblank USUBJID rows are not "
                    "16-character lowercase hex strings (IDs omitted)"
                ),
            )

    if "STUDYTYPE" in frame.columns:
        study_types = frame["STUDYTYPE"]
        value_counts = study_types.value_counts(dropna=False)
        counts: dict[str, int] = {}
        for value, count in value_counts.items():
            key = value if isinstance(value, str) and value != "" else "<blank>"
            counts[str(key)] = int(count)
        summary["study_type_counts"] = counts
        invalid_study_types = int((~study_types.isin(VALID_STUDY_TYPES)).sum())
        if invalid_study_types:
            _add_issue(
                errors,
                "invalid_study_type",
                label,
                f"{relpath}: {invalid_study_types} rows have STUDYTYPE outside {{1, 2}}",
            )

    feature_days: dict[str, Any] = {}
    for column in MAIN_FEATURE_DAY_COLUMNS:
        if column not in frame.columns:
            continue
        counts, finite = _numeric_issues(frame[column])
        gt_99 = int((finite > 99).sum())
        feature_days[column] = {
            **counts,
            "gt_99": gt_99,
            **_range_summary(finite),
        }
        if gt_99:
            _add_issue(
                errors,
                "feature_day_gt_99",
                label,
                f"{relpath}: {gt_99} rows have {column} > 99",
            )
        if counts["non_numeric"] + counts["non_finite"]:
            _add_issue(
                errors,
                "feature_day_non_numeric",
                label,
                f"{relpath}: {column} has non-numeric nonblank values",
            )
    if feature_days:
        summary["feature_days"] = feature_days

    if split == "train" and all(col in frame.columns for col in TARGET_COLUMNS):
        progress_counts, progress_finite = _numeric_issues(frame["PROGRESS"])
        event_count = int((progress_finite == 1.0).sum())
        censor_count = int((progress_finite == 0.0).sum())
        invalid_progress = int(len(frame) - event_count - censor_count)
        summary["progress"] = {
            "events": event_count,
            "censored": censor_count,
            "invalid": invalid_progress,
            "blank": progress_counts["blank"],
            "non_numeric": progress_counts["non_numeric"],
            "non_finite": progress_counts["non_finite"],
        }
        if invalid_progress:
            _add_issue(
                errors,
                "invalid_progress",
                label,
                f"{relpath}: {invalid_progress} rows have PROGRESS outside valid 0/1 values",
            )

        day_counts, day_finite = _numeric_issues(frame["PROGRESSDAY"])
        day_le_99 = int((day_finite <= 99).sum())
        summary["progressday"] = {
            **day_counts,
            "le_99": day_le_99,
            **_range_summary(day_finite),
        }
        if day_counts["blank"]:
            _add_issue(
                errors,
                "progressday_blank",
                label,
                (
                    f"{relpath}: {day_counts['blank']} rows have blank or "
                    "whitespace-only PROGRESSDAY"
                ),
            )
        if day_counts["non_numeric"] + day_counts["non_finite"]:
            _add_issue(
                errors,
                "progressday_non_numeric",
                label,
                f"{relpath}: PROGRESSDAY has non-numeric or non-finite nonblank values",
            )
        if day_le_99:
            _add_issue(
                errors,
                "progressday_le_99",
                label,
                f"{relpath}: {day_le_99} rows have PROGRESSDAY <= 99",
            )

    return summary, id_set


def _validate_supplementary_table(
    split: str,
    spec: TableSpec,
    frame: pd.DataFrame,
    split_ids: set[str] | None,
    data_root: str | Path,
    relpath: str,
    errors: list[dict[str, str]],
    warnings: list[dict[str, str]],
) -> dict[str, Any]:
    label = _info_path(data_root, relpath)
    observed_columns = list(frame.columns)
    header_ok = tuple(observed_columns) == spec.columns
    summary: dict[str, Any] = {
        "available": True,
        "rows": int(len(frame)),
        "columns": int(len(observed_columns)),
        "header_ok": header_ok,
    }
    if not header_ok:
        missing = [col for col in spec.columns if col not in observed_columns]
        unexpected = [col for col in observed_columns if col not in spec.columns]
        _add_issue(
            errors,
            "header_mismatch",
            label,
            (
                f"{relpath}: header mismatch "
                f"(missing={len(missing)}, unexpected={len(unexpected)})"
            ),
        )

    if "USUBJID" in frame.columns:
        ids = frame["USUBJID"]
        nonblank = ids.str.strip().ne("")
        empty_ids = int((~nonblank).sum())
        unique_ids = int(ids.loc[nonblank].nunique())
        invalid_id_format = _invalid_id_format_count(ids, nonblank)
        summary["patients"] = unique_ids
        summary["empty_ids"] = empty_ids
        summary["invalid_id_format_rows"] = invalid_id_format
        if empty_ids:
            _add_issue(
                errors,
                "empty_patient_id",
                label,
                f"{relpath}: {empty_ids} rows have an empty USUBJID",
            )
        if invalid_id_format:
            _add_issue(
                errors,
                "invalid_id_format",
                label,
                (
                    f"{relpath}: {invalid_id_format} nonblank USUBJID rows are not "
                    "16-character lowercase hex strings (IDs omitted)"
                ),
            )
        if split_ids is not None:
            orphan_mask = nonblank & ~ids.isin(split_ids)
            orphan_rows = int(orphan_mask.sum())
            orphan_patients = int(ids.loc[orphan_mask].nunique())
            summary["orphan_rows"] = orphan_rows
            summary["orphan_patients"] = orphan_patients
            if orphan_rows:
                _add_issue(
                    errors,
                    "orphan_patient_id",
                    label,
                    (
                        f"{relpath}: {orphan_rows} rows from {orphan_patients} patients "
                        f"are not in the {split} patient table"
                    ),
                )

    day_summaries: dict[str, Any] = {}
    for column in spec.day_columns:
        if column not in frame.columns:
            continue
        counts, finite = _numeric_issues(frame[column])
        gt_99 = int((finite > 99).sum())
        day_summaries[column] = {
            **counts,
            "gt_99": gt_99,
            **_range_summary(finite),
        }
        if gt_99:
            _add_issue(
                errors,
                "feature_day_gt_99",
                label,
                f"{relpath}: {gt_99} rows have {column} > 99",
            )
        if counts["non_numeric"] + counts["non_finite"]:
            _add_issue(
                errors,
                "feature_day_non_numeric",
                label,
                f"{relpath}: {column} has non-numeric nonblank values",
            )
    if day_summaries:
        summary["days"] = day_summaries

    key_columns = list(spec.candidate_key_columns)
    if all(col in frame.columns for col in key_columns):
        duplicate_rows = int(
            len(frame) - len(frame.drop_duplicates(subset=key_columns))
        )
        summary["duplicate_candidate_key_rows"] = duplicate_rows
        if duplicate_rows:
            _add_issue(
                warnings,
                "duplicate_visit_key",
                label,
                (
                    f"{relpath}: {duplicate_rows} extra rows share candidate key "
                    f"{','.join(key_columns)} (preserved, not deduplicated)"
                ),
            )
    return summary


def _validate_submission(
    frame: pd.DataFrame | None,
    test_ids: set[str] | None,
    data_root: str | Path,
    relpath: str,
    errors: list[dict[str, str]],
) -> dict[str, Any]:
    if frame is None:
        return {"available": False}
    label = _info_path(data_root, relpath)
    columns = list(frame.columns)
    header_ok = tuple(columns) == SUBMISSION_COLUMNS
    summary: dict[str, Any] = {
        "available": True,
        "rows": int(len(frame)),
        "columns": int(len(columns)),
        "header_ok": header_ok,
    }
    if not header_ok:
        _add_issue(
            errors,
            "submission_header_mismatch",
            label,
            f"{relpath}: expected header USUBJID,prediction",
        )

    submission_ids: set[str] = set()
    if "USUBJID" in frame.columns:
        ids = frame["USUBJID"]
        nonblank = ids.str.strip().ne("")
        empty_ids = int((~nonblank).sum())
        unique_ids = int(ids.loc[nonblank].nunique())
        duplicate_rows = int(len(ids.loc[nonblank]) - unique_ids)
        invalid_id_format = _invalid_id_format_count(ids, nonblank)
        submission_ids = set(ids.loc[nonblank].tolist())
        summary.update(
            {
                "unique_ids": unique_ids,
                "empty_ids": empty_ids,
                "duplicate_id_rows": duplicate_rows,
                "invalid_id_format_rows": invalid_id_format,
            }
        )
        if empty_ids:
            _add_issue(
                errors,
                "empty_patient_id",
                label,
                f"{relpath}: {empty_ids} rows have an empty USUBJID",
            )
        if duplicate_rows:
            _add_issue(
                errors,
                "duplicate_patient_id",
                label,
                f"{relpath}: {duplicate_rows} duplicate USUBJID rows (IDs omitted)",
            )
        if invalid_id_format:
            _add_issue(
                errors,
                "invalid_id_format",
                label,
                (
                    f"{relpath}: {invalid_id_format} nonblank USUBJID rows are not "
                    "16-character lowercase hex strings (IDs omitted)"
                ),
            )

    if "prediction" in frame.columns:
        counts, _finite = _numeric_issues(frame["prediction"])
        invalid = counts["blank"] + counts["non_numeric"] + counts["non_finite"]
        summary["prediction_checks"] = {**counts, "invalid": invalid}
        if invalid:
            _add_issue(
                errors,
                "submission_invalid_prediction",
                label,
                f"{relpath}: {invalid} predictions are blank, non-numeric, or non-finite",
            )

    if test_ids is not None and "USUBJID" in frame.columns:
        missing_ids = test_ids - submission_ids
        extra_ids = submission_ids - test_ids
        summary["missing_test_ids"] = len(missing_ids)
        summary["extra_ids"] = len(extra_ids)
        if missing_ids or extra_ids:
            _add_issue(
                errors,
                "submission_id_mismatch",
                label,
                (
                    f"{relpath}: {len(missing_ids)} test IDs missing and "
                    f"{len(extra_ids)} unexpected IDs present"
                ),
            )
    return summary


def inventory_dataset(
    data_root: str | Path,
    expectations: DatasetExpectations = DEFAULT_EXPECTATIONS,
) -> dict[str, Any]:
    """Validate presence, schema, IDs, day boundaries, targets, and submission."""

    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    files: list[dict[str, Any]] = []
    planned = _planned_files()

    loaded: dict[str, pd.DataFrame | None] = {}
    for _kind, relpath in planned:
        loaded[relpath] = _read_file(data_root, relpath, errors, files)

    splits: dict[str, Any] = {}
    split_ids: dict[str, set[str]] = {}
    main_frames: dict[str, pd.DataFrame] = {}
    for split in ("train", "test"):
        relpath = f"{split}.csv"
        frame = loaded.get(relpath)
        if frame is None:
            splits[split] = {"available": False}
            continue
        main_frames[split] = frame
        summary, ids = _validate_main_table(
            split=split,
            frame=frame,
            data_root=data_root,
            relpath=relpath,
            expectations=expectations,
            errors=errors,
        )
        split_ids[split] = ids
        supplementary: dict[str, Any] = {}
        for spec in SUPPLEMENTARY_SPECS:
            supp_relpath = f"{split}/{spec.filename}"
            supp_frame = loaded.get(supp_relpath)
            if supp_frame is None:
                supplementary[spec.name] = {"available": False}
                continue
            supplementary[spec.name] = _validate_supplementary_table(
                split=split,
                spec=spec,
                frame=supp_frame,
                split_ids=split_ids.get(split),
                data_root=data_root,
                relpath=supp_relpath,
                errors=errors,
                warnings=warnings,
            )
        summary["supplementary"] = supplementary
        splits[split] = summary

    cross_split_overlap_count: int | None = None
    if "train" in main_frames and "test" in main_frames:
        expected_test_columns = [
            col for col in main_frames["train"].columns if col not in TARGET_COLUMNS
        ]
        if list(main_frames["test"].columns) != expected_test_columns:
            _add_issue(
                errors,
                "train_test_schema_mismatch",
                _info_path(data_root, "test.csv"),
                (
                    "test.csv: header does not match train feature columns "
                    "(train minus target columns)"
                ),
            )
        overlap = split_ids.get("train", set()) & split_ids.get("test", set())
        cross_split_overlap_count = len(overlap)
        if overlap:
            _add_issue(
                errors,
                "cross_split_id_overlap",
                _info_path(data_root, "test.csv"),
                (
                    f"{len(overlap)} USUBJID values appear in both train and test "
                    "(IDs omitted; no linkage attempted)"
                ),
            )

    submission_summary = _validate_submission(
        frame=loaded.get("sample_submission.csv"),
        test_ids=split_ids.get("test"),
        data_root=data_root,
        relpath="sample_submission.csv",
        errors=errors,
    )

    return {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "data_root": Path(data_root).as_posix(),
        "expected_file_count": len(planned),
        "observed_file_count": len(files),
        "all_files_present": len(files) == len(planned),
        "files": files,
        "splits": splits,
        "cross_split_id_overlap_count": cross_split_overlap_count,
        "sample_submission": submission_summary,
        "errors": errors,
        "warnings": warnings,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "ok": len(errors) == 0,
    }


def build_file_manifest(result: dict[str, Any]) -> dict[str, Any]:
    """Extract a raw-data hash manifest from an inventory result."""

    return {
        "schema_version": INVENTORY_SCHEMA_VERSION,
        "data_root": result["data_root"],
        "file_count": len(result["files"]),
        "files": result["files"],
    }

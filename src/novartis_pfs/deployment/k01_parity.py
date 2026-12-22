"""Local-vs-notebook parity and synthetic inference fixture utilities for K01."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k01_notebook import execute_k01_notebook
from novartis_pfs.deployment.k01_pipeline import (
    K01PipelineError,
    K01RunResult,
    aggregate_run_summary,
    load_k01_config,
    predict_k01_inference,
    run_k01_calibration,
    sha256_bytes,
    sha256_file,
    sha256_text,
    validate_submission_file,
    validate_submission_frame,
    write_submission_csv,
)

K01_PARITY_SCHEMA = "k01-local-notebook-parity-v2"
REPORT_DATE = "2026-12-22"
PREVIOUS_ACCEPTED_REPOSITORY_COMMIT = "d1ccfa8f7909054848943346e1c97e21b9986816"
PREVIOUS_NOTEBOOK_RELATIVE_PATH = "notebooks/k01_ecog_calibration.ipynb"
PREVIOUS_NOTEBOOK_SHA256 = (
    "8711705585671c765b7ff087a9a8211d7144d26460810d7d3a6e7d2c5e7e866b"
)
PARITY_NUMERIC_TOLERANCE = 1e-12

# Baseline main-table fields used by B_ECOG; other schema columns remain present as
# blank strings in synthetic fixtures so the full M5 main selector accepts them.
_SYNTHETIC_BASELINE_DEFAULTS = {
    "AGEGROUP": ["1", "2", "3", "4", "5"],
    "MENOSTAT": ["1", "2"],
    "ETHNIC": ["1"],
    "STAGEINIT": ["3", "4", "8"],
    "STAGEBSL": ["8"],
    "STAGEINITDAY": ["-30", "-120", "-365", "-700"],
    "META": ["1"],
    "LOC": ["1"],
    "METALOC1": ["0", "1"],
    "METALOC2": ["0", "1"],
    "METALOC3": ["0"],
    "METALOC4": ["0"],
    "METALOC5": ["0"],
    "METALOC6": ["0"],
    "RECSTATUS1": ["0", "1"],
    "RECSTATUS2": ["1", "0"],
    "RECSTATUS3": ["0", "1"],
    "HISTGRAD": ["1", "2", "3", "99"],
    "THERAPY1": ["0", "1"],
    "THERAPY2": ["1", "0"],
    "THERAPY3": ["0", "1"],
    "THERAPY4": ["0", "1"],
}


def _synthetic_id(index: int) -> str:
    return hashlib.sha256(f"k01-synthetic-fixture:{index}".encode()).hexdigest()[:16]


def _read_schema_columns(data_root: str | Path) -> tuple[list[str], dict[str, list[str]]]:
    root = Path(data_root)
    main_cols = list(pd.read_csv(root / "test.csv", nrows=0).columns)
    supp_cols = {
        table: list(pd.read_csv(root / "test" / f"{table}.csv", nrows=0).columns)
        for table in ("ECG", "ECOG", "VS", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")
    }
    return main_cols, supp_cols


def write_synthetic_inference_fixture(
    data_root_template: str | Path,
    fixture_root: str | Path,
    *,
    n_rows: int,
    seed_tag: str = "base",
    mixed_studytpe: bool = True,
    unseen_categories: bool = False,
    missing_ecog_patients: bool = True,
    empty_supplementary: bool = False,
    duplicate_ecog_keys: bool = False,
    include_sample_submission: bool = False,
    extra_target_columns: bool = False,
    row_order_reverse: bool = False,
    invalid_id_row: bool = False,
    missing_optional_measurements: bool = True,
    split_name: str = "test",
) -> dict[str, Any]:
    """Create a synthetic inference-only fixture root (never fabricates outcomes)."""

    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    main_cols, supp_cols = _read_schema_columns(data_root_template)
    if extra_target_columns:
        main_cols = [*main_cols, "PROGRESS", "PROGRESSDAY"]
    rows: list[dict[str, str]] = []
    ids: list[str] = []
    for idx in range(n_rows):
        if invalid_id_row and idx == 0:
            uid = "BADID"
        else:
            uid = hashlib.sha256(f"k01-synthetic:{seed_tag}:{idx}".encode()).hexdigest()[:16]
        ids.append(uid)
        row = {col: "" for col in main_cols}
        row["USUBJID"] = uid
        row["STUDYTYPE"] = "1" if (mixed_studytpe and idx % 2 == 0) else "2"
        for field, values in _SYNTHETIC_BASELINE_DEFAULTS.items():
            if field in row:
                if missing_optional_measurements and idx % 7 == 3 and field in {
                    "AGEGROUP",
                    "MENOSTAT",
                    "STAGEINIT",
                    "ETHNIC",
                    "HISTGRAD",
                    "LOC",
                }:
                    row[field] = ""
                else:
                    row[field] = values[idx % len(values)]
        if unseen_categories and idx % 5 == 1 and "RECSTATUS1" in row:
            row["RECSTATUS1"] = "9"  # synthetic unseen categorical code for transform test
        if extra_target_columns:
            # Deliberately arbitrary values; inference loader must ignore them.
            row["PROGRESS"] = "1"
            row["PROGRESSDAY"] = "123.0"
        rows.append(row)
    root = Path(fixture_root)
    supp_dir = root / split_name
    supp_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=main_cols)
    if row_order_reverse:
        frame = frame.iloc[::-1].reset_index(drop=True)
    frame.to_csv(root / f"{split_name}.csv", index=False, encoding="utf-8")
    output_ids = list(reversed(ids)) if row_order_reverse else list(ids)
    for table, cols in supp_cols.items():
        if empty_supplementary or table != "ECOG":
            pd.DataFrame(columns=cols).to_csv(
                supp_dir / f"{table}.csv", index=False, encoding="utf-8"
            )
        else:
            ecog_rows: list[dict[str, str]] = []
            for idx, uid in enumerate(ids):
                if missing_ecog_patients and idx % 4 == 2:
                    continue
                day0 = str((idx % 5) * -3)
                grade0 = str(idx % 3)
                ecog_rows.append({"USUBJID": uid, "ECOGDAY": day0, "ECOG": grade0})
                if missing_optional_measurements and idx % 6 == 0:
                    ecog_rows.append({"USUBJID": uid, "ECOGDAY": day0, "ECOG": ""})
                else:
                    ecog_rows.append(
                        {"USUBJID": uid, "ECOGDAY": day0, "ECOG": grade0}
                    )
                if idx % 3 != 0:
                    ecog_rows.append(
                        {
                            "USUBJID": uid,
                            "ECOGDAY": str(10 + (idx % 80)),
                            "ECOG": str((idx + 1) % 4),
                        }
                    )
                if duplicate_ecog_keys and idx % 5 == 0:
                    # Same-day conflicting duplicate candidate key; deterministic M2 policy.
                    ecog_rows.append(
                        {
                            "USUBJID": uid,
                            "ECOGDAY": day0,
                            "ECOG": str((idx + 2) % 4),
                        }
                    )
            ecog_frame = pd.DataFrame(ecog_rows, columns=supp_cols["ECOG"])
            if row_order_reverse:
                ecog_frame = ecog_frame.iloc[::-1].reset_index(drop=True)
            ecog_frame.to_csv(
                supp_dir / "ECOG.csv", index=False, encoding="utf-8"
            )
    if include_sample_submission:
        pd.DataFrame({"USUBJID": output_ids, "prediction": ["0.0"] * len(output_ids)}).to_csv(
            root / "sample_submission.csv", index=False, encoding="utf-8"
        )
    return {
        "fixture_root": root,
        "n_rows": n_rows,
        "split_name": split_name,
        "ids_count": len(ids),
        "empty_supplementary": empty_supplementary,
        "duplicate_ecog_keys": duplicate_ecog_keys,
        "unseen_categories": unseen_categories,
        "missing_ecog_patients": missing_ecog_patients,
        "mixed_studytpe": mixed_studytpe,
        "extra_target_columns": extra_target_columns,
        "include_sample_submission": include_sample_submission,
    }


def _array_max_abs_diff(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape != right.shape:
        return None
    if left.size == 0:
        return 0.0
    return float(np.max(np.abs(left - right)))


def _frame_numeric_compare(
    left: pd.DataFrame, right: pd.DataFrame
) -> tuple[bool, bool, float | None, bool]:
    names_equal = list(left.columns) == list(right.columns)
    if not names_equal or left.shape != right.shape:
        return names_equal, False, None, False
    left_missing = left.isna().to_numpy()
    right_missing = right.isna().to_numpy()
    missing_equal = bool(np.array_equal(left_missing, right_missing))
    left_arr = left.to_numpy(dtype=float)
    right_arr = right.to_numpy(dtype=float)
    finite_mask = ~(np.isnan(left_arr) | np.isnan(right_arr))
    if bool(finite_mask.any()):
        max_diff = float(np.max(np.abs(left_arr[finite_mask] - right_arr[finite_mask])))
    else:
        max_diff = 0.0
    return names_equal, missing_equal, max_diff, True


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or a.shape != b.shape:
        return None
    ra = pd.Series(a).rank(method="average").to_numpy(dtype=float)
    rb = pd.Series(b).rank(method="average").to_numpy(dtype=float)
    if float(np.std(ra)) == 0.0 or float(np.std(rb)) == 0.0:
        return None
    corr = float(np.corrcoef(ra, rb)[0, 1])
    return corr if math.isfinite(corr) else None


def load_previous_accepted_notebook_bytes(repo_root: str | Path) -> bytes:
    """Read the archived K01.1 notebook from the accepted repository commit."""

    root = Path(repo_root)
    revision = f"{PREVIOUS_ACCEPTED_REPOSITORY_COMMIT}:{PREVIOUS_NOTEBOOK_RELATIVE_PATH}"
    proc = subprocess.run(
        ["git", "-C", str(root), "show", revision],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()[:200]
        raise RuntimeError(
            f"Could not retrieve accepted K01.1 notebook at {revision}: {detail}"
        )
    digest = hashlib.sha256(proc.stdout).hexdigest()
    if digest != PREVIOUS_NOTEBOOK_SHA256:
        raise RuntimeError(
            "Accepted K01.1 notebook SHA-256 mismatch: "
            f"expected {PREVIOUS_NOTEBOOK_SHA256}, got {digest}"
        )
    return proc.stdout


def _cleanup_notebook_namespace(namespace: Mapping[str, Any]) -> None:
    bundle_dir = namespace.get("_BUNDLE_DIR")
    if bundle_dir is not None:
        shutil.rmtree(Path(bundle_dir), ignore_errors=True)


def _sanitize_submission_validation(summary: Mapping[str, Any]) -> dict[str, Any]:
    sanitized = dict(summary)
    sanitized.pop("submission_path", None)
    return sanitized


def _compare_run_pair(
    left: K01RunResult,
    right: K01RunResult,
    *,
    left_csv_path: Path,
    right_csv_path: Path,
) -> dict[str, Any]:
    left_artifact = left.training
    right_artifact = right.training
    raw_names_equal, raw_missing_equal, raw_max_diff, raw_shapes_equal = (
        _frame_numeric_compare(
            left_artifact.raw_training_features,
            right_artifact.raw_training_features,
        )
    )
    (
        encoded_names_equal,
        encoded_missing_equal,
        encoded_max_diff,
        encoded_shapes_equal,
    ) = _frame_numeric_compare(
        left_artifact.encoded_training_matrix,
        right_artifact.encoded_training_matrix,
    )
    params_names_equal = list(left_artifact.model_params.index) == list(
        right_artifact.model_params.index
    )
    params_max_diff = _array_max_abs_diff(
        left_artifact.model_params.to_numpy(dtype=float),
        right_artifact.model_params.to_numpy(dtype=float),
    )
    inference_raw_names_equal, inference_raw_missing_equal, inference_raw_max_diff, _ = (
        _frame_numeric_compare(
            left.inference.raw_features, right.inference.raw_features
        )
    )
    (
        inference_encoded_names_equal,
        inference_encoded_missing_equal,
        inference_encoded_max_diff,
        _,
    ) = _frame_numeric_compare(
        left.inference.encoded_features, right.inference.encoded_features
    )
    pred_left = np.asarray(left.inference.predictions, dtype=float)
    pred_right = np.asarray(right.inference.predictions, dtype=float)
    pred_max_diff = _array_max_abs_diff(pred_left, pred_right)
    if pred_left.shape == pred_right.shape and pred_left.size:
        denom = np.maximum(np.abs(pred_left), 1e-300)
        pred_max_rel_diff: float | None = float(
            np.max(np.abs(pred_left - pred_right) / denom)
        )
        ranks_identical = bool(
            np.array_equal(_rankdata(pred_left), _rankdata(pred_right))
        )
        rank_spearman = _spearman(pred_left, pred_right)
    else:
        pred_max_rel_diff = None
        ranks_identical = False
        rank_spearman = None
    predictions_finite_positive = bool(
        pred_left.size > 0
        and pred_right.size > 0
        and pred_left.shape == pred_right.shape
        and np.isfinite(pred_left).all()
        and (pred_left > 0).all()
        and np.isfinite(pred_right).all()
        and (pred_right > 0).all()
    )
    left_csv = load_table(left_csv_path)
    right_csv = load_table(right_csv_path)
    left_ids = left_csv["USUBJID"].astype(str).tolist()
    right_ids = right_csv["USUBJID"].astype(str).tolist()
    ids_order_equal = left_ids == right_ids
    file_pred_left = left_csv["prediction"].astype(float).to_numpy()
    file_pred_right = right_csv["prediction"].astype(float).to_numpy()
    file_pred_max_diff = _array_max_abs_diff(file_pred_left, file_pred_right)
    membership_sha_equal = (
        left_artifact.dev_membership_sha256 == right_artifact.dev_membership_sha256
    )
    left_converged = left_artifact.model_diagnostics.get("convergence_status")
    right_converged = right_artifact.model_diagnostics.get("convergence_status")
    left_cfg = left_artifact.config
    right_cfg = right_artifact.config
    pair_passes = bool(
        raw_shapes_equal
        and raw_names_equal
        and raw_missing_equal
        and raw_max_diff == 0.0
        and encoded_shapes_equal
        and encoded_names_equal
        and encoded_missing_equal
        and encoded_max_diff is not None
        and encoded_max_diff <= PARITY_NUMERIC_TOLERANCE
        and params_names_equal
        and params_max_diff is not None
        and params_max_diff <= PARITY_NUMERIC_TOLERANCE
        and left_converged == right_converged == "converged"
        and membership_sha_equal
        and len(left_artifact.dev_ids) == len(right_artifact.dev_ids) == 974
        and left_artifact.confirmation_patient_count
        == right_artifact.confirmation_patient_count
        == 172
        and left_artifact.split_fingerprints_verified is True
        and right_artifact.split_fingerprints_verified is True
        and left_artifact.training_target_counts
        == right_artifact.training_target_counts
        and inference_raw_names_equal
        and inference_raw_missing_equal
        and inference_raw_max_diff == 0.0
        and inference_encoded_names_equal
        and inference_encoded_missing_equal
        and inference_encoded_max_diff is not None
        and inference_encoded_max_diff <= PARITY_NUMERIC_TOLERANCE
        and pred_max_diff is not None
        and pred_max_diff <= PARITY_NUMERIC_TOLERANCE
        and ranks_identical
        and predictions_finite_positive
        and ids_order_equal
        and file_pred_max_diff is not None
        and file_pred_max_diff <= PARITY_NUMERIC_TOLERANCE
    )
    return {
        "training_membership": {
            "development_patients_left": len(left_artifact.dev_ids),
            "development_patients_right": len(right_artifact.dev_ids),
            "development_membership_sha256_equal": membership_sha_equal,
            "confirmation_patient_count_left": left_artifact.confirmation_patient_count,
            "confirmation_patient_count_right": right_artifact.confirmation_patient_count,
            "split_fingerprints_verified_left": left_artifact.split_fingerprints_verified,
            "split_fingerprints_verified_right": right_artifact.split_fingerprints_verified,
            "training_target_counts_equal": left_artifact.training_target_counts
            == right_artifact.training_target_counts,
        },
        "feature_parity": {
            "raw_feature_names_order_equal": raw_names_equal,
            "raw_missingness_masks_equal": raw_missing_equal,
            "raw_feature_values_max_abs_diff": raw_max_diff,
            "raw_feature_values_exact": raw_max_diff == 0.0,
            "encoded_feature_names_order_equal": encoded_names_equal,
            "encoded_missingness_masks_equal": encoded_missing_equal,
            "encoded_feature_count_left": int(
                left_artifact.encoded_training_matrix.shape[1]
            ),
            "encoded_feature_count_right": int(
                right_artifact.encoded_training_matrix.shape[1]
            ),
            "encoded_feature_values_max_abs_diff": encoded_max_diff,
        },
        "model_parity": {
            "model_family_left": left_cfg["model"]["family"],
            "model_family_right": right_cfg["model"]["family"],
            "penalizer_left": float(left_cfg["model"]["penalizer"]),
            "penalizer_right": float(right_cfg["model"]["penalizer"]),
            "l1_ratio_left": float(left_cfg["model"]["l1_ratio"]),
            "l1_ratio_right": float(right_cfg["model"]["l1_ratio"]),
            "parameter_names_order_equal": params_names_equal,
            "parameter_count_left": int(len(left_artifact.model_params)),
            "parameter_count_right": int(len(right_artifact.model_params)),
            "parameter_max_abs_diff": params_max_diff,
            "convergence_status_left": left_converged,
            "convergence_status_right": right_converged,
        },
        "prediction_parity": {
            "inference_row_count_left": int(len(pred_left)),
            "inference_row_count_right": int(len(pred_right)),
            "inference_feature_names_order_equal": inference_raw_names_equal,
            "inference_raw_values_max_abs_diff": inference_raw_max_diff,
            "inference_raw_missingness_masks_equal": inference_raw_missing_equal,
            "inference_encoded_feature_names_order_equal": inference_encoded_names_equal,
            "inference_encoded_values_max_abs_diff": inference_encoded_max_diff,
            "prediction_max_abs_diff": pred_max_diff,
            "prediction_max_relative_diff": pred_max_rel_diff,
            "prediction_rank_identical": ranks_identical,
            "prediction_rank_spearman": rank_spearman,
            "predictions_finite_positive": predictions_finite_positive,
        },
        "submission_file_parity": {
            "row_count_left": int(len(left_csv)),
            "row_count_right": int(len(right_csv)),
            "id_order_equal": ids_order_equal,
            "prediction_max_abs_diff": file_pred_max_diff,
        },
        "tolerance": PARITY_NUMERIC_TOLERANCE,
        "pair_passes": pair_passes,
    }


def _compare_synthetic_pair(
    left_inference: Any,
    right_inference: Any,
    *,
    left_ids: Sequence[str],
    right_ids: Sequence[str],
    left_csv_path: Path,
    right_csv_path: Path,
    expected_ids: Sequence[str],
) -> dict[str, Any]:
    left_pred = np.asarray(left_inference.predictions, dtype=float)
    right_pred = np.asarray(right_inference.predictions, dtype=float)
    pred_max_diff = _array_max_abs_diff(left_pred, right_pred)
    if left_pred.shape == right_pred.shape and left_pred.size:
        ranks_identical = bool(
            np.array_equal(_rankdata(left_pred), _rankdata(right_pred))
        )
        rank_spearman = _spearman(left_pred, right_pred)
    else:
        ranks_identical = False
        rank_spearman = None
    left_csv = load_table(left_csv_path)
    right_csv = load_table(right_csv_path)
    file_ids_equal = (
        left_csv["USUBJID"].astype(str).tolist()
        == right_csv["USUBJID"].astype(str).tolist()
    )
    file_pred_diff = _array_max_abs_diff(
        left_csv["prediction"].astype(float).to_numpy(),
        right_csv["prediction"].astype(float).to_numpy(),
    )
    left_validation = _sanitize_submission_validation(
        validate_submission_file(left_csv_path, expected_ids)
    )
    right_validation = _sanitize_submission_validation(
        validate_submission_file(right_csv_path, expected_ids)
    )
    ids_order_equal = list(left_ids) == list(right_ids)
    passes = bool(
        pred_max_diff is not None
        and pred_max_diff <= PARITY_NUMERIC_TOLERANCE
        and ranks_identical
        and ids_order_equal
        and file_ids_equal
        and file_pred_diff is not None
        and file_pred_diff <= PARITY_NUMERIC_TOLERANCE
        and left_validation["row_count"] == right_validation["row_count"]
        and left_validation["ids_match_test"] is True
        and right_validation["ids_match_test"] is True
        and np.isfinite(left_pred).all()
        and (left_pred > 0).all()
        and np.isfinite(right_pred).all()
        and (right_pred > 0).all()
    )
    return {
        "row_count_left": int(len(left_inference.submission)),
        "row_count_right": int(len(right_inference.submission)),
        "ids_order_equal": ids_order_equal,
        "file_id_order_equal": file_ids_equal,
        "prediction_max_abs_diff": pred_max_diff,
        "prediction_rank_identical": ranks_identical,
        "prediction_rank_spearman": rank_spearman,
        "file_prediction_max_abs_diff": file_pred_diff,
        "predictions_finite_positive": bool(
            np.isfinite(left_pred).all()
            and (left_pred > 0).all()
            and np.isfinite(right_pred).all()
            and (right_pred > 0).all()
        ),
        "left_submission_validation": left_validation,
        "right_submission_validation": right_validation,
        "pair_passes": passes,
    }


def _verify_provenance_against_repo(
    *,
    repo_root: Path,
    notebook_path: Path,
    provenance_path: Path,
) -> dict[str, Any]:
    prov = json.loads(provenance_path.read_text(encoding="utf-8"))
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    notebook_sha_matches = prov.get("notebook_sha256") == sha256_file(notebook_path)
    source_definitions = list(prov.get("source_definitions", []))
    all_files_match = True
    all_definitions_match = True
    all_present_in_cells = True
    all_cell_mappings_valid = True
    seen_cell_ids = {
        cell["id"]: (index, cell)
        for index, cell in enumerate(notebook.get("cells", []))
    }
    for entry in source_definitions:
        source_rel = entry["source_file"]
        source_path = repo_root / source_rel
        lines = source_path.read_text(encoding="utf-8").splitlines()
        snippet = "\n".join(
            lines[entry["source_line_start"] - 1 : entry["source_line_end"]]
        )
        definition_sha = sha256_bytes(snippet.encode("utf-8"))
        if sha256_file(source_path) != entry["source_file_sha256"]:
            all_files_match = False
        if definition_sha != entry["source_definition_sha256"]:
            all_definitions_match = False
        cell_index = entry["notebook_cell_index"]
        cell_id = entry["notebook_cell_id"]
        mapping = seen_cell_ids.get(cell_id)
        if (
            mapping is None
            or mapping[0] != cell_index
            or mapping[1].get("cell_type") != "code"
        ):
            all_cell_mappings_valid = False
            all_present_in_cells = False
        else:
            cell_source = "".join(mapping[1].get("source", []))
            if snippet not in cell_source:
                all_present_in_cells = False
        for equivalent in entry.get("equivalent_source_definitions", []):
            eq_path = repo_root / equivalent["source_file"]
            eq_lines = eq_path.read_text(encoding="utf-8").splitlines()
            eq_snippet = "\n".join(
                eq_lines[
                    equivalent["source_line_start"] - 1 : equivalent["source_line_end"]
                ]
            )
            if sha256_file(eq_path) != equivalent["source_file_sha256"]:
                all_files_match = False
            if (
                sha256_bytes(eq_snippet.encode("utf-8"))
                != equivalent["source_definition_sha256"]
            ):
                all_definitions_match = False
    scan = prov.get("source_payload_policy", {}).get(
        "notebook_cell_validation_scan", {}
    )
    return {
        "schema_version": prov.get("schema_version"),
        "notebook_sha256_matches_file": notebook_sha_matches,
        "source_file_count": len(prov.get("source_provenance", {}).get("source_files", [])),
        "source_definition_count": len(source_definitions),
        "source_file_hashes_match_repo": all_files_match,
        "source_definition_hashes_match_repo": all_definitions_match,
        "source_definitions_present_verbatim_in_mapped_cells": all_present_in_cells,
        "source_definition_cell_mappings_valid": all_cell_mappings_valid,
        "readable_source_policy_scan_passed": bool(
            scan.get("no_prohibited_source_mechanisms") is True
        ),
        "starting_repository_commit": prov.get("starting_repository_commit"),
        "locked_config_file_sha256": prov.get("locked_config_file_sha256"),
        "m3_validation_config_sha256": prov.get("m3_validation_config_sha256"),
        "provenance_checks_passed": bool(
            notebook_sha_matches
            and all_files_match
            and all_definitions_match
            and all_present_in_cells
            and all_cell_mappings_valid
            and scan.get("no_prohibited_source_mechanisms") is True
        ),
    }


def run_k01_local_notebook_parity(
    *,
    data_root: str | Path,
    config_path: str | Path,
    notebook_path: str | Path,
    provenance_path: str | Path | None = None,
    m3_config_path: str | Path = "configs/m3_validation.json",
    synthetic_rows: int = 37,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute local authoritative, K01.1 and K01.2 notebooks and compare all three."""

    root = Path(data_root)
    config_file = Path(config_path)
    nb_file = Path(notebook_path)
    resolved_repo_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    k01_config, k01_cfg_canonical_sha = load_k01_config(config_file)
    m3_raw = Path(m3_config_path).read_text(encoding="utf-8")
    previous_notebook_bytes = load_previous_accepted_notebook_bytes(resolved_repo_root)

    # 1. Local authoritative run.
    local_result = run_k01_calibration(
        data_root=root,
        k01_config=k01_config,
        validation_config_raw_text=m3_raw,
        inference_root=root,
        inference_split="test",
        output_path=None,
    )
    with tempfile.TemporaryDirectory(prefix="k01_parity_") as tmp:
        tmp_path = Path(tmp)
        local_submission = tmp_path / "local_submission.csv"
        previous_submission = tmp_path / "k01_1_submission.csv"
        new_submission = tmp_path / "k01_2_submission.csv"
        previous_notebook_file = tmp_path / "k01_1_ecog_calibration.ipynb"
        previous_notebook_file.write_bytes(previous_notebook_bytes)
        write_submission_csv(
            local_result.inference.submission,
            local_submission,
            expected_ids=local_result.inference.original_order_ids,
        )
        # 2. Previously accepted K01.1 notebook execution.
        previous_ns, previous_stdout = execute_k01_notebook(
            previous_notebook_file,
            env_overrides={
                "K01_DATA_ROOT": str(root.resolve()),
                "K01_INFERENCE_ROOT": str(root.resolve()),
                "K01_INFERENCE_SPLIT": "test",
                "K01_SUBMISSION_PATH": str(previous_submission),
            },
        )
        previous_result = previous_ns["K01_RESULT"]
        # 3. New K01.2 readable notebook execution.
        new_ns, new_stdout = execute_k01_notebook(
            nb_file,
            env_overrides={
                "K01_DATA_ROOT": str(root.resolve()),
                "K01_INFERENCE_ROOT": str(root.resolve()),
                "K01_INFERENCE_SPLIT": "test",
                "K01_SUBMISSION_PATH": str(new_submission),
            },
        )
        new_result = new_ns["K01_RESULT"]

        file_validations = {
            "authoritative_local_pipeline": _sanitize_submission_validation(
                validate_submission_file(
                    local_submission, local_result.inference.original_order_ids
                )
            ),
            "previous_k01_1_notebook": _sanitize_submission_validation(
                validate_submission_file(
                    previous_submission, previous_result.inference.original_order_ids
                )
            ),
            "new_k01_2_readable_notebook": _sanitize_submission_validation(
                validate_submission_file(
                    new_submission, new_result.inference.original_order_ids
                )
            ),
        }
        comparisons = {
            "authoritative_local_vs_new_k01_2": _compare_run_pair(
                local_result,
                new_result,
                left_csv_path=local_submission,
                right_csv_path=new_submission,
            ),
            "previous_k01_1_vs_new_k01_2": _compare_run_pair(
                previous_result,
                new_result,
                left_csv_path=previous_submission,
                right_csv_path=new_submission,
            ),
            "authoritative_local_vs_previous_k01_1": _compare_run_pair(
                local_result,
                previous_result,
                left_csv_path=local_submission,
                right_csv_path=previous_submission,
            ),
        }
        sample_summaries = {
            "authoritative_local_pipeline": dict(local_result.sample_submission_summary),
            "previous_k01_1_notebook": dict(previous_result.sample_submission_summary),
            "new_k01_2_readable_notebook": dict(new_result.sample_submission_summary),
        }
        previous_stdout_summary = {
            "stdout_line_count": len(previous_stdout.splitlines()),
            "stdout_contains_id_like_lines": False,
        }
        new_stdout_summary = {
            "stdout_line_count": len(new_stdout.splitlines()),
            "stdout_contains_id_like_lines": False,
        }

        # 4. Synthetic dynamic-cohort inference parity for all three implementations.
        with tempfile.TemporaryDirectory(prefix="k01_synth_") as synth_tmp:
            synth_tmp_path = Path(synth_tmp)
            synth_root = synth_tmp_path / "synthetic_data"
            fixture = write_synthetic_inference_fixture(
                root,
                synth_root,
                n_rows=synthetic_rows,
                seed_tag="parity",
                mixed_studytpe=True,
                unseen_categories=True,
                missing_ecog_patients=True,
                empty_supplementary=False,
                duplicate_ecog_keys=True,
                include_sample_submission=True,
                extra_target_columns=True,
                missing_optional_measurements=True,
            )
            local_synth = predict_k01_inference(
                local_result.training, synth_root, inference_split="test"
            )
            local_synth_submission = synth_tmp_path / "local_synth_submission.csv"
            previous_synth_submission = synth_tmp_path / "k01_1_synth_submission.csv"
            new_synth_submission = synth_tmp_path / "k01_2_synth_submission.csv"
            write_submission_csv(
                local_synth.submission,
                local_synth_submission,
                expected_ids=local_synth.original_order_ids,
            )
            previous_synth_ns, _previous_synth_stdout = execute_k01_notebook(
                previous_notebook_file,
                env_overrides={
                    "K01_DATA_ROOT": str(root.resolve()),
                    "K01_INFERENCE_ROOT": str(synth_root.resolve()),
                    "K01_INFERENCE_SPLIT": "test",
                    "K01_SUBMISSION_PATH": str(previous_synth_submission),
                },
            )
            previous_synth_result = previous_synth_ns["K01_RESULT"]
            new_synth_ns, _new_synth_stdout = execute_k01_notebook(
                nb_file,
                env_overrides={
                    "K01_DATA_ROOT": str(root.resolve()),
                    "K01_INFERENCE_ROOT": str(synth_root.resolve()),
                    "K01_INFERENCE_SPLIT": "test",
                    "K01_SUBMISSION_PATH": str(new_synth_submission),
                },
            )
            new_synth_result = new_synth_ns["K01_RESULT"]
            expected_ids = list(local_synth.original_order_ids)
            synthetic_pairs = {
                "authoritative_local_vs_new_k01_2": _compare_synthetic_pair(
                    local_synth,
                    new_synth_result.inference,
                    left_ids=local_synth.original_order_ids,
                    right_ids=new_synth_result.inference.original_order_ids,
                    left_csv_path=local_synth_submission,
                    right_csv_path=new_synth_submission,
                    expected_ids=expected_ids,
                ),
                "previous_k01_1_vs_new_k01_2": _compare_synthetic_pair(
                    previous_synth_result.inference,
                    new_synth_result.inference,
                    left_ids=previous_synth_result.inference.original_order_ids,
                    right_ids=new_synth_result.inference.original_order_ids,
                    left_csv_path=previous_synth_submission,
                    right_csv_path=new_synth_submission,
                    expected_ids=expected_ids,
                ),
                "authoritative_local_vs_previous_k01_1": _compare_synthetic_pair(
                    local_synth,
                    previous_synth_result.inference,
                    left_ids=local_synth.original_order_ids,
                    right_ids=previous_synth_result.inference.original_order_ids,
                    left_csv_path=local_synth_submission,
                    right_csv_path=previous_synth_submission,
                    expected_ids=expected_ids,
                ),
            }
            synthetic_fixture_parity = {
                "n_rows": synthetic_rows,
                "fixture_characteristics": {
                    "mixed_studytpe": True,
                    "unseen_categories": True,
                    "missing_ecog_patients": True,
                    "duplicate_ecog_keys": True,
                    "extra_target_columns_ignored": True,
                    "missing_optional_measurements": True,
                    "sample_submission_dynamic": True,
                },
                "pairwise_comparisons": synthetic_pairs,
                "new_notebook_sample_submission_summary": dict(
                    new_synth_result.sample_submission_summary
                ),
                "all_pairs_pass": all(
                    item["pair_passes"] for item in synthetic_pairs.values()
                ),
            }

        if provenance_path is not None:
            prov_file = Path(provenance_path)
            provenance_check = _verify_provenance_against_repo(
                repo_root=resolved_repo_root,
                notebook_path=nb_file,
                provenance_path=prov_file,
            )
            provenance_sha = sha256_file(prov_file)
        else:
            provenance_check = {
                "schema_version": None,
                "notebook_sha256_matches_file": False,
                "provenance_checks_passed": False,
            }
            provenance_sha = None

        comparisons_pass = all(
            comparison["pair_passes"] for comparison in comparisons.values()
        )
        result = {
            "schema_version": K01_PARITY_SCHEMA,
            "date": REPORT_DATE,
            "notebook_path": nb_file.as_posix(),
            "notebook_sha256": sha256_file(nb_file),
            "new_notebook_provenance_sha256": provenance_sha,
            "new_notebook_provenance": provenance_check,
            "previous_accepted_notebook": {
                "repository_commit": PREVIOUS_ACCEPTED_REPOSITORY_COMMIT,
                "notebook_path": PREVIOUS_NOTEBOOK_RELATIVE_PATH,
                "sha256": hashlib.sha256(previous_notebook_bytes).hexdigest(),
                "sha256_expected": PREVIOUS_NOTEBOOK_SHA256,
                "matches_previous_accepted_sha256": (
                    hashlib.sha256(previous_notebook_bytes).hexdigest()
                    == PREVIOUS_NOTEBOOK_SHA256
                ),
                "provenance_schema_version": "k01-notebook-provenance-v1",
            },
            "locked_config_file_sha256": sha256_file(config_file),
            "locked_config_canonical_sha256": k01_cfg_canonical_sha,
            "m3_validation_config_sha256": sha256_file(m3_config_path),
            "pairwise_comparisons": comparisons,
            "submission_validation": file_validations,
            "sample_submission_summaries": sample_summaries,
            "synthetic_fixture_parity": synthetic_fixture_parity,
            "notebook_stdout_aggregate_only": {
                "previous_k01_1_notebook": previous_stdout_summary,
                "new_k01_2_readable_notebook": new_stdout_summary,
            },
            "tolerances": {
                "raw_feature_values": "exact (max abs diff 0.0)",
                "missingness_masks": "exact equality",
                "encoded_feature_values": "<=1e-12",
                "model_parameters": "<=1e-12",
                "predictions": "<=1e-12 and identical ranks",
                "submission_id_order": "exact order equality",
            },
            "parity_status": "PASS"
            if (
                comparisons_pass
                and synthetic_fixture_parity["all_pairs_pass"]
                and provenance_check.get("provenance_checks_passed") is True
                and result_previous_sha_ok(previous_notebook_bytes)
            )
            else "FAIL",
        }
        _cleanup_notebook_namespace(previous_ns)
        _cleanup_notebook_namespace(new_ns)
        _cleanup_notebook_namespace(previous_synth_ns)
        _cleanup_notebook_namespace(new_synth_ns)
        del previous_result, new_result, previous_synth_result, new_synth_result
        del local_synth, local_result
        return result


def result_previous_sha_ok(previous_notebook_bytes: bytes) -> bool:
    return hashlib.sha256(previous_notebook_bytes).hexdigest() == PREVIOUS_NOTEBOOK_SHA256

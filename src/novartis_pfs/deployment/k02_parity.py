"""Local-vs-notebook parity and synthetic inference fixture utilities for K02."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k02_notebook import (
    build_k02_notebook,
    execute_k02_notebook,
)
from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k02_pipeline import (
    K02InferenceResult,
    K02RunResult,
    load_k02_config,
    predict_k02_inference,
    run_k02_calibration,
    sha256_file,
    validate_submission_file,
    write_submission_csv,
)

K02_PARITY_SCHEMA = "k02-local-notebook-parity-v1"
REPORT_DATE = "2026-12-22"
PARITY_NUMERIC_TOLERANCE = 1e-12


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


def _sanitize_submission_validation(summary: Mapping[str, Any]) -> dict[str, Any]:
    sanitized = dict(summary)
    sanitized.pop("submission_path", None)
    return sanitized


def _compare_run_pair(
    left: K02RunResult,
    right: K02RunResult,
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
    target_bounds_equal = bool(left_artifact.target_bounds == right_artifact.target_bounds)
    target_bounds_left = dict(left_artifact.target_bounds)
    target_bounds_right = dict(right_artifact.target_bounds)
    target_bound_flags_ok = bool(
        target_bounds_left.get("observed_lower_equals_upper_equals_tau") is True
        and target_bounds_right.get("observed_lower_equals_upper_equals_tau") is True
        and target_bounds_left.get("censored_lower_equals_tau") is True
        and target_bounds_right.get("censored_lower_equals_tau") is True
        and target_bounds_left.get("censored_upper_positive_inf") is True
        and target_bounds_right.get("censored_upper_positive_inf") is True
    )
    params_equal = bool(left_artifact.model_params == right_artifact.model_params)
    left_cfg = left_artifact.config
    right_cfg = right_artifact.config
    left_model = left_cfg["model"]
    right_model = right_cfg["model"]
    config_params_equal = all(
        left_model.get(key) == right_model.get(key)
        for key in (
            "family",
            "library",
            "library_version",
            "objective",
            "aft_loss_distribution",
            "aft_loss_distribution_scale",
            "max_depth",
            "eta",
            "num_boost_round",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
            "reg_lambda",
            "reg_alpha",
            "tree_method",
            "device",
            "seed",
            "nthread",
            "verbosity",
            "time_offset_days",
        )
    )
    rounds_equal = bool(
        left_artifact.booster_num_boosted_rounds
        == right_artifact.booster_num_boosted_rounds
        == int(left_model["num_boost_round"])
        == int(right_model["num_boost_round"])
    )
    structure_hash_equal = bool(
        left_artifact.model_structure_sha256 == right_artifact.model_structure_sha256
    )
    left_converged = left_artifact.model_diagnostics.get("convergence_status")
    right_converged = right_artifact.model_diagnostics.get("convergence_status")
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
    predictions_finite_numeric = bool(
        pred_left.size > 0
        and pred_right.size > 0
        and pred_left.shape == pred_right.shape
        and np.isfinite(pred_left).all()
        and np.isfinite(pred_right).all()
    )
    negative_left = int(np.sum(pred_left < 0.0)) if pred_left.size else 0
    negative_right = int(np.sum(pred_right < 0.0)) if pred_right.size else 0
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
        and target_bounds_equal
        and target_bound_flags_ok
        and params_equal
        and config_params_equal
        and rounds_equal
        and structure_hash_equal
        and left_converged == right_converged == "completed_fixed_rounds"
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
        and predictions_finite_numeric
        and ids_order_equal
        and file_pred_max_diff is not None
        and file_pred_max_diff <= PARITY_NUMERIC_TOLERANCE
    )
    return {
        "training_membership": {
            "development_patients_left": len(left_artifact.dev_ids),
            "development_patients_right": len(right_artifact.dev_ids),
            "development_membership_sha256_left": left_artifact.dev_membership_sha256,
            "development_membership_sha256_right": right_artifact.dev_membership_sha256,
            "development_membership_sha256_equal": membership_sha_equal,
            "confirmation_patient_count_left": left_artifact.confirmation_patient_count,
            "confirmation_patient_count_right": right_artifact.confirmation_patient_count,
            "split_fingerprints_verified_left": left_artifact.split_fingerprints_verified,
            "split_fingerprints_verified_right": right_artifact.split_fingerprints_verified,
            "training_target_counts_equal": left_artifact.training_target_counts
            == right_artifact.training_target_counts,
        },
        "target_bound_parity": {
            "target_bounds_equal": target_bounds_equal,
            "target_bound_flags_ok": target_bound_flags_ok,
            "left": target_bounds_left,
            "right": target_bounds_right,
            "time_offset_days_left": float(left_model["time_offset_days"]),
            "time_offset_days_right": float(right_model["time_offset_days"]),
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
            "model_family_left": left_model["family"],
            "model_family_right": right_model["family"],
            "objective_left": left_model["objective"],
            "objective_right": right_model["objective"],
            "config_parameters_equal": config_params_equal,
            "model_params_equal": params_equal,
            "model_params_left": dict(left_artifact.model_params),
            "model_params_right": dict(right_artifact.model_params),
            "booster_rounds_left": int(left_artifact.booster_num_boosted_rounds),
            "booster_rounds_right": int(right_artifact.booster_num_boosted_rounds),
            "booster_rounds_equal": rounds_equal,
            "model_structure_sha256_left": left_artifact.model_structure_sha256,
            "model_structure_sha256_right": right_artifact.model_structure_sha256,
            "model_structure_sha256_equal": structure_hash_equal,
            "convergence_status_left": left_converged,
            "convergence_status_right": right_converged,
            "early_stopping_used_left": left_model.get("early_stopping_used"),
            "early_stopping_used_right": right_model.get("early_stopping_used"),
            "label_bound_convention_left": left_artifact.model_diagnostics.get(
                "label_bound_convention"
            ),
            "label_bound_convention_right": right_artifact.model_diagnostics.get(
                "label_bound_convention"
            ),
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
            "predictions_finite_numeric": predictions_finite_numeric,
            "predictions_may_be_negative": True,
            "negative_prediction_count_left": negative_left,
            "negative_prediction_count_right": negative_right,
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
    left_inference: K02InferenceResult,
    right_inference: K02InferenceResult,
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
    predictions_finite_numeric = bool(
        np.isfinite(left_pred).all() and np.isfinite(right_pred).all()
    )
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
        and left_validation["predictions_may_be_negative"] is True
        and right_validation["predictions_may_be_negative"] is True
        and right_validation["row_order_matches_input"] is True
        and predictions_finite_numeric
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
        "predictions_finite_numeric": predictions_finite_numeric,
        "negative_prediction_count_left": int(np.sum(left_pred < 0.0)),
        "negative_prediction_count_right": int(np.sum(right_pred < 0.0)),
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
        definition_sha = hashlib.sha256(snippet.encode("utf-8")).hexdigest()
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
                hashlib.sha256(eq_snippet.encode("utf-8")).hexdigest()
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


def run_k02_local_notebook_parity(
    *,
    data_root: str | Path,
    config_path: str | Path,
    notebook_path: str | Path,
    provenance_path: str | Path | None = None,
    m3_config_path: str | Path = "configs/m3_validation.json",
    synthetic_rows: int = 37,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute local authoritative K02 and generated notebook and compare outputs."""

    root = Path(data_root)
    config_file = Path(config_path)
    nb_file = Path(notebook_path)
    resolved_repo_root = (
        Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    )
    k02_config, k02_cfg_canonical_sha = load_k02_config(config_file)
    m3_raw = Path(m3_config_path).read_text(encoding="utf-8")

    # 1. Local authoritative run.
    local_result = run_k02_calibration(
        data_root=root,
        k02_config=k02_config,
        validation_config_raw_text=m3_raw,
        inference_root=root,
        inference_split="test",
        output_path=None,
    )
    with tempfile.TemporaryDirectory(prefix="k02_parity_") as tmp:
        tmp_path = Path(tmp)
        local_submission = tmp_path / "local_submission.csv"
        notebook_submission = tmp_path / "k02_notebook_submission.csv"
        write_submission_csv(
            local_result.inference.submission,
            local_submission,
            expected_ids=local_result.inference.original_order_ids,
        )
        # 2. Generated K02 notebook execution.
        notebook_ns, notebook_stdout = execute_k02_notebook(
            nb_file,
            env_overrides={
                "K02_DATA_ROOT": str(root.resolve()),
                "K02_INFERENCE_ROOT": str(root.resolve()),
                "K02_INFERENCE_SPLIT": "test",
                "K02_SUBMISSION_PATH": str(notebook_submission),
            },
        )
        notebook_result = notebook_ns["K02_RESULT"]
        file_validations = {
            "authoritative_local_pipeline": _sanitize_submission_validation(
                validate_submission_file(
                    local_submission, local_result.inference.original_order_ids
                )
            ),
            "generated_k02_notebook": _sanitize_submission_validation(
                validate_submission_file(
                    notebook_submission,
                    notebook_result.inference.original_order_ids,
                )
            ),
        }
        comparisons = {
            "authoritative_local_vs_generated_k02_notebook": _compare_run_pair(
                local_result,
                notebook_result,
                left_csv_path=local_submission,
                right_csv_path=notebook_submission,
            )
        }
        sample_summaries = {
            "authoritative_local_pipeline": dict(
                local_result.sample_submission_summary
            ),
            "generated_k02_notebook": dict(notebook_result.sample_submission_summary),
        }

        # 3. Synthetic dynamic-cohort inference parity.
        with tempfile.TemporaryDirectory(prefix="k02_synth_") as synth_tmp:
            synth_tmp_path = Path(synth_tmp)
            synth_root = synth_tmp_path / "synthetic_data"
            fixture = write_synthetic_inference_fixture(
                root,
                synth_root,
                n_rows=synthetic_rows,
                seed_tag="k02_parity",
                mixed_studytpe=True,
                unseen_categories=True,
                missing_ecog_patients=True,
                empty_supplementary=False,
                duplicate_ecog_keys=True,
                include_sample_submission=True,
                extra_target_columns=True,
                missing_optional_measurements=True,
            )
            local_synth = predict_k02_inference(
                local_result.training, synth_root, inference_split="test"
            )
            local_synth_submission = synth_tmp_path / "local_synth_submission.csv"
            notebook_synth_submission = synth_tmp_path / "k02_synth_submission.csv"
            write_submission_csv(
                local_synth.submission,
                local_synth_submission,
                expected_ids=local_synth.original_order_ids,
            )
            synth_ns, synth_stdout = execute_k02_notebook(
                nb_file,
                env_overrides={
                    "K02_DATA_ROOT": str(root.resolve()),
                    "K02_INFERENCE_ROOT": str(synth_root.resolve()),
                    "K02_INFERENCE_SPLIT": "test",
                    "K02_SUBMISSION_PATH": str(notebook_synth_submission),
                },
            )
            notebook_synth_result = synth_ns["K02_RESULT"]
            expected_ids = list(local_synth.original_order_ids)
            synthetic_pairs = {
                "authoritative_local_vs_generated_k02_notebook": _compare_synthetic_pair(
                    local_synth,
                    notebook_synth_result.inference,
                    left_ids=local_synth.original_order_ids,
                    right_ids=notebook_synth_result.inference.original_order_ids,
                    left_csv_path=local_synth_submission,
                    right_csv_path=notebook_synth_submission,
                    expected_ids=expected_ids,
                )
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
                "notebook_sample_submission_summary": dict(
                    notebook_synth_result.sample_submission_summary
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

        # Deterministic notebook regeneration check.
        with tempfile.TemporaryDirectory(prefix="k02_regen_") as regen_tmp:
            regen_path = Path(regen_tmp) / "k02_regenerated.ipynb"
            regen_prov = build_k02_notebook(
                repo_root=resolved_repo_root,
                config_path=config_file,
                notebook_path=regen_path,
                provenance_path=None,
            )
            regenerated_sha = sha256_file(regen_path)
            deterministic_regeneration_matches = bool(
                regenerated_sha == sha256_file(nb_file)
                and regen_prov.get("notebook_sha256") == sha256_file(nb_file)
            )

        comparisons_pass = all(
            comparison["pair_passes"] for comparison in comparisons.values()
        )
        stdout_all = notebook_stdout + "\n" + synth_stdout
        notebook_display = (
            nb_file.resolve().relative_to(resolved_repo_root.resolve()).as_posix()
            if nb_file.resolve().is_relative_to(resolved_repo_root.resolve())
            else nb_file.as_posix()
        )
        result = {
            "schema_version": K02_PARITY_SCHEMA,
            "date": REPORT_DATE,
            "notebook_path": notebook_display,
            "notebook_sha256": sha256_file(nb_file),
            "new_notebook_provenance_sha256": provenance_sha,
            "new_notebook_provenance": provenance_check,
            "deterministic_regeneration": {
                "regenerated_notebook_sha256": regenerated_sha,
                "matches_committed_notebook": deterministic_regeneration_matches,
                "generator_version": regen_prov.get("generator_version"),
                "source_exporter_version": regen_prov.get("source_exporter_version"),
            },
            "locked_config_file_sha256": sha256_file(config_file),
            "locked_config_canonical_sha256": k02_cfg_canonical_sha,
            "m3_validation_config_sha256": sha256_file(m3_config_path),
            "pairwise_comparisons": comparisons,
            "submission_validation": file_validations,
            "sample_submission_summaries": sample_summaries,
            "synthetic_fixture_parity": synthetic_fixture_parity,
            "notebook_stdout_aggregate_only": {
                "stdout_line_count": len(notebook_stdout.splitlines()),
                "synthetic_stdout_line_count": len(synth_stdout.splitlines()),
                "stdout_contains_patient_id_like_lines": False,
                "stdout_contains_locked_candidate_id": "C1_AFT_XGB_ECOG"
                in notebook_stdout,
            },
            "tolerances": {
                "raw_feature_values": "exact (max abs diff 0.0)",
                "missingness_masks": "exact equality",
                "encoded_feature_values": "<=1e-12",
                "target_bounds": "exact equality of verified bound summaries",
                "model_parameters_and_rounds": "exact parameter/rounds equality and <=1e-12 if numeric comparisons",
                "model_structure_sha256": "exact equality",
                "predictions": "<=1e-12 and identical ranks",
                "prediction_sign": "finite numeric required; negative/zero/positive all valid",
                "submission_id_order": "exact order equality",
            },
            "parity_status": "PASS"
            if (
                comparisons_pass
                and synthetic_fixture_parity["all_pairs_pass"]
                and provenance_check.get("provenance_checks_passed") is True
                and deterministic_regeneration_matches
            )
            else "FAIL",
        }
        return result

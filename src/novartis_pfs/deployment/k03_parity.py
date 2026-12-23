"""Local-vs-notebook parity, row-order/batch invariance and synthetic fixtures for K03."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_notebook import (
    build_k03_notebook,
    execute_k03_notebook,
)
from novartis_pfs.deployment.k03_pipeline import (
    K03InferenceResult,
    K03RunResult,
    load_k03_config,
    predict_k03_inference,
    run_k03_calibration,
    sha256_file,
    validate_submission_file,
    write_submission_csv,
)

K03_PARITY_SCHEMA = "k03-local-notebook-parity-v1"
REPORT_DATE = "2026-12-23"
PARITY_NUMERIC_TOLERANCE = 1e-12
_COMPONENT_IDS = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)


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


def _sanitize_validation(summary: Mapping[str, Any]) -> dict[str, Any]:
    sanitized = dict(summary)
    sanitized.pop("submission_path", None)
    return sanitized


def _normalizer_reference_max_abs_diff(left: Any, right: Any) -> float | None:
    left_arr = np.asarray(left.normalizer.reference_sorted, dtype=float)
    right_arr = np.asarray(right.normalizer.reference_sorted, dtype=float)
    return _array_max_abs_diff(left_arr, right_arr)


def _compare_component_training(
    left: Any, right: Any
) -> dict[str, Any]:
    raw_names_equal, raw_missing_equal, raw_max_diff, raw_shapes_equal = (
        _frame_numeric_compare(left.raw_training_features, right.raw_training_features)
    )
    enc_names_equal, enc_missing_equal, enc_max_diff, enc_shapes_equal = (
        _frame_numeric_compare(
            left.encoded_training_matrix, right.encoded_training_matrix
        )
    )
    normalizer_ref_diff = _normalizer_reference_max_abs_diff(left, right)
    params_equal = dict(left.model_params) == dict(right.model_params)
    diagnostics_equal = dict(left.model_diagnostics) == dict(right.model_diagnostics)
    id_fields_equal = all(
        getattr(left, field) == getattr(right, field)
        for field in (
            "component_id",
            "m7_candidate_id",
            "family",
            "model_kind",
            "feature_space",
            "blocks",
            "policy",
        )
    )
    ref_stats_equal = (
        dict(left.training_reference_stats) == dict(right.training_reference_stats)
    )
    normalizer_meta_equal = (
        dict(left.normalizer_metadata) == dict(right.normalizer_metadata)
    )
    preprocessor_meta_equal = (
        dict(left.preprocessor_manifest) == dict(right.preprocessor_manifest)
    )
    passes = bool(
        id_fields_equal
        and raw_shapes_equal
        and raw_names_equal
        and raw_missing_equal
        and raw_max_diff == 0.0
        and enc_shapes_equal
        and enc_names_equal
        and enc_missing_equal
        and enc_max_diff is not None
        and enc_max_diff <= PARITY_NUMERIC_TOLERANCE
        and params_equal
        and diagnostics_equal
        and left.model_fingerprint == right.model_fingerprint
        and left.training_reference_fingerprint
        == right.training_reference_fingerprint
        and ref_stats_equal
        and normalizer_meta_equal
        and normalizer_ref_diff == 0.0
        and preprocessor_meta_equal
    )
    return {
        "component_identity_equal": id_fields_equal,
        "raw_feature_names_order_equal": raw_names_equal,
        "raw_missingness_masks_equal": raw_missing_equal,
        "raw_feature_values_max_abs_diff": raw_max_diff,
        "raw_feature_values_exact": raw_max_diff == 0.0,
        "raw_training_shape_left": list(left.raw_training_features.shape),
        "raw_training_shape_right": list(right.raw_training_features.shape),
        "encoded_feature_names_order_equal": enc_names_equal,
        "encoded_missingness_masks_equal": enc_missing_equal,
        "encoded_feature_values_max_abs_diff": enc_max_diff,
        "encoded_feature_count_left": int(left.encoded_training_matrix.shape[1]),
        "encoded_feature_count_right": int(right.encoded_training_matrix.shape[1]),
        "model_params_equal": params_equal,
        "model_params_left": dict(left.model_params),
        "model_params_right": dict(right.model_params),
        "model_diagnostics_equal": diagnostics_equal,
        "model_diagnostics_left": dict(left.model_diagnostics),
        "model_diagnostics_right": dict(right.model_diagnostics),
        "model_fingerprint_left": left.model_fingerprint,
        "model_fingerprint_right": right.model_fingerprint,
        "model_fingerprint_equal": left.model_fingerprint == right.model_fingerprint,
        "training_reference_fingerprint_left": left.training_reference_fingerprint,
        "training_reference_fingerprint_right": right.training_reference_fingerprint,
        "training_reference_fingerprint_equal": left.training_reference_fingerprint
        == right.training_reference_fingerprint,
        "training_reference_stats_equal": ref_stats_equal,
        "training_reference_stats_left": dict(left.training_reference_stats),
        "training_reference_stats_right": dict(right.training_reference_stats),
        "normalizer_metadata_equal": normalizer_meta_equal,
        "normalizer_reference_sorted_max_abs_diff": normalizer_ref_diff,
        "preprocessor_manifest_equal": preprocessor_meta_equal,
        "component_pair_passes": passes,
    }


def _compare_component_inference(
    left: Any, right: Any
) -> dict[str, Any]:
    raw_names_equal, raw_missing_equal, raw_max_diff, raw_shapes_equal = (
        _frame_numeric_compare(left.raw_features, right.raw_features)
    )
    enc_names_equal, enc_missing_equal, enc_max_diff, enc_shapes_equal = (
        _frame_numeric_compare(left.encoded_features, right.encoded_features)
    )
    raw_pred_left = np.asarray(left.raw_predictions, dtype=float)
    raw_pred_right = np.asarray(right.raw_predictions, dtype=float)
    raw_pred_diff = _array_max_abs_diff(raw_pred_left, raw_pred_right)
    norm_pred_left = np.asarray(left.normalized_predictions, dtype=float)
    norm_pred_right = np.asarray(right.normalized_predictions, dtype=float)
    norm_pred_diff = _array_max_abs_diff(norm_pred_left, norm_pred_right)
    raw_ranks_equal = bool(
        raw_pred_left.shape == raw_pred_right.shape
        and np.array_equal(_rankdata(raw_pred_left), _rankdata(raw_pred_right))
    )
    norm_ranks_equal = bool(
        norm_pred_left.shape == norm_pred_right.shape
        and np.array_equal(_rankdata(norm_pred_left), _rankdata(norm_pred_right))
    )
    norm_in_unit = bool(
        norm_pred_left.size > 0
        and np.isfinite(norm_pred_left).all()
        and np.isfinite(norm_pred_right).all()
        and np.all(norm_pred_left >= -1e-12)
        and np.all(norm_pred_left <= 1.0 + 1e-12)
    )
    metadata_equal = dict(left.normalizer_metadata) == dict(right.normalizer_metadata)
    passes = bool(
        left.component_id == right.component_id
        and list(left.raw_feature_columns) == list(right.raw_feature_columns)
        and raw_shapes_equal
        and raw_names_equal
        and raw_missing_equal
        and raw_max_diff == 0.0
        and enc_shapes_equal
        and enc_names_equal
        and enc_missing_equal
        and enc_max_diff is not None
        and enc_max_diff <= PARITY_NUMERIC_TOLERANCE
        and raw_pred_diff is not None
        and raw_pred_diff <= PARITY_NUMERIC_TOLERANCE
        and norm_pred_diff is not None
        and norm_pred_diff <= PARITY_NUMERIC_TOLERANCE
        and raw_ranks_equal
        and norm_ranks_equal
        and norm_in_unit
        and metadata_equal
    )
    return {
        "component_id": left.component_id,
        "raw_feature_names_order_equal": raw_names_equal,
        "raw_feature_count_left": int(left.raw_features.shape[1]),
        "raw_feature_count_right": int(right.raw_features.shape[1]),
        "raw_missingness_masks_equal": raw_missing_equal,
        "raw_feature_values_max_abs_diff": raw_max_diff,
        "encoded_feature_names_order_equal": enc_names_equal,
        "encoded_feature_count_left": int(left.encoded_features.shape[1]),
        "encoded_feature_count_right": int(right.encoded_features.shape[1]),
        "encoded_missingness_masks_equal": enc_missing_equal,
        "encoded_feature_values_max_abs_diff": enc_max_diff,
        "raw_prediction_max_abs_diff": raw_pred_diff,
        "raw_prediction_rank_identical": raw_ranks_equal,
        "raw_predictions_finite": bool(np.isfinite(raw_pred_left).all()),
        "normalized_prediction_max_abs_diff": norm_pred_diff,
        "normalized_prediction_rank_identical": norm_ranks_equal,
        "normalized_predictions_finite": bool(np.isfinite(norm_pred_left).all()),
        "normalized_predictions_in_unit_interval": norm_in_unit,
        "normalized_prediction_min_left": float(np.min(norm_pred_left)),
        "normalized_prediction_max_left": float(np.max(norm_pred_left)),
        "normalizer_metadata_equal": metadata_equal,
        "component_pair_passes": passes,
    }


def _compare_ensemble_and_submission(
    *,
    left_inference: K03InferenceResult,
    right_inference: K03InferenceResult,
    left_ids: Sequence[str],
    right_ids: Sequence[str],
    left_csv_path: Path,
    right_csv_path: Path,
    expected_ids: Sequence[str],
) -> dict[str, Any]:
    left_ens = np.asarray(left_inference.ensemble_predictions, dtype=float)
    right_ens = np.asarray(right_inference.ensemble_predictions, dtype=float)
    ens_diff = _array_max_abs_diff(left_ens, right_ens)
    rank_identical = bool(
        left_ens.shape == right_ens.shape
        and np.array_equal(_rankdata(left_ens), _rankdata(right_ens))
    )
    spearman = _spearman(left_ens, right_ens)
    in_unit = bool(
        left_ens.size > 0
        and np.isfinite(left_ens).all()
        and np.isfinite(right_ens).all()
        and np.all(left_ens >= -1e-12)
        and np.all(left_ens <= 1.0 + 1e-12)
        and np.all(right_ens >= -1e-12)
        and np.all(right_ens <= 1.0 + 1e-12)
    )
    left_csv = load_table(left_csv_path)
    right_csv = load_table(right_csv_path)
    file_ids_left = [str(v) for v in left_csv["USUBJID"].tolist()]
    file_ids_right = [str(v) for v in right_csv["USUBJID"].tolist()]
    file_ids_equal = file_ids_left == file_ids_right
    file_pred_diff = _array_max_abs_diff(
        left_csv["prediction"].astype(float).to_numpy(),
        right_csv["prediction"].astype(float).to_numpy(),
    )
    left_validation = _sanitize_validation(
        validate_submission_file(left_csv_path, expected_ids)
    )
    right_validation = _sanitize_validation(
        validate_submission_file(right_csv_path, expected_ids)
    )
    ids_order_equal = list(left_ids) == list(right_ids)
    submission_columns_order_equal = (
        list(left_inference.submission.columns)
        == list(right_inference.submission.columns)
        == ["USUBJID", "prediction"]
    )
    row_count_equal = len(left_ens) == len(right_ens) == len(expected_ids)
    passes = bool(
        ens_diff is not None
        and ens_diff <= PARITY_NUMERIC_TOLERANCE
        and rank_identical
        and in_unit
        and ids_order_equal
        and submission_columns_order_equal
        and row_count_equal
        and file_ids_equal
        and file_pred_diff is not None
        and file_pred_diff <= PARITY_NUMERIC_TOLERANCE
        and left_validation["row_count"] == right_validation["row_count"]
        and left_validation["ids_match_test"] is True
        and right_validation["ids_match_test"] is True
        and left_validation["predictions_finite_numeric"] is True
        and right_validation["predictions_finite_numeric"] is True
        and right_validation["row_order_matches_input"] is True
    )
    return {
        "inference_row_count_left": int(len(left_ens)),
        "inference_row_count_right": int(len(right_ens)),
        "ids_order_equal": ids_order_equal,
        "submission_columns_order_equal": submission_columns_order_equal,
        "ensemble_prediction_max_abs_diff": ens_diff,
        "ensemble_prediction_rank_identical": rank_identical,
        "ensemble_prediction_rank_spearman": spearman,
        "predictions_finite_numeric": bool(
            np.isfinite(left_ens).all() and np.isfinite(right_ens).all()
        ),
        "predictions_normalized_risk_in_unit_interval": in_unit,
        "ensemble_prediction_min_left": float(np.min(left_ens)),
        "ensemble_prediction_max_left": float(np.max(left_ens)),
        "ensemble_prediction_mean_left": float(np.mean(left_ens)),
        "submission_file_row_count_left": int(len(left_csv)),
        "submission_file_row_count_right": int(len(right_csv)),
        "submission_file_id_order_equal": file_ids_equal,
        "submission_file_prediction_max_abs_diff": file_pred_diff,
        "left_submission_validation": left_validation,
        "right_submission_validation": right_validation,
        "ensemble_and_submission_passes": passes,
    }


def _compare_inference_pair(
    *,
    left_inference: K03InferenceResult,
    right_inference: K03InferenceResult,
    left_csv_path: Path,
    right_csv_path: Path,
    expected_ids: Sequence[str],
) -> dict[str, Any]:
    component_inference = {
        cid: _compare_component_inference(
            left_inference.components[cid], right_inference.components[cid]
        )
        for cid in _COMPONENT_IDS
    }
    ensemble = _compare_ensemble_and_submission(
        left_inference=left_inference,
        right_inference=right_inference,
        left_ids=left_inference.original_order_ids,
        right_ids=right_inference.original_order_ids,
        left_csv_path=left_csv_path,
        right_csv_path=right_csv_path,
        expected_ids=expected_ids,
    )
    return {
        "component_inference_parity": component_inference,
        "ensemble_and_submission_parity": ensemble,
        "pair_passes": bool(
            all(v["component_pair_passes"] for v in component_inference.values())
            and ensemble["ensemble_and_submission_passes"]
        ),
    }


def _compare_run_pair(
    left: K03RunResult,
    right: K03RunResult,
    *,
    left_csv_path: Path,
    right_csv_path: Path,
) -> dict[str, Any]:
    left_art = left.training
    right_art = right.training
    membership_sha_equal = (
        left_art.dev_membership_sha256 == right_art.dev_membership_sha256
    )
    membership = {
        "development_patients_left": len(left_art.dev_ids),
        "development_patients_right": len(right_art.dev_ids),
        "development_membership_sha256_left": left_art.dev_membership_sha256,
        "development_membership_sha256_right": right_art.dev_membership_sha256,
        "development_membership_sha256_equal": membership_sha_equal,
        "confirmation_patient_count_left": left_art.confirmation_patient_count,
        "confirmation_patient_count_right": right_art.confirmation_patient_count,
        "split_fingerprints_verified_left": left_art.split_fingerprints_verified,
        "split_fingerprints_verified_right": right_art.split_fingerprints_verified,
        "training_target_counts_equal": left_art.training_target_counts
        == right_art.training_target_counts,
        "training_target_counts_left": dict(left_art.training_target_counts),
        "training_target_counts_right": dict(right_art.training_target_counts),
        "membership_passes": bool(
            membership_sha_equal
            and len(left_art.dev_ids) == len(right_art.dev_ids) == 974
            and left_art.confirmation_patient_count
            == right_art.confirmation_patient_count
            == 172
            and left_art.split_fingerprints_verified is True
            and right_art.split_fingerprints_verified is True
            and left_art.training_target_counts == right_art.training_target_counts
        ),
    }
    component_training = {
        cid: _compare_component_training(
            left_art.components[cid], right_art.components[cid]
        )
        for cid in _COMPONENT_IDS
    }
    inference_compare = _compare_inference_pair(
        left_inference=left.inference,
        right_inference=right.inference,
        left_csv_path=left_csv_path,
        right_csv_path=right_csv_path,
        expected_ids=left.inference.original_order_ids,
    )
    ensemble = inference_compare["ensemble_and_submission_parity"]
    ensemble["prediction_max_abs_diff"] = ensemble["ensemble_prediction_max_abs_diff"]
    ensemble["prediction_rank_identical"] = ensemble[
        "ensemble_prediction_rank_identical"
    ]
    ensemble["prediction_rank_spearman"] = ensemble[
        "ensemble_prediction_rank_spearman"
    ]
    ensemble["predictions_may_be_negative"] = False
    ensemble["predictions_normalized_risk_scale"] = True
    pair_passes = bool(
        membership["membership_passes"]
        and all(v["component_pair_passes"] for v in component_training.values())
        and inference_compare["pair_passes"]
        and left_art.config == right_art.config
    )
    return {
        "training_membership": membership,
        "component_training_parity": component_training,
        "component_inference_parity": inference_compare[
            "component_inference_parity"
        ],
        "ensemble_and_submission_parity": ensemble,
        "prediction_parity": ensemble,
        "locked_config_equal": left_art.config == right_art.config,
        "tolerance": PARITY_NUMERIC_TOLERANCE,
        "pair_passes": pair_passes,
    }


def _copy_fixture_variant(
    source_root: Path,
    dest_root: Path,
    *,
    permutation_seed: int | None = None,
    subset_ids: Sequence[str] | None = None,
    shuffle_supplementary: bool = False,
) -> list[str]:
    """Create a deterministic row-order or row-subset variant of an inference fixture."""
    if dest_root.exists():
        shutil.rmtree(dest_root)
    shutil.copytree(source_root, dest_root)
    split = "test"
    main_path = dest_root / f"{split}.csv"
    main = pd.read_csv(main_path, dtype=str, keep_default_na=False)
    if subset_ids is not None:
        wanted = [str(v) for v in subset_ids]
        main = main[main["USUBJID"].astype(str).isin(set(wanted))].copy()
        order = {pid: idx for idx, pid in enumerate(wanted)}
        main["__order__"] = main["USUBJID"].astype(str).map(order)
        main = main.sort_values("__order__", kind="mergesort").drop(columns="__order__")
    elif permutation_seed is not None:
        rng = np.random.default_rng(permutation_seed)
        order = rng.permutation(len(main))
        main = main.iloc[order].reset_index(drop=True)
    ids = [str(v) for v in main["USUBJID"].tolist()]
    main.to_csv(main_path, index=False, encoding="utf-8")
    if subset_ids is not None:
        wanted = set(ids)
    else:
        wanted = None
    for table_path in sorted((dest_root / split).glob("*.csv")):
        frame = pd.read_csv(table_path, dtype=str, keep_default_na=False)
        if "USUBJID" in frame.columns and wanted is not None:
            frame = frame[frame["USUBJID"].astype(str).isin(wanted)].reset_index(drop=True)
        if shuffle_supplementary and len(frame) > 1:
            frame = frame.sample(frac=1.0, random_state=17).reset_index(drop=True)
        frame.to_csv(table_path, index=False, encoding="utf-8")
    sample_path = dest_root / "sample_submission.csv"
    if sample_path.is_file():
        pd.DataFrame({"USUBJID": ids, "prediction": ["0.0"] * len(ids)}).to_csv(
            sample_path, index=False, encoding="utf-8"
        )
    return ids


def _predictions_by_id(inference: K03InferenceResult) -> dict[str, float]:
    return {
        pid: float(pred)
        for pid, pred in zip(
            inference.original_order_ids, inference.ensemble_predictions
        )
    }


def _map_max_abs_diff(
    left_map: Mapping[str, float], right_map: Mapping[str, float]
) -> float:
    shared = sorted(set(left_map) & set(right_map))
    if set(left_map) != set(right_map) or not shared:
        return float("inf")
    return float(max(abs(left_map[p] - right_map[p]) for p in shared))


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


def run_k03_local_notebook_parity(
    *,
    data_root: str | Path,
    config_path: str | Path,
    notebook_path: str | Path,
    provenance_path: str | Path | None = None,
    m3_config_path: str | Path = "configs/m3_validation.json",
    synthetic_rows: int = 37,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute local K03 pipeline and generated notebook and compare outputs."""
    root = Path(data_root)
    config_file = Path(config_path)
    nb_file = Path(notebook_path)
    resolved_repo_root = (
        Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    )
    k03_config, k03_cfg_canonical_sha = load_k03_config(config_file)
    m3_raw = Path(m3_config_path).read_text(encoding="utf-8")

    local_result = run_k03_calibration(
        data_root=root,
        k03_config=k03_config,
        validation_config_raw_text=m3_raw,
        inference_root=root,
        inference_split="test",
        output_path=None,
    )
    with tempfile.TemporaryDirectory(prefix="k03_parity_") as tmp:
        tmp_path = Path(tmp)
        local_submission = tmp_path / "local_submission.csv"
        notebook_submission = tmp_path / "k03_notebook_submission.csv"
        write_submission_csv(
            local_result.inference.submission,
            local_submission,
            expected_ids=local_result.inference.original_order_ids,
        )
        notebook_ns, notebook_stdout = execute_k03_notebook(
            nb_file,
            env_overrides={
                "K03_DATA_ROOT": str(root.resolve()),
                "K03_INFERENCE_ROOT": str(root.resolve()),
                "K03_INFERENCE_SPLIT": "test",
                "K03_SUBMISSION_PATH": str(notebook_submission),
            },
        )
        notebook_result = notebook_ns["K03_RESULT"]
        file_validations = {
            "authoritative_local_pipeline": _sanitize_validation(
                validate_submission_file(
                    local_submission, local_result.inference.original_order_ids
                )
            ),
            "generated_k03_notebook": _sanitize_validation(
                validate_submission_file(
                    notebook_submission,
                    notebook_result.inference.original_order_ids,
                )
            ),
        }
        comparisons = {
            "authoritative_local_vs_generated_k03_notebook": _compare_run_pair(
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
            "generated_k03_notebook": dict(notebook_result.sample_submission_summary),
        }

        # Synthetic 37-row dynamic-cohort parity.
        with tempfile.TemporaryDirectory(prefix="k03_synth_") as synth_tmp:
            synth_tmp_path = Path(synth_tmp)
            synth_root = synth_tmp_path / "synthetic_data"
            write_synthetic_inference_fixture(
                root,
                synth_root,
                n_rows=synthetic_rows,
                seed_tag="k03_parity",
                mixed_studytpe=True,
                unseen_categories=True,
                missing_ecog_patients=True,
                empty_supplementary=False,
                duplicate_ecog_keys=True,
                include_sample_submission=True,
                extra_target_columns=True,
                missing_optional_measurements=True,
            )
            local_synth = predict_k03_inference(
                local_result.training, synth_root, inference_split="test"
            )
            local_synth_submission = synth_tmp_path / "local_synth_submission.csv"
            notebook_synth_submission = synth_tmp_path / "k03_synth_submission.csv"
            write_submission_csv(
                local_synth.submission,
                local_synth_submission,
                expected_ids=local_synth.original_order_ids,
            )
            synth_ns, synth_stdout = execute_k03_notebook(
                nb_file,
                env_overrides={
                    "K03_DATA_ROOT": str(root.resolve()),
                    "K03_INFERENCE_ROOT": str(synth_root.resolve()),
                    "K03_INFERENCE_SPLIT": "test",
                    "K03_SUBMISSION_PATH": str(notebook_synth_submission),
                },
            )
            notebook_synth_result = synth_ns["K03_RESULT"]
            expected_ids = list(local_synth.original_order_ids)
            synth_pair = _compare_inference_pair(
                left_inference=local_synth,
                right_inference=notebook_synth_result.inference,
                left_csv_path=local_synth_submission,
                right_csv_path=notebook_synth_submission,
                expected_ids=expected_ids,
            )
            synth_training_parity = {
                "development_membership_sha256_equal": (
                    notebook_synth_result.training.dev_membership_sha256
                    == local_result.training.dev_membership_sha256
                ),
                "component_model_fingerprints_equal": {
                    cid: (
                        notebook_synth_result.training.components[cid].model_fingerprint
                        == local_result.training.components[cid].model_fingerprint
                    )
                    for cid in _COMPONENT_IDS
                },
                "component_training_reference_fingerprints_equal": {
                    cid: (
                        notebook_synth_result.training.components[
                            cid
                        ].training_reference_fingerprint
                        == local_result.training.components[
                            cid
                        ].training_reference_fingerprint
                    )
                    for cid in _COMPONENT_IDS
                },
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
                "pairwise_comparisons": {
                    "authoritative_local_vs_generated_k03_notebook": synth_pair
                },
                "training_parity_during_synthetic_notebook_run": synth_training_parity,
                "notebook_sample_submission_summary": dict(
                    notebook_synth_result.sample_submission_summary
                ),
                "all_pairs_pass": bool(
                    synth_pair["pair_passes"]
                    and all(
                        synth_training_parity[
                            "component_model_fingerprints_equal"
                        ].values()
                    )
                    and all(
                        synth_training_parity[
                            "component_training_reference_fingerprints_equal"
                        ].values()
                    )
                    and synth_training_parity[
                        "development_membership_sha256_equal"
                    ]
                ),
            }

            # Row-order invariance fixture: permuted test rows + shuffled supplementary tables.
            local_synth_map = _predictions_by_id(local_synth)
            row_order_a = synth_tmp_path / "row_order_a"
            row_order_b = synth_tmp_path / "row_order_b"
            permuted_ids = _copy_fixture_variant(
                synth_root,
                row_order_a,
                permutation_seed=29,
                shuffle_supplementary=False,
            )
            reversed_ids = list(reversed(permuted_ids))
            _copy_fixture_variant(
                synth_root,
                row_order_b,
                subset_ids=reversed_ids,
                shuffle_supplementary=True,
            )
            local_row_a = predict_k03_inference(
                local_result.training, row_order_a, inference_split="test"
            )
            local_row_b = predict_k03_inference(
                local_result.training, row_order_b, inference_split="test"
            )
            row_a_csv = synth_tmp_path / "local_row_a.csv"
            row_b_csv = synth_tmp_path / "local_row_b.csv"
            write_submission_csv(
                local_row_a.submission, row_a_csv, expected_ids=local_row_a.original_order_ids
            )
            write_submission_csv(
                local_row_b.submission, row_b_csv, expected_ids=local_row_b.original_order_ids
            )
            row_a_nb_csv = synth_tmp_path / "nb_row_a.csv"
            row_b_nb_csv = synth_tmp_path / "nb_row_b.csv"
            row_a_ns, _ = execute_k03_notebook(
                nb_file,
                env_overrides={
                    "K03_DATA_ROOT": str(root.resolve()),
                    "K03_INFERENCE_ROOT": str(row_order_a.resolve()),
                    "K03_INFERENCE_SPLIT": "test",
                    "K03_SUBMISSION_PATH": str(row_a_nb_csv),
                },
            )
            row_b_ns, _ = execute_k03_notebook(
                nb_file,
                env_overrides={
                    "K03_DATA_ROOT": str(root.resolve()),
                    "K03_INFERENCE_ROOT": str(row_order_b.resolve()),
                    "K03_INFERENCE_SPLIT": "test",
                    "K03_SUBMISSION_PATH": str(row_b_nb_csv),
                },
            )
            row_a_result = row_a_ns["K03_RESULT"]
            row_b_result = row_b_ns["K03_RESULT"]
            row_order_parity = {
                "permuted_fixture": {
                    "row_count": len(permuted_ids),
                    "submission_order_matches_permuted_input": (
                        list(row_a_result.inference.original_order_ids) == permuted_ids
                        and list(local_row_a.original_order_ids) == permuted_ids
                    ),
                    "local_vs_notebook": _compare_inference_pair(
                        left_inference=local_row_a,
                        right_inference=row_a_result.inference,
                        left_csv_path=row_a_csv,
                        right_csv_path=row_a_nb_csv,
                        expected_ids=permuted_ids,
                    ),
                    "notebook_prediction_max_abs_diff_vs_original_row_order": _map_max_abs_diff(
                        _predictions_by_id(row_a_result.inference), local_synth_map
                    ),
                    "local_prediction_max_abs_diff_vs_original_row_order": _map_max_abs_diff(
                        _predictions_by_id(local_row_a), local_synth_map
                    ),
                },
                "reverse_order_and_shuffled_tables": {
                    "row_count": len(reversed_ids),
                    "submission_order_matches_reversed_input": (
                        list(row_b_result.inference.original_order_ids) == reversed_ids
                        and list(local_row_b.original_order_ids) == reversed_ids
                    ),
                    "local_vs_notebook": _compare_inference_pair(
                        left_inference=local_row_b,
                        right_inference=row_b_result.inference,
                        left_csv_path=row_b_csv,
                        right_csv_path=row_b_nb_csv,
                        expected_ids=reversed_ids,
                    ),
                    "notebook_prediction_max_abs_diff_vs_original_row_order": _map_max_abs_diff(
                        _predictions_by_id(row_b_result.inference), local_synth_map
                    ),
                    "local_prediction_max_abs_diff_vs_original_row_order": _map_max_abs_diff(
                        _predictions_by_id(local_row_b), local_synth_map
                    ),
                    "supplementary_tables_shuffled_independently": True,
                },
            }
            row_order_parity["all_checks_pass"] = bool(
                row_order_parity["permuted_fixture"][
                    "submission_order_matches_permuted_input"
                ]
                and row_order_parity["permuted_fixture"]["local_vs_notebook"][
                    "pair_passes"
                ]
                and row_order_parity["permuted_fixture"][
                    "notebook_prediction_max_abs_diff_vs_original_row_order"
                ]
                <= PARITY_NUMERIC_TOLERANCE
                and row_order_parity["permuted_fixture"][
                    "local_prediction_max_abs_diff_vs_original_row_order"
                ]
                <= PARITY_NUMERIC_TOLERANCE
                and row_order_parity["reverse_order_and_shuffled_tables"][
                    "submission_order_matches_reversed_input"
                ]
                and row_order_parity["reverse_order_and_shuffled_tables"][
                    "local_vs_notebook"
                ]["pair_passes"]
                and row_order_parity["reverse_order_and_shuffled_tables"][
                    "notebook_prediction_max_abs_diff_vs_original_row_order"
                ]
                <= PARITY_NUMERIC_TOLERANCE
                and row_order_parity["reverse_order_and_shuffled_tables"][
                    "local_prediction_max_abs_diff_vs_original_row_order"
                ]
                <= PARITY_NUMERIC_TOLERANCE
            )

            # Batch-composition invariance: deterministic subsets of the 37-row fixture.
            full_ids = list(local_synth.original_order_ids)
            batch_sizes = (1, 5, 11)
            batch_records: dict[str, Any] = {}
            batch_pairs_pass = True
            for size in batch_sizes:
                subset_ids = full_ids[:size]
                subset_root = synth_tmp_path / f"batch_{size}"
                _copy_fixture_variant(synth_root, subset_root, subset_ids=subset_ids)
                subset_local = predict_k03_inference(
                    local_result.training, subset_root, inference_split="test"
                )
                subset_local_csv = synth_tmp_path / f"local_batch_{size}.csv"
                write_submission_csv(
                    subset_local.submission,
                    subset_local_csv,
                    expected_ids=subset_ids,
                )
                subset_map = _predictions_by_id(subset_local)
                diff_vs_full = _map_max_abs_diff(
                    {pid: subset_map[pid] for pid in subset_ids},
                    {pid: local_synth_map[pid] for pid in subset_ids},
                )
                record = {
                    "batch_size": size,
                    "submission_order_matches_input": (
                        list(subset_local.original_order_ids) == subset_ids
                    ),
                    "prediction_max_abs_diff_vs_full_cohort_same_patients": diff_vs_full,
                    "component_norm_max_abs_diff_vs_full_cohort": {},
                }
                for cid in _COMPONENT_IDS:
                    part = subset_local.components[cid]
                    full = local_synth.components[cid]
                    part_map = {
                        pid: float(val)
                        for pid, val in zip(subset_ids, part.normalized_predictions)
                    }
                    full_map = {
                        pid: float(val)
                        for pid, val in zip(full_ids, full.normalized_predictions)
                    }
                    record["component_norm_max_abs_diff_vs_full_cohort"][cid] = (
                        _map_max_abs_diff(part_map, {p: full_map[p] for p in subset_ids})
                    )
                batch_passed = bool(
                    record["submission_order_matches_input"]
                    and diff_vs_full <= PARITY_NUMERIC_TOLERANCE
                    and all(
                        v <= PARITY_NUMERIC_TOLERANCE
                        for v in record[
                            "component_norm_max_abs_diff_vs_full_cohort"
                        ].values()
                    )
                )
                record["batch_invariance_passes"] = batch_passed
                batch_pairs_pass = batch_pairs_pass and batch_passed
                batch_records[f"batch_{size}"] = record
            # Notebook execution on an additional 11-row subset for local-notebook parity.
            subset_size = 11
            subset_ids = full_ids[:subset_size]
            subset_root = synth_tmp_path / f"nb_batch_{subset_size}"
            _copy_fixture_variant(synth_root, subset_root, subset_ids=subset_ids)
            subset_local = predict_k03_inference(
                local_result.training, subset_root, inference_split="test"
            )
            subset_local_csv = synth_tmp_path / f"local_nb_batch_{subset_size}.csv"
            subset_nb_csv = synth_tmp_path / f"nb_batch_{subset_size}.csv"
            write_submission_csv(
                subset_local.submission, subset_local_csv, expected_ids=subset_ids
            )
            subset_ns, _ = execute_k03_notebook(
                nb_file,
                env_overrides={
                    "K03_DATA_ROOT": str(root.resolve()),
                    "K03_INFERENCE_ROOT": str(subset_root.resolve()),
                    "K03_INFERENCE_SPLIT": "test",
                    "K03_SUBMISSION_PATH": str(subset_nb_csv),
                },
            )
            subset_result = subset_ns["K03_RESULT"]
            batch_nb_pair = _compare_inference_pair(
                left_inference=subset_local,
                right_inference=subset_result.inference,
                left_csv_path=subset_local_csv,
                right_csv_path=subset_nb_csv,
                expected_ids=subset_ids,
            )
            batch_composition = {
                "subsets_tested": list(batch_sizes),
                "full_cohort_size": synthetic_rows,
                "invariance_records": batch_records,
                "notebook_subset_comparison": {
                    "subset_size": subset_size,
                    "submission_order_matches_input": (
                        list(subset_result.inference.original_order_ids) == subset_ids
                    ),
                    "local_vs_notebook": batch_nb_pair,
                },
                "all_checks_pass": bool(
                    batch_pairs_pass
                    and batch_nb_pair["pair_passes"]
                    and list(subset_result.inference.original_order_ids) == subset_ids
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

        with tempfile.TemporaryDirectory(prefix="k03_regen_") as regen_tmp:
            regen_path = Path(regen_tmp) / "k03_regenerated.ipynb"
            regen_prov = build_k03_notebook(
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
        all_patients_no_ids_in_stdout = True
        for pid in full_ids:
            if pid in notebook_stdout or pid in synth_stdout:
                all_patients_no_ids_in_stdout = False
                break
        stdout_all = notebook_stdout + "\n" + synth_stdout
        notebook_display = (
            nb_file.resolve().relative_to(resolved_repo_root.resolve()).as_posix()
            if nb_file.resolve().is_relative_to(resolved_repo_root.resolve())
            else nb_file.as_posix()
        )
        dependency_diagnostic_lines = [
            line
            for line in notebook_stdout.splitlines()
            if line.startswith("DEPENDENCY_DIAGNOSTIC ")
        ]
        result = {
            "schema_version": K03_PARITY_SCHEMA,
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
            "locked_config_canonical_sha256": k03_cfg_canonical_sha,
            "m3_validation_config_sha256": sha256_file(m3_config_path),
            "pairwise_comparisons": comparisons,
            "submission_validation": file_validations,
            "sample_submission_summaries": sample_summaries,
            "synthetic_fixture_parity": synthetic_fixture_parity,
            "row_order_invariance_parity": row_order_parity,
            "batch_composition_invariance_parity": batch_composition,
            "notebook_stdout_aggregate_only": {
                "stdout_line_count": len(notebook_stdout.splitlines()),
                "synthetic_stdout_line_count": len(synth_stdout.splitlines()),
                "stdout_contains_patient_id_like_lines": not all_patients_no_ids_in_stdout,
                "stdout_contains_locked_candidate_id": "ENS_K02_XGBCOX_RANK"
                in notebook_stdout,
                "explicit_dependency_diagnostic_lines_present": len(
                    dependency_diagnostic_lines
                )
                == 4,
                "dependency_diagnostic_lines": dependency_diagnostic_lines,
            },
            "tolerances": {
                "raw_feature_values": "exact (max abs diff 0.0)",
                "missingness_masks": "exact equality",
                "encoded_feature_values": "<=1e-12",
                "training_membership": "exact fingerprint equality",
                "model_parameters_fingerprint_diagnostics": "exact equality",
                "training_reference_scores_fingerprint": "exact equality",
                "normalizer_reference_sorted": "exact equality (max abs diff 0.0)",
                "raw_component_predictions": "<=1e-12 and identical ranks",
                "ecdf_normalized_component_predictions": "<=1e-12 and identical ranks",
                "ensemble_predictions": "<=1e-12 and identical ranks",
                "submission_id_order": "exact order equality",
                "row_order_and_batch_invariance": "<=1e-12 same patient IDs",
            },
            "parity_status": "PASS"
            if (
                comparisons_pass
                and synthetic_fixture_parity["all_pairs_pass"]
                and row_order_parity["all_checks_pass"]
                and batch_composition["all_checks_pass"]
                and provenance_check.get("provenance_checks_passed") is True
                and deterministic_regeneration_matches
            )
            else "FAIL",
        }
        return result

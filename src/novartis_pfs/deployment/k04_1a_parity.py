"""K04.1a cross-environment numerical compatibility and same-runtime parity verification."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_parity import _copy_fixture_variant
from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k04_parity import (
    _map_max_abs_diff,
    _predictions_by_id,
    _rankdata,
    _spearman,
    verify_k04_provenance_against_repo,
)
from novartis_pfs.deployment.k04_1a_pipeline import (
    K04_1A_ACCEPTED_K04_1_COMPATIBILITY_REPORT_SHA256,
    K04_1A_ACCEPTED_K04_1_CONFIG_SHA256,
    K04_1A_ACCEPTED_K04_1_CROSS_PARITY_SHA256,
    K04_1A_ACCEPTED_K04_1_LOCAL_PARITY_SHA256,
    K04_1A_ACCEPTED_K04_1_NOTEBOOK_SHA256,
    K04_1A_ACCEPTED_K04_1_PROFILE_SHA256,
    K04_1A_ACCEPTED_K04_1_PROVENANCE_SHA256,
    K04_1A_ACCEPTED_K04_1_RUNTIME_RESOURCES_SHA256,
    K04_1A_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE,
    K04_1A_CROSS_TOLERANCE_SPEARMAN_MIN,
    K04_1A_LOCAL_COMPATIBILITY_ENV_PATH,
    K04_1A_NOTEBOOK_PATH,
    K04_1A_ORIGINAL_K04_CONFIG_SHA256,
    K04_1A_ORIGINAL_K04_NOTEBOOK_SHA256,
    K04_1A_ORIGINAL_K04_PARITY_SHA256,
    K04_1A_ORIGINAL_K04_PROVENANCE_SHA256,
    K04_1A_ORIGINAL_K04_TRAINING_MANIFEST_SHA256,
    K04_1A_PYTHON_REQUIREMENT,
    K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
    K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
    load_k04_1a_config,
)
from novartis_pfs.deployment.k04_pipeline import (
    K04_TRAINING_CENSORED,
    K04_TRAINING_EVENTS,
    K04_TRAINING_MEMBERSHIP_SHA256,
    K04_TRAINING_TOTAL_PATIENTS,
)
from novartis_pfs.m10.config import M10_PRIVATE_ARTIFACT_HASHES, load_m10_config
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework

K04_1A_PARITY_SCHEMA = "k04-1a-native-runtime-parity-v1"
K04_1A_CROSS_ENV_SCHEMA = "k04-1a-cross-environment-parity-v1"
K04_1A_LOCAL_NOTEBOOK_SCHEMA = "k04-1a-local-notebook-parity-v1"
REPORT_DATE = "2026-12-26"
SAME_RUNTIME_TOLERANCE = 1e-12
_COMPONENT_IDS = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)
_COHORT_NAMES_LOCAL = (
    "placeholder_six",
    "synthetic_37",
    "structural_missing_23",
    "row_order_permuted",
    "row_order_reversed_shuffled",
    "subset_batch_11",
    "subset_batch_5",
    "subset_batch_1",
)
_COHORT_NAMES_NOTEBOOK = (
    "placeholder_six",
    "synthetic_37",
    "structural_missing_23",
    "row_order_permuted",
    "row_order_reversed_shuffled",
    "subset_batch_11",
)


def _load_worker_output(output_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    meta_path = output_dir / "meta.json"
    arrays_path = output_dir / "arrays.npz"
    if not meta_path.is_file() or not arrays_path.is_file():
        raise RuntimeError(f"K04.1a worker output missing in {output_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(arrays_path, allow_pickle=False) as z:
        arrays = {key: np.array(z[key], copy=True) for key in z.files}
    if meta.get("completed") is not True:
        raise RuntimeError("K04.1a worker did not complete")
    return meta, arrays


def _run_worker_process(
    *,
    python_executable: Path,
    mode: str,
    repo_root: Path,
    data_root: Path,
    config_path: Path,
    notebook_path: Path,
    cohorts: Mapping[str, str],
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cohorts_json = output_dir / "cohorts.json"
    cohorts_json.write_text(json.dumps(cohorts, sort_keys=True), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str((repo_root / "src").resolve()) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["PYTHONNOUSERSITE"] = "1"
    cmd = [
        str(python_executable),
        "-m",
        "novartis_pfs.deployment.k04_1a_worker",
        "--mode",
        mode,
        "--repo-root",
        str(repo_root),
        "--data-root",
        str(data_root),
        "--config",
        str(config_path),
        "--notebook",
        str(notebook_path),
        "--cohorts-json",
        str(cohorts_json),
        "--output-dir",
        str(output_dir),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, cwd=str(repo_root), capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"K04.1a worker mode {mode} failed (exit {proc.returncode}): {proc.stderr[-2000:]}"
        )
    meta, arrays = _load_worker_output(output_dir)
    return meta, arrays, {"wall_seconds": float(wall), "stdout": proc.stdout, "returncode": proc.returncode}


def _nested_compare(left: Any, right: Any, path: str = "") -> dict[str, Any]:
    """Compare nested JSON-like state; returns structural equality and numeric max diff."""

    mismatches: list[dict[str, Any]] = []
    max_abs_num_diff = 0.0
    numeric_count = 0

    def walk(a: Any, b: Any, where: str) -> None:
        nonlocal max_abs_num_diff, numeric_count
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            if set(a.keys()) != set(b.keys()):
                mismatches.append({"path": where, "reason": "key_set_mismatch"})
                return
            for key in sorted(a.keys(), key=str):
                walk(a[key], b[key], f"{where}.{key}" if where else str(key))
            return
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                mismatches.append({"path": where, "reason": "list_length_mismatch"})
                return
            for idx, (va, vb) in enumerate(zip(a, b)):
                walk(va, vb, f"{where}[{idx}]")
            return
        if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
            if bool(a) != bool(b):
                mismatches.append({"path": where, "reason": "bool_mismatch"})
            return
        if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(
            b, (int, float, np.integer, np.floating)
        ):
            af, bf = float(a), float(b)
            if not (math.isfinite(af) and math.isfinite(bf)):
                if not (math.isnan(af) and math.isnan(bf)) and af != bf:
                    mismatches.append({"path": where, "reason": "nonfinite_mismatch"})
                return
            diff = abs(af - bf)
            numeric_count += 1
            max_abs_num_diff = max(max_abs_num_diff, diff)
            if diff > 1e-12:
                mismatches.append({"path": where, "reason": "numeric_diff_gt_1e-12", "diff": diff})
            return
        if a != b:
            mismatches.append({"path": where, "reason": "value_mismatch"})

    walk(left, right, path)
    return {
        "structurally_identical": len(mismatches) == 0,
        "numeric_value_count": numeric_count,
        "max_abs_numeric_diff": float(max_abs_num_diff),
        "mismatch_count": len(mismatches),
        "mismatches_preview": mismatches[:5],
    }


def _array_compare(left: np.ndarray, right: np.ndarray, *, nan_aware: bool) -> dict[str, Any]:
    if left.shape != right.shape:
        return {
            "shape_equal": False,
            "shape_left": list(left.shape),
            "shape_right": list(right.shape),
            "missing_masks_equal": False,
            "max_abs_diff": None,
            "finite_left": bool(np.isfinite(left).all()),
            "finite_right": bool(np.isfinite(right).all()),
        }
    if left.dtype == np.bool_ or right.dtype == np.bool_:
        equal = bool(np.array_equal(left, right))
        return {
            "shape_equal": True,
            "shape_left": list(left.shape),
            "shape_right": list(right.shape),
            "missing_masks_equal": equal,
            "finite_mask_equal": True,
            "max_abs_diff": 0.0 if equal else 1.0,
            "finite_left": True,
            "finite_right": True,
            "boolean_array_equal": equal,
        }
    if nan_aware:
        left_missing = np.isnan(left)
        right_missing = np.isnan(right)
        missing_equal = bool(np.array_equal(left_missing, right_missing))
        left_finite = np.isfinite(left)
        right_finite = np.isfinite(right)
        if not bool(np.array_equal(left_finite, right_finite)):
            finite_ok = False
        else:
            finite_ok = True
        finite_mask = left_finite & right_finite
        diff = float(np.max(np.abs(left[finite_mask] - right[finite_mask]))) if bool(finite_mask.any()) else 0.0
        return {
            "shape_equal": True,
            "shape_left": list(left.shape),
            "shape_right": list(right.shape),
            "missing_masks_equal": missing_equal,
            "finite_mask_equal": finite_ok,
            "max_abs_diff": diff,
            "finite_left": bool(np.isfinite(left[finite_mask]).all()) if bool(finite_mask.any()) else True,
            "finite_right": bool(np.isfinite(right[finite_mask]).all()) if bool(finite_mask.any()) else True,
        }
    left_finite = bool(np.isfinite(left).all())
    right_finite = bool(np.isfinite(right).all())
    if left_finite and right_finite:
        diff = float(np.max(np.abs(left - right))) if left.size else 0.0
    else:
        diff = None
    return {
        "shape_equal": True,
        "shape_left": list(left.shape),
        "shape_right": list(right.shape),
        "missing_masks_equal": True,
        "finite_mask_equal": left_finite == right_finite,
        "max_abs_diff": diff,
        "finite_left": left_finite,
        "finite_right": right_finite,
    }


def _compare_training(
    left_meta: Mapping[str, Any],
    left_arrays: Mapping[str, np.ndarray],
    right_meta: Mapping[str, Any],
    right_arrays: Mapping[str, np.ndarray],
    *,
    exact_runtime_parity: bool,
) -> dict[str, Any]:
    ltr = left_meta["training"]
    rtr = right_meta["training"]
    membership_checks = {
        "training_membership_sha256_equal": (
            ltr["training_membership_sha256"] == rtr["training_membership_sha256"]
            == K04_TRAINING_MEMBERSHIP_SHA256
        ),
        "training_target_counts_equal": ltr["training_target_counts"] == rtr["training_target_counts"],
        "training_target_counts_are_1146_606_540": ltr["training_target_counts"]
        == {"n_patients": K04_TRAINING_TOTAL_PATIENTS, "events": K04_TRAINING_EVENTS, "censored": K04_TRAINING_CENSORED},
        "training_study_type_counts_equal": ltr["training_study_type_counts"] == rtr["training_study_type_counts"],
        "training_study_type_counts_are_registry_only": ltr["training_study_type_counts"] == {"2": 1146},
        "training_file_hashes_verified": bool(
            ltr["training_file_hashes_verified"] is True and rtr["training_file_hashes_verified"] is True
        ),
        "training_file_sha256_equal": dict(ltr["training_file_sha256"]) == dict(rtr["training_file_sha256"]),
        "component_order_equal": ltr["component_order"] == rtr["component_order"] == list(_COMPONENT_IDS),
        "previously_held_out_confirmation_absorbed_172": (
            int(ltr["previously_held_out_confirmation_patients_absorbed"]) == 172
            and int(rtr["previously_held_out_confirmation_patients_absorbed"]) == 172
        ),
        "no_in_sample_concordance": (
            ltr["in_sample_concordance_computed"] is False and rtr["in_sample_concordance_computed"] is False
        ),
        "historical_confirmation_not_independent": (
            ltr["historical_confirmation_estimate_not_independent_for_k04"] is True
            and rtr["historical_confirmation_estimate_not_independent_for_k04"] is True
        ),
    }
    component_out: dict[str, Any] = {}
    training_pass = all(membership_checks.values())
    for cid in _COMPONENT_IDS:
        lc = ltr["components"][cid]
        rc = rtr["components"][cid]
        ref_left = left_arrays[f"train_ref__{cid}"]
        ref_right = right_arrays[f"train_ref__{cid}"]
        norm_left = left_arrays[f"train_normref__{cid}"]
        norm_right = right_arrays[f"train_normref__{cid}"]
        raw_cmp = _array_compare(
            left_arrays[f"train_raw__{cid}"], right_arrays[f"train_raw__{cid}"], nan_aware=True
        )
        raw_missing = _array_compare(
            left_arrays[f"train_raw_missing__{cid}"],
            right_arrays[f"train_raw_missing__{cid}"],
            nan_aware=False,
        )
        enc_cmp = _array_compare(
            left_arrays[f"train_enc__{cid}"], right_arrays[f"train_enc__{cid}"], nan_aware=False
        )
        ref_cmp = _array_compare(ref_left, ref_right, nan_aware=False)
        norm_cmp = _array_compare(norm_left, norm_right, nan_aware=False)
        ref_rank_identical = bool(
            ref_left.shape == ref_right.shape and np.array_equal(_rankdata(ref_left), _rankdata(ref_right))
        )
        ref_spearman = (
            _spearman(ref_left, ref_right)
            if ref_left.shape == ref_right.shape and ref_left.size >= 2
            else None
        )
        norm_rank_identical = bool(
            norm_left.shape == norm_right.shape and np.array_equal(_rankdata(norm_left), _rankdata(norm_right))
        )
        norm_spearman = (
            _spearman(norm_left, norm_right)
            if norm_left.shape == norm_right.shape and norm_left.size >= 2
            else None
        )
        preproc_cmp = _nested_compare(lc["preprocessing_state"], rc["preprocessing_state"], "preprocessing_state")
        params_cmp = _nested_compare(lc["model_params"], rc["model_params"], "model_params")
        diag_keys = (
            "convergence_status",
            "tree_method",
            "device",
            "early_stopping_used",
            "fixed_train_budget_no_early_stopping",
            "num_boost_round",
            "n_features",
            "n_rows",
            "n_events",
            "n_censored",
            "aft_loss_distribution",
            "aft_loss_distribution_scale",
            "label_convention",
            "label_bound_convention",
            "pair_weighting",
            "prediction_scale",
            "prediction_semantics",
            "l2",
        )
        ldiag = {k: lc["model_diagnostics"].get(k) for k in diag_keys if k in lc["model_diagnostics"]}
        rdiag = {k: rc["model_diagnostics"].get(k) for k in diag_keys if k in rc["model_diagnostics"]}
        diag_cmp = _nested_compare(ldiag, rdiag, "model_diagnostics")
        coef_block = None
        if cid == "component_c_rank_transfer":
            coef_cmp = _array_compare(
                left_arrays["train_coef__component_c_rank_transfer"],
                right_arrays["train_coef__component_c_rank_transfer"],
                nan_aware=False,
            )
            coef_block = {
                "arrays": coef_cmp,
                "coefficient_names_equal": lc.get("linear_coefficient_names")
                == rc.get("linear_coefficient_names"),
                "coefficient_names_count": len(lc.get("linear_coefficient_names", [])),
                "passes": bool(
                    lc.get("linear_coefficient_names") == rc.get("linear_coefficient_names")
                    and coef_cmp["shape_equal"] and coef_cmp["max_abs_diff"] is not None
                    and coef_cmp["max_abs_diff"] <= 1e-12
                ),
            }
        conv_ok = lc["model_diagnostics"].get("convergence_status") in {
            "completed_fixed_rounds",
            "converged",
        } and rc["model_diagnostics"].get("convergence_status") in {
            "completed_fixed_rounds",
            "converged",
        }
        tol = SAME_RUNTIME_TOLERANCE
        checks = {
            "raw_feature_columns_equal": lc["raw_feature_columns"] == rc["raw_feature_columns"],
            "encoded_feature_columns_equal": lc["encoded_feature_columns"] == rc["encoded_feature_columns"],
            "encoded_feature_count_equal": len(lc["encoded_feature_columns"]) == len(rc["encoded_feature_columns"]),
            "raw_missing_masks_equal": bool(
                raw_cmp["missing_masks_equal"] is True and raw_missing["missing_masks_equal"] is True
            ),
            "raw_feature_values_within_tolerance": bool(
                raw_cmp["shape_equal"]
                and raw_cmp["max_abs_diff"] is not None
                and raw_cmp["max_abs_diff"] <= tol
            ),
            "encoded_missing_masks_equal": bool(enc_cmp["missing_masks_equal"] is True),
            "encoded_feature_values_within_tolerance": bool(
                enc_cmp["shape_equal"]
                and enc_cmp["max_abs_diff"] is not None
                and enc_cmp["max_abs_diff"] <= tol
            ),
            "model_params_equal": bool(params_cmp["structurally_identical"]),
            "preprocessing_state_equal_within_tolerance": bool(preproc_cmp["structurally_identical"]),
            "diagnostic_contract_equal": bool(diag_cmp["structurally_identical"]),
            "convergence_valid": bool(conv_ok),
            "training_reference_finite_and_shape_equal": bool(
                ref_cmp["shape_equal"] and ref_cmp["finite_left"] and ref_cmp["finite_right"]
            ),
            "normalizer_reference_finite_and_shape_equal": bool(
                norm_cmp["shape_equal"] and norm_cmp["finite_left"] and norm_cmp["finite_right"]
            ),
            "training_reference_values_within_1e-12": bool(
                ref_cmp["shape_equal"] and ref_cmp["max_abs_diff"] is not None
                and ref_cmp["max_abs_diff"] <= 1e-12
            ),
            "normalizer_reference_values_within_1e-12": bool(
                norm_cmp["shape_equal"] and norm_cmp["max_abs_diff"] is not None
                and norm_cmp["max_abs_diff"] <= 1e-12
            ),
            "model_fingerprint_equal": lc["model_fingerprint"] == rc["model_fingerprint"],
            "training_reference_fingerprint_equal": (
                lc["training_reference_fingerprint"] == rc["training_reference_fingerprint"]
            ),
            "linear_coefficient_checks_pass": True if coef_block is None else bool(coef_block["passes"]),
        }
        cross_exempt = {
            "model_fingerprint_equal",
            "training_reference_fingerprint_equal",
            "training_reference_values_within_1e-12",
            "normalizer_reference_values_within_1e-12",
        }
        hard_checks = {k: v for k, v in checks.items() if k not in cross_exempt}
        if exact_runtime_parity:
            for key in cross_exempt:
                hard_checks[key] = checks[key]
        comp_pass = all(hard_checks.values())
        training_pass = training_pass and comp_pass
        component_out[cid] = {
            "checks": checks,
            "cross_runtime_hard_check_keys": sorted(hard_checks),
            "component_pass": bool(comp_pass),
            "raw_feature_columns": lc["raw_feature_columns"],
            "encoded_feature_columns": lc["encoded_feature_columns"],
            "raw_array_comparison": raw_cmp,
            "raw_missing_mask_comparison": raw_missing,
            "encoded_array_comparison": enc_cmp,
            "training_reference_comparison": ref_cmp,
            "training_reference_max_abs_diff": ref_cmp["max_abs_diff"],
            "training_reference_rank_identical": ref_rank_identical,
            "training_reference_rank_spearman": ref_spearman,
            "normalizer_reference_comparison": norm_cmp,
            "normalizer_reference_max_abs_diff": norm_cmp["max_abs_diff"],
            "normalizer_reference_rank_identical": norm_rank_identical,
            "normalizer_reference_rank_spearman": norm_spearman,
            "preprocessing_state_comparison": preproc_cmp,
            "model_params_comparison": params_cmp,
            "model_diagnostics_contract_comparison": diag_cmp,
            "reference_model_library_version": lc["model_diagnostics"].get("library_version"),
            "native_model_library_version": rc["model_diagnostics"].get("library_version"),
            "model_fingerprint_left": lc["model_fingerprint"],
            "model_fingerprint_right": rc["model_fingerprint"],
            "model_fingerprint_equal": checks["model_fingerprint_equal"],
            "training_reference_fingerprint_left": lc["training_reference_fingerprint"],
            "training_reference_fingerprint_right": rc["training_reference_fingerprint"],
            "training_reference_fingerprint_equal": checks["training_reference_fingerprint_equal"],
            "training_reference_stats_equal": lc["training_reference_stats"] == rc["training_reference_stats"],
            "normalizer_metadata_equal": lc["normalizer_metadata"] == rc["normalizer_metadata"],
            "linear_coefficients": coef_block,
            "documented_fingerprint_difference": bool(
                not checks["model_fingerprint_equal"]
                or not checks["training_reference_fingerprint_equal"]
            ),
        }
    return {
        "membership_and_training_contract_checks": membership_checks,
        "components": component_out,
        "training_membership_sha256": ltr["training_membership_sha256"],
        "training_target_counts": ltr["training_target_counts"],
        "training_pass": bool(training_pass),
        "exact_runtime_parity": bool(exact_runtime_parity),
        "documented_model_fingerprint_differences": {
            cid: component_out[cid]["documented_fingerprint_difference"] for cid in _COMPONENT_IDS
        },
    }


def _compare_inference(
    left_meta: Mapping[str, Any],
    left_arrays: Mapping[str, np.ndarray],
    right_meta: Mapping[str, Any],
    right_arrays: Mapping[str, np.ndarray],
    cohort: str,
    *,
    exact_runtime_parity: bool,
) -> dict[str, Any]:
    lc = left_meta["cohorts"][cohort]
    rc = right_meta["cohorts"][cohort]
    prefix = f"inf__{cohort}"
    ids_equal = lc["original_order_ids"] == rc["original_order_ids"]
    common_checks: dict[str, Any] = {
        "row_count_equal": lc["row_count"] == rc["row_count"],
        "row_count": int(lc["row_count"]),
        "submission_id_order_equal": ids_equal,
        "submission_ids_unique_and_aligned": bool(
            len(set(lc["original_order_ids"])) == lc["row_count"] == len(set(rc["original_order_ids"]))
        ),
        "raw_feature_columns_equal": lc["raw_feature_columns"] == rc["raw_feature_columns"],
        "encoded_feature_columns_equal": lc["encoded_feature_columns"] == rc["encoded_feature_columns"],
        "left_submission_validation": lc.get("submission_file_validation", {}),
        "right_submission_validation": rc.get("submission_file_validation", {}),
    }
    comp_out: dict[str, Any] = {}
    component_pass = True
    tol = SAME_RUNTIME_TOLERANCE
    for cid in _COMPONENT_IDS:
        raw_cmp = _array_compare(
            left_arrays[f"{prefix}__raw__{cid}"], right_arrays[f"{prefix}__raw__{cid}"], nan_aware=True
        )
        raw_missing = _array_compare(
            left_arrays[f"{prefix}__raw_missing__{cid}"],
            right_arrays[f"{prefix}__raw_missing__{cid}"],
            nan_aware=False,
        )
        enc_cmp = _array_compare(
            left_arrays[f"{prefix}__enc__{cid}"], right_arrays[f"{prefix}__enc__{cid}"], nan_aware=False
        )
        raw_pred_cmp = _array_compare(
            left_arrays[f"{prefix}__raw_pred__{cid}"],
            right_arrays[f"{prefix}__raw_pred__{cid}"],
            nan_aware=False,
        )
        norm_pred_cmp = _array_compare(
            left_arrays[f"{prefix}__norm_pred__{cid}"],
            right_arrays[f"{prefix}__norm_pred__{cid}"],
            nan_aware=False,
        )
        raw_pred_l = left_arrays[f"{prefix}__raw_pred__{cid}"]
        raw_pred_r = right_arrays[f"{prefix}__raw_pred__{cid}"]
        norm_pred_l = left_arrays[f"{prefix}__norm_pred__{cid}"]
        norm_pred_r = right_arrays[f"{prefix}__norm_pred__{cid}"]
        raw_rank_identical = bool(
            raw_pred_l.shape == raw_pred_r.shape
            and np.array_equal(_rankdata(raw_pred_l), _rankdata(raw_pred_r))
        )
        norm_rank_identical = bool(
            norm_pred_l.shape == norm_pred_r.shape
            and np.array_equal(_rankdata(norm_pred_l), _rankdata(norm_pred_r))
        )
        raw_rank_spearman = (
            _spearman(raw_pred_l, raw_pred_r)
            if raw_pred_l.shape == raw_pred_r.shape and raw_pred_l.size >= 2
            else None
        )
        norm_rank_spearman = (
            _spearman(norm_pred_l, norm_pred_r)
            if norm_pred_l.shape == norm_pred_r.shape and norm_pred_l.size >= 2
            else None
        )
        unit_interval = bool(
            norm_pred_l.size > 0
            and np.isfinite(norm_pred_l).all()
            and np.isfinite(norm_pred_r).all()
            and np.all(norm_pred_l >= -1e-12)
            and np.all(norm_pred_l <= 1.0 + 1e-12)
            and np.all(norm_pred_r >= -1e-12)
            and np.all(norm_pred_r <= 1.0 + 1e-12)
        )
        lmeta = lc["normalizer_metadata"][cid]
        rmeta = rc["normalizer_metadata"][cid]
        norm_meta_cmp = _nested_compare(lmeta, rmeta, "normalizer_metadata")
        norm_meta_contract_equal = all(
            lmeta.get(key) == rmeta.get(key)
            for key in (
                "method",
                "formula",
                "reference_size",
                "monotonic_nondecreasing",
                "fitted_on_training_only",
            )
        )
        norm_meta_numeric_finite = all(
            isinstance(lmeta.get(key), (int, float))
            and isinstance(rmeta.get(key), (int, float))
            and math.isfinite(float(lmeta[key]))
            and math.isfinite(float(rmeta[key]))
            for key in ("reference_min", "reference_max", "reference_mean")
        )
        comp_checks = {
            "raw_missing_masks_equal": bool(raw_cmp["missing_masks_equal"] is True),
            "raw_values_within_tolerance": bool(
                raw_cmp["shape_equal"] and raw_cmp["max_abs_diff"] is not None and raw_cmp["max_abs_diff"] <= tol
            ),
            "encoded_missing_masks_equal": bool(enc_cmp["missing_masks_equal"] is True),
            "encoded_values_within_tolerance": bool(
                enc_cmp["shape_equal"] and enc_cmp["max_abs_diff"] is not None and enc_cmp["max_abs_diff"] <= tol
            ),
            "raw_predictions_finite": bool(raw_pred_cmp["finite_left"] and raw_pred_cmp["finite_right"]),
            "normalized_predictions_finite": bool(norm_pred_cmp["finite_left"] and norm_pred_cmp["finite_right"]),
            "normalized_predictions_in_unit_interval": unit_interval,
            "normalizer_metadata_equal_within_tolerance": bool(norm_meta_cmp["structurally_identical"]),
            "normalizer_metadata_contract_equal": bool(norm_meta_contract_equal),
            "normalizer_metadata_numeric_finite": bool(norm_meta_numeric_finite),
            "raw_prediction_diff_within_1e-12": bool(
                raw_pred_cmp["shape_equal"] and raw_pred_cmp["max_abs_diff"] is not None
                and raw_pred_cmp["max_abs_diff"] <= 1e-12
            ),
            "normalized_prediction_diff_within_1e-12": bool(
                norm_pred_cmp["shape_equal"] and norm_pred_cmp["max_abs_diff"] is not None
                and norm_pred_cmp["max_abs_diff"] <= 1e-12
            ),
            "raw_prediction_rank_identical": raw_rank_identical,
            "normalized_prediction_rank_identical": norm_rank_identical,
        }
        if exact_runtime_parity:
            comp_hard = set(comp_checks)
        else:
            comp_hard = set(comp_checks) - {
                "normalizer_metadata_equal_within_tolerance",
                "raw_prediction_diff_within_1e-12",
                "normalized_prediction_diff_within_1e-12",
                "raw_prediction_rank_identical",
                "normalized_prediction_rank_identical",
            }
        cpass = all(comp_checks[key] for key in comp_hard)
        component_pass = component_pass and cpass
        comp_out[cid] = {
            "checks": comp_checks,
            "cross_runtime_hard_check_keys": sorted(comp_hard),
            "component_pass": bool(cpass),
            "raw_array_comparison": raw_cmp,
            "raw_missing_mask_comparison": raw_missing,
            "encoded_array_comparison": enc_cmp,
            "raw_prediction_comparison": raw_pred_cmp,
            "raw_prediction_max_abs_diff": raw_pred_cmp["max_abs_diff"],
            "normalized_prediction_comparison": norm_pred_cmp,
            "normalized_prediction_max_abs_diff": norm_pred_cmp["max_abs_diff"],
            "normalizer_metadata_comparison": norm_meta_cmp,
            "raw_prediction_rank_identical": raw_rank_identical,
            "raw_prediction_rank_spearman": raw_rank_spearman,
            "normalized_prediction_rank_identical": norm_rank_identical,
            "normalized_prediction_rank_spearman": norm_rank_spearman,
            "normalized_prediction_min_left": float(np.min(norm_pred_l)),
            "normalized_prediction_max_left": float(np.max(norm_pred_l)),
        }
    ensemble_l = left_arrays[f"{prefix}__ensemble"]
    ensemble_r = right_arrays[f"{prefix}__ensemble"]
    ens_cmp = _array_compare(ensemble_l, ensemble_r, nan_aware=False)
    if ensemble_l.shape == ensemble_r.shape and ensemble_l.size > 0:
        ranks_l = _rankdata(ensemble_l)
        ranks_r = _rankdata(ensemble_r)
        ranks_identical = bool(np.array_equal(ranks_l, ranks_r))
        rank_max_diff = float(np.max(np.abs(ranks_l - ranks_r)))
        spearman = _spearman(ensemble_l, ensemble_r)
        tie_l = np.equal.outer(ensemble_l, ensemble_l)
        tie_r = np.equal.outer(ensemble_r, ensemble_r)
        tie_structure_identical = bool(np.array_equal(tie_l, tie_r))
        finite = bool(np.isfinite(ensemble_l).all() and np.isfinite(ensemble_r).all())
        unit = bool(
            np.all(ensemble_l >= -1e-12) and np.all(ensemble_l <= 1.0 + 1e-12)
            and np.all(ensemble_r >= -1e-12) and np.all(ensemble_r <= 1.0 + 1e-12)
        )
    else:
        ranks_identical = False
        rank_max_diff = None
        spearman = None
        tie_structure_identical = False
        finite = False
        unit = False
    max_diff = ens_cmp["max_abs_diff"]
    if exact_runtime_parity:
        ens_checks = {
            "ensemble_predictions_finite": finite,
            "ensemble_predictions_in_unit_interval": unit,
            "ensemble_prediction_diff_within_tolerance": bool(
                max_diff is not None and max_diff <= SAME_RUNTIME_TOLERANCE
            ),
            "ensemble_rank_identical": ranks_identical,
            "ensemble_tie_structure_identical": tie_structure_identical,
            "ensemble_spearman_ge_0.999": bool(
                ensemble_l.size < 2 or (spearman is not None and spearman >= 0.999)
            ),
            "ensemble_spearman_not_evaluable_single_patient": bool(ensemble_l.size < 2),
        }
        ens_pass = all(
            ens_checks[k]
            for k in (
                "ensemble_predictions_finite",
                "ensemble_predictions_in_unit_interval",
                "ensemble_prediction_diff_within_tolerance",
                "ensemble_rank_identical",
                "ensemble_tie_structure_identical",
                "ensemble_spearman_ge_0.999",
            )
        )
    else:
        ens_checks = {
            "ensemble_predictions_finite": finite,
            "ensemble_predictions_in_unit_interval": unit,
            "ensemble_max_abs_normalized_prediction_diff_le_0.002": bool(
                max_diff is not None and max_diff <= K04_1A_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE
            ),
            "ensemble_spearman_ge_0.999": bool(
                ensemble_l.size < 2
                or (
                    spearman is not None
                    and spearman >= K04_1A_CROSS_TOLERANCE_SPEARMAN_MIN
                )
            ),
            "ensemble_spearman_not_evaluable_single_patient": bool(ensemble_l.size < 2),
            "ensemble_prediction_rank_identical": ranks_identical,
            "ensemble_tie_structure_identical": tie_structure_identical,
        }
        ens_pass = all(
            ens_checks[k]
            for k in (
                "ensemble_predictions_finite",
                "ensemble_predictions_in_unit_interval",
                "ensemble_max_abs_normalized_prediction_diff_le_0.002",
                "ensemble_spearman_ge_0.999",
            )
        )
    submission_validation_checks = {}
    for side in ("left_submission_validation", "right_submission_validation"):
        val = common_checks[side]
        submission_validation_checks[side] = {
            "row_count": val.get("row_count"),
            "columns_exact": val.get("columns_exact"),
            "ids_match_test": val.get("ids_match_test"),
            "ids_unique": val.get("ids_unique"),
            "ids_exact_string_preserved": val.get("ids_exact_string_preserved"),
            "predictions_finite_numeric": val.get("predictions_finite_numeric"),
            "file_utf8_valid": val.get("file_utf8_valid"),
            "row_order_matches_input": val.get("row_order_matches_input"),
            "passes": bool(
                val.get("row_count") == lc["row_count"]
                and val.get("columns_exact") is True
                and val.get("ids_match_test") is True
                and val.get("ids_unique") is True
                and val.get("ids_exact_string_preserved") is True
                and val.get("predictions_finite_numeric") is True
                and val.get("file_utf8_valid") is True
                and val.get("row_order_matches_input") is True
            ),
        }
    common_checks["submission_validation_checks"] = submission_validation_checks
    common_checks["all_submission_validations_pass"] = all(
        v["passes"] for v in submission_validation_checks.values()
    )
    pair_pass = bool(
        all(
            v
            for k, v in common_checks.items()
            if k
            not in {
                "left_submission_validation",
                "right_submission_validation",
                "submission_validation_checks",
                "row_count",
            }
        )
        and common_checks["all_submission_validations_pass"]
        and component_pass
        and ens_pass
    )
    return {
        "cohort": cohort,
        "row_count": int(lc["row_count"]),
        "common_checks": common_checks,
        "component_inference": comp_out,
        "ensemble_comparison": ens_cmp,
        "ensemble_prediction_max_abs_diff": max_diff,
        "ensemble_prediction_rank_identical": ranks_identical,
        "ensemble_prediction_rank_max_abs_diff": rank_max_diff,
        "ensemble_prediction_rank_spearman": spearman,
        "ensemble_tie_structure_identical": tie_structure_identical,
        "ensemble_predictions_finite": finite,
        "ensemble_predictions_in_unit_interval": unit,
        "ensemble_checks": ens_checks,
        "compatibility_pass": bool(ens_pass),
        "pair_passes": bool(pair_pass),
        "exact_runtime_parity": bool(exact_runtime_parity),
    }


def _map_from_arrays(meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray], cohort: str) -> dict[str, float]:
    ids = meta["cohorts"][cohort]["original_order_ids"]
    values = arrays[f"inf__{cohort}__ensemble"]
    return {str(pid): float(val) for pid, val in zip(ids, values)}


def _verify_preserved_reference_profiles(repo_root: Path) -> dict[str, Any]:
    original_expected = {
        "configs/k04_full_data_refit.json": K04_1A_ORIGINAL_K04_CONFIG_SHA256,
        "notebooks/k04_full_data_three_family_ensemble.ipynb": K04_1A_ORIGINAL_K04_NOTEBOOK_SHA256,
        "reports/k04_notebook_provenance.json": K04_1A_ORIGINAL_K04_PROVENANCE_SHA256,
        "reports/k04_local_notebook_parity.json": K04_1A_ORIGINAL_K04_PARITY_SHA256,
        "reports/k04_training_manifest.json": K04_1A_ORIGINAL_K04_TRAINING_MANIFEST_SHA256,
    }
    hashes: dict[str, str] = {}
    for rel, exp in original_expected.items():
        actual = sha256_file(repo_root / rel)
        if actual != exp:
            raise RuntimeError(f"Original K04 artifact altered: {rel}")
        hashes[rel] = actual
    ref_parity = json.loads((repo_root / "reports/k04_local_notebook_parity.json").read_text(encoding="utf-8"))
    comp = ref_parity["placeholder_six_patient_comparison"]["comparison"]
    original_summary = {
        "reference_profile_id": "original-local-k04-python313-numpy255-pandas233-scipy1181-xgboostcpu350-cpu-v1",
        "preserved_artifact_hashes": hashes,
        "m11_k04_local_notebook_parity_status": ref_parity["parity_status"],
        "m11_k04_placeholder_six_patients_pass": ref_parity["placeholder_six_patient_comparison"]["all_pairs_pass"],
        "m11_k04_synthetic_37_rows_pass": ref_parity["synthetic_fixture_parity"]["all_pairs_pass"],
        "m11_k04_structural_23_rows_pass": ref_parity["structural_trial_missingness_parity"]["all_pairs_pass"],
        "m11_k04_row_order_pass": ref_parity["row_order_invariance_parity"]["all_checks_pass"],
        "m11_k04_batch_composition_pass": ref_parity["batch_composition_invariance_parity"]["all_checks_pass"],
        "m11_k04_deterministic_regeneration_pass": ref_parity["deterministic_regeneration"]["matches_committed_notebook"],
        "m11_k04_same_runtime_exact_feature_diff": comp["component_training_parity"][
            "component_a_aft_ecog"
        ]["raw_feature_values_max_abs_diff"],
        "m11_k04_same_runtime_exact_ensemble_diff": comp["ensemble_and_submission_parity"][
            "ensemble_prediction_max_abs_diff"
        ],
        "reference_profile_same_runtime_parity_preserved": bool(
            ref_parity["parity_status"] == "PASS"
            and ref_parity["placeholder_six_patient_comparison"]["all_pairs_pass"] is True
            and ref_parity["synthetic_fixture_parity"]["all_pairs_pass"] is True
            and ref_parity["structural_trial_missingness_parity"]["all_pairs_pass"] is True
            and ref_parity["row_order_invariance_parity"]["all_checks_pass"] is True
            and ref_parity["batch_composition_invariance_parity"]["all_checks_pass"] is True
            and ref_parity["deterministic_regeneration"]["matches_committed_notebook"] is True
            and comp["component_training_parity"]["component_a_aft_ecog"]["raw_feature_values_max_abs_diff"] == 0.0
            and comp["ensemble_and_submission_parity"]["ensemble_prediction_max_abs_diff"] == 0.0
        ),
    }
    if original_summary["reference_profile_same_runtime_parity_preserved"] is not True:
        raise RuntimeError("Original K04 same-runtime parity evidence failed preservation checks")

    k04_1_expected = {
        "configs/k04_1_kaggle_native_runtime.json": K04_1A_ACCEPTED_K04_1_CONFIG_SHA256,
        "notebooks/k04_1_native_runtime_ensemble.ipynb": K04_1A_ACCEPTED_K04_1_NOTEBOOK_SHA256,
        "reports/k04_1_notebook_provenance.json": K04_1A_ACCEPTED_K04_1_PROVENANCE_SHA256,
        "reports/k04_1_native_runtime_profile.json": K04_1A_ACCEPTED_K04_1_PROFILE_SHA256,
        "reports/k04_1_cross_environment_parity.json": K04_1A_ACCEPTED_K04_1_CROSS_PARITY_SHA256,
        "reports/k04_1_local_notebook_parity.json": K04_1A_ACCEPTED_K04_1_LOCAL_PARITY_SHA256,
        "reports/k04_1_runtime_resources.json": K04_1A_ACCEPTED_K04_1_RUNTIME_RESOURCES_SHA256,
        "reports/K04_1_kaggle_native_runtime_compatibility.md": K04_1A_ACCEPTED_K04_1_COMPATIBILITY_REPORT_SHA256,
    }
    hashes_k041: dict[str, str] = {}
    for rel, exp in k04_1_expected.items():
        actual = sha256_file(repo_root / rel)
        if actual != exp:
            raise RuntimeError(f"Accepted K04.1 artifact altered: {rel}")
        hashes_k041[rel] = actual
    ref_parity_k041 = json.loads(
        (repo_root / "reports/k04_1_local_notebook_parity.json").read_text(encoding="utf-8")
    )
    k04_1_summary = {
        "reference_profile_id": "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "reference_profile_version": "1",
        "preserved_artifact_hashes": hashes_k041,
        "k04_1_local_notebook_parity_status": ref_parity_k041["parity_status"],
        "k04_1_same_runtime_parity_passes": ref_parity_k041["native_same_runtime_parity"][
            "same_runtime_parity_passes"
        ],
        "k04_1_dynamic_inference_tests_pass": ref_parity_k041["dynamic_inference_regression_tests"][
            "all_passes"
        ],
        "k04_1_placeholder_six_same_runtime_exact_diff": ref_parity_k041[
            "native_same_runtime_parity"
        ]["cohort_pairwise_exact_parity"]["placeholder_six"]["ensemble_prediction_max_abs_diff"],
        "k04_1_synthetic_37_same_runtime_exact_diff": ref_parity_k041[
            "native_same_runtime_parity"
        ]["cohort_pairwise_exact_parity"]["synthetic_37"]["ensemble_prediction_max_abs_diff"],
        "k04_1_structural_23_same_runtime_exact_diff": ref_parity_k041[
            "native_same_runtime_parity"
        ]["cohort_pairwise_exact_parity"]["structural_missing_23"]["ensemble_prediction_max_abs_diff"],
        "reference_profile_same_runtime_parity_preserved": bool(
            ref_parity_k041["parity_status"] == "PASS"
            and ref_parity_k041["native_same_runtime_parity"]["same_runtime_parity_passes"] is True
            and ref_parity_k041["dynamic_inference_regression_tests"]["all_passes"] is True
            and all(
                rec["ensemble_prediction_max_abs_diff"] == 0.0
                for rec in ref_parity_k041["native_same_runtime_parity"][
                    "cohort_pairwise_exact_parity"
                ].values()
            )
        ),
    }
    if k04_1_summary["reference_profile_same_runtime_parity_preserved"] is not True:
        raise RuntimeError("Accepted K04.1 same-runtime parity evidence failed preservation checks")
    return {
        "original_local_k04_reference_profile": original_summary,
        "accepted_k04_1_native_reference_profile": k04_1_summary,
    }


def _sanitize_repo_paths(payload: Any, repo_root: Path) -> Any:
    """Recursively replace absolute repository-root path prefixes for committed reports."""

    root_text = str(repo_root.resolve())
    if isinstance(payload, Mapping):
        return {key: _sanitize_repo_paths(value, repo_root) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_sanitize_repo_paths(value, repo_root) for value in payload]
    if isinstance(payload, str):
        return payload.replace(root_text, ".")
    return payload


def _verify_protected_evidence(repo_root: Path) -> dict[str, Any]:
    m10_cfg, m10_sha = load_m10_config("configs/m10_interpretability_audit.json")
    raw_checked = 0
    for rel, expected in m10_cfg["integrity_requirements"]["raw_csv_files_sha256"].items():
        if sha256_file(repo_root / rel) != expected:
            raise RuntimeError(f"Raw CSV altered: {rel}")
        raw_checked += 1
    for rel, expected in M10_PRIVATE_ARTIFACT_HASHES.items():
        path = repo_root / rel
        if path.is_file() and sha256_file(path) != expected:
            raise RuntimeError(f"M9.4B private artifact altered: {rel}")
    m3_contract, _bundle = verify_frozen_m3_framework(
        repo_root / "data",
        repo_root / "configs/m3_validation.json",
        repo_root / "reports/m3_fold_manifest.json",
    )
    return {
        "status": "PASS",
        "m10_config_sha256": m10_sha,
        "m10_protected_tracked_file_count": len(
            m10_cfg["integrity_requirements"]["preserved_tracked_files_sha256"]
        ),
        "raw_csv_files_verified": raw_checked,
        "m3_config_sha256": m3_contract.configuration_file_sha256,
        "m3_manifest_sha256": m3_contract.m3_manifest_sha256,
        "original_k04_config_unchanged": True,
        "original_k04_notebook_unchanged": True,
        "confirmation_evidence_untouched": True,
    }


def run_k04_1a_parity(
    *,
    repo_root: str | Path,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/k04_1a_kaggle_native_runtime.json",
    notebook_path: str | Path = "notebooks/k04_1a_native_runtime_ensemble.ipynb",
    native_python_path: str | Path | None = None,
) -> dict[str, Any]:
    repo_root_p = Path(repo_root).resolve()
    data_root_p = Path(data_root).resolve()
    config_path_p = Path(config_path)
    if not config_path_p.is_absolute():
        config_path_p = repo_root_p / config_path_p
    notebook_path_p = Path(notebook_path)
    if not notebook_path_p.is_absolute():
        notebook_path_p = repo_root_p / notebook_path_p
    original_k04_config = repo_root_p / "configs/k04_full_data_refit.json"
    original_k04_notebook = repo_root_p / "notebooks/k04_full_data_three_family_ensemble.ipynb"
    if native_python_path is None:
        native_python = repo_root_p / K04_1A_LOCAL_COMPATIBILITY_ENV_PATH
    else:
        native_python = Path(native_python_path)
        if not native_python.is_absolute():
            native_python = repo_root_p / native_python
    if not native_python.is_file():
        raise RuntimeError(
            f"K04.1a isolated local Kaggle-native compatibility environment missing: {native_python}"
        )
    config, config_sha = load_k04_1a_config(config_path_p)
    preserved = _verify_preserved_reference_profiles(repo_root_p)
    protected = _verify_protected_evidence(repo_root_p)

    tmp_base = Path("/tmp/opencode")
    if not tmp_base.is_dir():
        tmp_base = None
    with tempfile.TemporaryDirectory(prefix="k04_1a_parity_", dir=str(tmp_base) if tmp_base else None) as tmp:
        tmp_path = Path(tmp)
        synth_root = tmp_path / "synthetic_37"
        synth_meta = write_synthetic_inference_fixture(
            data_root_p,
            synth_root,
            n_rows=37,
            seed_tag="k04_1a_parity",
            mixed_studytpe=True,
            unseen_categories=True,
            missing_ecog_patients=True,
            empty_supplementary=False,
            duplicate_ecog_keys=True,
            include_sample_submission=True,
            extra_target_columns=True,
            missing_optional_measurements=True,
        )
        structural_root = tmp_path / "structural_missing_23"
        structural_meta = write_synthetic_inference_fixture(
            data_root_p,
            structural_root,
            n_rows=23,
            seed_tag="k04_1a_structural",
            mixed_studytpe=True,
            unseen_categories=True,
            missing_ecog_patients=True,
            empty_supplementary=True,
            duplicate_ecog_keys=False,
            include_sample_submission=True,
            extra_target_columns=True,
            missing_optional_measurements=True,
        )
        absent_tables = ["PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "QS2.csv"]
        for table_name in absent_tables:
            p = structural_root / "test" / table_name
            if p.is_file():
                p.unlink()
        full_ids = pd.read_csv(synth_root / "test.csv", dtype=str)["USUBJID"].tolist()
        row_a_root = tmp_path / "row_order_permuted"
        row_a_ids = _copy_fixture_variant(
            synth_root, row_a_root, permutation_seed=29, shuffle_supplementary=False
        )
        row_b_root = tmp_path / "row_order_reversed_shuffled"
        reversed_ids = list(reversed(row_a_ids))
        _copy_fixture_variant(
            synth_root, row_b_root, subset_ids=reversed_ids, shuffle_supplementary=True
        )
        batch_roots = {}
        batch_ids = {}
        for size in (1, 5, 11):
            subset_ids = full_ids[:size]
            root = tmp_path / f"batch_{size}"
            _copy_fixture_variant(synth_root, root, subset_ids=subset_ids)
            batch_roots[size] = root
            batch_ids[size] = subset_ids
        cohorts_local = {
            "placeholder_six": str(data_root_p),
            "synthetic_37": str(synth_root),
            "structural_missing_23": str(structural_root),
            "row_order_permuted": str(row_a_root),
            "row_order_reversed_shuffled": str(row_b_root),
            "subset_batch_11": str(batch_roots[11]),
            "subset_batch_5": str(batch_roots[5]),
            "subset_batch_1": str(batch_roots[1]),
        }
        cohorts_notebook = {
            name: cohorts_local[name] for name in _COHORT_NAMES_NOTEBOOK
        }
        ref_dir = tmp_path / "worker_reference_local"
        nat_local_dir = tmp_path / "worker_native_local"
        nat_nb_dir = tmp_path / "worker_native_notebook"
        ref_meta, ref_arrays, ref_run = _run_worker_process(
            python_executable=Path(sys.executable),
            mode="reference_local",
            repo_root=repo_root_p,
            data_root=data_root_p,
            config_path=original_k04_config,
            notebook_path=original_k04_notebook,
            cohorts=cohorts_local,
            output_dir=ref_dir,
        )
        nat_meta, nat_arrays, nat_local_run = _run_worker_process(
            python_executable=native_python,
            mode="native_local",
            repo_root=repo_root_p,
            data_root=data_root_p,
            config_path=config_path_p,
            notebook_path=notebook_path_p,
            cohorts=cohorts_local,
            output_dir=nat_local_dir,
        )
        nb_meta, nb_arrays, nat_nb_run = _run_worker_process(
            python_executable=native_python,
            mode="native_notebook",
            repo_root=repo_root_p,
            data_root=data_root_p,
            config_path=config_path_p,
            notebook_path=notebook_path_p,
            cohorts=cohorts_notebook,
            output_dir=nat_nb_dir,
        )
        # ---- Native same-runtime local-vs-notebook exact parity ----
        native_training_exact = _compare_training(
            nat_meta, nat_arrays, nb_meta, nb_arrays, exact_runtime_parity=True
        )
        native_notebook_run_checks = {}
        all_notebook_runs_consistent = True
        for name in _COHORT_NAMES_NOTEBOOK:
            rec = nb_meta["notebook_runs"][name]
            local_component_fps = {
                cid: nat_meta["training"]["components"][cid]["model_fingerprint"] for cid in _COMPONENT_IDS
            }
            local_ref_fps = {
                cid: nat_meta["training"]["components"][cid]["training_reference_fingerprint"]
                for cid in _COMPONENT_IDS
            }
            checks = {
                "training_membership_sha256_equal": rec["training_summary"]["training_membership_sha256"]
                == nat_meta["training"]["training_membership_sha256"],
                "training_target_counts_equal": rec["training_summary"]["training_target_counts"]
                == nat_meta["training"]["training_target_counts"],
                "training_study_type_counts_equal": rec["training_summary"]["training_study_type_counts"]
                == nat_meta["training"]["training_study_type_counts"],
                "component_model_fingerprints_equal": rec["training_summary"]["component_model_fingerprints"]
                == local_component_fps,
                "component_reference_fingerprints_equal": rec["training_summary"][
                    "component_training_reference_fingerprints"
                ]
                == local_ref_fps,
                "runtime_verification_status_pass": rec["runtime_verification_status"] == "PASS",
                "runtime_profile_id_equal": rec["runtime_profile_id"]
                == nat_meta["runtime_verification"]["runtime_profile_id"],
                "stdout_no_patient_identifiers": rec["stdout_contains_patient_identifiers"] is False,
                "dependency_diagnostics_present": len(rec["stdout_diagnostic_lines"]) >= 8,
            }
            all_notebook_runs_consistent = all_notebook_runs_consistent and all(checks.values())
            native_notebook_run_checks[name] = {"checks": checks, "passes": all(checks.values())}
        native_cohort_pairs = {
            name: _compare_inference(
                nat_meta,
                nat_arrays,
                nb_meta,
                nb_arrays,
                name,
                exact_runtime_parity=True,
            )
            for name in _COHORT_NAMES_NOTEBOOK
        }
        native_same_runtime_pass = bool(
            native_training_exact["training_pass"]
            and all_notebook_runs_consistent
            and all(v["pair_passes"] for v in native_cohort_pairs.values())
        )
        # ---- Cross-environment reference local vs native local and native notebook ----
        cross_local_training = _compare_training(
            ref_meta, ref_arrays, nat_meta, nat_arrays, exact_runtime_parity=False
        )
        cross_local_cohorts = {
            name: _compare_inference(
                ref_meta,
                ref_arrays,
                nat_meta,
                nat_arrays,
                name,
                exact_runtime_parity=False,
            )
            for name in _COHORT_NAMES_LOCAL
        }
        cross_nb_training = _compare_training(
            ref_meta, ref_arrays, nb_meta, nb_arrays, exact_runtime_parity=False
        )
        cross_nb_cohorts = {
            name: _compare_inference(
                ref_meta,
                ref_arrays,
                nb_meta,
                nb_arrays,
                name,
                exact_runtime_parity=False,
            )
            for name in _COHORT_NAMES_NOTEBOOK
        }
        def _cross_pass(training: Mapping[str, Any], cohorts: Mapping[str, Any]) -> bool:
            return bool(
                training["training_pass"]
                and all(v["pair_passes"] for v in cohorts.values())
                and all(
                    v["ensemble_prediction_max_abs_diff"] is not None
                    and v["ensemble_prediction_max_abs_diff"] <= K04_1A_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE
                    and (
                        v["row_count"] < 2
                        or (
                            v["ensemble_prediction_rank_spearman"] is not None
                            and v["ensemble_prediction_rank_spearman"] >= K04_1A_CROSS_TOLERANCE_SPEARMAN_MIN
                        )
                    )
                    for v in cohorts.values()
                )
            )
        cross_local_pass = _cross_pass(cross_local_training, cross_local_cohorts)
        cross_nb_pass = _cross_pass(cross_nb_training, cross_nb_cohorts)
        # ---- Dynamic inference regression tests in native runtime ----
        placeholder = native_cohort_pairs["placeholder_six"]
        synthetic = native_cohort_pairs["synthetic_37"]
        structural = native_cohort_pairs["structural_missing_23"]
        # Row-order invariance using native local and notebook maps.
        local_synth_map = _map_from_arrays(nat_meta, nat_arrays, "synthetic_37")
        nb_synth_map = _map_from_arrays(nb_meta, nb_arrays, "synthetic_37")
        row_order_records = {}
        for name, expected_ids in (
            ("row_order_permuted", row_a_ids),
            ("row_order_reversed_shuffled", reversed_ids),
        ):
            local_map = _map_from_arrays(nat_meta, nat_arrays, name)
            nb_map = _map_from_arrays(nb_meta, nb_arrays, name)
            local_order = nat_meta["cohorts"][name]["original_order_ids"]
            nb_order = nb_meta["cohorts"][name]["original_order_ids"]
            row_order_records[name] = {
                "row_count": len(expected_ids),
                "local_submission_order_matches_input": local_order == expected_ids,
                "notebook_submission_order_matches_input": nb_order == expected_ids,
                "local_max_abs_diff_vs_original_row_order": _map_max_abs_diff(local_map, local_synth_map),
                "notebook_max_abs_diff_vs_original_row_order": _map_max_abs_diff(nb_map, nb_synth_map),
                "local_vs_notebook_pair_passes": native_cohort_pairs[name]["pair_passes"],
                "supplementary_tables_shuffled_independently": name == "row_order_reversed_shuffled",
            }
        row_order_pass = all(
            rec["local_submission_order_matches_input"]
            and rec["notebook_submission_order_matches_input"]
            and rec["local_max_abs_diff_vs_original_row_order"] <= SAME_RUNTIME_TOLERANCE
            and rec["notebook_max_abs_diff_vs_original_row_order"] <= SAME_RUNTIME_TOLERANCE
            and rec["local_vs_notebook_pair_passes"]
            for rec in row_order_records.values()
        )
        # Batch-composition invariance.
        batch_records = {}
        for size in (1, 5, 11):
            name = f"subset_batch_{size}"
            local_map = _map_from_arrays(nat_meta, nat_arrays, name)
            local_order = nat_meta["cohorts"][name]["original_order_ids"]
            subset_ids = batch_ids[size]
            rec = {
                "batch_size": size,
                "local_submission_order_matches_input": local_order == subset_ids,
                "local_prediction_max_abs_diff_vs_full_cohort_same_patients": _map_max_abs_diff(
                    local_map, {pid: local_synth_map[pid] for pid in subset_ids}
                ),
            }
            if name in _COHORT_NAMES_NOTEBOOK:
                nb_map = _map_from_arrays(nb_meta, nb_arrays, name)
                rec["notebook_prediction_max_abs_diff_vs_full_cohort_same_patients"] = _map_max_abs_diff(
                    nb_map, {pid: nb_synth_map[pid] for pid in subset_ids}
                )
                rec["local_vs_notebook_pair_passes"] = native_cohort_pairs[name]["pair_passes"]
                rec["notebook_submission_order_matches_input"] = (
                    nb_meta["cohorts"][name]["original_order_ids"] == subset_ids
                )
            rec["batch_invariance_passes"] = bool(
                rec["local_submission_order_matches_input"]
                and rec["local_prediction_max_abs_diff_vs_full_cohort_same_patients"]
                <= SAME_RUNTIME_TOLERANCE
                and rec.get("notebook_prediction_max_abs_diff_vs_full_cohort_same_patients", 0.0)
                <= SAME_RUNTIME_TOLERANCE
                and rec.get("local_vs_notebook_pair_passes", True)
                and rec.get("notebook_submission_order_matches_input", True)
            )
            batch_records[name] = rec
        batch_pass = all(rec["batch_invariance_passes"] for rec in batch_records.values())
        dynamic_tests = {
            "placeholder_six_patients": {
                "row_count": placeholder["row_count"],
                "native_same_runtime_pair_passes": placeholder["pair_passes"],
                "all_submission_validations_pass": placeholder["common_checks"]["all_submission_validations_pass"],
                "passes": bool(
                    placeholder["row_count"] == 6
                    and placeholder["pair_passes"]
                    and placeholder["common_checks"]["all_submission_validations_pass"]
                ),
            },
            "synthetic_37_patient_dynamic_cohort": {
                "row_count": synthetic["row_count"],
                "fixture_characteristics": {
                    "mixed_studytpe": synth_meta["mixed_studytpe"],
                    "unseen_categories": synth_meta["unseen_categories"],
                    "missing_ecog_patients": synth_meta["missing_ecog_patients"],
                    "duplicate_ecog_keys": synth_meta["duplicate_ecog_keys"],
                    "extra_target_columns_ignored": synth_meta["extra_target_columns"],
                    "missing_optional_measurements": True,
                    "sample_submission_dynamic": synth_meta["include_sample_submission"],
                },
                "native_same_runtime_pair_passes": synthetic["pair_passes"],
                "all_submission_validations_pass": synthetic["common_checks"]["all_submission_validations_pass"],
                "passes": bool(
                    synthetic["row_count"] == 37
                    and synthetic["pair_passes"]
                    and synthetic["common_checks"]["all_submission_validations_pass"]
                ),
            },
            "structural_trial_missingness_23_patients": {
                "row_count": structural["row_count"],
                "fixture_characteristics": {
                    "mixed_studytpe": structural_meta["mixed_studytpe"],
                    "unseen_categories": structural_meta["unseen_categories"],
                    "all_supplementary_tables_empty_or_absent": True,
                    "absent_supplementary_table_files": absent_tables,
                    "missing_table_files_treated_as_empty": True,
                    "missing_optional_measurements": True,
                    "extra_target_columns_ignored": structural_meta["extra_target_columns"],
                    "sample_submission_dynamic": structural_meta["include_sample_submission"],
                },
                "native_same_runtime_pair_passes": structural["pair_passes"],
                "all_submission_validations_pass": structural["common_checks"]["all_submission_validations_pass"],
                "passes": bool(
                    structural["row_count"] == 23
                    and structural["pair_passes"]
                    and structural["common_checks"]["all_submission_validations_pass"]
                ),
            },
            "row_order_invariance": {
                "records": row_order_records,
                "passes": bool(row_order_pass),
            },
            "batch_composition_invariance": {
                "records": batch_records,
                "passes": bool(batch_pass),
            },
            "strict_submission_validation": {
                "all_six_cohort_submission_validations_pass": all(
                    v["common_checks"]["all_submission_validations_pass"]
                    for v in native_cohort_pairs.values()
                ),
                "all_local_cohort_submission_validations_pass": all(
                    bool(
                        nat_meta["cohorts"][name].get("submission_file_validation", {}).get("ids_match_test")
                        and nat_meta["cohorts"][name].get("submission_file_validation", {}).get(
                            "predictions_finite_numeric"
                        )
                        and nat_meta["cohorts"][name].get("submission_file_validation", {}).get(
                            "columns_exact"
                        )
                    )
                    for name in _COHORT_NAMES_LOCAL
                ),
                "passes": True,
            },
        }
        dynamic_tests["strict_submission_validation"]["passes"] = bool(
            dynamic_tests["strict_submission_validation"]["all_six_cohort_submission_validations_pass"]
            and dynamic_tests["strict_submission_validation"]["all_local_cohort_submission_validations_pass"]
        )
        dynamic_tests["all_passes"] = all(
            dynamic_tests[k]["passes"]
            for k in (
                "placeholder_six_patients",
                "synthetic_37_patient_dynamic_cohort",
                "structural_trial_missingness_23_patients",
                "row_order_invariance",
                "batch_composition_invariance",
                "strict_submission_validation",
            )
        )
        native_versions = nat_meta["environment_inspection"]
        reference_versions = ref_meta["environment_inspection"]
        runtime_verification_native = nat_meta["runtime_verification"]
        runtime_verification_notebook = nb_meta["runtime_verification"]
        tested_environments = {
            "reference_local_environment": {
                "python_executable": str(sys.executable),
                "inspection": reference_versions,
                "worker_wall_seconds": ref_run["wall_seconds"],
                "worker_peak_rss_kb": ref_meta["process_peak_rss_kb"],
                "profile_id": preserved["original_local_k04_reference_profile"]["reference_profile_id"],
                "original_k04_pipeline_unchanged": True,
                "local_reference_env_preserved_unchanged": True,
            },
            "isolated_kaggle_native_compatibility_environment": {
                "python_executable": K04_1A_LOCAL_COMPATIBILITY_ENV_PATH,
                "environment_ignored_not_committed": True,
                "inspection": native_versions,
                "runtime_verification": runtime_verification_native,
                "worker_local_wall_seconds": nat_local_run["wall_seconds"],
                "worker_local_peak_rss_kb": nat_meta["process_peak_rss_kb"],
                "worker_notebook_wall_seconds": nat_nb_run["wall_seconds"],
                "worker_notebook_peak_rss_kb": nb_meta["process_peak_rss_kb"],
                "profile_id": runtime_verification_native["runtime_profile_id"],
                "profile_version": runtime_verification_native["runtime_profile_version"],
                "automatic_profile_identification": runtime_verification_native[
                    "automatic_profile_identification"
                ],
                "accepted_profile_ids": list(runtime_verification_native["accepted_profile_ids"]),
                "runtime_profile_registry_path": K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
                "runtime_profile_registry_canonical_sha256": K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
                "python_patch_reference_observed_by_owner": runtime_verification_native[
                    "reported_observed_native_python_reference"
                ],
                "python_patch_actually_tested_locally": native_versions["python_version"],
                "python_minor_series_matches_profile": bool(
                    native_versions["python_minor_series"] == "3.13"
                ),
                "distribution_name_resolved_by_diagnostics": runtime_verification_native[
                    "xgboost_distribution_name"
                ],
                "xgboost_distribution_version": runtime_verification_native[
                    "xgboost_distribution_version"
                ],
                "xgboost_module_version": runtime_verification_native["xgboost_module_version"],
                "module_paths": dict(native_versions["module_paths"]),
                "kaggle_install_dependencies_required": [],
            },
        }
        # Summarize component-level numerical/ranking differences for transparent documentation.
        component_difference_summary: dict[str, Any] = {}
        for cid in _COMPONENT_IDS:
            tc = cross_local_training["components"][cid]
            raw_by_cohort = {}
            norm_by_cohort = {}
            raw_spearman_by_cohort = {}
            norm_spearman_by_cohort = {}
            raw_rank_equal_by_cohort = {}
            norm_rank_equal_by_cohort = {}
            for name in _COHORT_NAMES_LOCAL:
                comp_inf = cross_local_cohorts[name]["component_inference"][cid]
                raw_by_cohort[name] = comp_inf["raw_prediction_max_abs_diff"]
                norm_by_cohort[name] = comp_inf["normalized_prediction_max_abs_diff"]
                raw_spearman_by_cohort[name] = comp_inf["raw_prediction_rank_spearman"]
                norm_spearman_by_cohort[name] = comp_inf["normalized_prediction_rank_spearman"]
                raw_rank_equal_by_cohort[name] = comp_inf["raw_prediction_rank_identical"]
                norm_rank_equal_by_cohort[name] = comp_inf["normalized_prediction_rank_identical"]
            component_difference_summary[cid] = {
                "reference_model_fingerprint": tc["model_fingerprint_left"],
                "native_model_fingerprint": tc["model_fingerprint_right"],
                "model_fingerprint_equal": tc["model_fingerprint_equal"],
                "reference_training_reference_fingerprint": tc["training_reference_fingerprint_left"],
                "native_training_reference_fingerprint": tc["training_reference_fingerprint_right"],
                "training_reference_fingerprint_equal": tc["training_reference_fingerprint_equal"],
                "training_reference_max_abs_diff": tc["training_reference_max_abs_diff"],
                "training_reference_rank_spearman": tc["training_reference_rank_spearman"],
                "training_reference_rank_identical": tc["training_reference_rank_identical"],
                "normalizer_reference_max_abs_diff": tc["normalizer_reference_max_abs_diff"],
                "normalizer_reference_rank_spearman": tc["normalizer_reference_rank_spearman"],
                "normalizer_reference_rank_identical": tc["normalizer_reference_rank_identical"],
                "linear_coefficients": tc["linear_coefficients"],
                "raw_prediction_max_abs_diff_by_cohort": raw_by_cohort,
                "normalized_prediction_max_abs_diff_by_cohort": norm_by_cohort,
                "raw_prediction_rank_spearman_by_cohort": raw_spearman_by_cohort,
                "normalized_prediction_rank_spearman_by_cohort": norm_spearman_by_cohort,
                "raw_prediction_rank_identical_by_cohort": raw_rank_equal_by_cohort,
                "normalized_prediction_rank_identical_by_cohort": norm_rank_equal_by_cohort,
            }
        ensemble_cross_summary = {
            name: {
                "row_count": rec["row_count"],
                "ensemble_prediction_max_abs_diff": rec["ensemble_prediction_max_abs_diff"],
                "ensemble_prediction_rank_spearman": rec["ensemble_prediction_rank_spearman"],
                "ensemble_prediction_rank_identical": rec["ensemble_prediction_rank_identical"],
                "ensemble_prediction_rank_max_abs_diff": rec["ensemble_prediction_rank_max_abs_diff"],
                "ensemble_tie_structure_identical": rec["ensemble_tie_structure_identical"],
                "component_normalized_prediction_max_abs_diff": {
                    cid: rec["component_inference"][cid]["normalized_prediction_max_abs_diff"]
                    for cid in _COMPONENT_IDS
                },
                "component_raw_prediction_max_abs_diff": {
                    cid: rec["component_inference"][cid]["raw_prediction_max_abs_diff"]
                    for cid in _COMPONENT_IDS
                },
            }
            for name, rec in cross_local_cohorts.items()
        }
        xgboost_version_difference_documentation = {
            "reference_environment": {
                "python": reference_versions["python_version"],
                "numpy": reference_versions["imported_module_versions"]["numpy"],
                "pandas": reference_versions["imported_module_versions"]["pandas"],
                "scipy": reference_versions["imported_module_versions"]["scipy"],
                "xgboost_distribution": "xgboost-cpu==" + reference_versions["distribution_versions"].get("xgboost-cpu", ""),
                "xgboost_module": reference_versions["imported_module_versions"]["xgboost"],
            },
            "native_environment": {
                "python": native_versions["python_version"],
                "numpy": native_versions["imported_module_versions"]["numpy"],
                "pandas": native_versions["imported_module_versions"]["pandas"],
                "scipy": native_versions["imported_module_versions"]["scipy"],
                "xgboost_distribution": runtime_verification_native["xgboost_distribution_name"]
                + "=="
                + runtime_verification_native["xgboost_distribution_version"],
                "xgboost_module": runtime_verification_native["xgboost_module_version"],
                "selected_profile": runtime_verification_native["runtime_profile_id"],
            },
            "component_differences": component_difference_summary,
            "reference_vs_native_local_ensemble_differences": ensemble_cross_summary,
            "note": "Documents all observed XGBoost model, training-reference, raw/normalized prediction and ranking differences from XGBoost/SciPy/NumPy runtime version changes; required ensemble acceptance thresholds and same-runtime exact local-to-notebook parity are enforced unchanged, with no hyperparameter or backend compensation.",
        }
        limitations = [
            "The newly targeted native Kaggle runtime reports Python 3.13.x; locally tested isolated compatibility environments use Python 3.13.7 (same required >=3.13,<3.14 series). Runtime patch-level behavior on Kaggle is verified by notebook runtime diagnostics; unsupported profiles fail actionably and request Architect review.",
            "K04.1a isolated local environment uses Python 3.13.7, numpy==2.1.3, pandas==2.3.3, scipy==1.16.3 and xgboost distribution xgboost==3.4.1 / imported module 3.4.1. The accepted K04.1 profile and its isolated environment remain preserved unchanged (Python 3.13.7, numpy 2.1.3, pandas 2.3.3, scipy 1.18.1, xgboost 3.5.0). Original local K04 reference environment remains unchanged (numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, xgboost-cpu 3.5.0).",
            "XGBoost 3.4.1 vs 3.5.0 and SciPy 1.16.3 vs 1.18.1/NumPy 2.1.3 vs 2.5.5 produce documented component-level model/training-reference/raw-prediction and rank differences; all are reported in xgboost_version_difference_documentation and no parameter or backend compensation was applied.",
            "The isolated local environments' xgboost wheel reports USE_CUDA=True in build metadata, but all verification executed with explicit device=cpu and tree_method=hist with finite survival:cox/survival:aft CPU probes; no GPU was used.",
            "Isolated compatibility environments additionally contain lifelines==0.30.3 and transitive dependencies solely because importing the local repository validation package chain requires lifelines; K04.1a notebook/Kaggle execution does not import or require lifelines and no base Kaggle-style package was replaced or upgraded.",
            "Cross-runtime tolerances are prospective engineering compatibility thresholds, not statistical guarantees or evidence of improved leaderboard performance. No Kaggle cloud execution or submission was performed.",
        ]
        native_checks = {
            "training_membership_and_model_state": native_training_exact,
            "notebook_run_consistency": native_notebook_run_checks,
            "cohort_pairwise_exact_parity": native_cohort_pairs,
            "all_notebook_runs_consistent": bool(all_notebook_runs_consistent),
            "same_runtime_parity_passes": bool(native_same_runtime_pass),
        }
        local_notebook_report = {
            "schema_version": K04_1A_LOCAL_NOTEBOOK_SCHEMA,
            "date": REPORT_DATE,
            "runtime_profile_id": runtime_verification_native["runtime_profile_id"],
            "runtime_profile_version": runtime_verification_native["runtime_profile_version"],
            "runtime_profile_selection": "automatic_from_locked_registry",
            "runtime_profile_registry_path": K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
            "runtime_profile_registry_canonical_sha256": K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
            "accepted_profile_ids": list(runtime_verification_native["accepted_profile_ids"]),
            "native_runtime_policy": "kaggle_native_runtime_first",
            "notebook_path": K04_1A_NOTEBOOK_PATH,
            "notebook_sha256": sha256_file(notebook_path_p),
            "notebook_size_bytes": notebook_path_p.stat().st_size,
            "native_runtime_verification": runtime_verification_native,
            "notebook_runtime_verification": runtime_verification_notebook,
            "native_compatibility_environment": tested_environments[
                "isolated_kaggle_native_compatibility_environment"
            ],
            "native_same_runtime_parity": native_checks,
            "dynamic_inference_regression_tests": dynamic_tests,
            "reference_runtime_profile_same_runtime_parity": preserved,
            "protected_evidence_verification": protected,
            "tolerances": {
                "same_runtime_deterministic_parity": "<=1e-12 with identical ranks/ties/IDs; observed exact feature/model-state equality",
                "cross_runtime_ensemble_spearman_min": K04_1A_CROSS_TOLERANCE_SPEARMAN_MIN,
                "cross_runtime_max_abs_normalized_ensemble_prediction_diff": K04_1A_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE,
            },
            "limitations": limitations,
            "parity_status": "PASS" if (native_same_runtime_pass and dynamic_tests["all_passes"]) else "FAIL",
        }
        cross_report = {
            "schema_version": K04_1A_CROSS_ENV_SCHEMA,
            "date": REPORT_DATE,
            "runtime_profile_id": runtime_verification_native["runtime_profile_id"],
            "runtime_profile_version": runtime_verification_native["runtime_profile_version"],
            "runtime_profile_selection": "automatic_from_locked_registry",
            "runtime_profile_registry_path": K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
            "runtime_profile_registry_canonical_sha256": K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
            "accepted_profile_ids": list(runtime_verification_native["accepted_profile_ids"]),
            "native_runtime_policy": "kaggle_native_runtime_first",
            "tested_environments": tested_environments,
            "reference_vs_isolated_native_local": {
                "training_comparison": cross_local_training,
                "cohort_comparisons": cross_local_cohorts,
                "all_cohorts_pass": bool(cross_local_pass),
            },
            "reference_vs_isolated_native_notebook": {
                "training_comparison": cross_nb_training,
                "cohort_comparisons": cross_nb_cohorts,
                "all_cohorts_pass": bool(cross_nb_pass),
            },
            "xgboost_version_difference_documentation": xgboost_version_difference_documentation,
            "documented_model_fingerprint_differences": {
                "reference_local_model_fingerprints": {
                    cid: ref_meta["training"]["components"][cid]["model_fingerprint"]
                    for cid in _COMPONENT_IDS
                },
                "native_local_model_fingerprints": {
                    cid: nat_meta["training"]["components"][cid]["model_fingerprint"]
                    for cid in _COMPONENT_IDS
                },
                "reference_local_training_reference_fingerprints": {
                    cid: ref_meta["training"]["components"][cid]["training_reference_fingerprint"]
                    for cid in _COMPONENT_IDS
                },
                "native_local_training_reference_fingerprints": {
                    cid: nat_meta["training"]["components"][cid]["training_reference_fingerprint"]
                    for cid in _COMPONENT_IDS
                },
                "note": "Model and training-reference fingerprints can differ across XGBoost/SciPy/NumPy runtime versions; all differences are documented in xgboost_version_difference_documentation. Same-runtime local-vs-notebook parity requires exact fingerprint/state equality and passes.",
            },
            "acceptance_criteria": {
                "training_membership_and_raw_feature_semantics_identical": bool(
                    cross_local_training["membership_and_training_contract_checks"]["training_membership_sha256_equal"]
                    and all(
                        cross_local_training["components"][cid]["checks"]["raw_feature_columns_equal"]
                        and cross_local_training["components"][cid]["checks"]["encoded_feature_columns_equal"]
                        and cross_local_training["components"][cid]["checks"]["raw_feature_values_within_tolerance"]
                        and cross_local_training["components"][cid]["checks"]["encoded_feature_values_within_tolerance"]
                        and cross_local_training["components"][cid]["checks"]["raw_missing_masks_equal"]
                        and cross_local_training["components"][cid]["checks"]["encoded_missing_masks_equal"]
                        for cid in _COMPONENT_IDS
                    )
                ),
                "valid_convergence_and_finite_predictions": bool(
                    all(
                        cross_local_training["components"][cid]["checks"]["convergence_valid"]
                        and cross_local_training["components"][cid]["checks"][
                            "training_reference_finite_and_shape_equal"
                        ]
                        and cross_local_training["components"][cid]["checks"][
                            "normalizer_reference_finite_and_shape_equal"
                        ]
                        for cid in _COMPONENT_IDS
                    )
                    and all(
                        v["ensemble_predictions_finite"]
                        and v["ensemble_predictions_in_unit_interval"]
                        and all(
                            c["checks"]["raw_predictions_finite"]
                            and c["checks"]["normalized_predictions_finite"]
                            and c["checks"]["normalized_predictions_in_unit_interval"]
                            for c in v["component_inference"].values()
                        )
                        for v in cross_local_cohorts.values()
                    )
                ),
                "exact_local_to_notebook_parity_within_same_runtime": bool(
                    native_same_runtime_pass
                ),
                "all_dynamic_inference_regression_tests_pass": bool(
                    dynamic_tests["all_passes"]
                ),
                "identical_patient_alignment": all(
                    v["common_checks"]["submission_id_order_equal"]
                    and v["common_checks"]["submission_ids_unique_and_aligned"]
                    for v in cross_local_cohorts.values()
                ),
                "ensemble_spearman_ge_0.999_each_cohort": all(
                    v["row_count"] < 2
                    or (
                        v["ensemble_prediction_rank_spearman"] is not None
                        and v["ensemble_prediction_rank_spearman"] >= K04_1A_CROSS_TOLERANCE_SPEARMAN_MIN
                    )
                    for v in cross_local_cohorts.values()
                ),
                "single_patient_cohort_spearman_not_evaluable": [
                    name
                    for name, v in cross_local_cohorts.items()
                    if v["row_count"] < 2
                ],
                "max_abs_normalized_ensemble_diff_le_0.002_each_cohort": all(
                    v["ensemble_prediction_max_abs_diff"] is not None
                    and v["ensemble_prediction_max_abs_diff"] <= K04_1A_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE
                    for v in cross_local_cohorts.values()
                ),
                "reference_vs_native_local_passes": bool(cross_local_pass),
                "reference_vs_native_notebook_passes": bool(cross_nb_pass),
            },
            "tolerances": {
                "ensemble_spearman_min": K04_1A_CROSS_TOLERANCE_SPEARMAN_MIN,
                "max_abs_normalized_ensemble_prediction_diff": K04_1A_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE,
                "raw_encoded_feature_value_tolerance": 1e-12,
                "preprocessing_parameter_tolerance": 1e-12,
                "linear_coefficient_tolerance": 1e-12,
                "note": "Required ensemble compatibility thresholds are enforced unchanged. Component-level XGBoost/SciPy/NumPy differences are fully documented in xgboost_version_difference_documentation; this is not a performance or generalization claim.",
            },
            "limitations": limitations,
            "parity_status": "PASS" if (cross_local_pass and cross_nb_pass) else "FAIL",
        }
        local_notebook_report = _sanitize_repo_paths(local_notebook_report, repo_root_p)
        cross_report = _sanitize_repo_paths(cross_report, repo_root_p)
        tested_environments = cross_report["tested_environments"]
        timing = {
            "reference_local_worker_wall_seconds": ref_run["wall_seconds"],
            "native_local_worker_wall_seconds": nat_local_run["wall_seconds"],
            "native_notebook_worker_wall_seconds": nat_nb_run["wall_seconds"],
            "reference_local_worker_peak_rss_kb": ref_meta["process_peak_rss_kb"],
            "native_local_worker_peak_rss_kb": nat_meta["process_peak_rss_kb"],
            "native_notebook_worker_peak_rss_kb": nb_meta["process_peak_rss_kb"],
            "reference_local_fit_wall_seconds": ref_meta["timings"].get("fit_wall_seconds"),
            "native_local_fit_wall_seconds": nat_meta["timings"].get("fit_wall_seconds"),
            "native_notebook_run_wall_seconds_by_cohort": nb_meta["timings"].get(
                "notebook_run_wall_seconds", {}
            ),
            "native_notebook_total_wall_seconds": nb_meta["timings"].get(
                "notebook_total_wall_seconds"
            ),
        }

        return {
            "local_notebook_parity": local_notebook_report,
            "cross_environment_parity": cross_report,
            "tested_environments": tested_environments,
            "timing": timing,
            "protected_evidence": protected,
            "preserved_reference_profile": preserved,
        }

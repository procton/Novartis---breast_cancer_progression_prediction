"""Training-only standardization audit and adversarial validation-mutation checks."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m21.categorical import RareCategoricalEncoder
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21_1.config import (
    M21_1_CONFIG_PATH,
    compact_canonical_json,
    load_m21_1_config,
    sha256_text,
)
from novartis_pfs.m21_1.fold_utils import (
    M21_1FoldError,
    ecdf_fingerprint,
    reconstruct_fold_matrices,
)
from novartis_pfs.m21_1.reference import augment_reference_report

from .config import M21_1A_MILESTONE, M21_1_CONFIG_SHA256, M21_1_EXPECTED_FINGERPRINT


class M21_1AValidationLeakageError(RuntimeError):
    """Fatal validation leakage found in standardization audit."""


def matrix_standardization_metrics(matrix: np.ndarray) -> dict[str, Any]:
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0:
        raise M21_1FoldError("Standardization audit matrix must be non-empty 2-D")
    if not bool(np.isfinite(M).all()):
        raise M21_1FoldError("Standardization audit matrix contains non-finite values")
    means = M.mean(axis=0)
    stds = M.std(axis=0, ddof=0)
    abs_mean = np.abs(means)
    abs_std_dev = np.abs(stds - 1.0)
    return {
        "rows": int(M.shape[0]),
        "columns": int(M.shape[1]),
        "max_abs_mean": float(abs_mean.max()),
        "median_abs_mean": float(np.median(abs_mean)),
        "mean_abs_mean": float(abs_mean.mean()),
        "max_abs_std_deviation_from_one": float(abs_std_dev.max()),
        "median_abs_std_deviation_from_one": float(np.median(abs_std_dev)),
        "mean_abs_std_deviation_from_one": float(abs_std_dev.mean()),
        "zero_variance_columns": int(np.sum(stds <= 1e-15)),
        "min_column_mean": float(means.min()),
        "max_column_mean": float(means.max()),
        "min_column_std": float(stds.min()),
        "max_column_std": float(stds.max()),
        "standardization_formula": "column mean and population standard deviation ddof=0 computed on training rows; validation rows transformed with frozen training statistics",
    }


def _mutate_validation_transfer_frame(
    frame: pd.DataFrame,
    feature_kinds: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    out = frame.copy(deep=True)
    for col in out.columns:
        series = out[col]
        numeric = pd.to_numeric(series, errors="coerce")
        if feature_kinds is not None:
            is_numeric = str(feature_kinds[col]) == "numeric"
        else:
            is_numeric = bool(numeric.notna().all())
        if is_numeric:
            # Deterministic large shift and scale perturbation of numeric validation covariates.
            vals = numeric.astype(float)
            # Missing raw numeric values are represented as the predeclared adversarial large value;
            # transform-only imputation uses the frozen training median, never validation data.
            vals = vals.fillna(1_000_000.0)
            out[col] = vals * 1234.5 + 1_000_000.0
        else:
            out[col] = series.astype(str).map(lambda v: f"__ADV_MUTATED__{v}")
    return out


def _mutate_validation_categorical_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy(deep=True)
    for col in out.columns:
        out[col] = out[col].astype(str).map(lambda v: f"__ADV_MUTATED__{v}")
    return out


def adversarial_validation_mutation_check(
    context: Any,
    key: tuple[int, int],
    matrices: Mapping[str, Any],
) -> dict[str, Any]:
    """Mutate clean validation covariates after fitting and prove training states are unchanged."""
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    pre = matrices["preprocessor"]
    rare = matrices["rare_encoder"]
    scaler = matrices["scaler"]
    desc_before = compact_canonical_json(pre.describe())
    rare_state_before = compact_canonical_json({
        "categories_by_field": rare.categories_by_field,
        "support_counts_by_field": rare.support_counts_by_field,
        "rare_support_counts_by_field": rare.rare_support_counts_by_field,
        "probabilities_by_field": rare.probabilities_by_field,
    })
    scaler_state_before = compact_canonical_json(scaler.state_dict())
    Xtr_before = np.asarray(matrices["Xtr"], dtype=np.float64).copy()
    Ztr_before = np.asarray(matrices["Ztr"], dtype=np.float64).copy()
    Xval_clean_before = np.asarray(matrices["X_val_by_sid"]["clean"], dtype=np.float64).copy()
    Zval_clean_before = np.asarray(matrices["Z_val_by_sid"]["clean"], dtype=np.float64).copy()

    raw_val = context.slice_frame(context.transfer_frames["clean"], val_ids)
    mutated_raw_val = _mutate_validation_transfer_frame(raw_val, feature_kinds=pre.feature_kinds)
    mutated_x = pre.transform(mutated_raw_val).reset_index(drop=True)
    if list(mutated_x.columns) != list(matrices["x_names"]):
        raise M21_1FoldError("Adversarial validation X transform lost feature order")
    if np.array_equal(mutated_x.to_numpy(dtype=np.float64), Xval_clean_before):
        raise M21_1FoldError("Adversarial validation mutation did not change validation transform")

    cat_val = context.slice_frame(context.categorical_frame_clean, val_ids)
    mutated_cat_val = _mutate_validation_categorical_frame(cat_val)
    mutated_z = scaler.transform(rare.transform(mutated_cat_val)).reset_index(drop=True)
    if list(mutated_z.columns) != list(matrices["z_names"]):
        raise M21_1FoldError("Adversarial validation Z transform lost feature order")
    if np.array_equal(mutated_z.to_numpy(dtype=np.float64), Zval_clean_before):
        raise M21_1FoldError("Adversarial validation Z mutation did not change validation transform")

    desc_after = compact_canonical_json(pre.describe())
    rare_state_after = compact_canonical_json({
        "categories_by_field": rare.categories_by_field,
        "support_counts_by_field": rare.support_counts_by_field,
        "rare_support_counts_by_field": rare.rare_support_counts_by_field,
        "probabilities_by_field": rare.probabilities_by_field,
    })
    scaler_state_after = compact_canonical_json(scaler.state_dict())
    checks = {
        "preprocessor_state_unchanged": desc_before == desc_after,
        "rare_encoder_state_unchanged": rare_state_before == rare_state_after,
        "scaler_state_unchanged": scaler_state_before == scaler_state_after,
        "training_X_matrix_unchanged": bool(np.array_equal(np.asarray(matrices["Xtr"]), Xtr_before)),
        "training_Z_matrix_unchanged": bool(np.array_equal(np.asarray(matrices["Ztr"]), Ztr_before)),
        "validation_X_transform_changed": not bool(np.array_equal(mutated_x.to_numpy(dtype=np.float64), Xval_clean_before)),
        "validation_Z_transform_changed": not bool(np.array_equal(mutated_z.to_numpy(dtype=np.float64), Zval_clean_before)),
    }
    return {
        "fold_key": [int(key[0]), int(key[1])],
        "mutation_description": "Validation covariates only: numeric validation raw covariates multiplied by 1234.5 and shifted +1,000,000; categorical validation values replaced by deterministic adversarial unseen levels. Training frames and outcomes untouched; no refit.",
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "training_X_max_abs_change": float(np.max(np.abs(np.asarray(matrices["Xtr"]) - Xtr_before))),
        "training_Z_max_abs_change": float(np.max(np.abs(np.asarray(matrices["Ztr"]) - Ztr_before))),
    }


def build_standardization_audit(
    context: Any,
    config: Mapping[str, Any],
    *,
    keys: Sequence[tuple[int, int]] | None = None,
    include_adversarial: bool = True,
) -> dict[str, Any]:
    """Verify train-only scaling for X, Z and W on every frozen fold."""
    keys_sorted = sorted(context.fold_index) if keys is None else sorted(keys)
    per_fold: dict[str, Any] = {}
    aggregate: dict[str, dict[str, list[float]]] = {
        nm: {
            "train_max_abs_mean": [],
            "train_max_abs_std_deviation_from_one": [],
            "validation_max_abs_mean": [],
            "validation_max_abs_std_deviation_from_one": [],
            "validation_median_abs_mean": [],
            "validation_median_abs_std_deviation_from_one": [],
        }
        for nm in ("X", "Z", "W")
    }
    leakage_failures: list[dict[str, Any]] = []
    for key in keys_sorted:
        matrices = reconstruct_fold_matrices(context, key, config)
        fold_rec: dict[str, Any] = {
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "outer_train_n": int(len(matrices["train_ids"])),
            "validation_n": int(len(matrices["val_ids"])),
            "train_membership_sha256": sha256_text("\n".join(matrices["train_ids"]) + "\n"),
            "validation_membership_sha256": sha256_text("\n".join(matrices["val_ids"]) + "\n"),
            "preprocessor_fingerprint": matrices["preprocessor_fingerprint"],
            "rare_encoder_fingerprint": matrices["rare_encoder_fingerprint"],
            "scaler_fingerprint": matrices["scaler_fingerprint"],
            "matrices": {},
            "train_only_fit_verification": {},
            "adversarial_validation_mutation": {},
        }
        # Independent fresh train-only fits prove fitted state depends only on training rows.
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"])
        val_ids = list(meta["val_ids"])
        raw_train = context.slice_frame(context.transfer_frames["clean"], train_ids)
        fresh_pre = context.make_transfer_preprocessor()
        fresh_pre.fit(raw_train)
        fresh_Xtr = fresh_pre.transform(raw_train).reset_index(drop=True).to_numpy(dtype=np.float64)
        fresh_pre_desc = compact_canonical_json(fresh_pre.describe())
        current_pre_desc = compact_canonical_json(matrices["preprocessor"].describe())
        cat_train = context.slice_frame(context.categorical_frame_clean, train_ids)
        fresh_rare = RareCategoricalEncoder(support_min=20).fit(cat_train)
        fresh_scaler = StandardizedAppendedBlock().fit(fresh_rare.transform(cat_train))
        fresh_Ztr = fresh_scaler.transform(fresh_rare.transform(cat_train)).to_numpy(dtype=np.float64)
        fresh_scaler_state = compact_canonical_json(fresh_scaler.state_dict())
        current_scaler_state = compact_canonical_json(matrices["scaler"].state_dict())
        fresh_rare_state = compact_canonical_json({
            "categories_by_field": fresh_rare.categories_by_field,
            "support_counts_by_field": fresh_rare.support_counts_by_field,
            "rare_support_counts_by_field": fresh_rare.rare_support_counts_by_field,
            "probabilities_by_field": fresh_rare.probabilities_by_field,
        })
        current_rare_state = compact_canonical_json({
            "categories_by_field": matrices["rare_encoder"].categories_by_field,
            "support_counts_by_field": matrices["rare_encoder"].support_counts_by_field,
            "rare_support_counts_by_field": matrices["rare_encoder"].rare_support_counts_by_field,
            "probabilities_by_field": matrices["rare_encoder"].probabilities_by_field,
        })
        train_fit_checks = {
            "fresh_training_only_preprocessor_state_equals_stored": fresh_pre_desc == current_pre_desc,
            "fresh_training_only_rare_encoder_state_equals_stored": fresh_rare_state == current_rare_state,
            "fresh_training_only_scaler_state_equals_stored": fresh_scaler_state == current_scaler_state,
            "fresh_training_only_X_transform_equals_stored": bool(np.array_equal(fresh_Xtr, np.asarray(matrices["Xtr"]))),
            "fresh_training_only_Z_transform_equals_stored": bool(np.array_equal(fresh_Ztr, np.asarray(matrices["Ztr"]))),
        }
        # Verify validation Z equals frozen affine training-scaler transform.
        rare_val = matrices["rare_encoder"].transform(
            context.slice_frame(context.categorical_frame_clean, val_ids)
        )
        scaler = matrices["scaler"]
        manual_z_val = (rare_val.to_numpy(dtype=np.float64) - scaler.mean_[None, :]) / scaler.scale_[None, :]
        z_affine_diff = float(np.max(np.abs(manual_z_val - np.asarray(matrices["Z_val_by_sid"]["clean"]))))
        # Verify validation X was transformed with stored training preprocessor (identity call).
        raw_val = context.slice_frame(context.transfer_frames["clean"], val_ids)
        transformed_x_val = matrices["preprocessor"].transform(raw_val).reset_index(drop=True).to_numpy(dtype=np.float64)
        x_transform_diff = float(np.max(np.abs(transformed_x_val - np.asarray(matrices["X_val_by_sid"]["clean"]))))
        train_fit_checks["validation_Z_matches_frozen_training_affine_max_abs_diff_zero"] = z_affine_diff == 0.0
        train_fit_checks["validation_X_matches_frozen_training_preprocessor_max_abs_diff_zero"] = x_transform_diff == 0.0
        fold_rec["train_only_fit_verification"] = {
            "all_checks_passed": bool(all(train_fit_checks.values())),
            "checks": train_fit_checks,
            "validation_Z_frozen_training_affine_max_abs_diff": z_affine_diff,
            "validation_X_frozen_training_preprocessor_max_abs_diff": x_transform_diff,
        }
        for nm, tr, va in (
            ("X", matrices["Xtr"], matrices["X_val_by_sid"]["clean"]),
            ("Z", matrices["Ztr"], matrices["Z_val_by_sid"]["clean"]),
            ("W", matrices["Wtr"], matrices["W_val_by_sid"]["clean"]),
        ):
            tmetrics = matrix_standardization_metrics(tr)
            vmetrics = matrix_standardization_metrics(va)
            rec = {
                "training": {
                    "max_abs_standardized_mean": tmetrics["max_abs_mean"],
                    "max_abs_standard_deviation_deviation_from_one": tmetrics["max_abs_std_deviation_from_one"],
                    "median_abs_mean": tmetrics["median_abs_mean"],
                    "median_abs_std_deviation_from_one": tmetrics["median_abs_std_deviation_from_one"],
                    "rows": tmetrics["rows"],
                    "columns": tmetrics["columns"],
                    "zero_variance_columns": tmetrics["zero_variance_columns"],
                },
                "clean_validation": {
                    "max_abs_mean": vmetrics["max_abs_mean"],
                    "max_abs_standard_deviation_deviation_from_one": vmetrics["max_abs_std_deviation_from_one"],
                    "median_abs_mean": vmetrics["median_abs_mean"],
                    "median_abs_std_deviation_from_one": vmetrics["median_abs_std_deviation_from_one"],
                    "rows": vmetrics["rows"],
                    "columns": vmetrics["columns"],
                    "zero_variance_columns": vmetrics["zero_variance_columns"],
                },
            }
            fold_rec["matrices"][nm] = rec
            aggregate[nm]["train_max_abs_mean"].append(tmetrics["max_abs_mean"])
            aggregate[nm]["train_max_abs_std_deviation_from_one"].append(tmetrics["max_abs_std_deviation_from_one"])
            aggregate[nm]["validation_max_abs_mean"].append(vmetrics["max_abs_mean"])
            aggregate[nm]["validation_max_abs_std_deviation_from_one"].append(vmetrics["max_abs_std_deviation_from_one"])
            aggregate[nm]["validation_median_abs_mean"].append(vmetrics["median_abs_mean"])
            aggregate[nm]["validation_median_abs_std_deviation_from_one"].append(vmetrics["median_abs_std_deviation_from_one"])
            # Hard train-only assertions.
            if tmetrics["max_abs_mean"] > 1e-9:
                leakage_failures.append({"fold": list(key), "matrix": nm, "issue": "training_mean_not_zero", "value": tmetrics["max_abs_mean"]})
            if tmetrics["max_abs_std_deviation_from_one"] > 1e-9:
                leakage_failures.append({"fold": list(key), "matrix": nm, "issue": "training_std_not_one", "value": tmetrics["max_abs_std_deviation_from_one"]})
            # Validation natural distribution must not be forced to zero/one by restandardization.
            if vmetrics["max_abs_mean"] < 1e-8 and vmetrics["max_abs_std_deviation_from_one"] < 1e-8:
                leakage_failures.append({"fold": list(key), "matrix": nm, "issue": "validation_forced_to_train_moments", "value": [vmetrics["max_abs_mean"], vmetrics["max_abs_std_deviation_from_one"]]})
        if not all(train_fit_checks.values()):
            for name, ok in train_fit_checks.items():
                if not ok:
                    leakage_failures.append({"fold": list(key), "issue": name})
        if include_adversarial:
            adv = adversarial_validation_mutation_check(context, key, matrices)
            fold_rec["adversarial_validation_mutation"] = adv
            if not adv["all_checks_passed"]:
                for name, ok in adv["checks"].items():
                    if not ok:
                        leakage_failures.append({"fold": list(key), "issue": f"adversarial_{name}"})
        per_fold[f"{key[0]}:{key[1]}"] = fold_rec

    def _stats(vals: Sequence[float]) -> dict[str, float | None]:
        a = np.asarray(vals, dtype=float)
        if len(a) == 0:
            return {"mean": None, "min": None, "max": None, "median": None}
        return {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()), "median": float(np.median(a))}

    summary = {
        nm: {metric: _stats(vals) for metric, vals in rec.items()}
        for nm, rec in aggregate.items()
    }
    leakage = bool(leakage_failures)
    status = "M21_1A_BLOCKED_VALIDATION_LEAKAGE" if leakage else "PASS"
    return {
        "schema_version": "m21-1a-standardization-audit-v1",
        "date": "2026-12-27",
        "milestone": M21_1A_MILESTONE,
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": M21_1_CONFIG_SHA256,
        "experiment_fingerprint": M21_1_EXPECTED_FINGERPRINT,
        "status": status,
        "all_checks_passed": not leakage,
        "validation_leakage_detected": leakage,
        "leakage_failures": leakage_failures,
        "fold_count": len(keys_sorted),
        "scope": {
            "matrices": "X=accepted component-C transfer encoded matrix; Z=training-only standardized appended M21 categorical block; W=[X,Z]",
            "train_statistics": "fitted exclusively on outer-training rows; mean and population std ddof=0",
            "validation_statistics": "computed after transforming validation rows with frozen training-fitted scalers; expected not to be zero/one under natural distribution shift",
            "no_validation_only_restandardization": True,
            "adversarial_validation_mutation_included": bool(include_adversarial),
            "no_validation_outcome_access": True,
        },
        "definitions": {
            "training_max_abs_standardized_mean": "max over columns |mean(col)| on outer-training transformed matrix",
            "training_max_abs_standard_deviation_deviation_from_one": "max over columns |std_ddof0(col)-1| on outer-training transformed matrix",
            "validation_max_abs_mean": "max over columns |mean(col)| on clean validation transformed with training scaler",
            "validation_max_abs_standard_deviation_deviation_from_one": "max over columns |std_ddof0(col)-1| on clean validation transformed with training scaler",
            "validation_median_abs_mean": "median over columns |mean(col)| on clean validation transformed with training scaler",
            "validation_median_abs_standard_deviation_deviation_from_one": "median over columns |std_ddof0(col)-1| on clean validation transformed with training scaler",
        },
        "summary": summary,
        "by_fold": per_fold,
        "scientific_correction_note": (
            "Validation columns are NOT expected to have mean zero or standard deviation one: "
            "they are transformed with training-fitted means and standard deviations and retain "
            "natural distribution shifts. Prior narrative claiming both training and clean-validation "
            "columns had mean zero/std one within 1e-12 was mathematically incorrect and is corrected here."
        ),
        "conclusion": (
            "Training-only standardization verified; no validation leakage detected."
            if not leakage else "Validation leakage detected; M21.2 must not proceed."
        ),
    }

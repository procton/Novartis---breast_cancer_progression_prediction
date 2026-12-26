"""Residual risk correction models around the fixed K03 risk offset."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import (
    CORRECTION_CAP,
    LINEAR_LAMBDA,
    NEGATIVE_CONTROL_PERMUTATION_SEED,
    RESIDUAL_TAU,
)
from .features import M19FeatureError, ResidualFeaturePreprocessor
from .objectives import (
    M19ObjectiveError,
    ResidualObjectiveData,
    center_and_cap,
    fit_linear_residual,
    fit_xgboost_residual,
    linear_residual_objective,
    permutation_within_groups,
)


class M19ResidualError(RuntimeError):
    """Residual correction fitting or prediction failure."""


def _raw_feature_frame(
    master_frame: pd.DataFrame,
    columns: Sequence[str],
    ids: Sequence[str],
    dev_ids: Sequence[str],
) -> pd.DataFrame:
    index = {str(p): i for i, p in enumerate(dev_ids)}
    missing = [str(p) for p in ids if str(p) not in index]
    if missing:
        raise M19ResidualError("Residual feature IDs not found in aligned master frame")
    idx = [index[str(p)] for p in ids]
    cols = [str(c) for c in columns]
    sub = master_frame.iloc[idx][cols].reset_index(drop=True)
    return sub


def fit_residual_correction(
    *,
    raw_train_z: pd.DataFrame,
    feature_columns: Sequence[str],
    data: ResidualObjectiveData,
    correction: str,
    feature_set: str,
    permutation_groups: np.ndarray | None = None,
    permutation_seed: int = NEGATIVE_CONTROL_PERMUTATION_SEED,
) -> dict[str, Any]:
    """Fit one locked M19B correction model on outer-training rows only.

    ``data`` contains cross-fitted K03 offsets, event/time outcomes and the
    within-inner-fold comparable pair structure. Validation features/outcomes
    are never passed to this function.
    """
    cols = [str(c) for c in feature_columns]
    if list(raw_train_z.columns) != cols:
        raise M19ResidualError("Raw residual training feature columns mismatch")
    if len(raw_train_z) != int(data.n_patients):
        raise M19ResidualError("Raw residual training rows mismatch")
    permutation_meta: dict[str, Any] | None = None
    train_z_raw = raw_train_z.copy(deep=True)
    if correction == "xgboost_permuted":
        if permutation_groups is None or len(permutation_groups) != len(train_z_raw):
            raise M19ResidualError("Negative control requires aligned inner-fold permutation groups")
        train_z_raw, permutation_meta = permutation_within_groups(
            train_z_raw, permutation_groups, seed=permutation_seed
        )
        effective_kind = "xgboost"
    elif correction in ("linear", "xgboost"):
        effective_kind = correction
    else:
        raise M19ResidualError(f"Unknown correction kind: {correction}")

    pre = ResidualFeaturePreprocessor(raw_columns=tuple(cols))
    pre.fit(train_z_raw)
    X_train = pre.transform(train_z_raw).to_numpy(dtype=float)
    if not bool(np.isfinite(X_train).all()):
        raise M19ResidualError("Non-finite standardized residual training design")

    # Recheck pair convention: offsets and outcomes are never permuted with features.
    data.validate()

    if effective_kind == "linear":
        fit = fit_linear_residual(X_train, data, lam=LINEAR_LAMBDA)
        beta = np.asarray(fit["beta"], dtype=float)
        g_raw = np.asarray(fit["g_raw"], dtype=float)
        center_mean = float(np.mean(g_raw))
        g_capped, g_centered = center_and_cap(g_raw, center_mean=center_mean, cap=CORRECTION_CAP)
        capped_loss = float(data.loss_only(g_capped))
        reg = 0.5 * float(LINEAR_LAMBDA) * float(np.dot(beta, beta))
        train_obj_uncapped = float(fit["objective"])
        model = {
            "correction_effective": "linear",
            "correction_locked": correction,
            "feature_set": feature_set,
            "raw_columns": tuple(cols),
            "preprocessor": pre,
            "beta": beta,
            "center_mean": center_mean,
            "cap": float(CORRECTION_CAP),
            "tau": float(RESIDUAL_TAU),
            "fit_diagnostics": {
                "optimizer": fit["optimizer"],
                "objective_uncapped": train_obj_uncapped,
                "data_loss_uncapped": float(fit["data_loss"]),
                "regularization_penalty": float(fit["regularization"]),
                "gradient_max_abs": float(fit["gradient_max_abs"]),
                "initial_objective": float(fit["initial_objective"]),
                "initial_gradient_max_abs": float(fit["initial_gradient_max_abs"]),
                "capped_training_pair_loss": capped_loss,
                "uncapped_training_pair_loss": float(fit["data_loss"]),
                "beta_l2_norm": float(np.linalg.norm(beta)),
                "beta_max_abs": float(np.max(np.abs(beta))) if len(beta) else 0.0,
                "beta_nonzero_count": int(np.sum(np.abs(beta) > 1e-12)),
                "lambda": float(LINEAR_LAMBDA),
                "n_features": len(beta),
            },
            "permutation": permutation_meta,
            "preprocessor_metadata": pre.metadata(),
        }
        model["model_fingerprint"] = hashlib.sha256(
            np.asarray(beta, dtype=float).tobytes()
            + np.asarray([center_mean], dtype=float).tobytes()
            + "\n".join(pre.kept_columns).encode("utf-8")
        ).hexdigest()
        return model

    # Nonlinear custom-objective XGBoost correction.
    xfit = fit_xgboost_residual(X_train, data, num_boost_round=40)
    booster = xfit["booster"]
    g_raw = np.asarray(xfit["g_raw"], dtype=float)
    center_mean = float(np.mean(g_raw))
    g_capped, _g_centered = center_and_cap(g_raw, center_mean=center_mean, cap=CORRECTION_CAP)
    capped_loss = float(data.loss_only(g_capped))

    def predict_raw(X_query: np.ndarray) -> np.ndarray:
        import xgboost as xgb

        arr = np.asarray(X_query, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != X_train.shape[1]:
            raise M19ResidualError("XGBoost correction query feature shape mismatch")
        if not bool(np.isfinite(arr).all()):
            raise M19ResidualError("XGBoost correction query contains non-finite features")
        dq = xgb.DMatrix(arr, feature_names=[f"f{j}" for j in range(arr.shape[1])])
        out = np.asarray(
            booster.predict(dq, output_margin=True, validate_features=False), dtype=float
        ).reshape(-1)
        if len(out) != len(arr) or not bool(np.isfinite(out).all()):
            raise M19ResidualError("Non-finite raw XGBoost correction output")
        return out

    model = {
        "correction_effective": "xgboost",
        "correction_locked": correction,
        "feature_set": feature_set,
        "raw_columns": tuple(cols),
        "preprocessor": pre,
        "booster": booster,
        "predict_raw": predict_raw,
        "center_mean": center_mean,
        "cap": float(CORRECTION_CAP),
        "tau": float(RESIDUAL_TAU),
        "fit_diagnostics": {
            "xgboost_parameters": xfit["xgboost_parameters"],
            "num_boost_round": int(xfit["num_boost_round"]),
            "early_stopping_used": False,
            "base_margin_used": False,
            "initial_prediction_max_abs": float(xfit["initial_prediction_max_abs"]),
            "outer_patient_count_scale": int(xfit["outer_patient_count_scale"]),
            "train_objective_uncapped_data": float(xfit["train_objective_uncapped"]),
            "train_objective_initial_zero_correction": float(
                xfit["train_objective_initial_zero_correction"]
            ),
            "train_gradient_max_abs_uncapped": float(xfit["train_gradient_max_abs_uncapped"]),
            "initial_patient_gradient_max_abs": float(xfit["initial_patient_gradient_max_abs"]),
            "initial_patient_hessian_min_positive": float(
                xfit["initial_patient_hessian_min_positive"]
            ),
            "initial_hessian_scaled_max": float(xfit["initial_hessian_scaled_max"]),
            "capped_training_pair_loss": capped_loss,
            "warnings": list(xfit["warnings"]),
        },
        "permutation": permutation_meta,
        "preprocessor_metadata": pre.metadata(),
    }
    raw_json = booster.save_raw(raw_format="json")
    model["model_fingerprint"] = hashlib.sha256(
        bytes(raw_json)
        + np.asarray([center_mean], dtype=float).tobytes()
        + "\n".join(pre.kept_columns).encode("utf-8")
    ).hexdigest()
    return model


def predict_residual_raw(
    model: Mapping[str, Any],
    raw_query_z: pd.DataFrame,
) -> np.ndarray:
    pre: ResidualFeaturePreprocessor = model["preprocessor"]
    X = pre.transform(raw_query_z).to_numpy(dtype=float)
    if model["correction_effective"] == "linear":
        beta = np.asarray(model["beta"], dtype=float)
        raw = X @ beta
    else:
        raw = np.asarray(model["predict_raw"](X), dtype=float).reshape(-1)
    if len(raw) != len(raw_query_z) or not bool(np.isfinite(raw).all()):
        raise M19ResidualError("Non-finite or length-mismatched raw residual correction")
    return raw


def apply_residual_correction(
    model: Mapping[str, Any],
    *,
    raw_query_z: pd.DataFrame,
    k03_risk: Sequence[float] | np.ndarray,
    required_modality_available: bool,
) -> dict[str, Any]:
    """Apply fixed centering + +/-0.05 cap and add to unmodified K03 risk.

    When the entire required modality is structurally unavailable, returns an
    exact zero correction and preserves K03 predictions bit-for-bit.
    """
    k03 = np.asarray(k03_risk, dtype=float).reshape(-1)
    if len(k03) != len(raw_query_z) or not bool(np.isfinite(k03).all()):
        raise M19ResidualError("Invalid K03 baseline risk for residual application")
    n = len(k03)
    if not required_modality_available:
        zeros = np.zeros(n, dtype=float)
        final = k03.copy()
        if not np.array_equal(final, k03):
            raise M19ResidualError("Structural fallback failed exact K03 preservation")
        return {
            "correction_raw": zeros.copy(),
            "correction_centered": zeros.copy(),
            "correction_final": zeros,
            "final_risk": final,
            "center_mean": float(model["center_mean"]),
            "capped": False,
            "structural_fallback_zero_correction": True,
            "required_modality_available": False,
            "saturated_low_count": 0,
            "saturated_high_count": 0,
        }
    raw = predict_residual_raw(model, raw_query_z)
    center = float(model["center_mean"])
    cap = float(model.get("cap", CORRECTION_CAP))
    capped, centered = center_and_cap(raw, center_mean=center, cap=cap)
    final = k03 + capped
    if not bool(np.isfinite(final).all()):
        raise M19ResidualError("Non-finite final residual-corrected risk")
    return {
        "correction_raw": raw,
        "correction_centered": centered,
        "correction_final": capped,
        "final_risk": final,
        "center_mean": center,
        "cap": cap,
        "capped": bool(np.any(np.abs(centered) > cap)),
        "structural_fallback_zero_correction": False,
        "required_modality_available": True,
        "saturated_low_count": int(np.sum(centered < -cap)),
        "saturated_low_equal_count": int(np.sum(centered <= -cap)),
        "saturated_high_count": int(np.sum(centered > cap)),
        "saturated_high_equal_count": int(np.sum(centered >= cap)),
    }


def residual_feature_frame_for_ids(
    master_frame: pd.DataFrame,
    columns: Sequence[str],
    ids: Sequence[str],
    dev_ids: Sequence[str],
) -> pd.DataFrame:
    return _raw_feature_frame(master_frame, columns, ids, dev_ids)

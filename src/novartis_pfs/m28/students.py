"""M28 compact student models, cross-fitted teacher targets and panel arithmetic."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m19.features import make_compact_preprocessor
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.m27b.reference import fit_k05_p3

from .config import (
    ELIGIBLE_IDS, MATCHED_CONTROL_MAP, PANEL_IDS, STUDENT_SEED, sha256_text,
)
from .context import M28Context
from .reference import M28ReferenceError, inner_folds_for_key, predict_teacher_scenario
from .store import array_fingerprint, sorted_reference_fingerprint

PROHIBITED_INPUT_COLUMNS = {
    "USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "row_order",
    "split_membership", "file_path",
}


class M28StudentError(RuntimeError):
    """Invalid student feature contract, fit, prediction or target error."""


@dataclass
class FittedRegressionStudent:
    booster: Any
    feature_columns: tuple[str, ...]
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb
        frame = validate_student_feature_frame(X)
        if tuple(frame.columns) != self.feature_columns:
            raise M28StudentError("Student regression feature columns/order mismatch")
        dmat = xgb.DMatrix(frame.to_numpy(dtype=float), feature_names=list(frame.columns))
        vals = np.asarray(self.booster.predict(dmat), dtype=float).reshape(-1)
        if len(vals) != len(frame) or not bool(np.isfinite(vals).all()):
            raise M28StudentError("Student regression produced non-finite prediction")
        return vals


def validate_student_raw_columns(columns: Sequence[str], expected_compact: Sequence[str]) -> None:
    cols = [str(c) for c in columns]
    if cols != [str(c) for c in expected_compact]:
        raise M28StudentError("Student raw feature list differs from exact accepted compact 30 contract")
    bad = [c for c in cols if c in PROHIBITED_INPUT_COLUMNS or c.lower() in {x.lower() for x in PROHIBITED_INPUT_COLUMNS}]
    if bad:
        raise M28StudentError(f"Student input contains prohibited columns: {bad}")


def validate_student_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise M28StudentError("Student features must be a DataFrame")
    if frame.shape[1] == 0:
        raise M28StudentError("Empty student feature frame")
    cols = [str(c) for c in frame.columns]
    if len(set(cols)) != len(cols):
        raise M28StudentError("Duplicate student feature columns")
    if any(c in PROHIBITED_INPUT_COLUMNS for c in cols):
        raise M28StudentError("Prohibited identifier/routing/outcome column present in student feature matrix")
    vals = frame.to_numpy(dtype=float)
    if not bool(np.isfinite(vals).all()):
        raise M28StudentError("Non-finite values in student feature frame")
    return frame


def fit_compact_preprocessor(context: M28Context, train_ids: Sequence[str], compact_clean: pd.DataFrame) -> Any:
    train_ids = [str(p) for p in train_ids]
    dev_pos = {p: i for i, p in enumerate(context.dev_ids)}
    idx = np.asarray([dev_pos[p] for p in train_ids], dtype=int)
    train_raw = compact_clean.iloc[idx].reset_index(drop=True)
    validate_student_raw_columns(list(train_raw.columns), context.compact_columns)
    pre = make_compact_preprocessor(context.compact_blocks)
    pre.fit(train_raw)
    desc = pre.describe()
    if int(desc["raw_feature_count"]) != len(context.compact_columns):
        raise M28StudentError("Compact preprocessor raw feature count differs from locked compact 30")
    if bool(desc.get("fit_uses_validation_or_test")) is not False or bool(desc.get("contains_patient_ids_or_targets")) is not False:
        raise M28StudentError("Compact preprocessor isolation contract violation")
    return pre


def transform_compact(pre: Any, compact_raw: pd.DataFrame, *, scenario: str, expected_columns: Sequence[str]) -> pd.DataFrame:
    validate_student_raw_columns(list(compact_raw.columns), expected_columns)
    X = pre.transform(compact_raw).reset_index(drop=True)
    if scenario == "S03_input_ablation":
        X = pre.ablate_acquisition_inputs(X).reset_index(drop=True)
    X = validate_student_feature_frame(X)
    return X


def fit_supervised_compact(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    params: Mapping[str, Any],
    *,
    allowed_feature_columns: Sequence[str],
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    validate_student_feature_frame(X_train)
    if [str(c) for c in X_train.columns] != [str(c) for c in allowed_feature_columns]:
        raise M28StudentError("Supervised compact control feature columns differ from allowed compact encoded schema")
    p = dict(params)
    model = fit_xgboost_cox_model(
        X_train, targets,
        model_id="M28_CTRL_COMPACT_SUPERVISED",
        config_id="M28_CTRL_COMPACT_SUPERVISED_FIXED",
        params=p,
    )
    pred = np.asarray(model.predict(X_train), dtype=float).reshape(-1)
    if not bool(np.isfinite(pred).all()) or not bool((pred > 0.0).all()):
        raise M28StudentError("Supervised compact control training predictions invalid")
    fp = hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()
    diag = dict(model.diagnostics)
    diag["model_fingerprint"] = fp
    return model, pred, diag


def fit_pure_distillation(
    X_train: pd.DataFrame,
    y_standardized_teacher: np.ndarray,
    params: Mapping[str, Any],
    *,
    allowed_feature_columns: Sequence[str],
) -> tuple[FittedRegressionStudent, np.ndarray, dict[str, Any]]:
    import xgboost as xgb
    frame = validate_student_feature_frame(X_train)
    if [str(c) for c in frame.columns] != [str(c) for c in allowed_feature_columns]:
        raise M28StudentError("Pure student feature columns differ from allowed compact encoded schema")
    y = np.asarray(y_standardized_teacher, dtype=float).reshape(-1)
    if len(y) != len(frame) or not bool(np.isfinite(y).all()):
        raise M28StudentError("Pure distillation target length/non-finite mismatch")
    p = dict(params)
    num_round = int(p["num_boost_round"])
    xgb_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": str(p["tree_method"]),
        "device": str(p["device"]),
        "seed": int(p["seed"]),
        "nthread": int(p["nthread"]),
        "verbosity": 0,
        "max_depth": int(p["max_depth"]),
        "eta": float(p["eta"]),
        "min_child_weight": float(p["min_child_weight"]),
        "subsample": float(p["subsample"]),
        "colsample_bytree": float(p["colsample_bytree"]),
        "reg_lambda": float(p["reg_lambda"]),
        "reg_alpha": float(p["reg_alpha"]),
    }
    dmat = xgb.DMatrix(frame.to_numpy(dtype=float), label=y, feature_names=list(frame.columns))
    booster = xgb.train(xgb_params, dmat, num_boost_round=num_round, verbose_eval=False)
    fp = hashlib.sha256(bytes(booster.save_raw(raw_format="json"))).hexdigest()
    model = FittedRegressionStudent(
        booster=booster,
        feature_columns=tuple(str(c) for c in frame.columns),
        diagnostics={
            "library": "xgboost-cpu",
            "library_version": str(xgb.__version__),
            "objective": "reg:squarederror",
            "num_boost_round": num_round,
            "fixed_train_budget_no_early_stopping": True,
            "early_stopping_used": False,
            "convergence_status": "completed_fixed_rounds",
            "model_params": xgb_params,
            "model_fingerprint": fp,
            "n_rows": int(len(frame)),
            "n_features": int(frame.shape[1]),
            "target_mean": float(y.mean()),
            "target_sd_ddof0": float(y.std(ddof=0)),
        },
    )
    pred = np.asarray(model.predict(frame), dtype=float).reshape(-1)
    if not bool(np.isfinite(pred).all()):
        raise M28StudentError("Pure distillation training predictions non-finite")
    return model, pred, dict(model.diagnostics)


def fit_reference_ecdf(raw_scores: np.ndarray, label: str) -> dict[str, Any]:
    arr = np.asarray(raw_scores, dtype=float).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M28StudentError(f"Invalid {label} ECDF reference scores")
    ref = TrainingReferenceECDF.fit(arr)
    norm_train = np.asarray(ref.transform(arr), dtype=float).reshape(-1)
    return {
        "ecdf": ref,
        "reference_size": int(ref.reference_size),
        "reference_sorted_fingerprint": sorted_reference_fingerprint(ref.reference_sorted),
        "reference_raw_fingerprint_unsorted": array_fingerprint(arr),
        "reference_raw_stats": {
            "min": float(arr.min()), "max": float(arr.max()),
            "mean": float(arr.mean()), "sd_ddof0": float(arr.std(ddof=0)),
            "unique_count": int(len(np.unique(arr))),
            "median": float(np.median(arr)),
        },
        "normalized_training_stats": {
            "min": float(norm_train.min()), "max": float(norm_train.max()),
            "mean": float(norm_train.mean()), "sd_ddof0": float(norm_train.std(ddof=0)),
            "unique_count": int(len(np.unique(norm_train))),
            "tie_fraction": float(np.mean(norm_train[:, None] == norm_train[None, :])) if len(norm_train) <= 2000 else None,
            "quartiles_linear": [float(x) for x in np.quantile(norm_train, [0.25, 0.50, 0.75], method="linear")],
            "normalized_training_mean": float(norm_train.mean()),
        },
    }


def apply_ecdf(ref_info: Mapping[str, Any], raw_scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw_scores, dtype=float).reshape(-1)
    if not bool(np.isfinite(arr).all()):
        raise M28StudentError("Non-finite raw scores before ECDF transform")
    out = np.asarray(ref_info["ecdf"].transform(arr), dtype=float).reshape(-1)
    if len(out) != len(arr) or not bool(np.isfinite(out).all()):
        raise M28StudentError("ECDF transform produced invalid values")
    if bool((out < 0.0).any()) or bool((out > 1.0).any()):
        raise M28StudentError("ECDF normalized prediction outside [0,1]")
    return out


def combine_panel_predictions(
    *,
    ref_raw: np.ndarray,
    T: np.ndarray,
    S: np.ndarray,
    D: np.ndarray,
) -> dict[str, np.ndarray]:
    r = np.asarray(ref_raw, dtype=float).reshape(-1)
    t = np.asarray(T, dtype=float).reshape(-1)
    s = np.asarray(S, dtype=float).reshape(-1)
    d = np.asarray(D, dtype=float).reshape(-1)
    if not (len(r) == len(t) == len(s) == len(d)) or len(r) == 0:
        raise M28StudentError("Panel combination array length mismatch")
    for name, arr in (("ref", r), ("T", t), ("S", s), ("D", d)):
        if not bool(np.isfinite(arr).all()):
            raise M28StudentError(f"Non-finite component in panel combination: {name}")
    out = {
        "REF_K05_P3": r,
        "CTRL_COMPACT_SUPERVISED": s.copy(),
        "CTRL_CONVENTIONAL_ENSEMBLE": 0.50 * t + 0.50 * s,
        "M28_D1_PURE_DISTILLATION": d.copy(),
        "M28_D2_HYBRID_STUDENT": 0.50 * s + 0.50 * d,
        "M28_D3_TEACHER_DISTILLED": 0.50 * t + 0.50 * d,
        "M28_D4_TEACHER_HYBRID": 0.50 * t + 0.25 * s + 0.25 * d,
        "NORMALIZED_TEACHER_DIAGNOSTIC": t.copy(),
    }
    for k, arr in out.items():
        if len(arr) != len(r) or not bool(np.isfinite(arr).all()):
            raise M28StudentError(f"Invalid combined panel prediction: {k}")
    return out


def build_teacher_crossfit_targets(
    context: M28Context,
    key: tuple[int, int],
    *,
    m27b_oof_fingerprints: Mapping[tuple[int, int], str] | None = None,
) -> dict[str, Any]:
    """Fit complete teacher on each inner training fold and assemble exact outer-training OOF targets."""
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = set(meta["val_ids"])
    train_set = set(train_ids)
    outer_pos = {p: i for i, p in enumerate(train_ids)}
    inner = inner_folds_for_key(context, key)
    oof = np.full(len(train_ids), np.nan, dtype=float)
    seen = np.zeros(len(train_ids), dtype=int)
    records = []
    t0 = time.perf_counter()
    for item in inner:
        itrain = list(item["train_ids"]); ival = list(item["val_ids"])
        if not set(itrain).issubset(train_set) or not set(ival).issubset(train_set):
            raise M28ReferenceError(f"Inner partition escaped outer training at {key}")
        if set(itrain) & set(ival) or set(itrain) | set(ival) != train_set:
            raise M28ReferenceError(f"Inner partition not disjoint cover at {key}")
        if set(itrain) & val_ids or set(ival) & val_ids or set(ival) & set(context.confirm_ids):
            raise M28ReferenceError(f"Inner partition leaked outer validation/confirmation at {key}")
        ti = time.perf_counter()
        fitted_inner = fit_k05_p3(context, itrain)
        pred_val, comp = predict_teacher_scenario(fitted_inner, context, "clean", ival)
        elapsed = time.perf_counter() - ti
        if len(pred_val) != len(ival) or not bool(np.isfinite(pred_val).all()):
            raise M28ReferenceError(f"Inner teacher prediction invalid at {key}:{item['inner_fold']}")
        for pid, pred in zip(ival, pred_val):
            pos = outer_pos[pid]
            if np.isfinite(oof[pos]):
                raise M28ReferenceError(f"Duplicate inner teacher OOF assignment at {key}")
            oof[pos] = float(pred)
            seen[pos] += 1
        if set(itrain) & set(ival):
            raise M28ReferenceError("Self-target exposure detected")
        records.append({
            "inner_fold": int(item["inner_fold"]),
            "inner_seed": int(item["inner_seed"]),
            "inner_fingerprint": str(item["fingerprint"]),
            "n_inner_train": int(len(itrain)),
            "n_inner_validation": int(len(ival)),
            "inner_train_membership_sha256": sha256_text("\n".join(itrain) + "\n"),
            "inner_val_membership_sha256": sha256_text("\n".join(ival) + "\n"),
            "disjoint_inner_train_val": True,
            "disjoint_outer_validation_and_confirmation": True,
            "no_self_target_exposure": True,
            "target_mean": float(pred_val.mean()),
            "target_sd_ddof0": float(pred_val.std(ddof=0)),
            "target_min": float(pred_val.min()), "target_max": float(pred_val.max()),
            "target_fingerprint": array_fingerprint(pred_val),
            "inner_component_a_fingerprint": fitted_inner.metadata["component_a"]["model_fingerprint"],
            "inner_component_b2_fingerprint": fitted_inner.metadata["component_b2"]["model_fingerprint"],
            "inner_component_c7_coef_fingerprint": fitted_inner.metadata["component_c7"]["coefficient_fingerprint"],
            "fit_and_predict_seconds": float(elapsed),
        })
    if not bool(np.isfinite(oof).all()) or not bool((seen == 1).all()):
        raise M28ReferenceError(f"Inner teacher OOF incomplete/duplicate at {key}")
    oof_fp = array_fingerprint(oof)
    cached_fp = (m27b_oof_fingerprints or {}).get(key)
    cache_match = None if cached_fp is None else bool(cached_fp == oof_fp)
    if cached_fp is not None and not cache_match:
        raise M28ReferenceError(f"M28 inner teacher OOF fingerprint differs from M27B verified cache at {key}: {oof_fp} vs {cached_fp}")
    mean = float(oof.mean())
    sd = float(oof.std(ddof=0))
    if not (np.isfinite(mean) and np.isfinite(sd) and sd > 0.0):
        raise M28ReferenceError(f"Invalid teacher OOF target standardization at {key}")
    return {
        "fold_key": f"{key[0]}:{key[1]}",
        "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
        "train_ids": train_ids,
        "oof_raw": oof,
        "oof_fingerprint": oof_fp,
        "standardization": {
            "location_mean": mean,
            "scale_population_sd_ddof0": sd,
            "fit_scope": "outer-training inner cross-fitted teacher targets only",
            "positive_finite_scale": True,
            "target_clipping": False,
        },
        "oof_summary": {
            "n": int(len(oof)), "mean": mean, "sd_ddof0": sd,
            "min": float(oof.min()), "max": float(oof.max()),
            "q10": float(np.quantile(oof, 0.10)), "q25": float(np.quantile(oof, 0.25)),
            "q50": float(np.quantile(oof, 0.50)), "q75": float(np.quantile(oof, 0.75)),
            "q90": float(np.quantile(oof, 0.90)),
            "unique_count": int(len(np.unique(oof))),
        },
        "m27b_cached_oof_fingerprint_expected": cached_fp,
        "m27b_oof_fingerprint_match": cache_match,
        "inner_fold_records": records,
        "inner_location_scale_spread": {
            "inner_fold_target_means": [r["target_mean"] for r in records],
            "inner_fold_target_mean_min": float(min(r["target_mean"] for r in records)),
            "inner_fold_target_mean_max": float(max(r["target_mean"] for r in records)),
            "inner_fold_target_sds": [r["target_sd_ddof0"] for r in records],
            "inner_fold_target_sd_min": float(min(r["target_sd_ddof0"] for r in records)),
            "inner_fold_target_sd_max": float(max(r["target_sd_ddof0"] for r in records)),
        },
        "teacher_context_sizes": {
            "inner_training_n_range": [int(min(r["n_inner_train"] for r in records)), int(max(r["n_inner_train"] for r in records))],
            "inner_validation_n_range": [int(min(r["n_inner_validation"] for r in records)), int(max(r["n_inner_validation"] for r in records))],
            "outer_training_n": int(len(train_ids)),
            "documentation_note": "inner teacher fits use one third of outer-training patients per fold; outer teacher refitting uses complete outer-training partition for outer validation inference",
        },
        "crossfit_seconds": float(time.perf_counter() - t0),
    }


def standardize_teacher_targets(oof_raw: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    arr = np.asarray(oof_raw, dtype=float).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M28StudentError("Invalid cross-fitted teacher targets for standardization")
    mean = float(arr.mean())
    sd = float(arr.std(ddof=0))
    if not (np.isfinite(mean) and np.isfinite(sd) and sd > 0.0):
        raise M28StudentError("Non-positive or non-finite teacher target SD")
    return (arr - mean) / sd, {
        "location_mean": mean,
        "scale_population_sd_ddof0": sd,
        "no_clipping": True,
        "standardized_mean": float(((arr - mean) / sd).mean()),
        "standardized_sd_ddof0": float(((arr - mean) / sd).std(ddof=0)),
    }

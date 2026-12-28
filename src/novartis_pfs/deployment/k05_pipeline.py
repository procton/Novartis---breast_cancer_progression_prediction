"""K05 experimental three-family survival ensemble production pipeline (M23 V4_N07).

Candidate K05_ENHANCED_THREE_FAMILY_V4_N07 exactly preserves the accepted M23
V4_N07 architecture:
- A0: XGBoost survival:AFT on compact clinical_baseline + ECOG;
- B2: M22 B02_BURDEN XGBoost survival:Cox on compact features plus 8 documented
  toxicity-burden features;
- C7: M21.1 R07 projected-geometry full-pair Ridge linear ranker on
  F_SHARED_TRANSFER_V2;
- N07: final risk = (step_ECDF_A(a_raw) + step_ECDF_B(b_raw) + c7_raw) / 3.
Component C is intentionally not normalized. No clipping, second normalization,
validation/test fitting, STUDYTYPE predictor or tuning is authorized.
"""

from __future__ import annotations

import hashlib
import importlib as _importlib
import importlib.metadata as _importlib_metadata
import json
import math
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_A_PARAMS,
    K03_COMPONENT_B_PARAMS,
    K03_COMPONENT_C_PARAMS,
    K03_LOCKED_OFFSET_DAYS,
    K03PipelineError,
    SubmissionValidationError,
    _validate_numeric_predictions,
    sha256_bytes,
    sha256_file,
    sha256_text,
    validate_sample_submission_alignment,
    validate_submission_file,
    validate_submission_frame,
    write_submission_csv,
)
from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import (
    M5FeatureFactoryError,
    M5FeatureSources,
    M5InferenceSources,
    M5_MAIN_COLUMNS,
    M5_SUPPLEMENTARY_COLUMNS,
    _select_columns,
    _validate_uid_series,
    build_m5_feature_dataset,
    build_m5_inference_features,
    load_m5_feature_sources,
)
from novartis_pfs.m19.features import (
    BASE_COMPACT_COLUMNS,
    make_compact_preprocessor,
    make_transfer_preprocessor,
)
from novartis_pfs.m21.categorical import (
    FIELD_NAMES,
    RareCategoricalEncoder,
    build_categorical_field_frame,
)
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21_1.math_core import build_projection_transform, fingerprint_array
from novartis_pfs.m22.config import B02
from novartis_pfs.m22.features import assemble_candidate_raw, make_m22_preprocessor
from novartis_pfs.m22.toxicity import (
    ToxicityRepresentationFactory,
    feature_name_burden,
    parse_toxicity_raw_main,
)
from novartis_pfs.modeling.m6_models import (
    fit_pairwise_ranking_linear,
    fit_xgboost_aft_model,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.types import PatientAlignment, StudyMetadata, SurvivalTargets

K05_CONFIG_SCHEMA = "k05-experimental-calibration-config-v1"
K05_CONFIG_VERSION = "1"
K05_PIPELINE_VERSION = "k05-experimental-calibration-pipeline-v1"
K05_MILESTONE = "M25A/M25B"
K05_STARTING_CHECKPOINT = "a78784740e5b55786fe879f0346c4324b0296b56"
K05_CANDIDATE_ID = "K05_ENHANCED_THREE_FAMILY_V4_N07"
K05_ENSEMBLE_ID = "K05_ENHANCED_THREE_FAMILY_V4_N07"
K05_COMPONENT_ORDER = (
    "component_a_aft_ecog",
    "component_b_xgbcox_burden_ecog",
    "component_c_projected_pairwise_rank",
)
K05_COMPONENT_M23_IDS = ("A0", "B2", "C7")
K05_DEFAULT_COMPETITION_DATA_ROOT = "/kaggle/input/competitions/novartis-breastcancer"
K05_DEFAULT_SUBMISSION_PATH = "/kaggle/working/submission.csv"
K05_MAX_NOTEBOOK_SIZE_BYTES = 900000
K05_PREFERRED_NOTEBOOK_SIZE_BYTES = 750000
K05_KAGGLE_INSTALL_DEPENDENCIES: tuple[str, ...] = ()
K05_REQUIRED_RUNTIME_MODULES: tuple[str, ...] = ("numpy", "pandas", "scipy", "xgboost")
K05_TOXICITY_ZERO_SUPPORT_COLUMNS: tuple[str, ...] = ("SAEHLG_10", "SAEHLG_29", "SAEHLG_37")
K05_TOXICITY_REQUIRED_COLUMNS: tuple[str, ...] = ('CTCCOUNT', 'SAECOUNT', 'CTCSOC_1', 'CTCSOC_2', 'CTCSOC_3', 'CTCSOC_4', 'CTCSOC_5', 'CTCSOC_6', 'CTCSOC_7', 'CTCSOC_8', 'CTCSOC_9', 'CTCSOC_10', 'CTCSOC_11', 'CTCSOC_12', 'CTCSOC_13', 'CTCSOC_14', 'CTCSOC_15', 'CTCSOC_16', 'CTCSOC_17', 'CTCHLG_1', 'CTCHLG_2', 'CTCHLG_3', 'CTCHLG_4', 'CTCHLG_5', 'CTCHLG_6', 'CTCHLG_7', 'CTCHLG_8', 'CTCHLG_9', 'CTCHLG_10', 'CTCHLG_11', 'CTCHLG_12', 'CTCHLG_13', 'CTCHLG_14', 'CTCHLG_15', 'CTCHLG_16', 'CTCHLG_17', 'CTCHLG_18', 'CTCHLG_19', 'CTCHLG_20', 'CTCHLG_21', 'CTCHLG_22', 'CTCHLG_23', 'CTCHLG_24', 'CTCHLG_25', 'SAESOC_1', 'SAESOC_2', 'SAESOC_3', 'SAESOC_4', 'SAESOC_5', 'SAESOC_6', 'SAESOC_7', 'SAESOC_8', 'SAESOC_9', 'SAESOC_10', 'SAESOC_11', 'SAESOC_12', 'SAESOC_13', 'SAESOC_14', 'SAESOC_15', 'SAESOC_16', 'SAESOC_17', 'SAEHLG_1', 'SAEHLG_2', 'SAEHLG_3', 'SAEHLG_4', 'SAEHLG_5', 'SAEHLG_6', 'SAEHLG_7', 'SAEHLG_8', 'SAEHLG_9', 'SAEHLG_10', 'SAEHLG_11', 'SAEHLG_12', 'SAEHLG_14', 'SAEHLG_15', 'SAEHLG_16', 'SAEHLG_17', 'SAEHLG_18', 'SAEHLG_19', 'SAEHLG_20', 'SAEHLG_21', 'SAEHLG_23', 'SAEHLG_24', 'SAEHLG_25', 'SAEHLG_26', 'SAEHLG_27', 'SAEHLG_28', 'SAEHLG_29', 'SAEHLG_30', 'SAEHLG_31', 'SAEHLG_32', 'SAEHLG_33', 'SAEHLG_34', 'SAEHLG_35', 'SAEHLG_36', 'SAEHLG_37', 'SAEHLG_38', 'SAEHLG_39', 'SAEHLG_40', 'SAEHLG_41')
K05_REQUIRED_NATIVE_IMPORT_CHECKS = (
    "numpy.char",
    "numpy.linalg.svd",
    "numpy.linalg.pinv",
    "scipy.linalg.cholesky",
    "scipy.optimize.minimize",
    "scipy.special.expit",
    "xgboost.DMatrix",
    "xgboost.train",
    "xgboost survival:cox",
    "xgboost survival:aft",
)
K05_RUNTIME_PROFILE_REGISTRY_PATH = "configs/kaggle_native_runtime_profile_registry.json"
K05_RUNTIME_PROFILE_REGISTRY_FILE_SHA256 = "965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049"
K05_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256 = "c2286280e5193200c826cc47aa3c516c5e54ce43e4557568ac98861285da49eb"
K05_SUBMISSION_COLUMNS = ("USUBJID", "prediction")
K05_TRAINING_TOTAL_PATIENTS = 1146
K05_TRAINING_EVENTS = 606
K05_TRAINING_CENSORED = 540
K05_TRAINING_STUDY_TYPE = "2"
K05_MIN_PROGRESSDAY_GT_DAYS = 99.0
K05_TRAINING_MEMBERSHIP_SHA256 = "628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f"
K05_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS = 172
K05_DEV_PATIENTS = 974
K05_DEV_MEMBERSHIP_SHA256 = "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122"
K05_RANK_ABS_TOL = 1e-10
K05_RANK_REL_TOL = 1e-10
K05_RARE_SUPPORT_MIN = 20
K05_PROJECTION_NEAR_THRESHOLDS = (0.95, 0.999, 0.9999)
K05_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE = 0.002
K05_CROSS_TOLERANCE_SPEARMAN_MIN = 0.999
K05_SAME_RUNTIME_TOLERANCE = 1e-12
K05_SCIENTIFIC_DEFINITION_SHA256 = "81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541"
K05_NOTEBOOK_PATH = "notebooks/k05_enhanced_three_family_ensemble.ipynb"
K05_RUNTIME_FAILURE_ACTION = (
    "Stop immediately, leave Kaggle Install dependencies completely empty, do not "
    "install, replace, upgrade or downgrade any native package, use only a K05 "
    "verified native runtime profile, and request Architect review."
)
K05_TRAINING_FILE_SHA256: dict[str, str] = {
    "train.csv": "8fce58d206ac941ffbcfe4f69ad238b66d10d3f4fc79c36039fd457dbf98ef56",
    "train/ECG.csv": "0193c52418ffa381ff161a1ee263689386eb038ccccdf65a2ce09852b1342772",
    "train/ECOG.csv": "a20716377bd8ae813aaa6369cc09aa7032bf793400220699e6952c9a9106642e",
    "train/QS1.csv": "789b95703a738f657231423540a9542b68e79a0b94b74db8663118aceeca083f",
    "train/QS2.csv": "d2b7b70f413250ce87d7ea21839b1219839b3b7a0777ac28747634559c39a274",
    "train/PriorMED.csv": "425d19dcfef6ef94d63499460e4730479c611e77a4a20db5759b04f06b19022d",
    "train/PriorRAD.csv": "3da4a3c61bcd38ab2fa4cebeef14728ac3642e27e0dcf5573a5abe53892a4746",
    "train/PriorSUR.csv": "18cb2bd4e233d0ffe4e315cb0593536d5c65b86c5723374e50e9d20aea20e50b",
    "train/VS.csv": "6ac931bf1a38c4134df9349fee93f1d74fb75200600a3037aa03b05702924613",
}
K05_BURDEN_COLUMNS = tuple(feature_name_burden())
K05_BURDEN_RAW_COLUMNS = tuple(BASE_COMPACT_COLUMNS) + K05_BURDEN_COLUMNS
K05_PROHIBITED_FEATURE_TOKENS = (
    "USUBJID",
    "STUDYTYPE",
    "PROGRESS",
    "PROGRESSDAY",
    "qrsinterv",
    "printerv",
    "qrs_",
    "pr_",
)


class K05PipelineError(K03PipelineError):
    """Invalid K05 configuration, input, fit, temporal or inference state."""


class K05TemporalIntegrityError(K05PipelineError):
    """Explicit future/invalid timing detected in a production feature path."""


class K05RuntimeProfileError(K05PipelineError):
    """Actual native runtime does not match a K05-verified profile."""


@dataclass
class K05ComponentArtifact:
    component_id: str
    m23_component_id: str
    family: str
    model_kind: str
    raw_feature_columns: tuple[str, ...]
    encoded_feature_columns: tuple[str, ...] | None
    preprocessor: Any
    extra_transform: Any
    model: Any
    model_params: dict[str, Any]
    diagnostics: dict[str, Any]
    model_fingerprint: str
    training_raw_predictions: np.ndarray
    normalizer: TrainingReferenceECDF | None
    normalization_mode: str
    training_reference_sorted: np.ndarray | None
    training_reference_fingerprint: str | None
    projection_B: np.ndarray | None = None
    projection_stats: dict[str, Any] | None = None
    projection_fingerprint: str | None = None
    coefficient_names: tuple[str, ...] | None = None
    coefficient_array: np.ndarray | None = None
    coefficient_fingerprint: str | None = None
    feature_manifest: dict[str, Any] = field(default_factory=dict)


@dataclass
class K05TrainingArtifact:
    config: dict[str, Any]
    training_ids: tuple[str, ...]
    training_membership_sha256: str
    training_target_counts: dict[str, int]
    training_study_type_counts: dict[str, int]
    training_file_hashes_verified: bool
    training_file_sha256: dict[str, str]
    components: dict[str, K05ComponentArtifact]
    temporal_audit: dict[str, Any]
    full_data_fit: bool = True
    fit_diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class K05InferenceResult:
    submission: pd.DataFrame
    original_order_ids: tuple[str, ...]
    component_raw_predictions: dict[str, np.ndarray]
    component_normalized_or_n07_scores: dict[str, np.ndarray]
    ensemble_predictions: np.ndarray
    validation_summary: dict[str, Any]
    component_inference_diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class K05RunResult:
    training: K05TrainingArtifact
    inference: K05InferenceResult
    submission_path: str | None
    submission_summary: dict[str, Any]
    sample_submission_summary: dict[str, Any]


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def k05_scientific_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": config.get("candidate_id"),
        "ensemble_id": config.get("ensemble_id"),
        "component_order": list(config.get("component_order", [])),
        "components": config.get("components", {}),
        "preprocessing": config.get("preprocessing", {}),
        "normalization": config.get("normalization", {}),
        "temporal_policy": config.get("temporal_policy", {}),
    }


def k05_scientific_definition_sha256(config: Mapping[str, Any]) -> str:
    return sha256_text(_canonical_json(k05_scientific_payload(config)))


def _text_series(series: pd.Series) -> pd.Series:
    obj = series.astype(object)
    return obj.where(obj.notna(), "").astype(str).str.strip()


def _validate_day_column(series: pd.Series, column: str, *, context: str, allow_blank: bool, reject_gt: float = 99.0) -> dict[str, Any]:
    txt = _text_series(series)
    num = pd.to_numeric(txt, errors="coerce")
    bad_text = bool(((txt != "") & num.isna()).any())
    if bad_text:
        raise K05TemporalIntegrityError(f"{context}: {column} contains non-numeric nonblank values")
    blank_count = int((txt == "").sum())
    if not allow_blank and blank_count > 0:
        raise K05TemporalIntegrityError(f"{context}: {column} contains blank required timestamps ({blank_count} rows)")
    nonfinite = bool((~np.isfinite(num.to_numpy(dtype=float)) & (txt != "").to_numpy()).any())
    if nonfinite:
        raise K05TemporalIntegrityError(f"{context}: {column} contains non-finite timestamps")
    if reject_gt is None:
        gt_count = 0
    else:
        gt_mask = num > float(reject_gt)
        gt_count = int(gt_mask.sum())
        if gt_count > 0:
            raise K05TemporalIntegrityError(
                f"{context}: {column} >{float(reject_gt):g} rejected before feature construction ({gt_count} rows)"
            )
    return {
        "column": column,
        "rows": int(len(series)),
        "blank_rows": blank_count,
        "gt_99_rejected_rows": gt_count,
        "min_day": float(num.min()) if num.notna().any() else None,
        "max_day": float(num.max()) if num.notna().any() else None,
    }


def validate_k05_temporal_sources(sources: M5FeatureSources | M5InferenceSources) -> dict[str, Any]:
    """Defensive Day-99 / explicit-future validation before feature construction.

    Validation never mutates or filters valid accepted inputs. Explicit future
    values fail closed; unknown historical timing and blank prior end dates are
    preserved with accepted historical semantics.
    """

    main = sources.main_source
    supp = sources.supplementary_sources
    if "STAGEINITDAY" not in main.columns:
        raise K05TemporalIntegrityError("main table missing STAGEINITDAY for temporal validation")
    stage = _validate_day_column(main["STAGEINITDAY"], "STAGEINITDAY", context="main", allow_blank=True, reject_gt=99.0)
    prior_specs = {
        "PriorMED": ("PTMEDSTARTDAY", "PTMEDENDDAY"),
        "PriorRAD": ("RADIOSTARTDAY", "RADIOENDDAY"),
        "PriorSUR": ("SURGERYDAY", None),
    }
    prior_summary = {}
    for table, (sc, ec) in prior_specs.items():
        frame = supp.get(table)
        if frame is None:
            raise K05TemporalIntegrityError(f"missing supplementary table for temporal validation: {table}")
        required = [sc] + ([ec] if ec is not None else [])
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise K05TemporalIntegrityError(f"{table} missing temporal columns: {missing}")
        start = _validate_day_column(frame[sc], sc, context=table, allow_blank=True, reject_gt=99.0)
        end = _validate_day_column(frame[ec], ec, context=table, allow_blank=True, reject_gt=None) if ec is not None else None
        prior_summary[table] = {
            "rows": int(len(frame)),
            "start_column": sc,
            "start_blank_rows": int(start["blank_rows"]),
            "explicit_future_start_rejected_rows": int(start["gt_99_rejected_rows"]),
            "end_column": ec,
            "end_blank_rows": int(end["blank_rows"]) if end else None,
            "end_known_ongoing_gt_99_rows": int(((pd.to_numeric(_text_series(frame[ec]), errors="coerce") > 99.0) & (_text_series(frame[ec]) != "")).sum()) if ec is not None else None,
            "unknown_timing_retained_accepted_historical_semantics": True,
        }
    longitudinal = {}
    for table, cols in LONGITUDINAL_COLUMNS.items():
        frame = supp.get(table)
        if frame is None:
            raise K05TemporalIntegrityError(f"missing longitudinal table for temporal validation: {table}")
        if len(frame) == 0:
            longitudinal[table] = {"rows": 0, "day_column": cols[1], "blank_rows": 0, "gt_99_rejected_rows": 0}
            continue
        day_col = cols[1]
        if day_col not in frame.columns:
            raise K05TemporalIntegrityError(f"{table} missing day column {day_col}")
        longitudinal[table] = _validate_day_column(frame[day_col], day_col, context=table, allow_blank=False, reject_gt=99.0)
    return {
        "status": "PASS",
        "policy_id": "k05_defensive_temporal_validation_v1",
        "stageinitday": stage,
        "prior_tables": prior_summary,
        "longitudinal_tables": longitudinal,
        "explicit_future_information_rejected": True,
        "day_99_included": True,
        "day_100_plus_rejected": True,
        "unknown_prior_timing_retained": True,
        "no_silent_feature_removal": True,
        "source_main_row_count": int(len(main)),
    }


def _verify_k05_training_file_integrity(data_root: str | Path, config: Mapping[str, Any]) -> dict[str, str]:
    root = Path(data_root)
    hashes: dict[str, str] = {}
    expected = config["training_population"]["training_data_integrity_sha256"]
    for rel, expected_sha in sorted(expected.items()):
        path = root / rel
        if not path.is_file():
            raise K05PipelineError(f"K05 training file missing: {rel}")
        actual = sha256_file(path)
        if actual != expected_sha:
            raise K05PipelineError(f"K05 training file integrity SHA-256 mismatch: {rel}")
        hashes[str(rel)] = actual
    return hashes


def _validate_feature_columns(columns: Sequence[str], expected: Sequence[str], label: str) -> None:
    actual_list = [str(c) for c in columns]
    expected_list = [str(c) for c in expected]
    if actual_list != expected_list:
        raise K05PipelineError(f"K05 {label} raw feature columns/order mismatch")
    if len(set(actual_list)) != len(actual_list):
        raise K05PipelineError(f"K05 {label} raw feature columns contain duplicates")
    for col in actual_list:
        low = col.lower()
        if col in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY") or "qrsinterv" in low or "printerv" in low:
            raise K05PipelineError(f"K05 prohibited feature detected: {col}")


def _array_fingerprint(arr: Any) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    if not bool(np.isfinite(a).all()):
        raise K05PipelineError("Cannot fingerprint non-finite array")
    return hashlib.sha256(a.tobytes()).hexdigest()


def _sorted_reference_fingerprint(arr: Any) -> str:
    return _array_fingerprint(np.sort(np.asarray(arr, dtype=np.float64)))


def _xgb_model_fingerprint(model: Any) -> str:
    try:
        raw = bytes(model.booster.save_raw(raw_format="json"))
    except Exception as exc:
        raise K05PipelineError(f"Could not serialize XGBoost model fingerprint: {type(exc).__name__}") from exc
    return hashlib.sha256(raw).hexdigest()


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if len(a) == 0 or not bool(np.isfinite(a).all()):
        raise K05PipelineError("Invalid array for K05 statistics")
    q = [float(x) for x in np.quantile(a, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], method="linear")]
    return {
        "n": int(len(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "std_ddof0": float(np.std(a, ddof=0)),
        "median": float(np.median(a)),
        "iqr": float(np.quantile(a, 0.75, method="linear") - np.quantile(a, 0.25, method="linear")),
        "quantiles_01_05_25_50_75_95_99": q,
        "unique_count": int(len(np.unique(a))),
        "exact_tie_pair_count": int(sum(int(c) * (int(c) - 1) // 2 for c in np.unique(a, return_counts=True)[1])),
        "negative_fraction": float(np.mean(a < 0.0)),
        "greater_than_one_fraction": float(np.mean(a > 1.0)),
    }


def _k05_matrix_fingerprint(frame: Any) -> dict[str, Any]:
    arr = np.asarray(frame.to_numpy(dtype=np.float64) if hasattr(frame, "to_numpy") else frame, dtype=np.float64)
    if arr.ndim != 2:
        raise K05PipelineError("K05 matrix fingerprint expects 2-D input")
    cols = [str(c) for c in getattr(frame, "columns", range(arr.shape[1]))]
    isna = np.isnan(arr)
    safe = np.nan_to_num(arr, nan=-9.87654321e307, posinf=0.0, neginf=0.0).astype("<f8", copy=False)
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "feature_names_sha256": sha256_text("\n".join(cols) + "\n"),
        "missing_cell_count": int(isna.sum()),
        "missing_mask_sha256": hashlib.sha256(np.ascontiguousarray(isna.astype(np.uint8)).tobytes()).hexdigest(),
        "values_sha256": hashlib.sha256(np.ascontiguousarray(safe).tobytes()).hexdigest(),
    }


def _k05_preprocessor_fingerprint(pre: Any) -> str:
    desc = pre.describe()
    return sha256_text(_canonical_json({
        "encoded_feature_names": desc["encoded_feature_names"],
        "raw_features_dropped": desc["raw_features_dropped"],
        "encoded_columns_dropped": desc["encoded_columns_dropped"],
        "missing_indicator_by_raw_feature": desc["missing_indicator_by_raw_feature"],
        "categorical_raw_features_encoded": desc["categorical_raw_features_encoded"],
    }))


def _k05_rare_encoder_fingerprint(enc: Any) -> str:
    return sha256_text(_canonical_json({
        "categories_by_field": enc.categories_by_field,
        "support_counts_by_field": enc.support_counts_by_field,
        "rare_support_counts_by_field": enc.rare_support_counts_by_field,
        "probabilities_by_field": enc.probabilities_by_field,
    }))


def _k05_scaler_fingerprint(scaler: Any) -> str:
    return sha256_text(_canonical_json(scaler.state_dict()))


def _k05_compact_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def k05_validate_runtime_profile_registry(registry: Mapping[str, Any]) -> None:
    if not isinstance(registry, Mapping):
        raise K05RuntimeProfileError("K05 runtime profile registry must be an object")
    canonical_sha = sha256_bytes(_k05_compact_json(registry).encode("utf-8"))
    if canonical_sha != K05_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256:
        raise K05RuntimeProfileError("K05 runtime profile registry canonical hash mismatch")
    if registry.get("schema_version") != "kaggle-native-runtime-profile-registry-v1":
        raise K05RuntimeProfileError("K05 runtime profile registry schema mismatch")
    if registry.get("registry_version") != "1" or registry.get("native_runtime_policy") != "kaggle_native_runtime_first":
        raise K05RuntimeProfileError("K05 runtime profile registry version/policy mismatch")
    profiles = registry.get("profiles")
    expected_ids = [
        "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
    ]
    if not isinstance(profiles, list) or [p.get("profile_id") for p in profiles if isinstance(p, Mapping)] != expected_ids:
        raise K05RuntimeProfileError("K05 runtime profile registry profile ids mismatch")
    for profile in profiles:
        if profile.get("status") != "independently_validated" or profile.get("python_requirement") != ">=3.13,<3.14":
            raise K05RuntimeProfileError("K05 runtime profile validation/python contract mismatch")
        if profile.get("kaggle_install_dependencies") not in (None, []):
            raise K05RuntimeProfileError("K05 runtime profile Kaggle Install dependencies must be empty")
        if list(profile.get("xgboost_accepted_distribution_names", [])) != ["xgboost", "xgboost-cpu"]:
            raise K05RuntimeProfileError("K05 runtime profile XGBoost distribution contract mismatch")


def k05_inspect_native_environment() -> dict[str, Any]:
    loaded = {}
    for name in K05_REQUIRED_RUNTIME_MODULES:
        try:
            loaded[name] = _importlib.import_module(name)
        except Exception as exc:
            raise K05RuntimeProfileError(f"Required native module {name} could not be imported: {type(exc).__name__}: {exc}. {K05_RUNTIME_FAILURE_ACTION}") from exc
    versions = {}
    available = {}
    for name in ("numpy", "pandas", "scipy", "xgboost", "xgboost-cpu"):
        try:
            versions[name] = str(_importlib_metadata.version(name))
            available[name] = True
        except _importlib_metadata.PackageNotFoundError:
            available[name] = False
    candidates = [name for name in ("xgboost", "xgboost-cpu") if available.get(name)]
    return {
        "python_version": platform.python_version(),
        "python_minor_series": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_executable": sys.executable,
        "distribution_available": available,
        "distribution_versions": versions,
        "imported_module_versions": {
            "numpy": str(loaded["numpy"].__version__),
            "pandas": str(loaded["pandas"].__version__),
            "scipy": str(loaded["scipy"].__version__),
            "xgboost": str(loaded["xgboost"].__version__),
        },
        "module_paths": {
            "numpy": str(Path(loaded["numpy"].__file__).resolve()),
            "pandas": str(Path(loaded["pandas"].__file__).resolve()),
            "scipy": str(Path(loaded["scipy"].__file__).resolve()),
            "xgboost": str(Path(loaded["xgboost"].__file__).resolve()),
        },
        "xgboost_distribution_candidates_checked": ["xgboost", "xgboost-cpu"],
        "xgboost_distribution_candidates_present": candidates,
        "xgboost_distribution_name": candidates[0] if len(candidates) == 1 else None,
        "xgboost_distribution_version": versions.get(candidates[0]) if len(candidates) == 1 else None,
        "kaggle_install_dependencies_required": [],
    }


def k05_identify_runtime_profile(registry: Mapping[str, Any]) -> tuple[dict[str, Any], Mapping[str, Any]]:
    k05_validate_runtime_profile_registry(registry)
    env = k05_inspect_native_environment()
    if env["python_minor_series"] != "3.13":
        raise K05RuntimeProfileError("Unsupported Python minor series; " + K05_RUNTIME_FAILURE_ACTION)
    if len(env["xgboost_distribution_candidates_present"]) != 1:
        raise K05RuntimeProfileError("Exactly one compatible XGBoost distribution is required; " + K05_RUNTIME_FAILURE_ACTION)
    matching = []
    for profile in registry["profiles"]:
        ok = True
        for name, expected in profile["expected_distribution_versions"].items():
            if env["distribution_available"].get(name) is not True or env["distribution_versions"].get(name) != expected:
                ok = False
        for name, expected in profile["expected_module_versions"].items():
            if env["imported_module_versions"].get(name) != expected:
                ok = False
        xname = env["xgboost_distribution_candidates_present"][0]
        if xname not in profile["xgboost_accepted_distribution_names"] or env["distribution_versions"].get(xname) != profile["xgboost_expected_version"]:
            ok = False
        if ok:
            matching.append(profile)
    if len(matching) != 1:
        observed = f"python={env['python_version']}, distributions={env['distribution_versions']}, modules={env['imported_module_versions']}, xgb_candidates={env['xgboost_distribution_candidates_present']}"
        raise K05RuntimeProfileError(f"No unique validated native runtime profile matches observed runtime ({observed}); {K05_RUNTIME_FAILURE_ACTION}")
    return env, matching[0]


def k05_native_api_probe() -> dict[str, Any]:
    import numpy as np
    import numpy.char as np_char
    import scipy.linalg as scipy_linalg
    import scipy.optimize as scipy_optimize
    import scipy.special as scipy_special
    import xgboost as xgb
    checks = {}
    char_vals = np.asarray(np_char.str_len(np.asarray(["abc", "de"])), dtype=int)
    checks["numpy.char"] = bool(np.array_equal(char_vals, np.asarray([3, 2])))
    matrix = np.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=float)
    svd_u, svd_s, svd_vt = np.linalg.svd(matrix)
    svd_recon = float(np.max(np.abs(svd_u @ np.diag(svd_s) @ svd_vt - matrix)))
    checks["numpy.linalg.svd"] = bool(np.isfinite(svd_s).all() and svd_recon <= 1e-12)
    pinv = np.linalg.pinv(matrix)
    checks["numpy.linalg.pinv"] = bool(np.isfinite(pinv).all() and float(np.max(np.abs(pinv @ matrix @ pinv - pinv))) <= 1e-12)
    chol = np.asarray(scipy_linalg.cholesky(matrix, lower=True), dtype=float)
    checks["scipy.linalg.cholesky"] = bool(np.isfinite(chol).all() and float(np.max(np.abs(chol @ chol.T - matrix))) <= 1e-12)
    opt = scipy_optimize.minimize(lambda x: float((x[0] - 1.0) ** 2 + (x[1] + 2.0) ** 2), np.asarray([0.0, 0.0]), method="BFGS")
    checks["scipy.optimize.minimize"] = bool(opt.success and np.isfinite(opt.x).all() and float(np.max(np.abs(opt.x - np.asarray([1.0, -2.0])))) <= 1e-4)
    expit_vals = np.asarray(scipy_special.expit(np.asarray([-1.0, 0.0, 1.0])), dtype=float)
    checks["scipy.special.expit"] = bool(np.isfinite(expit_vals).all() and float(np.max(np.abs(expit_vals - np.asarray([0.2689414213699951, 0.5, 0.7310585786300049])))) <= 1e-12)
    X = np.asarray([[i * 0.1, (i % 5) * 0.2, (i % 7) * 0.05] for i in range(24)], dtype=float)
    times = np.asarray([100.0 + 12.0 * i for i in range(24)], dtype=float)
    events = np.asarray([1 if i % 2 == 0 else 0 for i in range(24)], dtype=int)
    params = {"objective": "survival:cox", "eval_metric": "cox-nloglik", "tree_method": "hist", "device": "cpu", "seed": 0, "nthread": 1, "verbosity": 0, "max_depth": 2, "eta": 0.1, "min_child_weight": 1.0, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0}
    dcox = xgb.DMatrix(X, label=np.where(events == 1, times, -times), feature_names=["f1", "f2", "f3"])
    cox = xgb.train(params, dcox, num_boost_round=2, verbose_eval=False)
    cox_pred = np.asarray(cox.predict(xgb.DMatrix(X, feature_names=["f1", "f2", "f3"])), dtype=float).reshape(-1)
    checks["xgboost survival:cox"] = bool(np.isfinite(cox_pred).all())
    daft = xgb.DMatrix(X, feature_names=["f1", "f2", "f3"])
    daft.set_float_info("label_lower_bound", times)
    daft.set_float_info("label_upper_bound", np.where(events == 1, times, np.inf))
    p_aft = dict(params); p_aft.update({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.0})
    aft = xgb.train(p_aft, daft, num_boost_round=2, verbose_eval=False)
    aft_pred = np.asarray(aft.predict(xgb.DMatrix(X, feature_names=["f1", "f2", "f3"])), dtype=float).reshape(-1)
    checks["xgboost survival:aft"] = bool(np.isfinite(aft_pred).all())
    checks["xgboost.DMatrix"] = bool(callable(getattr(xgb, "DMatrix", None)))
    checks["xgboost.train"] = bool(callable(getattr(xgb, "train", None)))
    backend = []
    for booster in (cox, aft):
        parsed = json.loads(booster.save_config())
        device = str(parsed["learner"]["generic_param"].get("device", ""))
        tm = str(parsed["learner"]["gradient_booster"]["gbtree_train_param"].get("tree_method", ""))
        if device != "cpu" or tm != "hist":
            raise K05RuntimeProfileError(f"XGBoost CPU backend mismatch device={device!r} tree_method={tm!r}; {K05_RUNTIME_FAILURE_ACTION}")
        backend.append({"device": device, "tree_method": tm})
    if not all(checks.values()):
        failed = sorted(k for k, v in checks.items() if not v)
        raise K05RuntimeProfileError("Required native API checks failed: " + ", ".join(failed) + "; " + K05_RUNTIME_FAILURE_ACTION)
    return {
        "required_apis_present": True,
        "api_checks": {k: {"passes": bool(v)} for k, v in checks.items()},
        "all_required_api_checks_passed": True,
        "predictions_finite": bool(np.isfinite(cox_pred).all() and np.isfinite(aft_pred).all()),
        "cpu_execution_verified": True,
        "booster_config_device": "cpu",
        "booster_config_tree_method": "hist",
        "gpu_used": False,
        "optional_research_dependency_imports": [],
    }


def verify_k05_native_runtime(config: Mapping[str, Any]) -> dict[str, Any]:
    registry = config["deployment"]["runtime_profile_registry"]
    k05_validate_runtime_profile_registry(registry)
    env, profile = k05_identify_runtime_profile(registry)
    probe = k05_native_api_probe()
    return {
        "status": "PASS",
        "runtime_profile_id": profile["profile_id"],
        "runtime_profile_version": profile["profile_version"],
        "runtime_profile_registry_path": config["deployment"]["runtime_profile_registry_path"],
        "runtime_profile_registry_file_sha256": config["deployment"]["runtime_profile_registry_file_sha256"],
        "runtime_profile_registry_canonical_sha256": config["deployment"]["runtime_profile_registry_canonical_sha256"],
        "accepted_profile_ids": [p["profile_id"] for p in registry["profiles"]],
        "matched_profile_count": 1,
        "native_runtime_policy": registry["native_runtime_policy"],
        "python_version": env["python_version"],
        "python_minor_series": env["python_minor_series"],
        "distribution_available": env["distribution_available"],
        "distribution_versions": env["distribution_versions"],
        "imported_module_versions": env["imported_module_versions"],
        "module_paths": env["module_paths"],
        "xgboost_distribution_name": env["xgboost_distribution_name"],
        "xgboost_distribution_version": env["xgboost_distribution_version"],
        "backend_probe": probe,
        "failure_action": K05_RUNTIME_FAILURE_ACTION,
        "automatic_profile_identification": True,
        "kaggle_install_dependencies_required": [],
    }


def load_k05_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_bytes(_canonical_json(config).encode("utf-8"))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise K05PipelineError(f"K05 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise K05PipelineError("K05 configuration is not valid UTF-8 JSON") from exc
    for key, expected in (
        ("schema_version", K05_CONFIG_SCHEMA),
        ("config_version", K05_CONFIG_VERSION),
        ("milestone", K05_MILESTONE),
        ("starting_checkpoint", K05_STARTING_CHECKPOINT),
        ("candidate_id", K05_CANDIDATE_ID),
        ("ensemble_id", K05_ENSEMBLE_ID),
    ):
        if config.get(key) != expected:
            raise K05PipelineError(f"K05 configuration {key} mismatch: {config.get(key)!r} != {expected!r}")
    for key in ("authorization", "accepted_source_references", "component_order", "components", "preprocessing", "normalization", "temporal_policy", "training_population", "development_reference_contract", "deployment", "allowed_training_dependent_changes", "prohibited_modifications", "scientific_definition_sha256", "expected_deliverables"):
        if key not in config:
            raise K05PipelineError(f"K05 configuration missing key: {key}")
    auth = config["authorization"]
    for key in (
        "local_implementation_authorized",
        "full_data_training_1146_authorized",
        "deterministic_refit_authorized",
        "notebook_generation_authorized",
        "local_notebook_parity_authorized",
        "commit_and_push_authorized",
        "experimental_calibration_only",
        "no_automatic_promotion",
        "no_automatic_kaggle_execution",
        "no_automatic_kaggle_submission",
        "no_leaderboard_probing",
        "no_confirmation_rescoring",
        "no_full_1146_model_selection",
    ):
        if auth.get(key) is not True:
            raise K05PipelineError(f"K05 authorization guard must be true: {key}")
    for key in ("no_new_scientific_model_selection", "no_hyperparameter_or_blend_weight_optimization", "no_production_studytpe_routing", "no_external_data_acquisition", "no_runtime_install", "no_gpu_required"):
        if auth.get(key) is not True:
            raise K05PipelineError(f"K05 authorization guard must be true: {key}")
    if tuple(config["component_order"]) != K05_COMPONENT_ORDER:
        raise K05PipelineError("K05 component order mismatch")
    comps = config["components"]
    if set(comps) != set(K05_COMPONENT_ORDER):
        raise K05PipelineError("K05 component definitions mismatch")
    if comps["component_a_aft_ecog"].get("model_params") != K03_COMPONENT_A_PARAMS:
        raise K05PipelineError("K05 component A model parameters differ from accepted K03 AFT")
    if comps["component_b_xgbcox_burden_ecog"].get("model_params") != K03_COMPONENT_B_PARAMS:
        raise K05PipelineError("K05 component B model parameters differ from accepted K03/M22 Cox")
    if list(comps["component_a_aft_ecog"].get("raw_feature_columns", [])) != list(BASE_COMPACT_COLUMNS):
        raise K05PipelineError("K05 component A raw feature columns mismatch")
    if list(comps["component_b_xgbcox_burden_ecog"].get("raw_feature_columns", [])) != list(K05_BURDEN_RAW_COLUMNS):
        raise K05PipelineError("K05 component B2 raw feature columns mismatch")
    if int(comps["component_c_projected_pairwise_rank"].get("raw_feature_count", -1)) != 146:
        raise K05PipelineError("K05 component C7 raw feature count mismatch")
    norm = config["normalization"]
    if norm.get("method") != "N07_raw_c_surrogate_equal_thirds":
        raise K05PipelineError("K05 N07 normalization method mismatch")
    if norm.get("component_c_normalization") != "none_raw_c7_risk_score":
        raise K05PipelineError("K05 must not normalize Component C")
    if norm.get("clipping") is not False or norm.get("second_normalization") is not False:
        raise K05PipelineError("K05 normalization/clipping contract mismatch")
    if config["temporal_policy"].get("policy_id") != "k05_defensive_temporal_validation_v1":
        raise K05PipelineError("K05 temporal policy id mismatch")
    tp = config["training_population"]
    if (
        int(tp.get("total_labeled_patients", -1)) != K05_TRAINING_TOTAL_PATIENTS
        or int(tp.get("observed_events", -1)) != K05_TRAINING_EVENTS
        or int(tp.get("right_censored_observations", -1)) != K05_TRAINING_CENSORED
        or str(tp.get("study_type")) != K05_TRAINING_STUDY_TYPE
        or tp.get("training_membership_sha256") != K05_TRAINING_MEMBERSHIP_SHA256
        or dict(tp.get("training_data_integrity_sha256", {})) != K05_TRAINING_FILE_SHA256
    ):
        raise K05PipelineError("K05 full training population contract mismatch")
    if k05_scientific_definition_sha256(config) != config["scientific_definition_sha256"]:
        raise K05PipelineError("K05 scientific definition SHA-256 mismatch")
    if K05_SCIENTIFIC_DEFINITION_SHA256 != "PENDING_M25A_FREEZE" and config["scientific_definition_sha256"] != K05_SCIENTIFIC_DEFINITION_SHA256:
        raise K05PipelineError("K05 locked scientific definition constant mismatch")
    dep = config["deployment"]
    if (
        list(dep.get("kaggle_install_dependencies", ["bad"])) != []
        or dep.get("default_kaggle_competition_data_root") != K05_DEFAULT_COMPETITION_DATA_ROOT
        or dep.get("submission_path") != K05_DEFAULT_SUBMISSION_PATH
        or int(dep.get("max_notebook_size_bytes", -1)) != K05_MAX_NOTEBOOK_SIZE_BYTES
        or dep.get("notebook_path") != K05_NOTEBOOK_PATH
    ):
        raise K05PipelineError("K05 deployment contract mismatch")
    registry = dep.get("runtime_profile_registry")
    if not isinstance(registry, Mapping):
        raise K05PipelineError("K05 embedded runtime profile registry missing")
    k05_validate_runtime_profile_registry(registry)
    if list(dep.get("accepted_runtime_profile_ids", [])) != [p["profile_id"] for p in registry["profiles"]]:
        raise K05PipelineError("K05 accepted runtime profile ids mismatch")
    return config, config_sha


def load_k05_inference_sources(
    data_root: str | Path,
    *,
    split: str = "test",
    include_ids: Iterable[str] | None = None,
) -> M5InferenceSources:
    """Dynamic inference loader with missing-table tolerance and exact ID strings."""
    root = Path(data_root)
    split_name = str(split)
    main_path = root / f"{split_name}.csv"
    if not main_path.is_file():
        raise FileNotFoundError(f"Inference main table not found: {main_path.name}")
    raw_main = load_table(main_path)
    _validate_uid_series(raw_main["USUBJID"], f"{split_name}.csv", unique=True)
    if "STUDYTYPE" not in raw_main.columns:
        raise M5FeatureFactoryError(f"{split_name}.csv missing required STUDYTYPE column")
    if include_ids is not None:
        keep = [str(pid) for pid in include_ids]
        if len(set(keep)) != len(keep):
            raise M5FeatureFactoryError("include_ids contains duplicate patient identifiers")
        allowed_ids = set(keep)
        present = set(raw_main["USUBJID"].astype(str))
        missing = allowed_ids - present
        if missing:
            raise M5FeatureFactoryError(f"include_ids requests {len(missing)} patients absent from {split_name}.csv")
        raw_main = raw_main.loc[raw_main["USUBJID"].astype(str).isin(allowed_ids)].copy(deep=True)
    original_order_ids = tuple(str(pid) for pid in raw_main["USUBJID"].tolist())
    raw_main = raw_main.sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    alignment = PatientAlignment(patient_ids=tuple(raw_main["USUBJID"].astype(str)))
    metadata = StudyMetadata(study_type=tuple(raw_main["STUDYTYPE"].astype(str).str.strip()))
    main_source = _select_columns(raw_main, list(M5_MAIN_COLUMNS) + list(K05_TOXICITY_ZERO_SUPPORT_COLUMNS), f"{split_name}.csv")
    allowed_for_supp = set(alignment.patient_ids)
    supplementary: dict[str, pd.DataFrame] = {}
    for table, columns in M5_SUPPLEMENTARY_COLUMNS.items():
        supp_path = root / split_name / f"{table}.csv"
        if not supp_path.is_file():
            raw_table = pd.DataFrame(columns=list(columns))
        else:
            try:
                raw_table = load_table(supp_path)
            except pd.errors.EmptyDataError:
                raw_table = pd.DataFrame(columns=list(columns))
            if len(raw_table) > 0:
                if "USUBJID" not in raw_table.columns:
                    raise M5FeatureFactoryError(f"{split_name}/{table}.csv missing required USUBJID column")
                _validate_uid_series(raw_table["USUBJID"], f"{split_name}/{table}.csv", unique=False)
                if include_ids is not None:
                    raw_table = raw_table.loc[raw_table["USUBJID"].astype(str).isin(allowed_for_supp)].copy(deep=True)
                outside = set(raw_table["USUBJID"].astype(str)) - allowed_for_supp
                if outside:
                    raise M5FeatureFactoryError(f"{split_name}/{table}.csv contains {len(outside)} patients absent from {split_name}.csv")
        supplementary[table] = _select_columns(raw_table, columns, f"{split_name}/{table}.csv")
    return M5InferenceSources(
        main_source=main_source,
        supplementary_sources=supplementary,
        alignment=alignment,
        metadata=metadata,
        original_order_ids=original_order_ids,
    )


def load_k05_raw_main(data_root: str | Path, split: str, ids: Sequence[str]) -> pd.DataFrame:
    path = Path(data_root) / f"{split}.csv"
    raw = load_table(path)
    if "USUBJID" not in raw.columns:
        raise K05PipelineError(f"{split}.csv missing USUBJID")
    raw["USUBJID"] = raw["USUBJID"].astype(str)
    if raw["USUBJID"].duplicated().any():
        raise K05PipelineError(f"{split}.csv contains duplicate USUBJID")
    required = ["USUBJID", *K05_TOXICITY_REQUIRED_COLUMNS]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise K05PipelineError(f"{split}.csv missing required toxicity columns: {missing[:8]}")
    raw = raw.set_index("USUBJID").loc[[str(v) for v in ids]].reset_index()
    if len(raw) != len(ids):
        raise K05PipelineError(f"{split}.csv row alignment mismatch")
    return raw


def fit_k05_training_artifact(
    *,
    data_root: str | Path,
    k05_config: Mapping[str, Any] | str | Path,
    include_ids: Iterable[str] | None = None,
    full_data_mode: bool = True,
) -> K05TrainingArtifact:
    fit_timing_start = time.perf_counter()
    config, _ = load_k05_config(k05_config)
    root = Path(data_root)
    verified_hashes = _verify_k05_training_file_integrity(root, config) if full_data_mode else {}
    include_list = None if include_ids is None else sorted(str(v) for v in include_ids)
    sources = load_m5_feature_sources(root, include_ids=include_list)
    temporal = validate_k05_temporal_sources(sources)
    timing_source_load = time.perf_counter()
    ids = [str(pid) for pid in sources.alignment.patient_ids]
    if len(set(ids)) != len(ids):
        raise K05PipelineError("K05 training membership duplicated identifiers")
    membership_sha = sha256_text("\n".join(sorted(ids)) + "\n")
    if full_data_mode:
        if len(ids) != K05_TRAINING_TOTAL_PATIENTS or membership_sha != K05_TRAINING_MEMBERSHIP_SHA256:
            raise K05PipelineError("K05 full training membership mismatch")
        study_counts: dict[str, int] = {}
        for val in sources.metadata.study_type:
            study_counts[str(val)] = study_counts.get(str(val), 0) + 1
        if study_counts != {K05_TRAINING_STUDY_TYPE: K05_TRAINING_TOTAL_PATIENTS}:
            raise K05PipelineError("K05 full training population must be STUDYTYPE=2")
        events = int(np.sum(sources.targets.event == 1))
        censored = int(np.sum(sources.targets.event == 0))
        if events != K05_TRAINING_EVENTS or censored != K05_TRAINING_CENSORED:
            raise K05PipelineError("K05 full training event/censoring counts mismatch")
        if not bool(np.all(sources.targets.time > K05_MIN_PROGRESSDAY_GT_DAYS)):
            raise K05PipelineError("K05 training Day-99 landmark contract mismatch")
    else:
        if len(ids) == 0:
            raise K05PipelineError("K05 development subset empty")
        events = int(np.sum(sources.targets.event == 1))
        censored = int(np.sum(sources.targets.event == 0))
        study_counts = {}
        for val in sources.metadata.study_type:
            study_counts[str(val)] = study_counts.get(str(val), 0) + 1
        if not bool(np.all(sources.targets.time > K05_MIN_PROGRESSDAY_GT_DAYS)):
            raise K05PipelineError("K05 subset Day-99 landmark contract mismatch")
    target_counts = {"n_patients": int(len(ids)), "events": events, "censored": censored}
    n = len(ids)
    targets = SurvivalTargets(
        event=np.asarray(sources.targets.event, dtype=int),
        time=np.asarray(sources.targets.time, dtype=float),
    )
    if len(targets.event) != n:
        raise K05PipelineError("K05 target alignment mismatch")

    # ------------------------------------------------------------------
    # Component A0: accepted K03 XGBoost survival:AFT on compact 30 features.
    # ------------------------------------------------------------------
    compact_ds = build_m5_feature_dataset(sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
    compact_raw = compact_ds.X.reset_index(drop=True).copy(deep=True)
    _validate_feature_columns(compact_raw.columns, config["components"]["component_a_aft_ecog"]["raw_feature_columns"], "component A")
    compact_blocks = {str(k): str(v) for k, v in compact_ds.manifest["feature_blocks"].items()}
    pre_a = make_compact_preprocessor(compact_blocks)
    pre_a.fit(compact_raw)
    X_a = pre_a.transform(compact_raw).reset_index(drop=True)
    model_a = fit_xgboost_aft_model(
        X_a,
        targets,
        model_id="K05_A0_AFT_ECOG",
        config_id="K05_A0_AFT_ECOG_FIXED",
        params=dict(K03_COMPONENT_A_PARAMS),
        offset_days=K03_LOCKED_OFFSET_DAYS,
    )
    train_a_raw = np.asarray(model_a.predict(X_a), dtype=np.float64).reshape(-1)
    if len(train_a_raw) != n or not bool(np.isfinite(train_a_raw).all()):
        raise K05PipelineError("K05 component A training raw predictions invalid")
    norm_a = TrainingReferenceECDF.fit(train_a_raw)
    diag_a = dict(model_a.diagnostics)
    raw_info_a = _k05_matrix_fingerprint(compact_raw)
    enc_info_a = _k05_matrix_fingerprint(X_a)
    diag_a.update({
        "k05_preprocessor_fingerprint": _k05_preprocessor_fingerprint(pre_a),
        "k05_raw_feature_names_sha256": raw_info_a["feature_names_sha256"],
        "k05_raw_missingness_mask_sha256": raw_info_a["missing_mask_sha256"],
        "k05_raw_matrix_values_sha256": raw_info_a["values_sha256"],
        "k05_raw_missing_cell_count": raw_info_a["missing_cell_count"],
        "k05_encoded_feature_names_sha256": enc_info_a["feature_names_sha256"],
        "k05_encoded_matrix_values_sha256": enc_info_a["values_sha256"],
    })
    component_a = K05ComponentArtifact(
        component_id="component_a_aft_ecog",
        m23_component_id="A0",
        family="xgboost_aft",
        model_kind="xgboost_aft",
        raw_feature_columns=tuple(compact_raw.columns),
        encoded_feature_columns=tuple(X_a.columns),
        preprocessor=pre_a,
        extra_transform=None,
        model=model_a,
        model_params=dict(K03_COMPONENT_A_PARAMS),
        diagnostics=diag_a,
        model_fingerprint=_xgb_model_fingerprint(model_a),
        training_raw_predictions=train_a_raw.copy(),
        normalizer=norm_a,
        normalization_mode="training_reference_step_ecdf_midrank",
        training_reference_sorted=np.sort(train_a_raw.copy()),
        training_reference_fingerprint=_sorted_reference_fingerprint(train_a_raw),
        feature_manifest=dict(compact_ds.manifest),
    )

    timing_component_a_done = time.perf_counter()

    # ------------------------------------------------------------------
    # Component B2: exact M22 B02_BURDEN Cox on compact + 8 burden features.
    # ------------------------------------------------------------------
    raw_main_train = load_k05_raw_main(root, "train", ids)
    table_train = parse_toxicity_raw_main(raw_main_train, ids)
    tox_factory = ToxicityRepresentationFactory.fit(
        table_train,
        min_positive_support=int(config["components"]["component_b_xgbcox_burden_ecog"]["toxicity_factory"]["min_positive_support"]),
        alpha=float(config["components"]["component_b_xgbcox_burden_ecog"]["toxicity_factory"]["alpha"]),
        svd_rank=int(config["components"]["component_b_xgbcox_burden_ecog"]["toxicity_factory"]["svd_rank"]),
    )
    blocks_train = tox_factory.compute_blocks(table_train)
    raw_b = assemble_candidate_raw(B02, compact_raw, blocks_train)
    _validate_feature_columns(raw_b.columns, config["components"]["component_b_xgbcox_burden_ecog"]["raw_feature_columns"], "component B2")
    pre_b = make_m22_preprocessor(B02, list(raw_b.columns), compact_blocks)
    pre_b.fit(raw_b)
    X_b = pre_b.transform(raw_b).reset_index(drop=True)
    model_b = fit_xgboost_cox_model(
        X_b,
        targets,
        model_id="K05_B2_XGBCOX_BURDEN",
        config_id="K05_B2_XGBCOX_BURDEN_FIXED",
        params=dict(K03_COMPONENT_B_PARAMS),
    )
    train_b_raw = np.asarray(model_b.predict(X_b), dtype=np.float64).reshape(-1)
    if len(train_b_raw) != n or not bool(np.isfinite(train_b_raw).all()) or not bool((train_b_raw > 0.0).all()):
        raise K05PipelineError("K05 component B2 training raw predictions invalid")
    norm_b = TrainingReferenceECDF.fit(train_b_raw)
    diag_b = dict(model_b.diagnostics)
    raw_info_b = _k05_matrix_fingerprint(raw_b)
    enc_info_b = _k05_matrix_fingerprint(X_b)
    diag_b.update({
        "k05_preprocessor_fingerprint": _k05_preprocessor_fingerprint(pre_b),
        "k05_raw_feature_names_sha256": raw_info_b["feature_names_sha256"],
        "k05_raw_missingness_mask_sha256": raw_info_b["missing_mask_sha256"],
        "k05_raw_matrix_values_sha256": raw_info_b["values_sha256"],
        "k05_raw_missing_cell_count": raw_info_b["missing_cell_count"],
        "k05_encoded_feature_names_sha256": enc_info_b["feature_names_sha256"],
        "k05_encoded_matrix_values_sha256": enc_info_b["values_sha256"],
    })
    component_b = K05ComponentArtifact(
        component_id="component_b_xgbcox_burden_ecog",
        m23_component_id="B2",
        family="xgboost_cox",
        model_kind="xgboost_cox",
        raw_feature_columns=tuple(raw_b.columns),
        encoded_feature_columns=tuple(X_b.columns),
        preprocessor=pre_b,
        extra_transform=tox_factory,
        model=model_b,
        model_params=dict(K03_COMPONENT_B_PARAMS),
        diagnostics=diag_b,
        model_fingerprint=_xgb_model_fingerprint(model_b),
        training_raw_predictions=train_b_raw.copy(),
        normalizer=norm_b,
        normalization_mode="training_reference_step_ecdf_midrank",
        training_reference_sorted=np.sort(train_b_raw.copy()),
        training_reference_fingerprint=_sorted_reference_fingerprint(train_b_raw),
        feature_manifest=dict(compact_ds.manifest),
    )

    timing_component_b_done = time.perf_counter()

    # ------------------------------------------------------------------
    # Component C7: M21.1 R07 projected geometry linear full-pair ranker.
    # ------------------------------------------------------------------
    transfer_ds = build_m5_feature_dataset(sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
    transfer_raw = transfer_ds.X.reset_index(drop=True).copy(deep=True)
    _validate_feature_columns(transfer_raw.columns, config["components"]["component_c_projected_pairwise_rank"]["raw_feature_columns"], "component C7")
    transfer_blocks = {str(k): str(v) for k, v in transfer_ds.manifest["feature_blocks"].items()}
    pre_c = make_transfer_preprocessor(list(transfer_raw.columns), transfer_blocks)
    pre_c.fit(transfer_raw)
    X_c = pre_c.transform(transfer_raw).reset_index(drop=True)
    X_tr = X_c.to_numpy(dtype=np.float64)
    raw_main_cat = raw_main_train
    ecog_table = sources.supplementary_sources["ECOG"]
    cat_frame = build_categorical_field_frame(raw_main_cat, ids, ecog_table=ecog_table)
    rare_encoder = RareCategoricalEncoder(support_min=K05_RARE_SUPPORT_MIN).fit(cat_frame)
    rare_train = rare_encoder.transform(cat_frame)
    scaler = StandardizedAppendedBlock().fit(rare_train)
    Z_df = scaler.transform(rare_train).reset_index(drop=True)
    Z_tr = Z_df.to_numpy(dtype=np.float64)
    projection, proj_stats = build_projection_transform(
        X_tr,
        Z_tr,
        rank_abs_tol=K05_RANK_ABS_TOL,
        rank_rel_tol=K05_RANK_REL_TOL,
        near_thresholds=K05_PROJECTION_NEAR_THRESHOLDS,
    )
    B = np.asarray(projection.B, dtype=np.float64)
    x_names = [str(c) for c in X_c.columns]
    design_names = x_names + [f"x_projected_geometry_{k:02d}" for k in range(B.shape[1])]
    D_tr = np.concatenate([X_tr, X_tr @ B], axis=1)
    if D_tr.shape[1] != len(design_names):
        raise K05PipelineError("K05 C7 projected design dimension mismatch")
    model_c = fit_pairwise_ranking_linear(
        pd.DataFrame(D_tr, columns=design_names),
        targets,
        model_id="K05_C7_PROJECTED_RANK",
        config_id="K05_C7_PROJECTED_RANK_FIXED",
        l2=float(K03_COMPONENT_C_PARAMS["l2"]),
        max_iter=int(K03_COMPONENT_C_PARAMS["max_iter"]),
    )
    coef_c = np.asarray(model_c.coef_.to_numpy(), dtype=np.float64).reshape(-1)
    if len(coef_c) != D_tr.shape[1] or not bool(np.isfinite(coef_c).all()):
        raise K05PipelineError("K05 C7 coefficients invalid")
    if model_c.diagnostics.get("convergence_status") != "converged":
        raise K05PipelineError("K05 C7 ranker did not converge")
    train_c_raw = D_tr @ coef_c
    if len(train_c_raw) != n or not bool(np.isfinite(train_c_raw).all()):
        raise K05PipelineError("K05 component C7 training raw predictions invalid")
    diag_c = dict(model_c.diagnostics)
    raw_info_c = _k05_matrix_fingerprint(transfer_raw)
    enc_info_c = _k05_matrix_fingerprint(X_c)
    diag_c.update({
        "k05_preprocessor_fingerprint": _k05_preprocessor_fingerprint(pre_c),
        "k05_rare_encoder_fingerprint": _k05_rare_encoder_fingerprint(rare_encoder),
        "k05_scaler_fingerprint": _k05_scaler_fingerprint(scaler),
        "k05_raw_feature_names_sha256": raw_info_c["feature_names_sha256"],
        "k05_raw_missingness_mask_sha256": raw_info_c["missing_mask_sha256"],
        "k05_raw_matrix_values_sha256": raw_info_c["values_sha256"],
        "k05_raw_missing_cell_count": raw_info_c["missing_cell_count"],
        "k05_encoded_feature_names_sha256": enc_info_c["feature_names_sha256"],
        "k05_encoded_matrix_values_sha256": enc_info_c["values_sha256"],
        "k05_projected_design_shape": [int(D_tr.shape[0]), int(D_tr.shape[1])],
        "k05_training_coefficient_l2_norm": float(np.linalg.norm(coef_c)),
    })
    component_c = K05ComponentArtifact(
        component_id="component_c_projected_pairwise_rank",
        m23_component_id="C7",
        family="projected_pairwise_ranking",
        model_kind="projected_pairwise_ranking",
        raw_feature_columns=tuple(transfer_raw.columns),
        encoded_feature_columns=tuple(x_names),
        preprocessor=pre_c,
        extra_transform=scaler,
        model=model_c,
        model_params=dict(K03_COMPONENT_C_PARAMS),
        diagnostics=diag_c,
        model_fingerprint=_array_fingerprint(coef_c),
        training_raw_predictions=train_c_raw.copy(),
        normalizer=None,
        normalization_mode="none_raw_c7_risk_score",
        training_reference_sorted=None,
        training_reference_fingerprint=None,
        projection_B=B,
        projection_stats=dict(proj_stats),
        projection_fingerprint=_array_fingerprint(B),
        coefficient_names=tuple(design_names),
        coefficient_array=coef_c.copy(),
        coefficient_fingerprint=_array_fingerprint(coef_c),
        feature_manifest=dict(transfer_ds.manifest),
    )
    timing_component_c_done = time.perf_counter()
    components = {
        "component_a_aft_ecog": component_a,
        "component_b_xgbcox_burden_ecog": component_b,
        "component_c_projected_pairwise_rank": component_c,
    }
    fit_diag = {
        "source_load_temporal_validation_seconds": float(timing_source_load - fit_timing_start),
        "component_a_fit_seconds": float(timing_component_a_done - timing_source_load),
        "component_b_fit_seconds": float(timing_component_b_done - timing_component_a_done),
        "component_c_fit_seconds": float(timing_component_c_done - timing_component_b_done),
        "total_fit_seconds": float(timing_component_c_done - fit_timing_start),
    }
    return K05TrainingArtifact(
        config=config,
        training_ids=tuple(ids),
        training_membership_sha256=membership_sha,
        training_target_counts=target_counts,
        training_study_type_counts=study_counts,
        training_file_hashes_verified=bool(full_data_mode),
        training_file_sha256=verified_hashes,
        components=components,
        temporal_audit=temporal,
        full_data_fit=bool(full_data_mode),
        fit_diagnostics=fit_diag,
    )


def predict_k05_from_sources(
    artifact: K05TrainingArtifact,
    inference_sources: M5InferenceSources,
) -> K05InferenceResult:
    config = artifact.config
    temporal = validate_k05_temporal_sources(inference_sources)
    sorted_ids = list(inference_sources.alignment.patient_ids)
    original_ids = list(inference_sources.original_order_ids) if inference_sources.original_order_ids is not None else list(sorted_ids)
    if len(set(original_ids)) != len(original_ids) or set(original_ids) != set(sorted_ids):
        raise K05PipelineError("K05 inference original order and alignment are inconsistent")
    order_idx = {pid: i for i, pid in enumerate(sorted_ids)}
    reorder = np.asarray([order_idx[pid] for pid in original_ids], dtype=int)
    compact_artifact = artifact.components["component_a_aft_ecog"]
    compact_blocks = {str(k): str(v) for k, v in compact_artifact.feature_manifest["feature_blocks"].items()}
    # Component A
    compact_inf = build_m5_inference_features(inference_sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
    compact_raw_inf = compact_inf.X.reset_index(drop=True).copy(deep=True)
    _validate_feature_columns(compact_raw_inf.columns, compact_artifact.raw_feature_columns, "component A inference")
    X_a_inf = artifact.components["component_a_aft_ecog"].preprocessor.transform(compact_raw_inf).reset_index(drop=True)
    a_raw_sorted = np.asarray(artifact.components["component_a_aft_ecog"].model.predict(X_a_inf), dtype=np.float64).reshape(-1)
    raw_info_a_inf = _k05_matrix_fingerprint(compact_raw_inf)
    enc_info_a_inf = _k05_matrix_fingerprint(X_a_inf)
    a_norm_sorted = np.asarray(artifact.components["component_a_aft_ecog"].normalizer.transform(a_raw_sorted), dtype=np.float64).reshape(-1)
    # Component B2
    b_art = artifact.components["component_b_xgbcox_burden_ecog"]
    table_inf = parse_toxicity_raw_main(inference_sources.main_source, sorted_ids)
    blocks_inf = b_art.extra_transform.compute_blocks(table_inf)
    raw_b_inf = assemble_candidate_raw(B02, compact_raw_inf, blocks_inf)
    _validate_feature_columns(raw_b_inf.columns, b_art.raw_feature_columns, "component B2 inference")
    X_b_inf = b_art.preprocessor.transform(raw_b_inf).reset_index(drop=True)
    b_raw_sorted = np.asarray(b_art.model.predict(X_b_inf), dtype=np.float64).reshape(-1)
    raw_info_b_inf = _k05_matrix_fingerprint(raw_b_inf)
    enc_info_b_inf = _k05_matrix_fingerprint(X_b_inf)
    b_norm_sorted = np.asarray(b_art.normalizer.transform(b_raw_sorted), dtype=np.float64).reshape(-1)
    # Component C7
    c_art = artifact.components["component_c_projected_pairwise_rank"]
    transfer_inf = build_m5_inference_features(inference_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
    transfer_raw_inf = transfer_inf.X.reset_index(drop=True).copy(deep=True)
    _validate_feature_columns(transfer_raw_inf.columns, c_art.raw_feature_columns, "component C7 inference")
    X_c_inf = c_art.preprocessor.transform(transfer_raw_inf).reset_index(drop=True)
    if tuple(X_c_inf.columns) != c_art.encoded_feature_columns:
        raise K05PipelineError("K05 component C7 encoded feature order mismatch")
    X_q = X_c_inf.to_numpy(dtype=np.float64)
    B = np.asarray(c_art.projection_B, dtype=np.float64)
    D_q = np.concatenate([X_q, X_q @ B], axis=1)
    c_raw_sorted = D_q @ np.asarray(c_art.coefficient_array, dtype=np.float64)
    raw_info_c_inf = _k05_matrix_fingerprint(transfer_raw_inf)
    enc_info_c_inf = _k05_matrix_fingerprint(X_c_inf)
    # N07 arithmetic: exact raw C, no normalization, no clipping.
    ensemble_sorted_3x = (a_norm_sorted + b_norm_sorted + c_raw_sorted) / 3.0
    for arr, label in ((a_raw_sorted, "A raw"), (a_norm_sorted, "A norm"), (b_raw_sorted, "B raw"), (b_norm_sorted, "B norm"), (c_raw_sorted, "C raw"), (ensemble_sorted_3x, "N07 ensemble")):
        if len(arr) != len(sorted_ids) or not bool(np.isfinite(arr).all()):
            raise K05PipelineError(f"K05 inference {label} predictions invalid")
    if bool((a_norm_sorted < -1e-12).any()) or bool((a_norm_sorted > 1.0 + 1e-12).any()):
        raise K05PipelineError("K05 component A normalized score outside [0,1]")
    if bool((b_norm_sorted < -1e-12).any()) or bool((b_norm_sorted > 1.0 + 1e-12).any()):
        raise K05PipelineError("K05 component B normalized score outside [0,1]")
    a_raw = a_raw_sorted[reorder]
    b_raw = b_raw_sorted[reorder]
    c_raw = c_raw_sorted[reorder]
    a_norm = a_norm_sorted[reorder]
    b_norm = b_norm_sorted[reorder]
    ensemble = ensemble_sorted_3x[reorder]
    ids_ordered = list(original_ids)
    submission = pd.DataFrame({"USUBJID": ids_ordered, "prediction": ensemble.astype(float)})
    validation_summary = validate_submission_frame(submission, ids_ordered)
    validation_summary["n07_no_clipping"] = True
    validation_summary["n07_raw_c_unmodified"] = True
    validation_summary["finite_scores"] = True
    validation_summary["negative_or_greater_than_one_permitted"] = True
    return K05InferenceResult(
        submission=submission,
        original_order_ids=tuple(ids_ordered),
        component_raw_predictions={
            "component_a_aft_ecog": a_raw,
            "component_b_xgbcox_burden_ecog": b_raw,
            "component_c_projected_pairwise_rank": c_raw,
        },
        component_normalized_or_n07_scores={
            "component_a_aft_ecog": a_norm,
            "component_b_xgbcox_burden_ecog": b_norm,
            "component_c_projected_pairwise_rank": c_raw,
        },
        ensemble_predictions=ensemble,
        validation_summary=validation_summary,
        component_inference_diagnostics={
            "component_a_aft_ecog": {
                "raw_feature_info": raw_info_a_inf,
                "encoded_info": enc_info_a_inf,
            },
            "component_b_xgbcox_burden_ecog": {
                "raw_feature_info": raw_info_b_inf,
                "encoded_info": enc_info_b_inf,
            },
            "component_c_projected_pairwise_rank": {
                "raw_feature_info": raw_info_c_inf,
                "encoded_info": enc_info_c_inf,
                "projected_design_shape": [int(D_q.shape[0]), int(D_q.shape[1])],
            },
        },
    )


def predict_k05_inference(
    artifact: K05TrainingArtifact,
    inference_root: str | Path,
    *,
    inference_split: str = "test",
    include_ids: Iterable[str] | None = None,
) -> K05InferenceResult:
    sources = load_k05_inference_sources(inference_root, split=inference_split, include_ids=include_ids)
    return predict_k05_from_sources(artifact, sources)


def run_k05_calibration(
    *,
    data_root: str | Path,
    k05_config: Mapping[str, Any] | str | Path,
    inference_root: str | Path | None = None,
    inference_split: str = "test",
    output_path: str | Path | None = None,
) -> K05RunResult:
    config, _ = load_k05_config(k05_config)
    artifact = fit_k05_training_artifact(data_root=data_root, k05_config=config, full_data_mode=True)
    inference_source_root = Path(inference_root) if inference_root is not None else Path(data_root)
    inference = predict_k05_inference(artifact, inference_source_root, inference_split=inference_split)
    sample_summary = validate_sample_submission_alignment(inference_source_root, inference.original_order_ids)
    submission_summary: dict[str, Any] = dict(inference.validation_summary)
    if output_path is not None:
        written = write_submission_csv(inference.submission, output_path, expected_ids=inference.original_order_ids)
        submission_summary = validate_submission_file(written, inference.original_order_ids)
        stored_path = written.as_posix()
    else:
        stored_path = None
    submission_summary["validation_only_without_write"] = output_path is None
    return K05RunResult(
        training=artifact,
        inference=inference,
        submission_path=stored_path,
        submission_summary=submission_summary,
        sample_submission_summary=sample_summary,
    )


def aggregate_k05_run_summary(result: K05RunResult, runtime_verification: Mapping[str, Any] | None = None) -> dict[str, Any]:
    tr = result.training
    comp_summary: dict[str, Any] = {}
    for cid in tr.components:
        comp = tr.components[cid]
        enc = comp.encoded_feature_columns or ()
        stats = _array_stats(comp.training_raw_predictions)
        comp_summary[cid] = {
            "component_id": cid,
            "m23_component_id": comp.m23_component_id,
            "family": comp.family,
            "model_kind": comp.model_kind,
            "raw_feature_count": len(comp.raw_feature_columns),
            "encoded_feature_count": len(enc),
            "model_fingerprint": comp.model_fingerprint,
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "training_reference_size": int(len(comp.training_reference_sorted)) if comp.training_reference_sorted is not None else None,
            "projection_fingerprint": comp.projection_fingerprint,
            "projection_rank_x": int(comp.projection_stats.get("rank_x")) if comp.projection_stats else None,
            "projection_rank_z": int(comp.projection_stats.get("rank_z")) if comp.projection_stats else None,
            "projection_rank_w": int(comp.projection_stats.get("rank_w")) if comp.projection_stats else None,
            "projection_B_shape": list(comp.projection_stats.get("B_shape", [])) if comp.projection_stats else None,
            "coefficient_fingerprint": comp.coefficient_fingerprint,
            "normalization_mode": comp.normalization_mode,
            "training_raw_prediction_stats": stats,
            "diagnostics": {
                "convergence_status": comp.diagnostics.get("convergence_status"),
                "num_boost_round": comp.diagnostics.get("num_boost_round"),
                "iterations": comp.diagnostics.get("iterations"),
                "objective_value": comp.diagnostics.get("objective_value"),
                "gradient_l2_norm": comp.diagnostics.get("gradient_l2_norm"),
                "optimizer_method": comp.diagnostics.get("optimizer_method"),
                "optimizer_success": comp.diagnostics.get("optimizer_success"),
                "solver_options": comp.diagnostics.get("solver_options"),
            },
        }
    inf = result.inference
    component_inference = {
        cid: {
            "raw_prediction_min": float(np.min(inf.component_raw_predictions[cid])),
            "raw_prediction_max": float(np.max(inf.component_raw_predictions[cid])),
            "n07_component_min": float(np.min(inf.component_normalized_or_n07_scores[cid])),
            "n07_component_max": float(np.max(inf.component_normalized_or_n07_scores[cid])),
            "finite": bool(np.isfinite(inf.component_raw_predictions[cid]).all()),
        }
        for cid in tr.components
    }
    ens = np.asarray(inf.ensemble_predictions, dtype=np.float64)
    return {
        "candidate_id": tr.config["candidate_id"],
        "ensemble_id": tr.config["ensemble_id"],
        "pipeline_version": K05_PIPELINE_VERSION,
        "milestone": K05_MILESTONE,
        "starting_checkpoint": tr.config["starting_checkpoint"],
        "scientific_definition_sha256": tr.config["scientific_definition_sha256"],
        "runtime_profile_id": (dict(runtime_verification).get("runtime_profile_id") if runtime_verification else None),
        "component_order": list(K05_COMPONENT_ORDER),
        "components": comp_summary,
        "training_population": {
            "total_patients": int(tr.training_target_counts["n_patients"]),
            "events": int(tr.training_target_counts["events"]),
            "censored": int(tr.training_target_counts["censored"]),
            "study_type_counts": dict(tr.training_study_type_counts),
            "training_membership_sha256": tr.training_membership_sha256,
            "training_file_hashes_verified": tr.training_file_hashes_verified,
            "temporal_validation_status": tr.temporal_audit["status"],
            "previously_held_out_confirmation_absorbed": K05_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS,
            "in_sample_concordance_computed": False,
            "historical_confirmation_not_independent_for_k05": True,
        },
        "normalization": {
            "method": "N07_raw_c_surrogate_equal_thirds",
            "formula": "prediction = (F_A_training(a_raw) + F_B_training(b_raw) + c7_raw) / 3",
            "component_a": "step_ecdf_midrank_training_reference",
            "component_b": "step_ecdf_midrank_training_reference",
            "component_c": "none_raw_c7_risk_score",
            "weights_equal_thirds": True,
            "no_clipping": True,
            "no_second_normalization": True,
            "higher_is_higher_risk": True,
        },
        "inference_patients": int(len(ens)),
        "ensemble_prediction_stats": _array_stats(ens),
        "components_inference": component_inference,
        "submission_summary": dict(result.submission_summary),
        "sample_submission_summary": dict(result.sample_submission_summary),
        "submission_path": result.submission_path,
    }

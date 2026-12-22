"""K01 locked B_ECOG Ridge Cox production/inference pipeline.

This module is the authoritative shared implementation used by:
- the local inference CLI (`novartis-pfs k01-infer`),
- verification/robustness scripts, and
- the self-contained Kaggle calibration notebook generator.

Production training uses only the frozen 974-patient development partition; the
172-patient confirmation partition is never used for fitting, preprocessing,
selection or evaluation. Inference input is read dynamically and never requires
or constructs survival targets.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.features.m5_factory import (
    BLOCK_CLINICAL_BASELINE,
    BLOCK_ECOG,
    M5_FEATURE_FACTORY_VERSION,
    M5_FEATURE_MANIFEST_VERSION,
    M5FeatureSources,
    M5InferenceSources,
    build_k01_ecog_feature_dataset,
    build_k01_ecog_inference_features,
    load_m5_feature_sources,
    load_m5_inference_sources,
    m5_feature_specs_for_k01_blocks,
)
from novartis_pfs.modeling.cox_numpy import fit_ridge_cox_numpy
from novartis_pfs.modeling.models import FittedCoxModel
from novartis_pfs.modeling.preprocessing_m5 import (
    M5_PREPROCESSING_VERSION,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
    GuardedM5Preprocessor,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    align_predictions_to_ids,
)
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.splits import build_splits_from_dataframe

K01_CONFIG_SCHEMA = "k01-calibration-config-v1"
K01_PIPELINE_VERSION = "k01-pipeline-v1"
K01_MODEL_ID = "K01_B_ECOG_FIXED"
K01_EXPECTED_COLUMNS = ("USUBJID", "prediction")
STRICT_ID_PATTERN = re.compile(r"^[0-9a-f]{16}$")


class K01PipelineError(RuntimeError):
    """Invalid K01 configuration, source input, fit or submission contract."""


class SubmissionValidationError(K01PipelineError):
    """Submission file/frame violates the competition contract."""


@dataclass
class K01TrainingArtifact:
    config: dict[str, Any]
    dev_ids: tuple[str, ...]
    confirmation_patient_count: int
    dev_membership_sha256: str
    split_fingerprints_verified: bool
    dataset: FeatureDataset
    raw_feature_columns: tuple[str, ...]
    feature_manifest: dict[str, Any]
    preprocessor: M5ClinicalPreprocessor
    preprocessor_manifest: dict[str, Any]
    raw_training_features: pd.DataFrame
    encoded_training_matrix: pd.DataFrame
    model: FittedCoxModel
    model_diagnostics: dict[str, Any]
    model_params: pd.Series
    training_target_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class K01InferenceResult:
    submission: pd.DataFrame
    original_order_ids: tuple[str, ...]
    raw_feature_columns: tuple[str, ...]
    raw_features: pd.DataFrame
    encoded_features: pd.DataFrame
    predictions: np.ndarray
    validation_summary: dict[str, Any]


@dataclass
class K01RunResult:
    training: K01TrainingArtifact
    inference: K01InferenceResult
    submission_path: str | None
    submission_summary: dict[str, Any]
    sample_submission_summary: dict[str, Any]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def development_membership_sha256(patient_ids: Iterable[str]) -> str:
    ids = [str(pid) for pid in patient_ids]
    if len(set(ids)) != len(ids):
        raise K01PipelineError("Development membership contains duplicate identifiers")
    return sha256_text("\n".join(sorted(ids)) + "\n")


def load_k01_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
        config_sha = sha256_text(canonical)
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise K01PipelineError(f"K01 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise K01PipelineError("K01 configuration is not valid JSON") from exc
    if config.get("schema_version") != K01_CONFIG_SCHEMA:
        raise K01PipelineError("K01 configuration schema_version mismatch")
    required = (
        "candidate_id",
        "model",
        "feature_blocks",
        "raw_feature_count",
        "raw_feature_columns",
        "missingness_policy",
        "preprocessing",
        "validation",
        "production_training",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise K01PipelineError(f"K01 configuration missing keys: {', '.join(missing)}")
    if config["candidate_id"] != "B_ECOG":
        raise K01PipelineError("K01 locked candidate_id must be B_ECOG")
    if list(config["feature_blocks"]) != ["clinical_baseline", "ecog"]:
        raise K01PipelineError("K01 locked feature blocks must be clinical_baseline + ecog")
    if int(config["raw_feature_count"]) != len(config["raw_feature_columns"]):
        raise K01PipelineError("K01 raw_feature_count does not match locked column list")
    if config["missingness_policy"] != "clinical_value_focused":
        raise K01PipelineError("K01 locked missingness policy must be clinical_value_focused")
    model = config["model"]
    if (
        model.get("family") != "ridge_cox"
        or float(model.get("penalizer", -1.0)) != 0.1
        or float(model.get("l1_ratio", -1.0)) != 0.0
    ):
        raise K01PipelineError("K01 locked model must be Ridge Cox penalizer=0.1 l1_ratio=0.0")
    production = config["production_training"]
    if (
        float(production.get("penalizer", -1.0)) != 0.1
        or float(production.get("l1_ratio", -1.0)) != 0.0
        or production.get("fit_partition") != "frozen_development_partition"
    ):
        raise K01PipelineError("K01 production_training lock mismatch")
    validation = config["validation"]
    if int(validation.get("development_partition_size", -1)) != 974:
        raise K01PipelineError("K01 locked development partition size must be 974")
    if int(validation.get("confirmation_partition_size", -1)) != 172:
        raise K01PipelineError("K01 locked confirmation partition size must be 172")
    if len(str(validation.get("development_membership_sha256", ""))) != 64:
        raise K01PipelineError("K01 development membership fingerprint missing")
    return config, config_sha


def parse_validation_config_text(
    raw_text: str,
    *,
    expected_sha256: str,
) -> tuple[dict[str, Any], str]:
    raw_bytes = raw_text.encode("utf-8")
    actual = sha256_bytes(raw_bytes)
    if actual != expected_sha256:
        raise K01PipelineError(
            f"M3 validation config SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    try:
        config = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise K01PipelineError("Embedded M3 validation configuration is not valid JSON") from exc
    return config, actual


def load_validation_config_text_file(
    path: str | Path, *, expected_sha256: str
) -> tuple[str, dict[str, Any], str]:
    config_path = Path(path)
    if not config_path.is_file():
        raise K01PipelineError(f"M3 validation configuration not found: {config_path}")
    raw_text = config_path.read_text(encoding="utf-8")
    config, sha = parse_validation_config_text(raw_text, expected_sha256=expected_sha256)
    return raw_text, config, sha


def resolve_development_partition(
    train_frame: pd.DataFrame,
    validation_config: Mapping[str, Any],
    k01_config: Mapping[str, Any],
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Reconstruct frozen confirmation/development and repeated CV partitions."""

    bundle = build_splits_from_dataframe(train_frame, validation_config)
    dev_ids = sorted(str(pid) for pid in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(pid) for pid in bundle.confirmation.confirmation_ids)
    expected = k01_config["validation"]
    if len(dev_ids) != int(expected["development_partition_size"]):
        raise K01PipelineError(
            f"Reconstructed development size {len(dev_ids)} differs from locked {expected['development_partition_size']}"
        )
    if len(confirm_ids) != int(expected["confirmation_partition_size"]):
        raise K01PipelineError(
            f"Reconstructed confirmation size {len(confirm_ids)} differs from locked {expected['confirmation_partition_size']}"
        )
    dev_sha = development_membership_sha256(dev_ids)
    if dev_sha != str(expected["development_membership_sha256"]):
        raise K01PipelineError(
            f"Reconstructed development membership fingerprint differs from locked value"
        )
    if bundle.confirmation.fingerprint != str(expected["confirmation_partition_sha256"]):
        raise K01PipelineError("Reconstructed confirmation partition fingerprint mismatch")
    fingerprints = bundle.manifest["split_fingerprints"]
    expected_folds = expected.get("outer_fold_sha256", {})
    actual_folds = fingerprints.get("outer_fold_sha256", {})
    if dict(expected_folds) != dict(actual_folds):
        raise K01PipelineError("Reconstructed outer-fold fingerprints differ from locked values")
    expected_repeats = expected.get("outer_repeat_sha256", {})
    actual_repeats = fingerprints.get("outer_repeat_sha256", {})
    if expected_repeats and dict(expected_repeats) != dict(actual_repeats):
        raise K01PipelineError("Reconstructed repeat fingerprints differ from locked values")
    if set(dev_ids) & set(confirm_ids):
        raise K01PipelineError("Development and confirmation partitions overlap")
    summary = {
        "development_partition_size": len(dev_ids),
        "confirmation_partition_size": len(confirm_ids),
        "confirmation_partition_sha256": str(bundle.confirmation.fingerprint),
        "development_membership_sha256": dev_sha,
        "outer_fold_sha256": {k: str(v) for k, v in sorted(actual_folds.items())},
        "outer_repeat_sha256": {k: str(v) for k, v in sorted(actual_repeats.items())},
        "split_fingerprints_verified": True,
        "confirmation_partition_used_for_fitting_or_evaluation": False,
    }
    return dev_ids, confirm_ids, summary


def _build_preprocessing_config(
    k01_config: Mapping[str, Any], *, policy: str | None = None
) -> M5PreprocessingConfig:
    prep = k01_config["preprocessing"]
    wins = prep.get("winsorize_quantiles")
    return M5PreprocessingConfig(
        policy=policy or str(k01_config["missingness_policy"]),
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=(float(wins[0]), float(wins[1])) if wins is not None else None,
        version=str(prep.get("version", M5_PREPROCESSING_VERSION)),
    )


def _feature_kinds_for_columns(columns: Sequence[str]) -> dict[str, str]:
    specs = m5_feature_specs_for_k01_blocks((BLOCK_CLINICAL_BASELINE, BLOCK_ECOG))
    kinds: dict[str, str] = {}
    for col in columns:
        if col not in specs:
            raise K01PipelineError(f"Unknown feature column in locked selection: {col}")
        kinds[str(col)] = specs[str(col)].raw_kind
    return kinds


def _verify_locked_feature_frame(
    manifest: Mapping[str, Any],
    k01_config: Mapping[str, Any],
    *,
    context: str,
) -> None:
    columns = list(manifest["raw_feature_columns"])
    expected = list(k01_config["raw_feature_columns"])
    if columns != expected:
        raise K01PipelineError(
            f"{context}: feature names/order differ from locked K01 configuration"
        )
    if len(columns) != int(k01_config["raw_feature_count"]):
        raise K01PipelineError(f"{context}: raw feature count differs from locked count")
    if manifest.get("acquisition_restricted") is not True:
        raise K01PipelineError(f"{context}: locked K01 feature space must be acquisition-restricted")
    if manifest.get("acquisition_sensitive_features"):
        raise K01PipelineError(f"{context}: acquisition-sensitive raw features present")


def fit_k01_production_model(
    *,
    data_root: str | Path,
    k01_config: Mapping[str, Any],
    validation_config_raw_text: str,
) -> K01TrainingArtifact:
    config, _ = load_k01_config(k01_config)
    validation_config, _ = parse_validation_config_text(
        validation_config_raw_text,
        expected_sha256=str(config["validation"]["m3_config_sha256"]),
    )
    root = Path(data_root)
    train_path = root / "train.csv"
    if not train_path.is_file():
        raise K01PipelineError(f"Training input not found: train.csv under configured root")
    train_raw = load_table(train_path)
    dev_ids, confirm_ids, split_summary = resolve_development_partition(
        train_raw, validation_config, config
    )
    # Load only development-patient feature sources/targets; confirmation rows are excluded
    # before target construction and never enter preprocessing/fitting.
    sources = load_m5_feature_sources(root, include_ids=dev_ids)
    if tuple(sources.alignment.patient_ids) != tuple(dev_ids):
        raise K01PipelineError("Development source alignment mismatch after filtering")
    if set(sources.alignment.patient_ids) & set(confirm_ids):
        raise K01PipelineError("Confirmation patient leaked into K01 training sources")
    dataset = build_k01_ecog_feature_dataset(sources)
    _verify_locked_feature_frame(dataset.manifest, config, context="training features")
    raw_columns = tuple(str(col) for col in dataset.X.columns)
    kinds = _feature_kinds_for_columns(raw_columns)
    prep_config = _build_preprocessing_config(config)
    preprocessor = M5ClinicalPreprocessor(
        kinds,
        raw_columns,
        config=prep_config,
        feature_blocks=dataset.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=dataset.manifest[
            "acquisition_sensitive_features"
        ],
        acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
    )
    guard = FoldIsolationGuard(
        sources.alignment.patient_ids,
        protected_ids=confirm_ids,
        stage="k01_production_fit",
    )
    guarded = GuardedM5Preprocessor(preprocessor, guard)
    train_partition = FoldPartition(
        X=dataset.X,
        targets=dataset.targets,
        alignment=dataset.alignment,
        metadata=dataset.metadata,
        role="train",
    )
    guarded.fit(train_partition)
    X_encoded = guarded.transform(dataset.X)
    production = config["production_training"]
    model = fit_ridge_cox_numpy(
        X_encoded,
        dataset.targets,
        model_id=K01_MODEL_ID,
        config_id=f"ridge_pen_{float(production['penalizer']):.1f}",
        penalizer=float(production["penalizer"]),
        l1_ratio=float(production["l1_ratio"]),
    )
    params = model.estimator.params_
    if not isinstance(params, pd.Series):
        raise K01PipelineError("Fitted Cox model lacks coefficient Series")
    if list(params.index) != list(X_encoded.columns):
        raise K01PipelineError("Fitted coefficient feature order mismatch")
    if not bool(np.isfinite(params.to_numpy(dtype=float)).all()):
        raise K01PipelineError("Fitted model contains non-finite parameters")
    diagnostics = dict(model.diagnostics)
    if diagnostics.get("convergence_status") != "converged":
        raise K01PipelineError("K01 production Cox fit did not converge")
    target_counts = {
        "n_patients": int(len(dataset.targets)),
        "events": int(np.sum(dataset.targets.event == 1)),
        "censored": int(np.sum(dataset.targets.event == 0)),
    }
    artifact = K01TrainingArtifact(
        config=config,
        dev_ids=tuple(dev_ids),
        confirmation_patient_count=len(confirm_ids),
        dev_membership_sha256=split_summary["development_membership_sha256"],
        split_fingerprints_verified=True,
        dataset=dataset,
        raw_feature_columns=raw_columns,
        feature_manifest=dataset.manifest,
        preprocessor=preprocessor,
        preprocessor_manifest=preprocessor.describe(),
        raw_training_features=dataset.X.reset_index(drop=True).copy(deep=True),
        encoded_training_matrix=X_encoded.reset_index(drop=True).copy(deep=True),
        model=model,
        model_diagnostics=diagnostics,
        model_params=params.copy(deep=True),
        training_target_counts=target_counts,
    )
    return artifact


def load_k01_inference_inputs(
    inference_root: str | Path,
    *,
    k01_config: Mapping[str, Any],
    inference_split: str = "test",
) -> tuple[M5InferenceSources, dict[str, Any]]:
    config, _ = load_k01_config(k01_config)
    inference_sources = load_m5_inference_sources(
        inference_root, split=inference_split
    )
    inference_features = build_k01_ecog_inference_features(inference_sources)
    _verify_locked_feature_frame(
        inference_features.manifest, config, context="inference features"
    )
    return inference_sources, inference_features.manifest


def predict_k01_inference(
    artifact: K01TrainingArtifact,
    inference_root: str | Path,
    *,
    inference_split: str = "test",
) -> K01InferenceResult:
    inference_sources = load_m5_inference_sources(inference_root, split=inference_split)
    inference_features = build_k01_ecog_inference_features(inference_sources)
    _verify_locked_feature_frame(
        inference_features.manifest, artifact.config, context="inference features"
    )
    if tuple(inference_features.X.columns) != tuple(artifact.raw_feature_columns):
        raise K01PipelineError("Inference raw feature columns/order differ from training")
    sorted_ids = list(inference_features.alignment.patient_ids)
    original_ids = (
        list(inference_sources.original_order_ids)
        if inference_sources.original_order_ids is not None
        else sorted_ids
    )
    if len(set(original_ids)) != len(original_ids) or set(original_ids) != set(sorted_ids):
        raise K01PipelineError("Inference original ID order and alignment are inconsistent")
    raw_ordered = inference_features.X.reset_index(drop=True).copy(deep=True)
    raw_ordered.index = pd.Index(sorted_ids, name="USUBJID")
    raw_ordered = raw_ordered.loc[original_ids].reset_index(drop=True)
    encoded_ordered = artifact.preprocessor.transform(raw_ordered)
    predictions = artifact.model.predict(encoded_ordered)
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(values) != len(original_ids):
        raise K01PipelineError("Prediction length differs from inference cohort size")
    if not bool(np.isfinite(values).all()) or not bool((values > 0).all()):
        raise K01PipelineError("Inference model produced non-finite or non-positive risks")
    submission = pd.DataFrame(
        {"USUBJID": list(original_ids), "prediction": values.astype(float)}
    )
    validation_summary = validate_submission_frame(submission, original_ids)
    return K01InferenceResult(
        submission=submission,
        original_order_ids=tuple(original_ids),
        raw_feature_columns=tuple(artifact.raw_feature_columns),
        raw_features=raw_ordered,
        encoded_features=encoded_ordered,
        predictions=values,
        validation_summary=validation_summary,
    )


def _validate_numeric_predictions(
    values: Sequence[Any], *, context: str = "prediction"
) -> np.ndarray:
    if isinstance(values, pd.Series):
        dtype = values.dtype
        if pd.api.types.is_bool_dtype(dtype):
            raise SubmissionValidationError(f"{context} must not be Boolean")
        if pd.api.types.is_complex_dtype(dtype):
            raise SubmissionValidationError(f"{context} must not be complex-valued")
        if pd.api.types.is_numeric_dtype(dtype):
            arr = values.to_numpy(dtype=float, na_value=np.nan)
            if not bool(np.isfinite(arr).all()):
                raise SubmissionValidationError(f"{context} contains non-finite values")
            return arr
        materialized = values.tolist()
    else:
        arr = np.asarray(values)
        if arr.ndim != 1:
            raise SubmissionValidationError(f"{context} must be one-dimensional")
        if np.issubdtype(arr.dtype, np.complexfloating):
            raise SubmissionValidationError(f"{context} must not be complex-valued")
        if arr.dtype == np.bool_:
            raise SubmissionValidationError(f"{context} must not be Boolean")
        if np.issubdtype(arr.dtype, np.number):
            out = arr.astype(float)
            if not bool(np.isfinite(out).all()):
                raise SubmissionValidationError(f"{context} contains non-finite values")
            return out
        materialized = arr.tolist()
    converted: list[float] = []
    for item in materialized:
        if isinstance(item, (bool, np.bool_)):
            raise SubmissionValidationError(f"{context} must not contain Boolean values")
        if isinstance(item, (complex, np.complexfloating)):
            raise SubmissionValidationError(f"{context} must not contain complex values")
        if isinstance(item, (str, bytes)) or item is None:
            raise SubmissionValidationError(f"{context} must be numeric")
        try:
            numeric = float(item)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SubmissionValidationError(f"{context} must be numeric") from exc
        if isinstance(numeric, complex) or not math.isfinite(numeric):
            raise SubmissionValidationError(f"{context} contains non-finite values")
        converted.append(numeric)
    return np.asarray(converted, dtype=float)


def validate_submission_frame(
    frame: pd.DataFrame,
    expected_ids: Sequence[str],
) -> dict[str, Any]:
    if not isinstance(frame, pd.DataFrame):
        raise SubmissionValidationError("Submission must be a pandas DataFrame")
    if list(frame.columns) != list(K01_EXPECTED_COLUMNS):
        raise SubmissionValidationError(
            f"Submission columns must be exactly {list(K01_EXPECTED_COLUMNS)}"
        )
    expected = [str(pid) for pid in expected_ids]
    if len(set(expected)) != len(expected):
        raise SubmissionValidationError("Expected test identifiers contain duplicates")
    raw_ids = frame["USUBJID"]
    ids: list[str] = []
    for value in raw_ids.tolist():
        if not isinstance(value, str):
            raise SubmissionValidationError("USUBJID values must be strings")
        if not STRICT_ID_PATTERN.fullmatch(value):
            raise SubmissionValidationError("USUBJID values must be 16-character lowercase hex strings")
        ids.append(value)
    if len(ids) != len(expected):
        raise SubmissionValidationError(
            f"Submission row count {len(ids)} differs from expected {len(expected)}"
        )
    if len(set(ids)) != len(ids):
        raise SubmissionValidationError("Submission contains duplicate identifiers")
    if set(ids) != set(expected):
        missing = len(set(expected) - set(ids))
        extra = len(set(ids) - set(expected))
        raise SubmissionValidationError(
            f"Submission identifier set mismatch: missing={missing}, extra={extra}"
        )
    values = _validate_numeric_predictions(frame["prediction"].to_numpy(), context="prediction")
    if len(values) != len(ids):
        raise SubmissionValidationError("Prediction length mismatch")
    return {
        "row_count": int(len(ids)),
        "columns_exact": True,
        "ids_unique": True,
        "ids_match_test": True,
        "ids_exact_string_preserved": True,
        "predictions_finite_numeric": True,
        "predictions_boolean_rejected": True,
        "predictions_complex_rejected": True,
        "row_order_matches_input": ids == expected,
    }


def write_submission_csv(
    submission: pd.DataFrame,
    output_path: str | Path,
    *,
    expected_ids: Sequence[str],
) -> Path:
    validate_submission_frame(submission, expected_ids)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    output = submission.loc[:, list(K01_EXPECTED_COLUMNS)].copy(deep=True)
    output.to_csv(
        tmp,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    tmp.replace(path)
    validate_submission_file(path, expected_ids)
    return path


def validate_submission_file(path: str | Path, expected_ids: Sequence[str]) -> dict[str, Any]:
    submission_path = Path(path)
    if not submission_path.is_file():
        raise SubmissionValidationError(f"Submission file not found: {submission_path.name}")
    raw = submission_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SubmissionValidationError("Submission file must be valid UTF-8") from exc
    lines = text.splitlines()
    if not lines:
        raise SubmissionValidationError("Submission file is empty")
    header = lines[0].split(",")
    if header != list(K01_EXPECTED_COLUMNS):
        raise SubmissionValidationError(
            f"Submission CSV header must be exactly {','.join(K01_EXPECTED_COLUMNS)}"
        )
    parsed = load_table(submission_path)
    ids = [str(v) for v in parsed["USUBJID"].tolist()]
    if any(value.strip() == "" or value.strip() != value for value in ids):
        raise SubmissionValidationError("Submission contains blank or whitespace-padded identifiers")
    expected = [str(pid) for pid in expected_ids]
    pred_text = parsed["prediction"].astype(str).str.strip()
    if bool(pred_text.isin(["True", "False", "true", "false", "NaN", "nan", "inf", "-inf", "Infinity"]).any()):
        raise SubmissionValidationError("Submission contains non-finite or Boolean-like predictions")
    try:
        values = [float(v) for v in pred_text.tolist()]
    except ValueError as exc:
        raise SubmissionValidationError("Submission predictions must be finite numeric") from exc
    if any(not math.isfinite(v) for v in values):
        raise SubmissionValidationError("Submission contains non-finite predictions")
    frame = pd.DataFrame({"USUBJID": ids, "prediction": np.asarray(values, dtype=float)})
    summary = validate_submission_frame(frame, expected)
    summary["file_utf8_valid"] = True
    summary["file_size_bytes"] = int(len(raw))
    summary["submission_path"] = submission_path.as_posix()
    return summary


def validate_sample_submission_alignment(
    data_root: str | Path,
    expected_ids: Sequence[str],
    *,
    sample_filename: str = "sample_submission.csv",
) -> dict[str, Any]:
    path = Path(data_root) / sample_filename
    if not path.is_file():
        return {
            "sample_submission_present": False,
            "validated": False,
            "note": "sample_submission.csv not present in configured input root",
        }
    sample = load_table(path)
    if "USUBJID" not in sample.columns:
        raise SubmissionValidationError("sample_submission.csv missing USUBJID column")
    ids = [str(v) for v in sample["USUBJID"].tolist()]
    expected = [str(pid) for pid in expected_ids]
    if len(set(ids)) != len(ids):
        raise SubmissionValidationError("sample_submission.csv contains duplicate identifiers")
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise SubmissionValidationError(
            "sample_submission.csv identifiers do not align with dynamic test cohort"
        )
    return {
        "sample_submission_present": True,
        "validated": True,
        "row_count": int(len(ids)),
        "ids_match_test": True,
        "sample_order_matches_test": ids == expected,
        "assumed_row_count": False,
    }


def run_k01_calibration(
    *,
    data_root: str | Path,
    k01_config: Mapping[str, Any],
    validation_config_raw_text: str,
    inference_root: str | Path | None = None,
    inference_split: str = "test",
    output_path: str | Path | None = None,
    return_artifacts: bool = True,
) -> K01RunResult:
    config, config_sha = load_k01_config(k01_config)
    artifact = fit_k01_production_model(
        data_root=data_root,
        k01_config=config,
        validation_config_raw_text=validation_config_raw_text,
    )
    inference_source_root = Path(inference_root) if inference_root is not None else Path(data_root)
    inference_result = predict_k01_inference(
        artifact,
        inference_source_root,
        inference_split=inference_split,
    )
    sample_summary = validate_sample_submission_alignment(
        inference_source_root, inference_result.original_order_ids
    )
    submission_summary: dict[str, Any] = dict(inference_result.validation_summary)
    if output_path is not None:
        written = write_submission_csv(
            inference_result.submission,
            output_path,
            expected_ids=inference_result.original_order_ids,
        )
        submission_summary = validate_submission_file(
            written, inference_result.original_order_ids
        )
        stored_path = written.as_posix()
    else:
        stored_path = None
    submission_summary["validation_only_without_write"] = output_path is None
    result = K01RunResult(
        training=artifact,
        inference=inference_result,
        submission_path=stored_path,
        submission_summary=submission_summary,
        sample_submission_summary=sample_summary,
    )
    if not return_artifacts:
        # Keep only aggregate-friendly result fields in caller context.
        result.training = artifact
    return result


def aggregate_run_summary(result: K01RunResult) -> dict[str, Any]:
    """Return aggregate-only summary suitable for notebook output/logging."""

    artifact = result.training
    params = artifact.model_params.to_numpy(dtype=float)
    encoded = artifact.encoded_training_matrix.to_numpy(dtype=float)
    return {
        "candidate_id": artifact.config["candidate_id"],
        "pipeline_version": K01_PIPELINE_VERSION,
        "model_family": artifact.config["model"]["family"],
        "penalizer": float(artifact.config["model"]["penalizer"]),
        "l1_ratio": float(artifact.config["model"]["l1_ratio"]),
        "feature_blocks": list(artifact.config["feature_blocks"]),
        "missingness_policy": artifact.config["missingness_policy"],
        "development_patients": len(artifact.dev_ids),
        "development_membership_sha256": artifact.dev_membership_sha256,
        "split_fingerprints_verified": artifact.split_fingerprints_verified,
        "training_target_counts": dict(artifact.training_target_counts),
        "raw_feature_count": len(artifact.raw_feature_columns),
        "encoded_feature_count": int(encoded.shape[1]),
        "encoded_training_matrix_sha256": sha256_text(
            np.ascontiguousarray(encoded).astype("<f8").tobytes().hex()
        ),
        "model_parameters_count": int(len(params)),
        "model_parameters_sha256": sha256_text(
            np.ascontiguousarray(params).astype("<f8").tobytes().hex()
        ),
        "model_convergence_status": artifact.model_diagnostics.get("convergence_status"),
        "inference_patients": int(len(result.inference.submission)),
        "submission_summary": dict(result.submission_summary),
        "sample_submission_summary": dict(result.sample_submission_summary),
        "submission_path": result.submission_path,
    }

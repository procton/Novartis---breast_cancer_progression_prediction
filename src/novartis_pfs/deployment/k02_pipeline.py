"""K02 locked C1_AFT_XGB_ECOG production/inference pipeline.

This module is the authoritative shared implementation used by:
- the local inference CLI (`novartis-pfs k02-infer`),
- verification/robustness scripts, and
- the self-contained readable Kaggle calibration notebook generator.

Production training uses only the frozen 974-patient development partition; the
172-patient confirmation partition is never used for fitting, preprocessing,
selection or evaluation. Inference input is read dynamically and never requires
or constructs survival targets.

The locked model is the M6 XGBoost native `survival:aft` candidate
`C1_AFT_XGB_ECOG` with fixed configuration `aft_d2_eta0.05_n100`. The target is
post-landmark survival time tau = PROGRESSDAY - 99: observed events use
label_lower_bound = label_upper_bound = tau, while right-censored observations
use label_lower_bound = tau and label_upper_bound = +inf. Submission risk is
`prediction = -predicted_survival_time`; higher values indicate greater
progression risk, and predictions may be negative or positive finite numbers.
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
from novartis_pfs.modeling.m6_models import (
    M6_MODEL_VERSION,
    POST_LANDMARK_OFFSET_DAYS,
    FittedXGBoostAFTModel,
    fit_xgboost_aft_model,
)
from novartis_pfs.modeling.preprocessing_m5 import (
    M5_PREPROCESSING_VERSION,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
    GuardedM5Preprocessor,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    SurvivalTargets,
    align_predictions_to_ids,
)
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.splits import build_splits_from_dataframe

K02_CONFIG_SCHEMA = "k02-calibration-config-v1"
K02_PIPELINE_VERSION = "k02-pipeline-v1"
K02_MODEL_ID = "K02_C1_AFT_XGB_ECOG_FIXED"
K02_CONFIG_ID = "aft_d2_eta0.05_n100"
K02_EXPECTED_COLUMNS = ("USUBJID", "prediction")
K02_LOCKED_FEATURE_BLOCKS = ("clinical_baseline", "ecog")
K02_LOCKED_POLICY = "clinical_value_focused"
K02_LOCKED_TIME_OFFSET_DAYS = 99.0
K02_LOCKED_MODEL_PARAMS: dict[str, Any] = {
    "aft_loss_distribution": "normal",
    "aft_loss_distribution_scale": 1.0,
    "max_depth": 2,
    "eta": 0.05,
    "num_boost_round": 100,
    "min_child_weight": 5.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "tree_method": "hist",
    "device": "cpu",
    "seed": 0,
    "nthread": 2,
    "verbosity": 0,
}
STRICT_ID_PATTERN = re.compile(r"^[0-9a-f]{16}$")


class K02PipelineError(RuntimeError):
    """Invalid K02 configuration, source input, fit or submission contract."""


class SubmissionValidationError(K02PipelineError):
    """Submission file/frame violates the competition contract."""


@dataclass
class K02TrainingArtifact:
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
    model: FittedXGBoostAFTModel
    model_diagnostics: dict[str, Any]
    model_params: dict[str, Any]
    model_structure_sha256: str
    booster_num_boosted_rounds: int
    target_bounds: dict[str, Any]
    training_target_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class K02InferenceResult:
    submission: pd.DataFrame
    original_order_ids: tuple[str, ...]
    raw_feature_columns: tuple[str, ...]
    raw_features: pd.DataFrame
    encoded_features: pd.DataFrame
    predictions: np.ndarray
    validation_summary: dict[str, Any]


@dataclass
class K02RunResult:
    training: K02TrainingArtifact
    inference: K02InferenceResult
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
        raise K02PipelineError("Development membership contains duplicate identifiers")
    return sha256_text("\n".join(sorted(ids)) + "\n")


def _validate_locked_model_config(model: Mapping[str, Any]) -> None:
    if (
        model.get("family") != "xgboost_aft"
        or model.get("library") != "xgboost-cpu"
        or str(model.get("library_version")) != "3.5.0"
        or model.get("objective") != "survival:aft"
        or model.get("locked_configuration_id") != K02_CONFIG_ID
    ):
        raise K02PipelineError("K02 locked model family/library/objective/config mismatch")
    for key, expected in K02_LOCKED_MODEL_PARAMS.items():
        if key not in model:
            raise K02PipelineError(f"K02 model configuration missing locked parameter {key}")
        actual = model[key]
        if isinstance(expected, float):
            if not math.isfinite(float(actual)) or float(actual) != expected:
                raise K02PipelineError(
                    f"K02 locked parameter {key} must equal {expected!r}, got {actual!r}"
                )
        elif isinstance(expected, int):
            if isinstance(actual, bool) or int(actual) != expected:
                raise K02PipelineError(
                    f"K02 locked parameter {key} must equal {expected!r}, got {actual!r}"
                )
        elif actual != expected:
            raise K02PipelineError(
                f"K02 locked parameter {key} must equal {expected!r}, got {actual!r}"
            )
    if float(model.get("time_offset_days", -1.0)) != K02_LOCKED_TIME_OFFSET_DAYS:
        raise K02PipelineError("K02 locked time offset must be 99 days")
    if model.get("negative_predictions_allowed") is not True:
        raise K02PipelineError("K02 locked predictions must allow finite negative values")
    if model.get("early_stopping_used") is not False or model.get("fixed_train_budget") is not True:
        raise K02PipelineError("K02 locked fixed boosting budget must not use early stopping")


def locked_model_fit_params(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return exact wrapper parameters from the locked K02 model config."""

    model = config["model"]
    _validate_locked_model_config(model)
    return {
        "aft_loss_distribution": str(model["aft_loss_distribution"]),
        "aft_loss_distribution_scale": float(model["aft_loss_distribution_scale"]),
        "max_depth": int(model["max_depth"]),
        "eta": float(model["eta"]),
        "num_boost_round": int(model["num_boost_round"]),
        "min_child_weight": float(model["min_child_weight"]),
        "subsample": float(model["subsample"]),
        "colsample_bytree": float(model["colsample_bytree"]),
        "reg_lambda": float(model["reg_lambda"]),
        "reg_alpha": float(model["reg_alpha"]),
        "tree_method": str(model["tree_method"]),
        "device": str(model["device"]),
        "seed": int(model["seed"]),
        "nthread": int(model["nthread"]),
        "verbosity": int(model["verbosity"]),
    }


def load_k02_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
        config_sha = sha256_text(canonical)
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise K02PipelineError(f"K02 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise K02PipelineError("K02 configuration is not valid JSON") from exc
    if config.get("schema_version") != K02_CONFIG_SCHEMA:
        raise K02PipelineError("K02 configuration schema_version mismatch")
    required = (
        "candidate_id",
        "locked_configuration_id",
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
        raise K02PipelineError(f"K02 configuration missing keys: {', '.join(missing)}")
    if config["candidate_id"] != "C1_AFT_XGB_ECOG":
        raise K02PipelineError("K02 locked candidate_id must be C1_AFT_XGB_ECOG")
    if str(config["locked_configuration_id"]) != K02_CONFIG_ID:
        raise K02PipelineError("K02 locked configuration id must be aft_d2_eta0.05_n100")
    if list(config["feature_blocks"]) != list(K02_LOCKED_FEATURE_BLOCKS):
        raise K02PipelineError("K02 locked feature blocks must be clinical_baseline + ecog")
    if int(config["raw_feature_count"]) != len(config["raw_feature_columns"]):
        raise K02PipelineError("K02 raw_feature_count does not match locked column list")
    if int(config["raw_feature_count"]) != 30:
        raise K02PipelineError("K02 locked raw feature count must be 30")
    if config["missingness_policy"] != K02_LOCKED_POLICY:
        raise K02PipelineError("K02 locked missingness policy must be clinical_value_focused")
    _validate_locked_model_config(config["model"])
    production = config["production_training"]
    if (
        production.get("fit_partition") != "frozen_development_partition"
        or production.get("fit_grid_search") is not False
        or str(production.get("config_id")) != K02_CONFIG_ID
    ):
        raise K02PipelineError("K02 production_training lock mismatch")
    validation = config["validation"]
    if int(validation.get("development_partition_size", -1)) != 974:
        raise K02PipelineError("K02 locked development partition size must be 974")
    if int(validation.get("confirmation_partition_size", -1)) != 172:
        raise K02PipelineError("K02 locked confirmation partition size must be 172")
    if len(str(validation.get("development_membership_sha256", ""))) != 64:
        raise K02PipelineError("K02 development membership fingerprint missing")
    return config, config_sha


def parse_validation_config_text(
    raw_text: str,
    *,
    expected_sha256: str,
) -> tuple[dict[str, Any], str]:
    raw_bytes = raw_text.encode("utf-8")
    actual = sha256_bytes(raw_bytes)
    if actual != expected_sha256:
        raise K02PipelineError(
            f"M3 validation config SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    try:
        config = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise K02PipelineError("Embedded M3 validation configuration is not valid JSON") from exc
    return config, actual


def load_validation_config_text_file(
    path: str | Path, *, expected_sha256: str
) -> tuple[str, dict[str, Any], str]:
    config_path = Path(path)
    if not config_path.is_file():
        raise K02PipelineError(f"M3 validation configuration not found: {config_path}")
    raw_text = config_path.read_text(encoding="utf-8")
    config, sha = parse_validation_config_text(raw_text, expected_sha256=expected_sha256)
    return raw_text, config, sha


def resolve_development_partition(
    train_frame: pd.DataFrame,
    validation_config: Mapping[str, Any],
    k02_config: Mapping[str, Any],
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Reconstruct frozen confirmation/development and repeated CV partitions."""

    bundle = build_splits_from_dataframe(train_frame, validation_config)
    dev_ids = sorted(str(pid) for pid in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(pid) for pid in bundle.confirmation.confirmation_ids)
    expected = k02_config["validation"]
    if len(dev_ids) != int(expected["development_partition_size"]):
        raise K02PipelineError(
            f"Reconstructed development size {len(dev_ids)} differs from locked {expected['development_partition_size']}"
        )
    if len(confirm_ids) != int(expected["confirmation_partition_size"]):
        raise K02PipelineError(
            f"Reconstructed confirmation size {len(confirm_ids)} differs from locked {expected['confirmation_partition_size']}"
        )
    dev_sha = development_membership_sha256(dev_ids)
    if dev_sha != str(expected["development_membership_sha256"]):
        raise K02PipelineError(
            "Reconstructed development membership fingerprint differs from locked value"
        )
    if bundle.confirmation.fingerprint != str(expected["confirmation_partition_sha256"]):
        raise K02PipelineError("Reconstructed confirmation partition fingerprint mismatch")
    fingerprints = bundle.manifest["split_fingerprints"]
    expected_folds = expected.get("outer_fold_sha256", {})
    actual_folds = fingerprints.get("outer_fold_sha256", {})
    if dict(expected_folds) != dict(actual_folds):
        raise K02PipelineError("Reconstructed outer-fold fingerprints differ from locked values")
    expected_repeats = expected.get("outer_repeat_sha256", {})
    actual_repeats = fingerprints.get("outer_repeat_sha256", {})
    if expected_repeats and dict(expected_repeats) != dict(actual_repeats):
        raise K02PipelineError("Reconstructed repeat fingerprints differ from locked values")
    if set(dev_ids) & set(confirm_ids):
        raise K02PipelineError("Development and confirmation partitions overlap")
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
    k02_config: Mapping[str, Any], *, policy: str | None = None
) -> M5PreprocessingConfig:
    prep = k02_config["preprocessing"]
    wins = prep.get("winsorize_quantiles")
    return M5PreprocessingConfig(
        policy=policy or str(k02_config["missingness_policy"]),
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=(float(wins[0]), float(wins[1])) if wins is not None else None,
        version=str(prep.get("version", M5_PREPROCESSING_VERSION)),
    )


def _feature_kinds_for_columns(columns: Sequence[str]) -> dict[str, str]:
    specs = m5_feature_specs_for_k01_blocks(
        (BLOCK_CLINICAL_BASELINE, BLOCK_ECOG)
    )
    kinds: dict[str, str] = {}
    for col in columns:
        if col not in specs:
            raise K02PipelineError(f"Unknown feature column in locked selection: {col}")
        kinds[str(col)] = specs[str(col)].raw_kind
    return kinds


def _verify_locked_feature_frame(
    manifest: Mapping[str, Any],
    k02_config: Mapping[str, Any],
    *,
    context: str,
) -> None:
    columns = list(manifest["raw_feature_columns"])
    expected = list(k02_config["raw_feature_columns"])
    if columns != expected:
        raise K02PipelineError(
            f"{context}: feature names/order differ from locked K02 configuration"
        )
    if len(columns) != int(k02_config["raw_feature_count"]):
        raise K02PipelineError(f"{context}: raw feature count differs from locked count")
    if manifest.get("acquisition_restricted") is not True:
        raise K02PipelineError(f"{context}: locked K02 feature space must be acquisition-restricted")
    if manifest.get("acquisition_sensitive_features"):
        raise K02PipelineError(f"{context}: acquisition-sensitive raw features present")


def build_aft_target_bounds_summary(
    targets: SurvivalTargets,
    *,
    offset_days: float = K02_LOCKED_TIME_OFFSET_DAYS,
) -> dict[str, Any]:
    """Verify and summarize M6/K02 XGBoost AFT lower/upper label bounds."""

    times = np.asarray(targets.time, dtype=float).reshape(-1)
    event = np.asarray(targets.event, dtype=int).reshape(-1)
    if len(times) != len(event) or len(times) == 0:
        raise K02PipelineError("AFT target bounds require non-empty aligned time/event arrays")
    if not np.all(np.isfinite(times)):
        raise K02PipelineError("AFT observed follow-up times must be finite")
    if not np.all(np.isin(event, [0, 1])):
        raise K02PipelineError("AFT event indicator must be binary 0/1")
    tau = times - float(offset_days)
    if bool(np.any(tau <= 0.0)) or not bool(np.all(np.isfinite(tau))):
        raise K02PipelineError("AFT post-landmark tau = PROGRESSDAY - 99 must be finite and > 0")
    lower = tau.astype(float)
    upper = np.where(event == 1, lower, np.inf).astype(float)
    event_mask = event == 1
    censored_mask = event == 0
    observed_lower_equals_tau = bool(np.array_equal(lower[event_mask], tau[event_mask]))
    observed_upper_equals_tau = bool(np.array_equal(upper[event_mask], tau[event_mask]))
    observed_bounds_equal = bool(
        np.all(lower[event_mask] == tau[event_mask])
        and np.all(upper[event_mask] == tau[event_mask])
        and np.all(lower[event_mask] == upper[event_mask])
    )
    censored_lower_equals_tau = bool(
        np.all(lower[censored_mask] == tau[censored_mask])
    )
    censored_upper_positive_inf = bool(
        np.all(np.isposinf(upper[censored_mask]))
        if int(censored_mask.sum()) > 0
        else True
    )
    return {
        "offset_days": float(offset_days),
        "time_transform": f"tau = PROGRESSDAY - {float(offset_days):g}",
        "n_rows": int(len(tau)),
        "n_events": int(event_mask.sum()),
        "n_censored": int(censored_mask.sum()),
        "tau_min": float(np.min(tau)),
        "tau_max": float(np.max(tau)),
        "lower_bound_min": float(np.min(lower)),
        "lower_bound_max": float(np.max(lower)),
        "observed_upper_bound_min": (
            float(np.min(upper[event_mask])) if int(event_mask.sum()) > 0 else None
        ),
        "observed_upper_bound_max": (
            float(np.max(upper[event_mask])) if int(event_mask.sum()) > 0 else None
        ),
        "observed_lower_equals_upper_equals_tau": observed_bounds_equal,
        "observed_lower_equals_tau": observed_lower_equals_tau,
        "observed_upper_equals_tau": observed_upper_equals_tau,
        "censored_lower_equals_tau": censored_lower_equals_tau,
        "censored_upper_positive_inf": censored_upper_positive_inf,
        "lower_bound_equals_tau_all": bool(np.array_equal(lower, tau)),
        "label_bound_convention": (
            "observed: label_lower_bound=label_upper_bound=tau; "
            "right-censored: label_lower_bound=tau, label_upper_bound=+inf"
        ),
    }


def _fit_model_contract_check(
    fitted: FittedXGBoostAFTModel,
    *,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], str, int]:
    diagnostics = dict(fitted.diagnostics)
    if diagnostics.get("objective") != "survival:aft":
        raise K02PipelineError("K02 fitted model objective is not survival:aft")
    if diagnostics.get("convergence_status") != "completed_fixed_rounds":
        raise K02PipelineError("K02 XGBoost AFT fit did not complete fixed boosting rounds")
    if diagnostics.get("early_stopping_used") is not False:
        raise K02PipelineError("K02 fit unexpectedly used early stopping")
    expected_params = locked_model_fit_params(config)
    model = config["model"]
    expected_rounds = int(model["num_boost_round"])
    actual_rounds = int(diagnostics.get("num_boost_round", -1))
    if actual_rounds != expected_rounds:
        raise K02PipelineError("K02 fitted boosting rounds differ from locked configuration")
    try:
        booster_rounds = int(fitted.booster.num_boosted_rounds())
    except Exception as exc:
        raise K02PipelineError("Could not inspect XGBoost booster boosting rounds") from exc
    if booster_rounds != expected_rounds:
        raise K02PipelineError("K02 booster rounds differ from locked configuration")
    fitted_params = dict(diagnostics.get("model_params", {}))
    expected_subset = {
        key: expected_params[key]
        for key in model["booster_parameter_keys"]
    }
    if fitted_params != expected_subset:
        raise K02PipelineError("K02 fitted booster parameters differ from locked configuration")
    for key in (
        "aft_loss_distribution",
        "aft_loss_distribution_scale",
        "tree_method",
        "device",
    ):
        value = diagnostics.get(key)
        if isinstance(expected_params[key], float):
            same = value is not None and float(value) == expected_params[key]
        else:
            same = value == expected_params[key]
        if not same:
            raise K02PipelineError(
                f"K02 fitted diagnostic {key} differs from locked configuration"
            )
    if diagnostics.get("label_bound_convention") != str(model["label_bound_convention"]):
        raise K02PipelineError("K02 fitted model label-bound diagnostics mismatch")
    diagnostics["booster_num_boosted_rounds"] = booster_rounds
    try:
        raw_model = fitted.booster.save_raw(raw_format="json")
        structure_sha = sha256_bytes(raw_model)
    except Exception as exc:
        raise K02PipelineError("Could not serialize fitted XGBoost booster for provenance") from exc
    return diagnostics, structure_sha, booster_rounds


def fit_k02_production_model(
    *,
    data_root: str | Path,
    k02_config: Mapping[str, Any],
    validation_config_raw_text: str,
) -> K02TrainingArtifact:
    config, _ = load_k02_config(k02_config)
    validation_config, _ = parse_validation_config_text(
        validation_config_raw_text,
        expected_sha256=str(config["validation"]["m3_config_sha256"]),
    )
    root = Path(data_root)
    train_path = root / "train.csv"
    if not train_path.is_file():
        raise K02PipelineError("Training input not found: train.csv under configured root")
    train_raw = load_table(train_path)
    dev_ids, confirm_ids, split_summary = resolve_development_partition(
        train_raw, validation_config, config
    )
    # Load only development-patient feature sources/targets; confirmation rows are
    # excluded before target construction and never enter preprocessing/fitting.
    sources = load_m5_feature_sources(root, include_ids=dev_ids)
    if tuple(sources.alignment.patient_ids) != tuple(dev_ids):
        raise K02PipelineError("Development source alignment mismatch after filtering")
    if set(sources.alignment.patient_ids) & set(confirm_ids):
        raise K02PipelineError("Confirmation patient leaked into K02 training sources")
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
        stage="k02_production_fit",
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
    target_bounds = build_aft_target_bounds_summary(
        dataset.targets, offset_days=float(config["model"]["time_offset_days"])
    )
    model = fit_xgboost_aft_model(
        X_encoded,
        dataset.targets,
        model_id=K02_MODEL_ID,
        config_id=K02_CONFIG_ID,
        params=locked_model_fit_params(config),
        offset_days=float(config["model"]["time_offset_days"]),
    )
    diagnostics, structure_sha, booster_rounds = _fit_model_contract_check(
        model, config=config
    )
    if diagnostics.get("n_rows") != len(dataset.X):
        raise K02PipelineError("K02 model diagnostics n_rows differ from training matrix")
    if diagnostics.get("n_features") != int(X_encoded.shape[1]):
        raise K02PipelineError("K02 model diagnostics n_features differ from encoded matrix")
    train_predictions = np.asarray(model.predict(X_encoded), dtype=float)
    if len(train_predictions) != len(dataset.X) or not bool(np.isfinite(train_predictions).all()):
        raise K02PipelineError("K02 model produced non-finite or mis-sized training risks")
    target_counts = {
        "n_patients": int(len(dataset.targets)),
        "events": int(np.sum(dataset.targets.event == 1)),
        "censored": int(np.sum(dataset.targets.event == 0)),
    }
    artifact = K02TrainingArtifact(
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
        model_params=dict(diagnostics.get("model_params", {})),
        model_structure_sha256=structure_sha,
        booster_num_boosted_rounds=booster_rounds,
        target_bounds=target_bounds,
        training_target_counts=target_counts,
    )
    return artifact


def load_k02_inference_inputs(
    inference_root: str | Path,
    *,
    k02_config: Mapping[str, Any],
    inference_split: str = "test",
) -> tuple[M5InferenceSources, dict[str, Any]]:
    config, _ = load_k02_config(k02_config)
    inference_sources = load_m5_inference_sources(
        inference_root, split=inference_split
    )
    inference_features = build_k01_ecog_inference_features(inference_sources)
    _verify_locked_feature_frame(
        inference_features.manifest, config, context="inference features"
    )
    return inference_sources, inference_features.manifest


def predict_k02_inference(
    artifact: K02TrainingArtifact,
    inference_root: str | Path,
    *,
    inference_split: str = "test",
) -> K02InferenceResult:
    inference_sources = load_m5_inference_sources(inference_root, split=inference_split)
    inference_features = build_k01_ecog_inference_features(inference_sources)
    _verify_locked_feature_frame(
        inference_features.manifest, artifact.config, context="inference features"
    )
    if tuple(inference_features.X.columns) != tuple(artifact.raw_feature_columns):
        raise K02PipelineError("Inference raw feature columns/order differ from training")
    sorted_ids = list(inference_features.alignment.patient_ids)
    original_ids = (
        list(inference_sources.original_order_ids)
        if inference_sources.original_order_ids is not None
        else sorted_ids
    )
    if len(set(original_ids)) != len(original_ids) or set(original_ids) != set(sorted_ids):
        raise K02PipelineError("Inference original ID order and alignment are inconsistent")
    raw_ordered = inference_features.X.reset_index(drop=True).copy(deep=True)
    raw_ordered.index = pd.Index(sorted_ids, name="USUBJID")
    raw_ordered = raw_ordered.loc[original_ids].reset_index(drop=True)
    encoded_ordered = artifact.preprocessor.transform(raw_ordered)
    predictions = artifact.model.predict(encoded_ordered)
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(values) != len(original_ids):
        raise K02PipelineError("Prediction length differs from inference cohort size")
    # K02 risk = -predicted survival time; negative/positive finite values are valid.
    if not bool(np.isfinite(values).all()):
        raise K02PipelineError("Inference model produced non-finite risks")
    submission = pd.DataFrame(
        {"USUBJID": list(original_ids), "prediction": values.astype(float)}
    )
    validation_summary = validate_submission_frame(submission, original_ids)
    validation_summary["predictions_may_be_negative"] = True
    validation_summary["predictions_finite_numeric"] = True
    return K02InferenceResult(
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
    if list(frame.columns) != list(K02_EXPECTED_COLUMNS):
        raise SubmissionValidationError(
            f"Submission columns must be exactly {list(K02_EXPECTED_COLUMNS)}"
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
            raise SubmissionValidationError(
                "USUBJID values must be 16-character lowercase hex strings"
            )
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
    values = _validate_numeric_predictions(
        frame["prediction"].to_numpy(), context="prediction"
    )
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
        "predictions_negative_allowed": True,
        "predictions_may_be_negative": True,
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
    output = submission.loc[:, list(K02_EXPECTED_COLUMNS)].copy(deep=True)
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
        raise SubmissionValidationError(
            f"Submission file not found: {submission_path.name}"
        )
    raw = submission_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SubmissionValidationError("Submission file must be valid UTF-8") from exc
    lines = text.splitlines()
    if not lines:
        raise SubmissionValidationError("Submission file is empty")
    header = lines[0].split(",")
    if header != list(K02_EXPECTED_COLUMNS):
        raise SubmissionValidationError(
            f"Submission CSV header must be exactly {','.join(K02_EXPECTED_COLUMNS)}"
        )
    parsed = load_table(submission_path)
    ids = [str(v) for v in parsed["USUBJID"].tolist()]
    if any(value.strip() == "" or value.strip() != value for value in ids):
        raise SubmissionValidationError(
            "Submission contains blank or whitespace-padded identifiers"
        )
    expected = [str(pid) for pid in expected_ids]
    pred_text = parsed["prediction"].astype(str).str.strip()
    if bool(
        pred_text.isin(
            ["True", "False", "true", "false", "NaN", "nan", "inf", "-inf", "Infinity"]
        ).any()
    ):
        raise SubmissionValidationError(
            "Submission contains non-finite or Boolean-like predictions"
        )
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


def run_k02_calibration(
    *,
    data_root: str | Path,
    k02_config: Mapping[str, Any],
    validation_config_raw_text: str,
    inference_root: str | Path | None = None,
    inference_split: str = "test",
    output_path: str | Path | None = None,
    return_artifacts: bool = True,
) -> K02RunResult:
    config, _ = load_k02_config(k02_config)
    artifact = fit_k02_production_model(
        data_root=data_root,
        k02_config=config,
        validation_config_raw_text=validation_config_raw_text,
    )
    inference_source_root = (
        Path(inference_root) if inference_root is not None else Path(data_root)
    )
    inference_result = predict_k02_inference(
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
    result = K02RunResult(
        training=artifact,
        inference=inference_result,
        submission_path=stored_path,
        submission_summary=submission_summary,
        sample_submission_summary=sample_summary,
    )
    return result


def aggregate_run_summary(result: K02RunResult) -> dict[str, Any]:
    """Return aggregate-only summary suitable for notebook output/logging."""

    artifact = result.training
    encoded = artifact.encoded_training_matrix.to_numpy(dtype=float)
    model = artifact.config["model"]
    return {
        "candidate_id": artifact.config["candidate_id"],
        "locked_configuration_id": artifact.config["locked_configuration_id"],
        "pipeline_version": K02_PIPELINE_VERSION,
        "model_family": model["family"],
        "model_library": model["library"],
        "model_library_version": model["library_version"],
        "objective": model["objective"],
        "aft_loss_distribution": model["aft_loss_distribution"],
        "aft_loss_distribution_scale": float(model["aft_loss_distribution_scale"]),
        "time_offset_days": float(model["time_offset_days"]),
        "target_transform": model["target_transform"],
        "target_bounds": dict(artifact.target_bounds),
        "model_parameters": dict(artifact.model_params),
        "booster_num_boost_round": int(artifact.booster_num_boosted_rounds),
        "model_structure_sha256": artifact.model_structure_sha256,
        "model_prediction_semantics": model["prediction_semantics"],
        "negative_predictions_allowed": True,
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
        "model_convergence_status": artifact.model_diagnostics.get("convergence_status"),
        "model_diagnostics": dict(artifact.model_diagnostics),
        "inference_patients": int(len(result.inference.submission)),
        "inference_predictions_finite_numeric": bool(
            np.isfinite(result.inference.predictions).all()
        ),
        "submission_summary": dict(result.submission_summary),
        "sample_submission_summary": dict(result.sample_submission_summary),
        "submission_path": result.submission_path,
    }

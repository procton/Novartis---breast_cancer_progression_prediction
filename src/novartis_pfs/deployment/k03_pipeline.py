"""K03 locked three-family survival ensemble production/inference pipeline.

Implements the accepted M7 ensemble ENS_K02_XGBCOX_RANK:
- component A: REF_K02_AFT_ECOG_CLEAN (XGBoost survival:aft on clinical_baseline+ecog)
- component B: M7_XGBCOX_ECOG_CLEAN (XGBoost survival:cox on clinical_baseline+ecog)
- component C: M7_RANK_TRANSFER_CLEAN (regularized linear pairwise rank on F_SHARED_TRANSFER_V2)

Each component is fitted on the frozen 974-patient development partition only;
the confirmation partition is never used. Each component produces training
reference scores on that same training partition, which define a frozen
training-reference empirical CDF midrank normalizer. Inference component risk
scores are normalized with those frozen reference distributions and averaged
with equal weights (1/3 each). No test/validation data are used to fit
normalization or any component parameter.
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
    M5FeatureSources,
    M5InferenceSources,
    build_m5_feature_dataset,
    build_m5_inference_features,
    load_m5_feature_sources,
    load_m5_inference_sources,
    m5_feature_specs,
)
from novartis_pfs.modeling.m6_models import (
    M6_MODEL_VERSION,
    POST_LANDMARK_OFFSET_DAYS,
    FittedPairwiseRankingModel,
    FittedXGBoostAFTModel,
    fit_pairwise_ranking_linear,
    fit_xgboost_aft_model,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.models import FittedXGBoostCoxModel, fit_xgboost_cox_model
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
)
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.splits import build_splits_from_dataframe

K03_CONFIG_SCHEMA = "k03-calibration-config-v1"
K03_PIPELINE_VERSION = "k03-pipeline-v1"
K03_CANDIDATE_ID = "ENS_K02_XGBCOX_RANK"
K03_EXPECTED_COLUMNS = ("USUBJID", "prediction")
K03_COMPONENT_ORDER = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)
K03_COMPONENT_M7_IDS = {
    "component_a_aft_ecog": "REF_K02_AFT_ECOG_CLEAN",
    "component_b_xgbcox_ecog": "M7_XGBCOX_ECOG_CLEAN",
    "component_c_rank_transfer": "M7_RANK_TRANSFER_CLEAN",
}
K03_M7_CONFIG_SHA256 = "97c0b02f2e11fced0f992d560adb9c31f9ecaf08ab122ff3ecad512c7d33a697"
K03_LOCKED_POLICY = "clinical_value_focused"
K03_LOCKED_OFFSET_DAYS = 99.0
K03_COMPONENT_A_PARAMS: dict[str, Any] = {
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
K03_COMPONENT_B_PARAMS: dict[str, Any] = {
    "max_depth": 2,
    "eta": 0.05,
    "num_boost_round": 100,
    "min_child_weight": 10.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 10.0,
    "reg_alpha": 0.0,
    "tree_method": "hist",
    "device": "cpu",
    "seed": 0,
    "nthread": 2,
    "verbosity": 0,
}
K03_COMPONENT_C_PARAMS: dict[str, Any] = {"l2": 1.0, "max_iter": 400}
K03_EXPECTED_RAW_COUNTS = {
    "component_a_aft_ecog": 30,
    "component_b_xgbcox_ecog": 30,
    "component_c_rank_transfer": 146,
}
STRICT_ID_PATTERN = re.compile(r"^[0-9a-f]{16}$")


class K03PipelineError(RuntimeError):
    """Invalid K03 configuration, source input, fit or submission contract."""


class SubmissionValidationError(K03PipelineError):
    """Submission file/frame violates the competition contract."""


@dataclass
class K03ComponentTrainingArtifact:
    component_id: str
    m7_candidate_id: str
    family: str
    model_kind: str
    feature_space: str | None
    blocks: tuple[str, ...] | None
    policy: str
    raw_feature_columns: tuple[str, ...]
    feature_manifest: dict[str, Any]
    preprocessor: M5ClinicalPreprocessor
    preprocessor_manifest: dict[str, Any]
    raw_training_features: pd.DataFrame
    encoded_training_matrix: pd.DataFrame
    model: Any
    model_diagnostics: dict[str, Any]
    model_params: dict[str, Any]
    model_fingerprint: str
    training_reference_scores: np.ndarray
    normalizer: TrainingReferenceECDF
    normalizer_metadata: dict[str, Any]
    training_reference_fingerprint: str
    training_reference_stats: dict[str, Any]


@dataclass
class K03TrainingArtifact:
    config: dict[str, Any]
    dev_ids: tuple[str, ...]
    confirmation_patient_count: int
    dev_membership_sha256: str
    split_fingerprints_verified: bool
    component_order: tuple[str, ...]
    components: dict[str, K03ComponentTrainingArtifact]
    training_target_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class K03ComponentInferenceResult:
    component_id: str
    raw_feature_columns: tuple[str, ...]
    raw_features: pd.DataFrame
    encoded_features: pd.DataFrame
    raw_predictions: np.ndarray
    normalized_predictions: np.ndarray
    normalizer_metadata: dict[str, Any]


@dataclass
class K03InferenceResult:
    submission: pd.DataFrame
    original_order_ids: tuple[str, ...]
    components: dict[str, K03ComponentInferenceResult]
    ensemble_predictions: np.ndarray
    validation_summary: dict[str, Any]


@dataclass
class K03RunResult:
    training: K03TrainingArtifact
    inference: K03InferenceResult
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
        raise K03PipelineError("Development membership contains duplicate identifiers")
    return sha256_text("\n".join(sorted(ids)) + "\n")


def _validate_exact_params(actual: Mapping[str, Any], expected: Mapping[str, Any], context: str) -> None:
    for key, expected_value in expected.items():
        if key not in actual:
            raise K03PipelineError(f"{context}: missing locked parameter {key}")
        value = actual[key]
        if isinstance(expected_value, float):
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) != expected_value:
                raise K03PipelineError(f"{context}: parameter {key} must equal {expected_value!r}")
        elif isinstance(expected_value, int) and not isinstance(expected_value, bool):
            if isinstance(value, bool) or int(value) != expected_value:
                raise K03PipelineError(f"{context}: parameter {key} must equal {expected_value!r}")
        elif value != expected_value:
            raise K03PipelineError(f"{context}: parameter {key} must equal {expected_value!r}")


def _validate_component_config(
    component_id: str,
    component: Mapping[str, Any],
    expected_m7_id: str,
    *,
    expected_raw_count: int,
) -> None:
    if component_id not in K03_COMPONENT_M7_IDS:
        raise K03PipelineError(f"Unknown K03 component id: {component_id}")
    if str(component.get("component_id")) != component_id:
        raise K03PipelineError(f"Component id mismatch for {component_id}")
    if str(component.get("m7_candidate_id")) != expected_m7_id:
        raise K03PipelineError(f"Component {component_id} must map to M7 candidate {expected_m7_id}")
    if str(component.get("policy")) != K03_LOCKED_POLICY:
        raise K03PipelineError(f"Component {component_id} policy must be clinical_value_focused")
    raw_cols = list(component.get("raw_feature_columns", []))
    if len(raw_cols) != expected_raw_count or int(component.get("raw_feature_count", -1)) != expected_raw_count:
        raise K03PipelineError(f"Component {component_id} raw feature count must be {expected_raw_count}")
    if len(set(raw_cols)) != len(raw_cols):
        raise K03PipelineError(f"Component {component_id} raw feature columns contain duplicates")
    if str(component.get("augmentation_plan")) != "clean" or str(component.get("training_mode")) != "clean":
        raise K03PipelineError(f"Component {component_id} must use clean training without augmentation")
    kind = str(component.get("model_kind"))
    if component_id == "component_a_aft_ecog":
        if kind != "xgboost_aft" or list(component.get("blocks") or []) != ["clinical_baseline", "ecog"] or component.get("feature_space") is not None:
            raise K03PipelineError("Component A locked feature/model contract mismatch")
        _validate_exact_params(component.get("model_params", {}), K03_COMPONENT_A_PARAMS, "component A")
    elif component_id == "component_b_xgbcox_ecog":
        if kind != "xgboost_cox" or list(component.get("blocks") or []) != ["clinical_baseline", "ecog"] or component.get("feature_space") is not None:
            raise K03PipelineError("Component B locked feature/model contract mismatch")
        _validate_exact_params(component.get("model_params", {}), K03_COMPONENT_B_PARAMS, "component B")
    elif component_id == "component_c_rank_transfer":
        if kind != "pairwise_ranking" or component.get("blocks") is not None or str(component.get("feature_space")) != "F_SHARED_TRANSFER_V2":
            raise K03PipelineError("Component C locked feature/model contract mismatch")
        _validate_exact_params(component.get("model_params", {}), K03_COMPONENT_C_PARAMS, "component C")


def load_k03_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
        config_sha = sha256_text(canonical)
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise K03PipelineError(f"K03 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise K03PipelineError("K03 configuration is not valid JSON") from exc
    if config.get("schema_version") != K03_CONFIG_SCHEMA:
        raise K03PipelineError("K03 configuration schema_version mismatch")
    required = (
        "starting_checkpoint",
        "candidate_id",
        "ensemble_id",
        "component_order",
        "components",
        "ensemble",
        "m7_reference",
        "validation",
        "preprocessing",
        "production_training",
    )
    missing = [k for k in required if k not in config]
    if missing:
        raise K03PipelineError(f"K03 configuration missing keys: {', '.join(missing)}")
    if config["starting_checkpoint"] != "ab03bcc2cb661a1e32278737f254800d61f0da33":
        raise K03PipelineError("K03 starting_checkpoint mismatch")
    if config["candidate_id"] != K03_CANDIDATE_ID or config["ensemble_id"] != K03_CANDIDATE_ID:
        raise K03PipelineError("K03 locked candidate/ensemble id mismatch")
    if tuple(config["component_order"]) != K03_COMPONENT_ORDER:
        raise K03PipelineError("K03 component_order mismatch")
    components = config["components"]
    if set(components) != set(K03_COMPONENT_ORDER):
        raise K03PipelineError("K03 components set mismatch")
    for cid in K03_COMPONENT_ORDER:
        _validate_component_config(
            cid,
            components[cid],
            K03_COMPONENT_M7_IDS[cid],
            expected_raw_count=K03_EXPECTED_RAW_COUNTS[cid],
        )
    ens = config["ensemble"]
    expected_weights = {cid: 1.0 / 3.0 for cid in K03_COMPONENT_ORDER}
    _validate_exact_params(ens.get("weights", {}), expected_weights, "ensemble weights")
    norm = ens.get("normalization", {})
    if str(norm.get("method")) != "training_reference_empirical_cdf_midrank":
        raise K03PipelineError("K03 normalization method mismatch")
    if norm.get("fit_on_test_or_validation_data") is not False:
        raise K03PipelineError("K03 normalization must be training-reference only")
    if str(config["production_training"].get("fit_partition")) != "frozen_development_partition":
        raise K03PipelineError("K03 production fit partition must be frozen_development_partition")
    if int(config["production_training"].get("fit_development_patients", -1)) != 974:
        raise K03PipelineError("K03 production fit development patient count must be 974")
    if config["production_training"].get("fit_grid_search") is not False:
        raise K03PipelineError("K03 production fit_grid_search must be false")
    if config["production_training"].get("full_1146_refit_authorized") is not False:
        raise K03PipelineError("K03 full 1,146-patient refit is not authorized")
    validation = config["validation"]
    if int(validation.get("development_partition_size", -1)) != 974:
        raise K03PipelineError("K03 locked development partition size must be 974")
    if int(validation.get("confirmation_partition_size", -1)) != 172:
        raise K03PipelineError("K03 locked confirmation partition size must be 172")
    if len(str(validation.get("development_membership_sha256", ""))) != 64:
        raise K03PipelineError("K03 development membership fingerprint missing")
    ref = config["m7_reference"]
    if str(ref.get("config_sha256")) != K03_M7_CONFIG_SHA256:
        raise K03PipelineError("K03 M7 reference config SHA-256 mismatch")
    if tuple(ref.get("candidate_ids", [])) != tuple(K03_COMPONENT_M7_IDS.values()):
        raise K03PipelineError("K03 M7 reference candidate ids mismatch")
    return config, config_sha


def parse_validation_config_text(raw_text: str, *, expected_sha256: str) -> tuple[dict[str, Any], str]:
    raw_bytes = raw_text.encode("utf-8")
    actual = sha256_bytes(raw_bytes)
    if actual != expected_sha256:
        raise K03PipelineError(
            f"M3 validation config SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    try:
        config = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise K03PipelineError("Embedded M3 validation configuration is not valid JSON") from exc
    return config, actual


def load_validation_config_text_file(path: str | Path, *, expected_sha256: str) -> tuple[str, dict[str, Any], str]:
    config_path = Path(path)
    if not config_path.is_file():
        raise K03PipelineError(f"M3 validation configuration not found: {config_path}")
    raw_text = config_path.read_text(encoding="utf-8")
    config, sha = parse_validation_config_text(raw_text, expected_sha256=expected_sha256)
    return raw_text, config, sha


def resolve_development_partition(
    train_frame: pd.DataFrame,
    validation_config: Mapping[str, Any],
    k03_config: Mapping[str, Any],
) -> tuple[list[str], list[str], dict[str, Any]]:
    bundle = build_splits_from_dataframe(train_frame, validation_config)
    dev_ids = sorted(str(pid) for pid in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(pid) for pid in bundle.confirmation.confirmation_ids)
    expected = k03_config["validation"]
    if len(dev_ids) != int(expected["development_partition_size"]):
        raise K03PipelineError("Reconstructed development partition size differs from locked value")
    if len(confirm_ids) != int(expected["confirmation_partition_size"]):
        raise K03PipelineError("Reconstructed confirmation partition size differs from locked value")
    dev_sha = development_membership_sha256(dev_ids)
    if dev_sha != str(expected["development_membership_sha256"]):
        raise K03PipelineError("Reconstructed development membership fingerprint differs from locked value")
    if bundle.confirmation.fingerprint != str(expected["confirmation_partition_sha256"]):
        raise K03PipelineError("Reconstructed confirmation partition fingerprint mismatch")
    fingerprints = bundle.manifest["split_fingerprints"]
    actual_folds = fingerprints.get("outer_fold_sha256", {})
    if dict(expected.get("outer_fold_sha256", {})) != dict(actual_folds):
        raise K03PipelineError("Reconstructed outer-fold fingerprints differ from locked values")
    actual_repeats = fingerprints.get("outer_repeat_sha256", {})
    if expected.get("outer_repeat_sha256") and dict(expected["outer_repeat_sha256"]) != dict(actual_repeats):
        raise K03PipelineError("Reconstructed repeat fingerprints differ from locked values")
    if set(dev_ids) & set(confirm_ids):
        raise K03PipelineError("Development and confirmation partitions overlap")
    summary = {
        "development_partition_size": len(dev_ids),
        "confirmation_partition_size": len(confirm_ids),
        "confirmation_partition_sha256": str(bundle.confirmation.fingerprint),
        "development_membership_sha256": dev_sha,
        "split_fingerprints_verified": True,
        "confirmation_partition_used_for_fitting_or_evaluation": False,
    }
    return dev_ids, confirm_ids, summary


def _build_preprocessing_config(config: Mapping[str, Any]) -> M5PreprocessingConfig:
    prep = config["preprocessing"]
    wins = prep.get("winsorize_quantiles")
    return M5PreprocessingConfig(
        policy=str(config.get("ensemble", {}).get("policy", K03_LOCKED_POLICY))
        if "policy" in config.get("ensemble", {})
        else K03_LOCKED_POLICY,
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=(float(wins[0]), float(wins[1])) if wins is not None else None,
        version=str(prep.get("version", M5_PREPROCESSING_VERSION)),
    )


def _build_component_dataset(
    dev_sources: M5FeatureSources,
    component_cfg: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[FeatureDataset, dict[str, str], M5PreprocessingConfig, M5ClinicalPreprocessor]:
    component_id = str(component_cfg["component_id"])
    dataset = build_m5_feature_dataset(
        dev_sources,
        feature_space=component_cfg.get("feature_space"),
        blocks=list(component_cfg.get("blocks") or []) if component_cfg.get("blocks") is not None else None,
        acquisition_restricted=True,
    )
    expected_columns = list(component_cfg["raw_feature_columns"])
    actual_columns = list(dataset.X.columns)
    if actual_columns != expected_columns:
        raise K03PipelineError(
            f"{component_id}: raw feature names/order differ from locked K03 configuration"
        )
    if len(actual_columns) != int(component_cfg["raw_feature_count"]):
        raise K03PipelineError(f"{component_id}: raw feature count differs from locked count")
    if dataset.manifest.get("acquisition_restricted") is not True:
        raise K03PipelineError(f"{component_id}: component feature space must be acquisition-restricted")
    if dataset.manifest.get("acquisition_sensitive_features"):
        raise K03PipelineError(f"{component_id}: acquisition-sensitive raw features present")
    specs = m5_feature_specs()
    kinds: dict[str, str] = {}
    for column in actual_columns:
        if column not in specs:
            raise K03PipelineError(f"{component_id}: unknown raw feature {column}")
        kinds[str(column)] = specs[str(column)].raw_kind
    prep_config = _build_preprocessing_config(config)
    preprocessor = M5ClinicalPreprocessor(
        kinds,
        actual_columns,
        config=prep_config,
        feature_blocks=dataset.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=dataset.manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
    )
    return dataset, kinds, prep_config, preprocessor


def _diagnostics_compact(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    keep = (
        "library",
        "library_version",
        "objective",
        "convergence_status",
        "iterations",
        "optimizer_success",
        "log_likelihood",
        "num_boost_round",
        "fixed_train_budget_no_early_stopping",
        "early_stopping_used",
        "tree_method",
        "device",
        "build_use_cuda",
        "n_features",
        "n_rows",
        "n_events",
        "n_censored",
        "active_coefficients_abs_gt_1e-8",
        "coefficient_l1_norm",
        "coefficient_l2_norm",
        "pair_construction",
        "pair_weighting",
        "n_pairs",
        "convergence_warning_count",
        "warnings",
        "label_bound_convention",
        "label_convention",
        "prediction_scale",
        "prediction_semantics",
        "l2",
        "penalizer",
        "l1_ratio",
        "model_params",
        "time_offset_days",
        "time_transform",
        "aft_loss_distribution",
        "aft_loss_distribution_scale",
        "wrapper_version",
        "model_version",
    )
    return {k: diagnostics.get(k) for k in keep if k in diagnostics}


def _fit_component_model(
    component_cfg: Mapping[str, Any],
    X_encoded: pd.DataFrame,
    targets: SurvivalTargets,
) -> tuple[Any, dict[str, Any], dict[str, Any], str]:
    component_id = str(component_cfg["component_id"])
    m7_id = str(component_cfg["m7_candidate_id"])
    params = dict(component_cfg["model_params"])
    config_id = f"{m7_id}_fixed"
    if component_id == "component_a_aft_ecog":
        _validate_exact_params(params, K03_COMPONENT_A_PARAMS, "component A fit")
        model = fit_xgboost_aft_model(
            X_encoded,
            targets,
            model_id=m7_id,
            config_id=config_id,
            params=params,
            offset_days=K03_LOCKED_OFFSET_DAYS,
        )
        diagnostics = dict(model.diagnostics)
        if diagnostics.get("objective") != "survival:aft":
            raise K03PipelineError("Component A objective mismatch")
        if diagnostics.get("convergence_status") != "completed_fixed_rounds":
            raise K03PipelineError("Component A failed to complete fixed boosting rounds")
        if diagnostics.get("early_stopping_used") is not False:
            raise K03PipelineError("Component A unexpectedly used early stopping")
        if diagnostics.get("label_bound_convention") != (
            "lower=observed follow-up tau; upper=tau for events and +inf for right-censored"
        ):
            raise K03PipelineError("Component A label-bound convention mismatch")
        if int(diagnostics.get("num_boost_round", -1)) != 100:
            raise K03PipelineError("Component A boosting rounds mismatch")
        if diagnostics.get("aft_loss_distribution") != "normal" or float(diagnostics.get("aft_loss_distribution_scale", -1.0)) != 1.0:
            raise K03PipelineError("Component A AFT loss distribution mismatch")
        expected_model_params = {k: params[k] for k in ("max_depth", "eta", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "seed", "nthread")}
        if diagnostics.get("model_params") != expected_model_params:
            raise K03PipelineError("Component A fitted booster parameters mismatch")
        try:
            raw_model = model.booster.save_raw(raw_format="json")
        except Exception as exc:
            raise K03PipelineError("Could not serialize Component A booster") from exc
        fingerprint = sha256_bytes(raw_model)
        model_params = {
            "objective": "survival:aft",
            "config_id": config_id,
            "num_boost_round": 100,
            "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": 1.0,
            "time_offset_days": K03_LOCKED_OFFSET_DAYS,
            **expected_model_params,
        }
    elif component_id == "component_b_xgbcox_ecog":
        _validate_exact_params(params, K03_COMPONENT_B_PARAMS, "component B fit")
        model = fit_xgboost_cox_model(
            X_encoded,
            targets,
            model_id=m7_id,
            config_id=config_id,
            params=params,
        )
        diagnostics = dict(model.diagnostics)
        if diagnostics.get("objective") != "survival:cox":
            raise K03PipelineError("Component B objective mismatch")
        if diagnostics.get("convergence_status") != "completed_fixed_rounds":
            raise K03PipelineError("Component B failed to complete fixed boosting rounds")
        if diagnostics.get("early_stopping_used") is not False:
            raise K03PipelineError("Component B unexpectedly used early stopping")
        if diagnostics.get("label_convention") != (
            "positive label = observed event time; negative label = right-censored time"
        ):
            raise K03PipelineError("Component B label convention mismatch")
        if int(diagnostics.get("num_boost_round", -1)) != 100:
            raise K03PipelineError("Component B boosting rounds mismatch")
        expected_model_params = {k: params[k] for k in ("max_depth", "eta", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "seed", "nthread")}
        if diagnostics.get("model_params") != expected_model_params:
            raise K03PipelineError("Component B fitted booster parameters mismatch")
        try:
            raw_model = model.booster.save_raw(raw_format="json")
        except Exception as exc:
            raise K03PipelineError("Could not serialize Component B booster") from exc
        fingerprint = sha256_bytes(raw_model)
        model_params = {
            "objective": "survival:cox",
            "config_id": config_id,
            "num_boost_round": 100,
            **expected_model_params,
        }
    elif component_id == "component_c_rank_transfer":
        _validate_exact_params(params, K03_COMPONENT_C_PARAMS, "component C fit")
        model = fit_pairwise_ranking_linear(
            X_encoded,
            targets,
            model_id=m7_id,
            config_id=config_id,
            l2=float(params["l2"]),
            max_iter=int(params["max_iter"]),
        )
        diagnostics = dict(model.diagnostics)
        if diagnostics.get("convergence_status") != "converged":
            raise K03PipelineError("Component C pairwise ranking did not converge")
        if float(diagnostics.get("l2", -1.0)) != 1.0:
            raise K03PipelineError("Component C l2 mismatch")
        if str(diagnostics.get("pair_weighting")) != "uniform_unweighted_official_metric_pairs":
            raise K03PipelineError("Component C pair weighting semantics mismatch")
        coef = model.coef_
        if isinstance(coef, pd.Series):
            coef_arr = coef.to_numpy(dtype=float)
            names = list(map(str, coef.index))
        else:
            coef_arr = np.asarray(coef, dtype=float).reshape(-1)
            names = list(model.feature_columns)
        if not bool(np.isfinite(coef_arr).all()):
            raise K03PipelineError("Component C produced non-finite coefficients")
        fingerprint = sha256_bytes(
            ("\n".join(names) + "\n").encode("utf-8")
            + np.ascontiguousarray(coef_arr).astype("<f8").tobytes()
        )
        model_params = {
            "objective": "pairwise_survival_ranking_mean_softplus",
            "config_id": config_id,
            "l2": 1.0,
            "max_iter": 400,
            "n_features": int(len(coef_arr)),
            "n_pairs": int(diagnostics.get("n_pairs", -1)),
            "pair_weighting": "uniform_unweighted_official_metric_pairs",
        }
    else:
        raise K03PipelineError(f"Unsupported component {component_id}")
    if int(diagnostics.get("n_rows", -1)) != len(X_encoded) or int(diagnostics.get("n_features", -1)) != X_encoded.shape[1]:
        raise K03PipelineError(f"{component_id}: diagnostics row/feature mismatch")
    return model, _diagnostics_compact(diagnostics), model_params, fingerprint


def _training_reference_summary(scores: np.ndarray) -> tuple[str, dict[str, Any]]:
    values = np.asarray(scores, dtype=float).reshape(-1)
    if len(values) == 0 or not bool(np.isfinite(values).all()):
        raise K03PipelineError("Training reference scores must be non-empty finite")
    digest = sha256_bytes(np.ascontiguousarray(values).astype("<f8").tobytes())
    stats = {
        "count": int(len(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std_ddof0": float(np.std(values)),
        "unique_count": int(len(np.unique(values))),
        "ties_present": bool(len(np.unique(values)) < len(values)),
        "sha256_float64_little_endian_training_order": digest,
    }
    return digest, stats


def fit_k03_production_model(
    *,
    data_root: str | Path,
    k03_config: Mapping[str, Any] | str | Path,
    validation_config_raw_text: str,
) -> K03TrainingArtifact:
    config, _ = load_k03_config(k03_config)
    validation_config, _ = parse_validation_config_text(
        validation_config_raw_text,
        expected_sha256=str(config["validation"]["m3_config_sha256"]),
    )
    root = Path(data_root)
    train_path = root / "train.csv"
    if not train_path.is_file():
        raise K03PipelineError("Training input not found: train.csv under configured root")
    train_raw = load_table(train_path)
    dev_ids, confirm_ids, split_summary = resolve_development_partition(
        train_raw, validation_config, config
    )
    sources = load_m5_feature_sources(root, include_ids=dev_ids)
    if tuple(str(v) for v in sources.alignment.patient_ids) != tuple(dev_ids):
        raise K03PipelineError("Development source alignment mismatch after filtering")
    if set(sources.alignment.patient_ids) & set(confirm_ids):
        raise K03PipelineError("Confirmation patient leaked into K03 training sources")
    component_artifacts: dict[str, K03ComponentTrainingArtifact] = {}
    for component_id in K03_COMPONENT_ORDER:
        component_cfg = config["components"][component_id]
        dataset, kinds, prep_config, preprocessor = _build_component_dataset(
            sources, component_cfg, config
        )
        guard = FoldIsolationGuard(
            sources.alignment.patient_ids,
            protected_ids=confirm_ids,
            stage=f"k03_production_fit:{component_id}",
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
        X_encoded = guarded.transform(dataset.X).reset_index(drop=True)
        model, diagnostics, model_params, model_fingerprint = _fit_component_model(
            component_cfg, X_encoded, dataset.targets
        )
        raw_train_predictions = np.asarray(model.predict(X_encoded), dtype=float).reshape(-1)
        if len(raw_train_predictions) != len(dataset.X) or not bool(np.isfinite(raw_train_predictions).all()):
            raise K03PipelineError(f"{component_id}: non-finite/mis-sized training reference predictions")
        if component_id in {"component_a_aft_ecog", "component_b_xgbcox_ecog"} and component_id == "component_b_xgbcox_ecog":
            if not bool((raw_train_predictions > 0.0).all()):
                raise K03PipelineError("Component B hazard predictions must be positive")
        normalizer = TrainingReferenceECDF.fit(raw_train_predictions)
        normalizer_metadata = normalizer.metadata()
        normalizer_metadata["reference_min"] = float(np.min(raw_train_predictions))
        normalizer_metadata["reference_max"] = float(np.max(raw_train_predictions))
        normalizer_metadata["reference_mean"] = float(np.mean(raw_train_predictions))
        ref_fp, ref_stats = _training_reference_summary(raw_train_predictions)
        component_artifacts[component_id] = K03ComponentTrainingArtifact(
            component_id=component_id,
            m7_candidate_id=str(component_cfg["m7_candidate_id"]),
            family=str(component_cfg["family"]),
            model_kind=str(component_cfg["model_kind"]),
            feature_space=component_cfg.get("feature_space"),
            blocks=tuple(component_cfg["blocks"]) if component_cfg.get("blocks") is not None else None,
            policy=str(component_cfg["policy"]),
            raw_feature_columns=tuple(dataset.X.columns),
            feature_manifest=dict(dataset.manifest),
            preprocessor=preprocessor,
            preprocessor_manifest=preprocessor.describe(),
            raw_training_features=dataset.X.reset_index(drop=True).copy(deep=True),
            encoded_training_matrix=X_encoded.copy(deep=True),
            model=model,
            model_diagnostics=diagnostics,
            model_params=model_params,
            model_fingerprint=model_fingerprint,
            training_reference_scores=raw_train_predictions.copy(),
            normalizer=normalizer,
            normalizer_metadata=normalizer_metadata,
            training_reference_fingerprint=ref_fp,
            training_reference_stats=ref_stats,
        )
    target_counts = {
        "n_patients": int(len(sources.targets)),
        "events": int(np.sum(sources.targets.event == 1)),
        "censored": int(np.sum(sources.targets.event == 0)),
    }
    return K03TrainingArtifact(
        config=config,
        dev_ids=tuple(dev_ids),
        confirmation_patient_count=len(confirm_ids),
        dev_membership_sha256=split_summary["development_membership_sha256"],
        split_fingerprints_verified=True,
        component_order=K03_COMPONENT_ORDER,
        components=component_artifacts,
        training_target_counts=target_counts,
    )


def _validate_component_inference_frame(
    component_cfg: Mapping[str, Any],
    manifest: Mapping[str, Any],
    raw_frame_columns: Sequence[str],
    *,
    component_id: str,
) -> None:
    expected = list(component_cfg["raw_feature_columns"])
    if list(manifest.get("raw_feature_columns", [])) != expected:
        raise K03PipelineError(f"{component_id}: inference manifest feature columns differ from locked K03 configuration")
    if list(map(str, raw_frame_columns)) != expected:
        raise K03PipelineError(f"{component_id}: inference raw feature frame columns differ from locked configuration")
    if manifest.get("acquisition_restricted") is not True:
        raise K03PipelineError(f"{component_id}: inference feature space must be acquisition-restricted")
    if manifest.get("acquisition_sensitive_features"):
        raise K03PipelineError(f"{component_id}: acquisition-sensitive inference raw features present")


def predict_k03_inference(
    artifact: K03TrainingArtifact,
    inference_root: str | Path,
    *,
    inference_split: str = "test",
) -> K03InferenceResult:
    config = artifact.config
    inference_sources = load_m5_inference_sources(inference_root, split=inference_split)
    sorted_ids = list(inference_sources.alignment.patient_ids)
    original_ids = (
        list(inference_sources.original_order_ids)
        if inference_sources.original_order_ids is not None
        else sorted_ids
    )
    if len(set(original_ids)) != len(original_ids) or set(original_ids) != set(sorted_ids):
        raise K03PipelineError("Inference original order and alignment are inconsistent")
    order_idx = {pid: i for i, pid in enumerate(sorted_ids)}
    reorder = np.asarray([order_idx[pid] for pid in original_ids], dtype=int)
    component_results: dict[str, K03ComponentInferenceResult] = {}
    for component_id in artifact.component_order:
        component_cfg = config["components"][component_id]
        component_artifact = artifact.components[component_id]
        raw_manifest = (
            build_m5_inference_features(
                inference_sources,
                feature_space=component_cfg.get("feature_space"),
                blocks=list(component_cfg["blocks"]) if component_cfg.get("blocks") is not None else None,
                acquisition_restricted=True,
            )
            if component_cfg.get("blocks") is not None
            else build_m5_inference_features(
                inference_sources,
                feature_space=component_cfg.get("feature_space"),
                acquisition_restricted=True,
            )
        )
        _validate_component_inference_frame(
            component_cfg,
            raw_manifest.manifest,
            raw_manifest.X.columns,
            component_id=component_id,
        )
        sorted_X = raw_manifest.X.reset_index(drop=True)
        if len(sorted_X) != len(sorted_ids):
            raise K03PipelineError(f"{component_id}: inference feature row count mismatch")
        raw_ordered = sorted_X.iloc[reorder].reset_index(drop=True).copy(deep=True)
        if tuple(raw_ordered.columns) != component_artifact.raw_feature_columns:
            raise K03PipelineError(f"{component_id}: inference raw feature columns/order differ from training")
        encoded_ordered = component_artifact.preprocessor.transform(raw_ordered).reset_index(drop=True)
        raw_predictions = np.asarray(
            component_artifact.model.predict(encoded_ordered), dtype=float
        ).reshape(-1)
        if len(raw_predictions) != len(original_ids) or not bool(np.isfinite(raw_predictions).all()):
            raise K03PipelineError(f"{component_id}: non-finite/mis-sized inference predictions")
        if component_id == "component_b_xgbcox_ecog" and not bool((raw_predictions > 0.0).all()):
            raise K03PipelineError("Component B inference hazard predictions must be positive")
        normalized = np.asarray(
            component_artifact.normalizer.transform(raw_predictions), dtype=float
        ).reshape(-1)
        if len(normalized) != len(original_ids) or not bool(np.isfinite(normalized).all()):
            raise K03PipelineError(f"{component_id}: non-finite/mis-sized normalized predictions")
        if bool(np.any(normalized < -1e-12)) or bool(np.any(normalized > 1.0 + 1e-12)):
            raise K03PipelineError(f"{component_id}: normalized predictions outside [0,1]")
        component_results[component_id] = K03ComponentInferenceResult(
            component_id=component_id,
            raw_feature_columns=tuple(raw_ordered.columns),
            raw_features=raw_ordered,
            encoded_features=encoded_ordered,
            raw_predictions=raw_predictions,
            normalized_predictions=normalized,
            normalizer_metadata=dict(component_artifact.normalizer_metadata),
        )
    weights = config["ensemble"]["weights"]
    normalized_stack = np.vstack(
        [component_results[cid].normalized_predictions for cid in artifact.component_order]
    )
    # Accepted M7 equal-weight aggregation: arithmetic mean across component rows
    # (np.mean on the stacked normalized predictions) preserved exactly.
    ensemble_predictions = np.mean(normalized_stack, axis=0)
    if len(ensemble_predictions) != len(original_ids) or not bool(np.isfinite(ensemble_predictions).all()):
        raise K03PipelineError("Ensemble produced non-finite/mis-sized predictions")
    if bool(np.any(ensemble_predictions < -1e-12)) or bool(np.any(ensemble_predictions > 1.0 + 1e-12)):
        raise K03PipelineError("Ensemble normalized predictions outside [0,1]")
    submission = pd.DataFrame(
        {"USUBJID": list(original_ids), "prediction": ensemble_predictions.astype(float)}
    )
    validation_summary = validate_submission_frame(submission, original_ids)
    validation_summary["predictions_normalized_risk_in_unit_interval"] = True
    return K03InferenceResult(
        submission=submission,
        original_order_ids=tuple(original_ids),
        components=component_results,
        ensemble_predictions=ensemble_predictions,
        validation_summary=validation_summary,
    )


def _validate_numeric_predictions(values: Sequence[Any], *, context: str = "prediction") -> np.ndarray:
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


def validate_submission_frame(frame: pd.DataFrame, expected_ids: Sequence[str]) -> dict[str, Any]:
    if not isinstance(frame, pd.DataFrame):
        raise SubmissionValidationError("Submission must be a pandas DataFrame")
    if list(frame.columns) != list(K03_EXPECTED_COLUMNS):
        raise SubmissionValidationError(
            f"Submission columns must be exactly {list(K03_EXPECTED_COLUMNS)}"
        )
    expected = [str(pid) for pid in expected_ids]
    if len(set(expected)) != len(expected):
        raise SubmissionValidationError("Expected test identifiers contain duplicates")
    ids: list[str] = []
    for value in frame["USUBJID"].tolist():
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
    submission: pd.DataFrame, output_path: str | Path, *, expected_ids: Sequence[str]
) -> Path:
    validate_submission_frame(submission, expected_ids)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    output = submission.loc[:, list(K03_EXPECTED_COLUMNS)].copy(deep=True)
    output.to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n")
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
    if header != list(K03_EXPECTED_COLUMNS):
        raise SubmissionValidationError(
            f"Submission CSV header must be exactly {','.join(K03_EXPECTED_COLUMNS)}"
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
    data_root: str | Path, expected_ids: Sequence[str], *, sample_filename: str = "sample_submission.csv"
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
        raise SubmissionValidationError("sample_submission.csv identifiers do not align with dynamic test cohort")
    return {
        "sample_submission_present": True,
        "validated": True,
        "row_count": int(len(ids)),
        "ids_match_test": True,
        "sample_order_matches_test": ids == expected,
        "assumed_row_count": False,
    }


def run_k03_calibration(
    *,
    data_root: str | Path,
    k03_config: Mapping[str, Any],
    validation_config_raw_text: str,
    inference_root: str | Path | None = None,
    inference_split: str = "test",
    output_path: str | Path | None = None,
    return_artifacts: bool = True,
) -> K03RunResult:
    config, _ = load_k03_config(k03_config)
    artifact = fit_k03_production_model(
        data_root=data_root,
        k03_config=config,
        validation_config_raw_text=validation_config_raw_text,
    )
    inference_source_root = Path(inference_root) if inference_root is not None else Path(data_root)
    inference_result = predict_k03_inference(
        artifact, inference_source_root, inference_split=inference_split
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
        submission_summary = validate_submission_file(written, inference_result.original_order_ids)
        stored_path = written.as_posix()
    else:
        stored_path = None
    submission_summary["validation_only_without_write"] = output_path is None
    return K03RunResult(
        training=artifact,
        inference=inference_result,
        submission_path=stored_path,
        submission_summary=submission_summary,
        sample_submission_summary=sample_summary,
    )


def aggregate_run_summary(result: K03RunResult) -> dict[str, Any]:
    artifact = result.training
    comp_summary: dict[str, Any] = {}
    for component_id in artifact.component_order:
        comp = artifact.components[component_id]
        encoded = comp.encoded_training_matrix
        comp_summary[component_id] = {
            "component_id": component_id,
            "m7_candidate_id": comp.m7_candidate_id,
            "family": comp.family,
            "model_kind": comp.model_kind,
            "feature_space": comp.feature_space,
            "blocks": list(comp.blocks) if comp.blocks is not None else [],
            "policy": comp.policy,
            "raw_feature_count": len(comp.raw_feature_columns),
            "encoded_feature_count": int(encoded.shape[1]),
            "encoded_feature_names_sha256": comp.preprocessor_manifest.get("encoded_feature_names_sha256"),
            "encoded_training_matrix_sha256": sha256_bytes(
                np.ascontiguousarray(encoded.to_numpy(dtype=float)).astype("<f8").tobytes()
            ),
            "model_params": dict(comp.model_params),
            "model_diagnostics": dict(comp.model_diagnostics),
            "model_fingerprint": comp.model_fingerprint,
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "training_reference_stats": dict(comp.training_reference_stats),
            "normalizer_metadata": dict(comp.normalizer_metadata),
        }
    inf = result.inference
    component_inference = {
        cid: {
            "raw_feature_count": int(len(inf.components[cid].raw_feature_columns)),
            "encoded_feature_count": int(inf.components[cid].encoded_features.shape[1]),
            "raw_prediction_min": float(np.min(inf.components[cid].raw_predictions)),
            "raw_prediction_max": float(np.max(inf.components[cid].raw_predictions)),
            "normalized_prediction_min": float(np.min(inf.components[cid].normalized_predictions)),
            "normalized_prediction_max": float(np.max(inf.components[cid].normalized_predictions)),
            "normalized_predictions_finite": bool(np.isfinite(inf.components[cid].normalized_predictions).all()),
        }
        for cid in artifact.component_order
    }
    ens = np.asarray(inf.ensemble_predictions, dtype=float)
    return {
        "candidate_id": artifact.config["candidate_id"],
        "ensemble_id": artifact.config["ensemble_id"],
        "pipeline_version": K03_PIPELINE_VERSION,
        "starting_checkpoint": artifact.config["starting_checkpoint"],
        "component_order": list(artifact.component_order),
        "component_summaries": comp_summary,
        "ensemble": {
            "method": artifact.config["ensemble"]["method"],
            "weights": dict(artifact.config["ensemble"]["weights"]),
            "normalization": dict(artifact.config["ensemble"]["normalization"]),
            "equal_weights": True,
            "higher_is_higher_risk": True,
        },
        "development_patients": len(artifact.dev_ids),
        "development_membership_sha256": artifact.dev_membership_sha256,
        "split_fingerprints_verified": artifact.split_fingerprints_verified,
        "training_target_counts": dict(artifact.training_target_counts),
        "inference_patients": int(len(ens)),
        "ensemble_prediction_stats": {
            "min": float(np.min(ens)),
            "max": float(np.max(ens)),
            "mean": float(np.mean(ens)),
            "finite": bool(np.isfinite(ens).all()),
            "normalized_risk_in_unit_interval": bool(np.all(ens >= -1e-12) and np.all(ens <= 1.0 + 1e-12)),
            "unique_count": int(len(np.unique(ens))),
        },
        "component_inference_stats": component_inference,
        "submission_summary": dict(result.submission_summary),
        "sample_submission_summary": dict(result.sample_submission_summary),
        "submission_path": result.submission_path,
    }

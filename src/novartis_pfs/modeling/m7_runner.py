"""M7 domain-generalization campaign runner.

Executes the frozen 15-fold development campaign with deterministic raw-source
training augmentation, candidate fitting, all 13 frozen robustness scenarios,
paired/bootstrap comparisons, S06 subgroup diagnostics, Stage D pseudo-domain
diagnostics/transfer and Stage E ensemble pilot. Aggregate evidence is written
under reports/; all patient-level checkpoints/predictions stay under ignored
artifacts/m7/.
"""

from __future__ import annotations

import csv
import json
import math
import resource
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    BLOCK_ACQUISITION,
    BLOCK_CONCOMITANT_MED,
    BLOCK_MEDICAL_HISTORY,
    BLOCK_SAFETY,
    M5FeatureSources,
    M5_SPACES,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
    subset_m5_feature_sources,
)
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.cox_numpy import fit_ridge_cox_numpy
from novartis_pfs.modeling.m4_runner import (
    _atomic_write_json,
    _build_scenario_specs,
    _canonical_json,
    _convert_results_to_repeats,
    _sha256_file,
    _sha256_text,
)
from novartis_pfs.modeling.m5_runner import (
    _aggregate_primary_from_repeats,
    _compact_preprocessing_for_cv,
    _feature_source_tables,
)
from novartis_pfs.modeling.m6_models import (
    FittedXGBoostAFTModel,
    fit_pairwise_ranking_linear,
    fit_xgboost_aft_model,
)
from novartis_pfs.modeling.m6_runner import _compute_s06_all_models
from novartis_pfs.modeling.m7_augmentation import (
    M7_AUGMENTATION_VERSION,
    AugmentationError,
    build_augmented_views,
    empty_supplementary_tables,
    patient_aggregate_weights,
    thin_m5_sources,
)
from novartis_pfs.modeling.m7_domain_audit import (
    build_domain_shift_audit,
    build_pseudo_domains,
    write_feature_audit_csv,
)
from novartis_pfs.modeling.m7_models import (
    TrainingReferenceECDF,
    fit_weighted_xgboost_aft_model,
)
from novartis_pfs.modeling.models import (
    FittedXGBoostCoxModel,
    ModelError,
    ModelFitError,
    fit_xgboost_cox_model,
)
from novartis_pfs.modeling.perturbations import (
    DAY_COLUMNS,
    drop_table_columns_if_present,
    load_zero_support_columns,
)
from novartis_pfs.modeling.preprocessing_m5 import (
    GuardedM5Preprocessor,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
    M5PreprocessingError,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    ModelingDataError,
    SurvivalTargets,
    align_predictions_to_ids,
    split_feature_dataset,
)
from novartis_pfs.validation.aggregation import paired_fold_deltas
from novartis_pfs.validation.isolation import FoldIsolationGuard, LeakageError
from novartis_pfs.validation.metric import (
    MetricError,
    fold_registry_concordance,
    pairwise_diagnostics,
    within_study_concordance,
)

M7_CONFIG_SCHEMA = "m7-domain-generalization-config-v1"
M7_RUNNER_VERSION = "m7-experiment-v1"
M7_CHECKPOINT_SCHEMA = "m7-fold-checkpoint-v1"
REPORT_DATE = "2026-12-23"
ECOG_SCENARIO_SPECS = {
    "K01_S_ECOG_DROPOUT": {"kind": "ecog", "mode": "drop_ecog"},
    "K01_S_ECOG_BASELINE_ONLY": {"kind": "ecog", "mode": "ecog_baseline_only"},
    "K01_S_ECOG_FOLLOWUP_ONLY": {"kind": "ecog", "mode": "ecog_followup_only"},
}
MODEL_KINDS = ("cox", "xgboost_aft", "xgboost_cox", "pairwise_ranking")
TRAINING_MODES = ("clean", "weighted_stack", "replica_average")


class M7ExperimentError(RuntimeError):
    """M7 campaign contract or configuration failure."""


class M7CheckpointError(M7ExperimentError):
    """Invalid or mismatched local M7 checkpoint."""


@dataclass(frozen=True)
class M7CandidateSpec:
    candidate_id: str
    stage: str
    role: str
    family: str
    model_kind: str
    model_params: dict[str, Any]
    blocks: tuple[str, ...] | None
    feature_space: str | None
    policy: str
    augmentation_plan: str
    training_mode: str
    description: str


@dataclass
class SpaceContext:
    key: tuple[Any, ...]
    feature_space: str | None
    blocks: tuple[str, ...] | None
    dataset: FeatureDataset
    manifest: Mapping[str, Any]
    kinds: dict[str, str]
    raw_columns: tuple[str, ...]


@dataclass
class FoldSpaceContext:
    space: SpaceContext
    outer_train: FoldPartition
    outer_val: FoldPartition
    guarded: GuardedM5Preprocessor
    preprocessor_manifest: dict[str, Any]
    X_train_encoded: pd.DataFrame
    X_val_encoded: pd.DataFrame
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]


@dataclass
class M7FittedPredictor:
    mode: str
    models: list[Any]
    normalizers: list[TrainingReferenceECDF] | None
    feature_columns: tuple[str, ...]
    model_feature_columns: list[tuple[str, ...]] | None = None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if tuple(str(c) for c in X.columns) != self.feature_columns:
            raise M7ExperimentError("M7 predictor encoded feature columns/order mismatch")
        model_cols_list = self.model_feature_columns or [self.feature_columns] * len(self.models)
        if self.mode == "replica_average":
            if self.normalizers is None or len(self.models) != len(self.normalizers):
                raise M7ExperimentError("Replica predictor models/normalizers mismatch")
            arrays = []
            for model, cols, normalizer in zip(self.models, model_cols_list, self.normalizers):
                frame = X.loc[:, list(cols)]
                arrays.append(normalizer.transform(model.predict(frame)))
            values = np.mean(np.vstack(arrays), axis=0)
        else:
            frame = X.loc[:, list(model_cols_list[0])]
            values = np.asarray(self.models[0].predict(frame), dtype=float).reshape(-1)
        if len(values) != len(X) or not bool(np.isfinite(values).all()):
            raise M7ExperimentError("M7 predictor produced non-finite/mis-sized risks")
        return values


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _sha_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fit_params_from_candidate(candidate: M7CandidateSpec) -> dict[str, Any]:
    return dict(candidate.model_params)


def load_m7_config(
    config_path: str | Path,
) -> tuple[dict[str, Any], str, dict[str, M7CandidateSpec]]:
    path = Path(config_path)
    if not path.is_file():
        raise M7ExperimentError(f"M7 configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M7ExperimentError("M7 configuration is not valid JSON") from exc
    if config.get("schema_version") != M7_CONFIG_SCHEMA:
        raise M7ExperimentError("M7 configuration schema_version mismatch")
    required = (
        "starting_checkpoint",
        "owner_reported_external_evaluation",
        "local_references",
        "frozen_m3",
        "augmentation",
        "candidates",
        "bootstrap",
        "robustness",
        "pseudo_domains",
        "ensemble_pilot",
    )
    missing = [k for k in required if k not in config]
    if missing:
        raise M7ExperimentError(f"M7 config missing keys: {', '.join(missing)}")
    if config["starting_checkpoint"] != "d8ed4d57c1fc77e34542edf9cc8ea5bb0f1c79d7":
        raise M7ExperimentError("M7 starting checkpoint mismatch")
    ext = config["owner_reported_external_evaluation"]
    if (
        ext.get("K01", {}).get("public_score") != 0.66
        or ext.get("K02", {}).get("public_score") != 0.66
    ):
        raise M7ExperimentError("M7 Owner-reported K01/K02 external evidence missing")
    if "not" not in str(ext.get("interpretation", "")).lower():
        raise M7ExperimentError("M7 external evidence interpretation required")
    aug = config["augmentation"]
    if aug.get("version") != M7_AUGMENTATION_VERSION:
        raise M7ExperimentError("M7 augmentation version mismatch")
    if set(aug.get("plans", {})) != {"clean", "moderate", "strong"}:
        raise M7ExperimentError("M7 augmentation plans must be clean/moderate/strong")
    policies = aug.get("policies", {})
    for required_policy in (
        "original",
        "thin75",
        "thin50",
        "ecog_dropout",
        "ecog_baseline_only",
        "ecog_followup_only",
        "prior_history_absent",
        "ecog_availability_mix",
        "combined_availability",
    ):
        if required_policy not in policies:
            raise M7ExperimentError(f"M7 augmentation policy missing: {required_policy}")
    specs: dict[str, M7CandidateSpec] = {}
    for entry in config["candidates"]:
        cid = str(entry["candidate_id"])
        if cid in specs:
            raise M7ExperimentError(f"Duplicate candidate_id: {cid}")
        model_kind = str(entry["model_kind"])
        if model_kind not in MODEL_KINDS:
            raise M7ExperimentError(f"Unknown model_kind {model_kind} for {cid}")
        family = str(entry.get("family", model_kind))
        mode = str(entry["training_mode"])
        if mode not in TRAINING_MODES:
            raise M7ExperimentError(f"Unknown training_mode {mode} for {cid}")
        plan = str(entry["augmentation_plan"])
        if plan not in policies and plan not in aug["plans"]:
            raise M7ExperimentError(f"Unknown augmentation_plan {plan} for {cid}")
        if plan not in aug["plans"]:
            raise M7ExperimentError(f"Unknown augmentation plan {plan} for {cid}")
        if mode == "weighted_stack" and model_kind != "xgboost_aft":
            raise M7ExperimentError(f"weighted_stack supported only for xgboost_aft: {cid}")
        if plan == "clean" and mode != "clean":
            raise M7ExperimentError(f"Clean plan must use clean training_mode: {cid}")
        if plan != "clean" and mode == "clean":
            # An augmented plan with clean mode is not used here.
            raise M7ExperimentError(f"Augmented plan requires augmented training mode: {cid}")
        params = dict(entry.get("model_params", {}))
        if model_kind == "cox":
            for key in ("penalizer", "l1_ratio"):
                if key not in params or not np.isfinite(float(params[key])):
                    raise M7ExperimentError(f"Cox params missing/invalid {key} for {cid}")
            if float(params["l1_ratio"]) != 0.0:
                raise M7ExperimentError(f"Ridge Cox l1_ratio must be 0.0 for {cid}")
        elif model_kind == "xgboost_aft":
            for key in (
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
            ):
                if key not in params:
                    raise M7ExperimentError(f"AFT params missing {key} for {cid}")
            if str(params["aft_loss_distribution"]) != "normal" or float(params["aft_loss_distribution_scale"]) != 1.0:
                raise M7ExperimentError(f"Unexpected AFT distribution params for {cid}")
        elif model_kind == "xgboost_cox":
            for key in (
                "max_depth", "eta", "num_boost_round", "min_child_weight",
                "subsample", "colsample_bytree", "reg_lambda", "reg_alpha",
                "tree_method", "device", "seed", "nthread", "verbosity",
            ):
                if key not in params:
                    raise M7ExperimentError(f"XGB Cox params missing {key} for {cid}")
        elif model_kind == "pairwise_ranking":
            for key in ("l2", "max_iter"):
                if key not in params:
                    raise M7ExperimentError(f"Ranking params missing {key} for {cid}")
        feature_space = entry.get("feature_space")
        blocks = entry.get("blocks")
        if feature_space is not None:
            feature_space = str(feature_space)
            if feature_space not in M5_SPACES:
                raise M7ExperimentError(f"Unknown feature_space {feature_space} for {cid}")
            if blocks is not None:
                raise M7ExperimentError(f"Candidate {cid} sets both blocks and feature_space")
        else:
            if not blocks:
                raise M7ExperimentError(f"Candidate {cid} needs blocks or feature_space")
            blocks = tuple(str(b) for b in blocks)
            if any(b in {BLOCK_ACQUISITION, BLOCK_SAFETY, BLOCK_MEDICAL_HISTORY, BLOCK_CONCOMITANT_MED} for b in blocks):
                raise M7ExperimentError(f"Acquisition-sensitive blocks not allowed in {cid}")
        if str(entry.get("policy", "")) != "clinical_value_focused":
            raise M7ExperimentError(f"K02/M7 policy must be clinical_value_focused for {cid}")
        specs[cid] = M7CandidateSpec(
            candidate_id=cid,
            stage=str(entry.get("stage", "C")),
            role=str(entry.get("role", "candidate")),
            family=family,
            model_kind=model_kind,
            model_params=params,
            blocks=blocks,
            feature_space=feature_space,
            policy=str(entry["policy"]),
            augmentation_plan=plan,
            training_mode=mode,
            description=str(entry.get("description", cid)),
        )
    for required_id in ("REF_K01_ECOG_CLEAN", "REF_K02_AFT_ECOG_CLEAN"):
        if required_id not in specs:
            raise M7ExperimentError(f"Required reference candidate missing: {required_id}")
    ens = config["ensemble_pilot"]
    for component_candidate in ens["components"].values():
        if str(component_candidate) not in specs:
            raise M7ExperimentError(f"Ensemble component candidate missing: {component_candidate}")
    for model_id in config["pseudo_domains"]["transfer_models"]:
        if str(model_id) not in specs:
            raise M7ExperimentError(f"Pseudo-domain transfer model missing: {model_id}")
    return config, _sha256_file(path), specs


class M7ExperimentStore:
    """Local checksummed checkpoint store under ignored artifacts/m7."""

    def __init__(self, root: str | Path, fingerprint: str, metadata: Mapping[str, Any]) -> None:
        self.fingerprint = fingerprint
        self.root = Path(root) / f"m7-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m7-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "metadata": dict(metadata),
        }
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing != expected:
                raise M7CheckpointError("Existing M7 manifest does not match configuration fingerprint")
        else:
            _atomic_write_json(self.manifest_path, expected)

    def path(self, candidate_id: str, repeat_seed: int, outer_fold: int) -> Path:
        return self.root / f"fold_{candidate_id}_{repeat_seed}_{outer_fold}.json"

    def save_fold(
        self,
        *,
        candidate_id: str,
        repeat_index: int,
        repeat_seed: int,
        outer_fold: int,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        base = {
            "schema_version": M7_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
            **dict(payload),
        }
        checksum = _sha_text(_canonical_json(base))
        full = {**base, "checkpoint_sha256": checksum}
        _atomic_write_json(self.path(candidate_id, repeat_seed, outer_fold), full)
        return full

    def load_fold(
        self,
        *,
        candidate_id: str,
        repeat_index: int,
        repeat_seed: int,
        outer_fold: int,
        split_fingerprint: str,
    ) -> dict[str, Any] | None:
        path = self.path(candidate_id, repeat_seed, outer_fold)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise M7CheckpointError(f"Corrupt M7 checkpoint: {path.name}") from exc
        if not isinstance(data, dict) or "checkpoint_sha256" not in data:
            raise M7CheckpointError(f"Missing checkpoint checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if _sha_text(_canonical_json(base)) != data["checkpoint_sha256"]:
            raise M7CheckpointError(f"M7 checkpoint checksum mismatch: {path.name}")
        expected = {
            "schema_version": M7_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
        }
        for key, value in expected.items():
            if data.get(key) != value:
                raise M7CheckpointError(f"M7 checkpoint identity mismatch {key}: {path.name}")
        if data.get("split_fingerprint") != split_fingerprint:
            raise M7CheckpointError(f"M7 checkpoint split fingerprint mismatch: {path.name}")
        return data


def _preprocessing_config(config: Mapping[str, Any]) -> M5PreprocessingConfig:
    prep = config["preprocessing"]
    wins = prep.get("winsorize_quantiles")
    return M5PreprocessingConfig(
        policy=str(prep["policy"]),
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=(float(wins[0]), float(wins[1])) if wins is not None else None,
        version=str(prep["version"]),
    )


def _space_key(candidate: M7CandidateSpec) -> tuple[Any, ...]:
    if candidate.feature_space is not None:
        return ("space", candidate.feature_space, None)
    return ("blocks", tuple(candidate.blocks or ()), None)


def _build_dataset_for_space(
    *,
    dev_sources: M5FeatureSources,
    feature_space: str | None,
    blocks: Sequence[str] | None,
    acquisition_restricted: bool | None = None,
) -> FeatureDataset:
    if feature_space is not None:
        return build_m5_feature_dataset(
            dev_sources,
            feature_space=feature_space,
            acquisition_restricted=acquisition_restricted,
        )
    return build_m5_feature_dataset(
        dev_sources,
        blocks=list(blocks or []),
        acquisition_restricted=acquisition_restricted,
    )


def _get_space_context(
    candidate: M7CandidateSpec,
    *,
    dev_sources: M5FeatureSources,
    space_cache: dict[tuple[Any, ...], SpaceContext],
    specs_all: Mapping[str, Any],
) -> SpaceContext:
    key = _space_key(candidate)
    if key in space_cache:
        return space_cache[key]
    dataset = _build_dataset_for_space(
        dev_sources=dev_sources,
        feature_space=candidate.feature_space,
        blocks=candidate.blocks,
        acquisition_restricted=True,
    )
    kinds = {}
    for col in dataset.X.columns:
        if col not in specs_all:
            raise M7ExperimentError(f"Missing feature kind metadata for {col}")
        kinds[str(col)] = specs_all[str(col)].raw_kind
    if len(kinds) != len(dataset.X.columns):
        raise M7ExperimentError("Feature kind metadata mismatch")
    ctx = SpaceContext(
        key=key,
        feature_space=candidate.feature_space,
        blocks=candidate.blocks,
        dataset=dataset,
        manifest=dataset.manifest,
        kinds=kinds,
        raw_columns=tuple(str(c) for c in dataset.X.columns),
    )
    space_cache[key] = ctx
    return ctx


def _score_partition(
    partition: FoldPartition,
    expected_ids: Sequence[str],
    predictions: Sequence[float] | np.ndarray,
) -> tuple[Any, np.ndarray]:
    ids = [str(v) for v in partition.alignment.patient_ids]
    if len(predictions) != len(ids):
        raise M7ExperimentError("Prediction length differs from partition row count")
    idx = {pid: i for i, pid in enumerate(ids)}
    expected = [str(pid) for pid in expected_ids]
    if any(pid not in idx for pid in expected):
        raise M7ExperimentError("Expected validation IDs missing from partition")
    order = np.array([idx[pid] for pid in expected], dtype=int)
    times = np.asarray(partition.targets.time, dtype=float)[order]
    events = np.asarray(partition.targets.event, dtype=int)[order]
    pred = np.asarray(predictions, dtype=float)[order]
    if not bool(np.isfinite(pred).all()):
        raise M7ExperimentError("Non-finite prediction encountered")
    score = fold_registry_concordance(times, pred, events)
    return score, pred


def _assert_fold_counts(score: Any, expected: Mapping[str, Any], context: str) -> None:
    for field_name in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field_name == "n_patients" else field_name)
        if int(actual) != int(expected[field_name]):
            raise M7ExperimentError(
                f"{context}: fold {field_name} {actual} differs from frozen {expected[field_name]}"
            )


def _fit_single_model(
    candidate: M7CandidateSpec,
    X: pd.DataFrame,
    targets: SurvivalTargets,
):
    cid = candidate.candidate_id
    config_id = f"{cid}_fixed"
    params = dict(candidate.model_params)
    if candidate.model_kind == "cox":
        return fit_ridge_cox_numpy(
            X,
            targets,
            model_id=cid,
            config_id=config_id,
            penalizer=float(params["penalizer"]),
            l1_ratio=float(params["l1_ratio"]),
        )
    if candidate.model_kind == "xgboost_aft":
        return fit_xgboost_aft_model(
            X,
            targets,
            model_id=cid,
            config_id=config_id,
            params=params,
            offset_days=99.0,
        )
    if candidate.model_kind == "xgboost_cox":
        return fit_xgboost_cox_model(
            X,
            targets,
            model_id=cid,
            config_id=config_id,
            params=params,
        )
    if candidate.model_kind == "pairwise_ranking":
        return fit_pairwise_ranking_linear(
            X,
            targets,
            model_id=cid,
            config_id=config_id,
            l2=float(params["l2"]),
            max_iter=int(params["max_iter"]),
        )
    raise M7ExperimentError(f"Unsupported model kind: {candidate.model_kind}")


def _model_diagnostics_summary(
    candidate: M7CandidateSpec,
    fitted: Any,
) -> dict[str, Any]:
    diag = dict(getattr(fitted, "diagnostics", {}) or {})
    status = diag.get("convergence_status")
    if candidate.model_kind in {"cox", "pairwise_ranking"}:
        valid = status == "converged"
    else:
        valid = status == "completed_fixed_rounds"
    if not valid:
        raise M7ExperimentError(
            f"{candidate.candidate_id}: fit not valid ({status})"
        )
    if candidate.model_kind in {"xgboost_aft", "xgboost_cox"}:
        expected_obj = "survival:aft" if candidate.model_kind == "xgboost_aft" else "survival:cox"
        if diag.get("objective") != expected_obj:
            raise M7ExperimentError(f"{candidate.candidate_id}: unexpected objective {diag.get('objective')}")
        if diag.get("early_stopping_used") not in (False, None):
            raise M7ExperimentError(f"{candidate.candidate_id}: unexpected early stopping")
        if int(diag.get("num_boost_round", candidate.model_params.get("num_boost_round", -1))) != int(
            candidate.model_params["num_boost_round"]
        ):
            raise M7ExperimentError(f"{candidate.candidate_id}: boosting rounds mismatch")
    if candidate.model_kind == "xgboost_aft":
        if diag.get("label_bound_convention") != (
            "lower=observed follow-up tau; upper=tau for events and +inf for right-censored"
        ):
            raise M7ExperimentError(f"{candidate.candidate_id}: AFT label bounds mismatch")
    if candidate.model_kind == "xgboost_cox":
        if diag.get("label_convention") != (
            "positive label = observed event time; negative label = right-censored time"
        ):
            raise M7ExperimentError(f"{candidate.candidate_id}: Cox labels mismatch")
    coef = getattr(fitted, "coef_", None)
    if coef is not None and not bool(np.isfinite(np.asarray(coef, dtype=float)).all()):
        raise M7ExperimentError(f"{candidate.candidate_id}: non-finite fitted parameters")
    diag["model_diagnostics_compact"] = {
        key: diag.get(key)
        for key in (
            "library",
            "library_version",
            "objective",
            "convergence_status",
            "num_boost_round",
            "n_features",
            "n_rows",
            "n_events",
            "n_censored",
            "model_params",
            "sample_weight_balance",
            "label_bound_convention",
            "label_convention",
            "early_stopping_used",
            "warnings",
        )
        if key in diag
    }
    return diag


class FoldExecutionCache:
    """Per-fold caches shared across candidates within the same feature space."""

    def __init__(
        self,
        *,
        config: Mapping[str, Any],
        protocol: Mapping[str, Any],
        scenario_specs: Mapping[str, Mapping[str, Any]],
        zero_support_columns: Sequence[str],
        dev_sources: M5FeatureSources,
        bundle: Any,
        repeat: Any,
        fold: Any,
    ) -> None:
        self.config = config
        self.protocol = protocol
        self.scenario_specs = scenario_specs
        self.zero_support_columns = list(zero_support_columns)
        self.dev_sources = dev_sources
        self.bundle = bundle
        self.repeat = repeat
        self.fold = fold
        self.repeat_index = int(repeat.repeat_index)
        self.repeat_seed = int(repeat.repeat_seed)
        self.outer_fold = int(fold.outer_fold)
        self.train_ids = tuple(sorted(str(v) for v in fold.training_ids))
        self.val_ids = tuple(sorted(str(v) for v in fold.validation_ids))
        self.confirmation_ids = tuple(
            sorted(str(v) for v in bundle.confirmation.confirmation_ids)
        )
        self._train_sources: M5FeatureSources | None = None
        self._val_sources: M5FeatureSources | None = None
        self._fold_spaces: dict[tuple[Any, ...], FoldSpaceContext] = {}
        self._plan_views: dict[str, dict[str, Any]] = {}
        self._view_encoded: dict[tuple[Any, ...], pd.DataFrame] = {}
        self._stress_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    @property
    def train_sources(self) -> M5FeatureSources:
        if self._train_sources is None:
            sources = subset_m5_feature_sources(self.dev_sources, self.train_ids)
            if tuple(str(v) for v in sources.alignment.patient_ids) != self.train_ids:
                raise M7ExperimentError("Training source alignment mismatch")
            if set(sources.alignment.patient_ids) & (
                set(self.val_ids) | set(self.confirmation_ids)
            ):
                raise M7ExperimentError("Validation/confirmation patient entered training augmentation sources")
            self._train_sources = sources
        return self._train_sources

    @property
    def val_sources(self) -> M5FeatureSources:
        if self._val_sources is None:
            sources = subset_m5_feature_sources(self.dev_sources, self.val_ids)
            if tuple(str(v) for v in sources.alignment.patient_ids) != self.val_ids:
                raise M7ExperimentError("Validation source alignment mismatch")
            self._val_sources = sources
        return self._val_sources

    def get_fold_space(self, space: SpaceContext) -> FoldSpaceContext:
        if space.key in self._fold_spaces:
            return self._fold_spaces[space.key]
        outer_train, outer_val = split_feature_dataset(
            space.dataset, list(self.train_ids), list(self.val_ids)
        )
        if tuple(str(v) for v in outer_train.alignment.patient_ids) != self.train_ids:
            raise M7ExperimentError("Outer training alignment order mismatch")
        if tuple(str(v) for v in outer_val.alignment.patient_ids) != self.val_ids:
            raise M7ExperimentError("Outer validation alignment order mismatch")
        guard = FoldIsolationGuard(
            outer_train.alignment.patient_ids,
            protected_ids=sorted(set(self.val_ids) | set(self.confirmation_ids)),
            stage=f"m7:{space.key}:{self.repeat_seed}:{self.outer_fold}",
        )
        prep_cfg = _preprocessing_config(self.config)
        pre = M5ClinicalPreprocessor(
            space.kinds,
            list(space.dataset.X.columns),
            config=prep_cfg,
            feature_blocks=space.manifest["feature_blocks"],
            acquisition_sensitive_raw_features=space.manifest[
                "acquisition_sensitive_features"
            ],
            acquisition_restricted=bool(space.manifest["acquisition_restricted"]),
        )
        guarded = GuardedM5Preprocessor(pre, guard)
        guarded.fit(outer_train)
        X_train = guarded.transform(outer_train.X).reset_index(drop=True)
        X_val = guarded.transform(outer_val.X).reset_index(drop=True)
        ctx = FoldSpaceContext(
            space=space,
            outer_train=outer_train,
            outer_val=outer_val,
            guarded=guarded,
            preprocessor_manifest=_compact_preprocessing_for_cv(guarded.describe()),
            X_train_encoded=X_train,
            X_val_encoded=X_val,
            train_ids=self.train_ids,
            val_ids=self.val_ids,
        )
        self._fold_spaces[space.key] = ctx
        return ctx

    def _get_plan_views(self, plan_name: str) -> dict[str, Any]:
        if plan_name not in self._plan_views:
            views = build_augmented_views(
                self.train_sources,
                self.config["augmentation"],
                plan_name,
                context=f"m7:{self.repeat_seed}:{self.outer_fold}",
            )
            if set(str(v) for v in views[0].sources.alignment.patient_ids) != set(self.train_ids):
                raise M7ExperimentError("Augmented view patient set differs from training IDs")
            by_id = {view.view_id: view for view in views}
            self._plan_views[plan_name] = by_id
        return self._plan_views[plan_name]

    def get_view_sources(self, plan_name: str, view_id: str) -> M5FeatureSources:
        views = self._get_plan_views(plan_name)
        if view_id not in views:
            raise M7ExperimentError(f"View {view_id} not found in plan {plan_name}")
        return views[view_id].sources

    def get_view_encoded(
        self,
        fold_space: FoldSpaceContext,
        plan_name: str,
        view_id: str,
    ) -> pd.DataFrame:
        key = (fold_space.space.key, plan_name, view_id)
        if key in self._view_encoded:
            return self._view_encoded[key]
        if plan_name == "clean" or view_id == "view_00_original":
            encoded = fold_space.X_train_encoded.copy(deep=True)
            self._view_encoded[key] = encoded
            return encoded
        source_view = self.get_view_sources(plan_name, view_id)
        ds = _build_dataset_for_space(
            dev_sources=source_view,
            feature_space=fold_space.space.feature_space,
            blocks=fold_space.space.blocks,
            acquisition_restricted=bool(fold_space.space.manifest["acquisition_restricted"]),
        )
        if tuple(str(v) for v in ds.alignment.patient_ids) != self.train_ids:
            raise M7ExperimentError("Augmented view feature alignment differs from training")
        if list(ds.X.columns) != list(fold_space.space.raw_columns):
            raise M7ExperimentError("Augmented view raw feature columns differ from clean space")
        if not np.array_equal(ds.targets.event, fold_space.outer_train.targets.event) or not np.array_equal(
            ds.targets.time, fold_space.outer_train.targets.time
        ):
            raise M7ExperimentError("Augmented view outcomes changed")
        encoded = fold_space.guarded.transform(ds.X).reset_index(drop=True)
        if list(encoded.columns) != list(fold_space.X_train_encoded.columns):
            raise M7ExperimentError("Augmented view encoded columns differ from clean training")
        self._view_encoded[key] = encoded
        return encoded

    def _stress_dataset_frame(
        self,
        fold_space: FoldSpaceContext,
        stress_sources: M5FeatureSources,
    ) -> pd.DataFrame:
        ds = _build_dataset_for_space(
            dev_sources=stress_sources,
            feature_space=fold_space.space.feature_space,
            blocks=fold_space.space.blocks,
            acquisition_restricted=bool(fold_space.space.manifest["acquisition_restricted"]),
        )
        ids = [str(v) for v in ds.alignment.patient_ids]
        mapping = {pid: i for i, pid in enumerate(ids)}
        if set(ids) != set(self.val_ids) or len(ids) != len(self.val_ids):
            raise M7ExperimentError("Stress feature dataset patient set differs from validation")
        order = np.asarray([mapping[pid] for pid in self.val_ids], dtype=int)
        raw = ds.X.iloc[order].reset_index(drop=True)
        if list(raw.columns) != list(fold_space.outer_val.X.columns):
            raise M7ExperimentError("Stress raw feature columns differ from clean validation")
        return raw

    def get_stress_case(
        self,
        fold_space: FoldSpaceContext,
        scenario_id: str,
    ) -> dict[str, Any]:
        key = (fold_space.space.key, scenario_id)
        if key in self._stress_cache:
            return self._stress_cache[key]
        spec = self.scenario_specs[scenario_id]
        kind = str(spec["kind"])
        used_tables = _feature_source_tables(fold_space.space.dataset)
        clean_raw = fold_space.outer_val.X.reset_index(drop=True)
        clean_encoded = fold_space.X_val_encoded
        result: dict[str, Any] = {
            "scenario_id": scenario_id,
            "encoded": clean_encoded,
            "use_clean_encoded": True,
            "feature_matrix_identical_to_clean": True,
            "perturbation_applied": False,
            "affected_source_tables_used_by_features": [],
            "invariant_required": False,
            "extra": {},
        }
        if scenario_id == "S03_input_ablation":
            pre = fold_space.guarded.raw
            target_cols = sorted(
                set(pre.acquisition_sensitive_encoded_columns)
                | set(pre.categorical_missing_level_encoded_columns)
            )
            ablated = pre.ablate_acquisition_inputs(clean_encoded) if target_cols else clean_encoded.copy(deep=True)
            identical_matrix = bool(ablated.equals(clean_encoded))
            result.update(
                {
                    "encoded": ablated if not identical_matrix else clean_encoded,
                    "use_clean_encoded": identical_matrix,
                    "feature_matrix_identical_to_clean": identical_matrix,
                    "perturbation_applied": not identical_matrix,
                    "invariant_required": len(target_cols) == 0,
                    "extra": {
                        "input_ablation_target_column_count": len(target_cols),
                        "input_ablation_target_columns": target_cols,
                        "encoded_matrix_identical_to_clean": identical_matrix,
                        "acquisition_sensitive_encoded_columns": list(
                            pre.acquisition_sensitive_encoded_columns
                        ),
                        "categorical_missing_unseen_level_columns": list(
                            pre.categorical_missing_level_encoded_columns
                        ),
                    },
                }
            )
            self._stress_cache[key] = result
            return result
        if kind == "s01_mask":
            source_columns = [str(c) for c in spec.get("columns", ["QRSINTERV", "PRINTERV"])]
            present: list[str] = []
            ecg = self.val_sources.supplementary_sources.get("ECG")
            if ecg is not None:
                present = [c for c in source_columns if c in ecg.columns]
            result.update(
                {
                    "invariant_required": True,
                    "extra": {
                        "source_columns_present_and_removed": present,
                        "structural_exclusion_applied_in_feature_factory": True,
                    },
                }
            )
            self._stress_cache[key] = result
            return result
        if kind == "s04_unsupported":
            feature_specs = fold_space.space.manifest.get("feature_specs", {})
            source_cols: set[str] = set()
            for col in fold_space.space.dataset.X.columns:
                meta = feature_specs.get(str(col), {})
                source_cols.update(str(x) for x in meta.get("source_columns", []))
            intersection = sorted(source_cols & set(self.zero_support_columns))
            if intersection:
                raise M7ExperimentError(
                    "S04 violated: zero-support source columns in features: "
                    + ", ".join(intersection[:5])
                )
            result.update(
                {
                    "invariant_required": True,
                    "extra": {
                        "zero_support_columns_excluded_count": len(self.zero_support_columns),
                        "feature_source_columns_intersect_zero_support": 0,
                    },
                }
            )
            self._stress_cache[key] = result
            return result
        if kind == "s02_thin":
            affected = sorted(
                table for table in used_tables if table in set(DAY_COLUMNS)
            )
            if not affected:
                result.update(
                    {
                        "invariant_required": True,
                        "extra": {"retention_percent": int(spec["retention_percent"]), "thin_seed": int(spec["seed"])},
                    }
                )
                self._stress_cache[key] = result
                return result
            stress_sources = thin_m5_sources(
                self.val_sources,
                retention_percent=int(spec["retention_percent"]),
                seed=int(spec["seed"]),
                context=f"m7_validation:{scenario_id}",
            )
            raw = self._stress_dataset_frame(fold_space, stress_sources)
            features_identical = bool(raw.equals(clean_raw))
            encoded = fold_space.guarded.transform(raw).reset_index(drop=True)
            result.update(
                {
                    "encoded": encoded,
                    "use_clean_encoded": features_identical,
                    "feature_matrix_identical_to_clean": features_identical,
                    "perturbation_applied": not features_identical,
                    "affected_source_tables_used_by_features": affected,
                    "invariant_required": False,
                    "extra": {
                        "retention_percent": int(spec["retention_percent"]),
                        "thin_seed": int(spec["seed"]),
                    },
                }
            )
            self._stress_cache[key] = result
            return result
        if kind == "s05_drop":
            dropped = [str(t) for t in spec.get("dropped_tables", [])]
            affected = sorted(set(dropped) & set(used_tables))
            if not affected:
                result.update(
                    {
                        "invariant_required": True,
                        "extra": {"dropped_tables": dropped},
                    }
                )
                self._stress_cache[key] = result
                return result
            stress_sources = empty_supplementary_tables(
                self.val_sources, dropped, context=f"m7_validation:{scenario_id}"
            )
            raw = self._stress_dataset_frame(fold_space, stress_sources)
            features_identical = bool(raw.equals(clean_raw))
            encoded = fold_space.guarded.transform(raw).reset_index(drop=True)
            result.update(
                {
                    "encoded": encoded,
                    "use_clean_encoded": features_identical,
                    "feature_matrix_identical_to_clean": features_identical,
                    "perturbation_applied": not features_identical,
                    "affected_source_tables_used_by_features": affected,
                    "invariant_required": False,
                    "extra": {"dropped_tables": dropped},
                }
            )
            self._stress_cache[key] = result
            return result
        if kind == "ecog":
            mode = str(spec["mode"])
            from novartis_pfs.modeling.m7_augmentation import apply_ecog_policy

            affected = ["ECOG"] if "ECOG" in used_tables else []
            if not affected:
                result.update(
                    {
                        "invariant_required": False,
                        "extra": {"mode": mode, "ecog_not_used_by_feature_space": True},
                    }
                )
                self._stress_cache[key] = result
                return result
            stress_sources = apply_ecog_policy(
                self.val_sources,
                mode=mode,
                context=f"m7_validation:{scenario_id}",
            )
            raw = self._stress_dataset_frame(fold_space, stress_sources)
            features_identical = bool(raw.equals(clean_raw))
            encoded = fold_space.guarded.transform(raw).reset_index(drop=True)
            result.update(
                {
                    "encoded": encoded,
                    "use_clean_encoded": features_identical,
                    "feature_matrix_identical_to_clean": features_identical,
                    "perturbation_applied": not features_identical,
                    "affected_source_tables_used_by_features": affected,
                    "invariant_required": False,
                    "extra": {"mode": mode},
                }
            )
            self._stress_cache[key] = result
            return result
        raise M7ExperimentError(f"Unsupported stress scenario kind: {kind} ({scenario_id})")


def _fit_candidate_fold(
    *,
    candidate: M7CandidateSpec,
    cache: FoldExecutionCache,
    space: SpaceContext,
    expected_fold: Mapping[str, Any],
) -> dict[str, Any]:
    fold_space = cache.get_fold_space(space)
    clean_targets = fold_space.outer_train.targets
    views_count = 0
    view_metadata: list[dict[str, Any]] = []
    model_diagnostics: list[dict[str, Any]] = []
    structure_hashes: list[str] = []
    fit_start = time.perf_counter()
    if candidate.training_mode == "clean":
        views_count = 1
        view_metadata = [
            {
                "view_id": "view_00_original",
                "policy": "original",
                "row_count": int(len(fold_space.X_train_encoded)),
                "weighted_rows": False,
            }
        ]
        fitted = _fit_single_model(candidate, fold_space.X_train_encoded, clean_targets)
        diag = _model_diagnostics_summary(candidate, fitted)
        model_diagnostics.append(diag.get("model_diagnostics_compact", {}))
        predictor = M7FittedPredictor(
            mode="clean",
            models=[fitted],
            normalizers=None,
            feature_columns=tuple(str(c) for c in fold_space.X_train_encoded.columns),
            model_feature_columns=[tuple(str(c) for c in fold_space.X_train_encoded.columns)],
        )
        if hasattr(fitted, "booster"):
            try:
                structure_hashes.append(_sha_text(fitted.booster.save_raw(raw_format="json").decode("latin1")))
            except Exception:
                structure_hashes.append("")
        weight_summary = None
    elif candidate.training_mode == "weighted_stack":
        plan_name = candidate.augmentation_plan
        plan_entries = cache.config["augmentation"]["plans"][plan_name]
        view_ids = [str(item["view_id"]) for item in plan_entries]
        views_count = len(view_ids)
        frames: list[pd.DataFrame] = []
        targets_event: list[np.ndarray] = []
        targets_time: list[np.ndarray] = []
        view_ids_sequences: list[Sequence[str]] = []
        for view_id in view_ids:
            encoded = cache.get_view_encoded(fold_space, plan_name, view_id)
            if list(encoded.columns) != list(fold_space.X_train_encoded.columns):
                raise M7ExperimentError("Weighted stack view encoded columns mismatch")
            frames.append(encoded)
            # All view frames are aligned to the same sorted training patients.
            targets_event.append(np.asarray(clean_targets.event, dtype=int))
            targets_time.append(np.asarray(clean_targets.time, dtype=float))
            view_ids_sequences.append(fold_space.train_ids)
            policy_name = next(
                str(item["policy"]) for item in plan_entries if str(item["view_id"]) == view_id
            )
            view_metadata.append(
                {
                    "view_id": view_id,
                    "policy": policy_name,
                    "row_count": int(len(encoded)),
                    "weighted_rows": True,
                }
            )
        weights, weight_summary = patient_aggregate_weights(view_ids_sequences)
        X_stack = pd.concat(frames, ignore_index=True)
        stacked_targets = SurvivalTargets(
            event=np.concatenate(targets_event),
            time=np.concatenate(targets_time),
        )
        fitted = fit_weighted_xgboost_aft_model(
            X_stack,
            stacked_targets,
            sample_weight=weights,
            model_id=candidate.candidate_id,
            config_id=f"{candidate.candidate_id}_weighted_stack",
            params=dict(candidate.model_params),
            offset_days=99.0,
        )
        diag = _model_diagnostics_summary(candidate, fitted)
        if not weight_summary["all_patient_weights_controlled"]:
            raise M7ExperimentError("Weighted stack patient aggregate weights not controlled")
        diag["patient_weight_control"] = weight_summary
        diag["view_count"] = views_count
        model_diagnostics.append(diag.get("model_diagnostics_compact", {}))
        if diag.get("sample_weight_balance", {}).get("row_weight_unique_count") != 1:
            if weight_summary["n_views"] > 0:
                # All rows should carry exactly 1/n_views under this policy.
                expected_row_weight = 1.0 / float(views_count)
                if abs(float(weight_summary["row_weight"]) - expected_row_weight) > 1e-12:
                    raise M7ExperimentError("Weighted stack row weights differ from 1/n_views")
        try:
            structure_hashes.append(_sha_text(fitted.booster.save_raw(raw_format="json").decode("latin1")))
        except Exception:
            structure_hashes.append("")
        predictor = M7FittedPredictor(
            mode="weighted_stack",
            models=[fitted],
            normalizers=None,
            feature_columns=tuple(str(c) for c in fold_space.X_train_encoded.columns),
            model_feature_columns=[tuple(str(c) for c in fold_space.X_train_encoded.columns)],
        )
    else:  # replica_average
        plan_name = candidate.augmentation_plan
        plan_entries = cache.config["augmentation"]["plans"][plan_name]
        models = []
        normalizers = []
        model_feature_columns: list[tuple[str, ...]] = []
        for item in plan_entries:
            view_id = str(item["view_id"])
            encoded = cache.get_view_encoded(fold_space, plan_name, view_id)
            matrix = encoded.to_numpy(dtype=float)
            # Training-view-only constant-column filtering (critical for risk-set Cox on complete dropout views).
            keep_cols = tuple(
                str(col)
                for col, values in zip(encoded.columns, matrix.T)
                if float(np.std(values)) > 1e-12
            )
            if not keep_cols:
                raise M7ExperimentError(f"{candidate.candidate_id}: no varying encoded columns in view {view_id}")
            view_encoded = encoded.loc[:, list(keep_cols)]
            model = _fit_single_model(candidate, view_encoded, clean_targets)
            diag = _model_diagnostics_summary(candidate, model)
            train_scores = np.asarray(model.predict(view_encoded), dtype=float).reshape(-1)
            normalizer = TrainingReferenceECDF.fit(train_scores)
            models.append(model)
            normalizers.append(normalizer)
            model_feature_columns.append(keep_cols)
            model_diagnostics.append(diag.get("model_diagnostics_compact", {}))
            view_metadata.append(
                {
                    "view_id": view_id,
                    "policy": str(item["policy"]),
                    "row_count": int(len(encoded)),
                    "weighted_rows": False,
                    "training_reference_size": normalizer.reference_size,
                    "model_feature_count": len(keep_cols),
                }
            )
            if hasattr(model, "booster"):
                try:
                    structure_hashes.append(_sha_text(model.booster.save_raw(raw_format="json").decode("latin1")))
                except Exception:
                    structure_hashes.append("")
        views_count = len(models)
        predictor = M7FittedPredictor(
            mode="replica_average",
            models=models,
            normalizers=normalizers,
            feature_columns=tuple(str(c) for c in fold_space.X_train_encoded.columns),
            model_feature_columns=model_feature_columns,
        )
        weight_summary = None
    fit_runtime = time.perf_counter() - fit_start

    clean_pred = np.asarray(predictor.predict(fold_space.X_val_encoded), dtype=float).reshape(-1)
    clean_score, clean_pred = _score_partition(
        fold_space.outer_val, fold_space.val_ids, clean_pred
    )
    _assert_fold_counts(clean_score, expected_fold, f"{candidate.candidate_id}:clean")
    if not bool(np.isfinite(clean_pred).all()):
        raise M7ExperimentError(f"{candidate.candidate_id}: non-finite clean predictions")
    train_ref = np.asarray(predictor.predict(fold_space.X_train_encoded), dtype=float).reshape(-1)
    if not bool(np.isfinite(train_ref).all()):
        raise M7ExperimentError(f"{candidate.candidate_id}: non-finite training reference scores")
    preprocessing_manifest = dict(fold_space.preprocessor_manifest)

    clean_result = {
        "model_id": candidate.candidate_id,
        "config_id": f"{candidate.candidate_id}_fixed",
        "family": candidate.family,
        "model_kind": candidate.model_kind,
        "stage": candidate.stage,
        "role": candidate.role,
        "policy": candidate.policy,
        "augmentation_plan": candidate.augmentation_plan,
        "training_mode": candidate.training_mode,
        "repeat_index": cache.repeat_index,
        "repeat_seed": cache.repeat_seed,
        "outer_fold": cache.outer_fold,
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "n_patients": int(clean_score.n),
        "events": int(clean_score.events),
        "censored": int(clean_score.censored),
        "comparable_pairs": int(clean_score.comparable_pairs),
        "c_index": float(clean_score.c_index),
        "concordant_pairs": int(clean_score.concordant_pairs),
        "tied_pairs": int(clean_score.tied_pairs),
        "discordant_pairs": int(clean_score.discordant_pairs),
        "encoded_feature_count": int(preprocessing_manifest.get("encoded_feature_count", fold_space.X_train_encoded.shape[1])),
        "raw_feature_count": int(preprocessing_manifest.get("raw_feature_count", len(space.raw_columns))),
        "encoded_feature_names_sha256": preprocessing_manifest.get("encoded_feature_names_sha256"),
        "preprocessing_manifest": preprocessing_manifest,
        "model_params": dict(candidate.model_params),
        "view_count": int(views_count),
        "views": view_metadata,
        "model_diagnostics": model_diagnostics,
        "model_structure_hashes": structure_hashes,
        "weight_summary": weight_summary,
        "prediction_finite": True,
        "prediction_min": float(np.min(clean_pred)),
        "prediction_max": float(np.max(clean_pred)),
        "negative_prediction_count": int(np.sum(clean_pred < 0.0)),
        "fit_runtime_seconds": float(fit_runtime),
    }
    clean_predictions = [
        {"USUBJID": pid, "prediction": float(pred)}
        for pid, pred in zip(fold_space.val_ids, clean_pred)
    ]

    # All 13 frozen robustness scenarios with unchanged clean-fitted pipeline.
    robust_start = time.perf_counter()
    scenario_results: dict[str, Any] = {}
    scenario_predictions: dict[str, list[dict[str, Any]]] = {}
    for scenario_id in cache.config["robustness"]["scenarios_evaluated"]:
        case = cache.get_stress_case(fold_space, scenario_id)
        if case["use_clean_encoded"]:
            stressed_pred = clean_pred.copy()
        else:
            stressed_pred = np.asarray(
                predictor.predict(case["encoded"]), dtype=float
            ).reshape(-1)
            if len(stressed_pred) != len(fold_space.val_ids):
                raise M7ExperimentError(f"{candidate.candidate_id}: stress prediction length mismatch")
        stress_score, stressed_pred = _score_partition(
            fold_space.outer_val, fold_space.val_ids, stressed_pred
        )
        _assert_fold_counts(
            stress_score, expected_fold, f"{candidate.candidate_id}:{scenario_id}"
        )
        predictions_identical = bool(np.array_equal(stressed_pred, clean_pred))
        features_identical = bool(case["feature_matrix_identical_to_clean"])
        if bool(case["invariant_required"]) and (
            not predictions_identical or not features_identical
        ):
            raise M7ExperimentError(
                f"{candidate.candidate_id}: invariant scenario {scenario_id} altered features/predictions"
            )
        scenario_results[scenario_id] = {
            "scenario_id": scenario_id,
            "c_index": float(stress_score.c_index),
            "comparable_pairs": int(stress_score.comparable_pairs),
            "n_patients": int(stress_score.n),
            "events": int(stress_score.events),
            "censored": int(stress_score.censored),
            "predictions_identical_to_clean": predictions_identical,
            "feature_matrix_identical_to_clean": features_identical,
            "invariant_required": bool(case["invariant_required"]),
            "perturbation_applied": bool(case["perturbation_applied"]),
            "affected_source_tables_used_by_features": list(
                case["affected_source_tables_used_by_features"]
            ),
            "outcomes_unchanged": True,
            "preprocessing_refit_on_stress": False,
            "clean_fitted_pipeline_reused": True,
            **dict(case["extra"]),
        }
        scenario_predictions[scenario_id] = [
            {"USUBJID": pid, "prediction": float(pred)}
            for pid, pred in zip(fold_space.val_ids, stressed_pred)
        ]
    robustness_runtime = time.perf_counter() - robust_start
    return {
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "clean_result": clean_result,
        "clean_predictions": clean_predictions,
        "training_reference_ids": list(cache.train_ids),
        "training_reference_scores": [float(v) for v in train_ref],
        "scenario_results": scenario_results,
        "scenario_predictions": scenario_predictions,
        "robustness_runtime_seconds": float(robustness_runtime),
    }


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(__file__).resolve().parents[3] / candidate


def _prepare_campaign_context(
    *,
    data_root: str | Path,
    config: Mapping[str, Any],
    config_sha: str,
) -> dict[str, Any]:
    frozen = config["frozen_m3"]
    config_path = _resolve_repo_path(frozen["config_path"])
    manifest_path = _resolve_repo_path(frozen["fold_manifest_path"])
    if _sha256_file(config_path) != str(frozen["config_sha256"]):
        raise M7ExperimentError("M3 validation config SHA-256 mismatch")
    if _sha256_file(manifest_path) != str(frozen["fold_manifest_sha256"]):
        raise M7ExperimentError("M3 fold manifest SHA-256 mismatch")
    contract, bundle = verify_frozen_m3_framework(
        data_root, config_path, manifest_path
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172:
        raise M7ExperimentError("Frozen partition sizes differ from 974/172")
    dev_sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M7ExperimentError("Development source alignment mismatch")
    if set(dev_args := set(dev_ids)) & set(confirm_ids):
        raise M7ExperimentError("Development/confirmation overlap")
    protocol_path = _resolve_repo_path(config["robustness"]["protocol_reference"])
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "predeclared_not_evaluated_in_M3":
        raise M7ExperimentError("Unexpected M3 robustness protocol status")
    base_specs = _build_scenario_specs(protocol)
    scenario_specs: dict[str, Any] = {**base_specs, **ECOG_SCENARIO_SPECS}
    scenario_specs["S03_input_ablation"] = {"kind": "s03_input_ablation"}
    if set(config["robustness"]["scenarios_evaluated"]) != set(scenario_specs):
        raise M7ExperimentError("M7 robustness scenario set differs from frozen 13 scenarios")
    zero_support_columns = load_zero_support_columns(
        _resolve_repo_path(frozen["m2_feature_audit_path"])
    )
    if len(zero_support_columns) != 60:
        raise M7ExperimentError(
            f"Expected 60 zero-support columns for S04; found {len(zero_support_columns)}"
        )
    return {
        "contract": contract,
        "bundle": bundle,
        "dev_ids": dev_ids,
        "confirmation_ids": confirm_ids,
        "dev_sources": dev_sources,
        "protocol": protocol,
        "scenario_specs": scenario_specs,
        "zero_support_columns": zero_support_columns,
        "config_sha": config_sha,
    }


def _library_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "xgboost-cpu", "lifelines"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    versions["m7_runner_version"] = M7_RUNNER_VERSION
    versions["m7_augmentation_version"] = M7_AUGMENTATION_VERSION
    return versions


def run_m7_campaign(
    *,
    data_root: str | Path = "data",
    reports_dir: str | Path = "reports",
    config_path: str | Path = "configs/m7_domain_generalization.json",
    artifacts_root: str | Path | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    process_start = time.perf_counter()
    config, config_sha, specs = load_m7_config(config_path)
    context = _prepare_campaign_context(
        data_root=data_root, config=config, config_sha=config_sha
    )
    contract = context["contract"]
    bundle = context["bundle"]
    dev_sources = context["dev_sources"]
    dev_ids = context["dev_ids"]
    confirmation_ids = context["confirmation_ids"]
    scenario_specs = context["scenario_specs"]
    zero_support_columns = context["zero_support_columns"]
    protocol = context["protocol"]
    library_versions = _library_versions()
    artifact_root_path = Path(artifacts_root or config["local_artifacts_root"])
    fingerprint_payload = {
        "config_sha256": config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "m3_configuration_sha256": contract.configuration_file_sha256,
        "library_versions": library_versions,
    }
    fingerprint = _sha_text(_canonical_json(fingerprint_payload))
    store = M7ExperimentStore(
        artifact_root_path,
        fingerprint,
        {
            "config_path": Path(config_path).as_posix(),
            "config_sha256": config_sha,
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "library_versions": library_versions,
        },
    )

    specs_all = m5_feature_specs()
    space_cache: dict[tuple[Any, ...], SpaceContext] = {}
    candidate_ids = list(specs.keys())
    checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in candidate_ids}
    failed_candidates: dict[str, dict[str, Any]] = {}
    folds_computed = 0
    folds_reused = 0
    fold_runtime_total = 0.0
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            repeat_index = int(repeat.repeat_index)
            repeat_seed = int(repeat.repeat_seed)
            outer_fold = int(fold.outer_fold)
            expected_fold = contract.expected_folds[(repeat_seed, outer_fold)]
            split_fp = str(expected_fold["fingerprint"])
            missing: list[str] = []
            for cid in candidate_ids:
                if cid in failed_candidates:
                    continue
                existing = store.load_fold(
                    candidate_id=cid,
                    repeat_index=repeat_index,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    split_fingerprint=split_fp,
                )
                if existing is not None:
                    checkpoints[cid][(repeat_seed, outer_fold)] = existing
                    folds_reused += 1
                else:
                    missing.append(cid)
            if not missing:
                continue
            cache = FoldExecutionCache(
                config=config,
                protocol=protocol,
                scenario_specs=scenario_specs,
                zero_support_columns=zero_support_columns,
                dev_sources=dev_sources,
                bundle=bundle,
                repeat=repeat,
                fold=fold,
            )
            for cid in missing:
                cand = specs[cid]
                try:
                    t0 = time.perf_counter()
                    space = _get_space_context(
                        cand,
                        dev_sources=dev_sources,
                        space_cache=space_cache,
                        specs_all=specs_all,
                    )
                    payload = _fit_candidate_fold(
                        candidate=cand,
                        cache=cache,
                        space=space,
                        expected_fold=expected_fold,
                    )
                    saved = store.save_fold(
                        candidate_id=cid,
                        repeat_index=repeat_index,
                        repeat_seed=repeat_seed,
                        outer_fold=outer_fold,
                        payload=payload,
                    )
                    checkpoints[cid][(repeat_seed, outer_fold)] = saved
                    folds_computed += 1
                    fold_runtime_total += time.perf_counter() - t0
                except Exception as exc:
                    failed_candidates[cid] = {
                        "candidate_id": cid,
                        "repeat_seed": repeat_seed,
                        "outer_fold": outer_fold,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:500],
                    }
                    checkpoints[cid].clear()
                    print(
                        f"M7 candidate failed: {cid} {repeat_seed}:{outer_fold} "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )

    complete_candidate_ids = [
        cid
        for cid in candidate_ids
        if cid not in failed_candidates
        and len(checkpoints[cid]) == len(contract.expected_folds)
    ]
    # Delegate postprocessing/evidence writing to analysis module.
    from novartis_pfs.modeling.m7_analysis import finalize_m7_campaign

    result = finalize_m7_campaign(
        config=config,
        config_sha=config_sha,
        specs=specs,
        context=context,
        complete_candidate_ids=complete_candidate_ids,
        failed_candidates=failed_candidates,
        checkpoints=checkpoints,
        store=store,
        experiment_fingerprint=fingerprint,
        library_versions=library_versions,
        reports_dir=Path(reports_dir),
        write_reports=write_reports,
        folds_computed=folds_computed,
        folds_reused=folds_reused,
        fold_runtime_total=fold_runtime_total,
        process_start=process_start,
    )
    return result

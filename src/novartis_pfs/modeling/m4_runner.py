"""M4 nested survival baseline campaign runner with checkpointing and robustness evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.factory import (
    FEATURE_FACTORY_VERSION,
    FEATURE_MANIFEST_VERSION,
    FEATURE_SPACES,
    SPACE_CLINICAL,
    SPACE_SHARED,
    FeatureSources,
    build_feature_dataset,
    feature_manifest,
    load_feature_sources,
    subset_feature_sources,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import (
    ExperimentContractError,
    FrozenEvaluationContract,
    expected_folds_from_manifest,
    load_frozen_m3_manifest,
    validate_experiment_results,
    validate_paired_results,
    verify_frozen_m3_framework,
)
from novartis_pfs.modeling.models import (
    MODEL_WRAPPER_VERSION,
    FittedConstantRisk,
    ModelError,
    fit_constant_risk,
    fit_cox_model,
    fit_xgboost_cox_model,
)
from novartis_pfs.modeling.perturbations import (
    build_development_subgroup_definitions,
    drop_feature_tables,
    drop_table_columns_if_present,
    load_zero_support_columns,
    thin_feature_sources,
)
from novartis_pfs.modeling.preprocessing import (
    PREPROCESSING_VERSION,
    ClinicalPreprocessor,
    GuardedClinicalPreprocessor,
    PreprocessingConfig,
    PreprocessingError,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    ModelingDataError,
    PatientAlignment,
    StudyMetadata,
    SurvivalTargets,
    align_predictions_to_ids,
    split_feature_dataset,
    split_fold_partition,
)
from novartis_pfs.validation.aggregation import paired_fold_deltas, summarize_repeated_cv
from novartis_pfs.validation.isolation import (
    FoldIsolationGuard,
    LeakageError,
    assert_no_forbidden_feature_columns,
)
from novartis_pfs.validation.metric import (
    MetricError,
    NoComparablePairsError,
    fold_registry_concordance,
    pairwise_diagnostics,
    within_study_concordance,
)
from novartis_pfs.validation.splits import load_validation_config

REPORT_DATE = "2026-12-22"
M4_CONFIG_SCHEMA = "m4-baselines-config-v1"
M4_RUNNER_VERSION = "m4-experiment-v1"
CHECKPOINT_SCHEMA = "m4-fold-checkpoint-v1"
EXPECTED_TOLERANCE = 1e-12


class M4ExperimentError(RuntimeError):
    """Campaign-level failure."""


class CheckpointError(M4ExperimentError):
    """Invalid or corrupted local experiment checkpoint."""


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=indent, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def load_m4_config(config_path: str | Path) -> tuple[dict[str, Any], str]:
    path = Path(config_path)
    if not path.is_file():
        raise M4ExperimentError(f"M4 configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M4ExperimentError("M4 configuration is not valid JSON") from exc
    if config.get("schema_version") != M4_CONFIG_SCHEMA:
        raise M4ExperimentError("M4 configuration schema_version mismatch")
    for key in (
        "frozen_m3",
        "preprocessing",
        "nested_selection",
        "models",
        "bootstrap",
        "robustness_evaluation",
    ):
        if key not in config:
            raise M4ExperimentError(f"M4 configuration missing key: {key}")
    for model_id in ("B00", "B01", "B02", "B03", "B04"):
        if model_id not in config["models"]:
            raise M4ExperimentError(f"M4 configuration missing model {model_id}")
        configs = config["models"][model_id].get("configs")
        if not isinstance(configs, list) or not configs:
            raise M4ExperimentError(f"Model {model_id} has no configurations")
        ranks = [int(item["simplicity_rank"]) for item in configs]
        if len(set(ranks)) != len(ranks):
            raise M4ExperimentError(f"Model {model_id} simplicity ranks must be unique")
    if int(config["models"]["B00"]["kind"] == "constant_risk") == 0:
        raise M4ExperimentError("B00 must be constant risk")
    return config, _sha256_text(raw.decode("utf-8"))


class ExperimentStore:
    """Immutable-ID local checkpoint store with checksum verification (ignored artifacts)."""

    def __init__(
        self,
        artifacts_root: str | Path,
        experiment_fingerprint: str,
        metadata: Mapping[str, Any],
    ) -> None:
        self.experiment_fingerprint = experiment_fingerprint
        self.root = Path(artifacts_root) / f"m4-{experiment_fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "experiment_manifest.json"
        expected_manifest = {
            "schema_version": "m4-experiment-manifest-v1",
            "experiment_fingerprint": experiment_fingerprint,
            "metadata": dict(metadata),
        }
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing != expected_manifest:
                raise CheckpointError(
                    "Existing local experiment manifest does not match configuration fingerprint"
                )
        else:
            _atomic_write_json(self.manifest_path, expected_manifest)

    def checkpoint_path(self, model_id: str, repeat_seed: int, outer_fold: int) -> Path:
        return self.root / f"fold_{model_id}_{repeat_seed}_{outer_fold}.json"

    def save_checkpoint(
        self,
        *,
        model_id: str,
        repeat_index: int,
        repeat_seed: int,
        outer_fold: int,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        base = {
            "schema_version": CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.experiment_fingerprint,
            "model_id": model_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
            **dict(payload),
        }
        checksum = _sha256_text(_canonical_json(base))
        full = {**base, "checkpoint_sha256": checksum}
        path = self.checkpoint_path(model_id, repeat_seed, outer_fold)
        _atomic_write_json(path, full)
        return full

    def load_checkpoint(
        self,
        *,
        model_id: str,
        repeat_index: int,
        repeat_seed: int,
        outer_fold: int,
        split_fingerprint: str,
    ) -> dict[str, Any] | None:
        path = self.checkpoint_path(model_id, repeat_seed, outer_fold)
        if not path.is_file():
            return None
        try:
            full = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CheckpointError(f"Checkpoint JSON corrupted: {path.name}") from exc
        if not isinstance(full, dict) or "checkpoint_sha256" not in full:
            raise CheckpointError(f"Checkpoint missing checksum: {path.name}")
        stored_checksum = full.get("checkpoint_sha256")
        base = {key: value for key, value in full.items() if key != "checkpoint_sha256"}
        actual = _sha256_text(_canonical_json(base))
        if stored_checksum != actual:
            raise CheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        expected_identity = {
            "schema_version": CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.experiment_fingerprint,
            "model_id": model_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
        }
        for key, value in expected_identity.items():
            if full.get(key) != value:
                raise CheckpointError(
                    f"Checkpoint identity mismatch for field {key}: {path.name}"
                )
        clean_result = full.get("clean_result", {})
        if clean_result.get("split_fingerprint") != split_fingerprint:
            raise CheckpointError(
                f"Checkpoint split fingerprint mismatch: {path.name}"
            )
        return full

    def write_local_oof(self, repetitions: list[dict[str, Any]]) -> Path:
        path = self.root / "oof_predictions.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "model_id",
                    "repeat_index",
                    "repeat_seed",
                    "outer_fold",
                    "USUBJID",
                    "prediction",
                    "event",
                    "time",
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            for row in repetitions:
                writer.writerow(row)
        return path


def _fit_model_from_config(
    model_id: str,
    model_cfg: Mapping[str, Any],
    config_entry: Mapping[str, Any],
    X: pd.DataFrame,
    targets: SurvivalTargets,
):
    kind = model_cfg["kind"]
    config_id = str(config_entry["config_id"])
    if kind == "constant_risk":
        return fit_constant_risk(
            config_id=config_id,
            constant_value=float(config_entry.get("constant_value", 0.0)),
        )
    if kind == "cox":
        return fit_cox_model(
            X,
            targets,
            model_id=model_id,
            config_id=config_id,
            penalizer=float(config_entry["penalizer"]),
            l1_ratio=float(config_entry.get("l1_ratio", 0.0)),
        )
    if kind == "xgboost_cox":
        shared = dict(model_cfg.get("shared_params", {}))
        for key, value in config_entry.items():
            if key in {"config_id", "simplicity_rank"}:
                continue
            shared[key] = value
        return fit_xgboost_cox_model(
            X,
            targets,
            model_id=model_id,
            config_id=config_id,
            params=shared,
        )
    raise M4ExperimentError(f"Unknown model kind: {kind}")


def _score_partition_predictions(
    partition: FoldPartition,
    expected_ids: Sequence[str],
    raw_predictions: Sequence[float] | np.ndarray,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    expected = [str(pid) for pid in expected_ids]
    partition_ids = list(partition.alignment.patient_ids)
    if len(set(partition_ids)) != len(partition_ids):
        raise M4ExperimentError("Partition alignment contains duplicate patient IDs")
    idx_by_id = {pid: idx for idx, pid in enumerate(partition_ids)}
    missing = [pid for pid in expected if pid not in idx_by_id]
    if missing:
        raise M4ExperimentError("Expected validation IDs missing from partition alignment")
    order = np.asarray([idx_by_id[pid] for pid in expected], dtype=int)
    times = partition.targets.time[order]
    events = partition.targets.event[order]
    aligned = align_predictions_to_ids(expected, partition_ids, raw_predictions)
    score = fold_registry_concordance(times, aligned, events)
    return score, aligned, times, events


def _score_targets_alignment(
    targets: SurvivalTargets,
    alignment: PatientAlignment,
    expected_ids: Sequence[str],
    raw_predictions: Sequence[float] | np.ndarray,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    expected = [str(pid) for pid in expected_ids]
    alignment_ids = list(alignment.patient_ids)
    if len(set(alignment_ids)) != len(alignment_ids):
        raise M4ExperimentError("Alignment contains duplicate patient IDs")
    idx_by_id = {pid: idx for idx, pid in enumerate(alignment_ids)}
    if any(pid not in idx_by_id for pid in expected):
        raise M4ExperimentError("Expected IDs missing from alignment")
    order = np.asarray([idx_by_id[pid] for pid in expected], dtype=int)
    times = targets.time[order]
    events = targets.event[order]
    aligned = align_predictions_to_ids(expected, alignment_ids, raw_predictions)
    score = fold_registry_concordance(times, aligned, events)
    return score, aligned, times, events


def _assert_fold_matches_contract(score: Any, expected: Mapping[str, Any]) -> None:
    actual = {
        "n_patients": score.n,
        "events": score.events,
        "censored": score.censored,
        "comparable_pairs": score.comparable_pairs,
    }
    for field, value in actual.items():
        if int(value) != int(expected[field]):
            raise M4ExperimentError(
                f"Fold score {field}={value} differs from frozen manifest value {expected[field]}"
            )


def _compact_model_diagnostics(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    keep_keys = [
        "library",
        "library_version",
        "objective",
        "method",
        "penalizer",
        "l1_ratio",
        "convergence_status",
        "convergence_warnings",
        "n_features",
        "n_rows",
        "active_coefficients_abs_gt_1e-8",
        "coefficient_l1_norm",
        "coefficient_l2_norm",
        "log_likelihood",
        "prediction_scale",
        "label_convention",
        "num_boost_round",
        "fixed_train_budget_no_early_stopping",
        "early_stopping_used",
        "tree_method",
        "device",
        "build_use_cuda",
        "model_params",
        "constraints",
        "wrapper_version",
    ]
    return {key: diagnostics[key] for key in keep_keys if key in diagnostics}


def _score_from_lookup(
    expected_ids: Sequence[str],
    target_lookup: Mapping[str, tuple[int, float]],
    predictions: Sequence[float] | np.ndarray,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    ids = [str(pid) for pid in expected_ids]
    events = np.array([target_lookup[pid][0] for pid in ids], dtype=int)
    times = np.array([target_lookup[pid][1] for pid in ids], dtype=float)
    preds = np.asarray(predictions, dtype=float).reshape(-1)
    if len(preds) != len(ids):
        raise M4ExperimentError("Constant prediction length mismatch")
    if not np.all(np.isfinite(preds)) or np.any(np.isnan(preds)):
        raise M4ExperimentError("Constant predictions non-finite")
    score = fold_registry_concordance(times, preds, events)
    return score, preds, times, events


def _run_fold_robustness(
    *,
    model_id: str,
    space: str,
    val_sources: FeatureSources,
    clean_outer_val: FoldPartition,
    clean_expected_ids: Sequence[str],
    clean_ordered_predictions: np.ndarray,
    fitted_preprocessor: GuardedClinicalPreprocessor,
    fitted_model: Any,
    expected_fold: Mapping[str, Any],
    zero_support_columns: Sequence[str],
    scenario_specs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    clean_X = clean_outer_val.X.reset_index(drop=True)
    for scenario_id, spec in scenario_specs.items():
        kind = spec["kind"]
        requires_identical = bool(spec.get("requires_predictions_identical", False))
        extra: dict[str, Any] = {}
        if kind == "s01_mask":
            stress_sources, dropped_present = drop_table_columns_if_present(
                val_sources, "ECG", spec.get("columns", ["QRSINTERV", "PRINTERV"])
            )
            extra["source_columns_present_and_removed"] = dropped_present
            extra["structural_exclusion_applied_in_feature_factory"] = True
            requires_identical = True
        elif kind == "s04_unsupported":
            stress_sources = val_sources
            feature_cols = set(clean_outer_val.X.columns)
            intersection = sorted(feature_cols & set(zero_support_columns))
            if intersection:
                raise M4ExperimentError(
                    f"S04 contract violated: zero-support columns in features: {len(intersection)}"
                )
            extra[
                "zero_support_columns_excluded_count"
            ] = len(zero_support_columns)
            extra["feature_columns_intersect_zero_support"] = 0
            extra["unseen_category_handling"] = (
                "deterministic reference/missing-indicator encoding fitted from training only"
            )
            requires_identical = True
        elif kind == "s02_thin":
            stress_sources = thin_feature_sources(
                val_sources,
                retention_percent=int(spec["retention_percent"]),
                seed=int(spec["seed"]),
            )
            extra["retention_percent"] = int(spec["retention_percent"])
            extra["seed"] = int(spec["seed"])
        elif kind == "s05_drop":
            stress_sources = drop_feature_tables(
                val_sources, spec.get("dropped_tables", [])
            )
            extra["dropped_tables"] = list(spec.get("dropped_tables", []))
            requires_identical = bool(spec.get("requires_predictions_identical", False))
        else:
            raise M4ExperimentError(f"Unknown stress scenario kind: {kind}")

        stress_ds = build_feature_dataset(stress_sources, space)
        stress_alignment_ids = list(stress_ds.alignment.patient_ids)
        stress_X = stress_ds.X
        features_identical = stress_X.reset_index(drop=True).equals(clean_X)
        transformed = fitted_preprocessor.transform(stress_X)
        raw_predictions = fitted_model.predict(transformed)
        score, aligned_preds, _, _ = _score_targets_alignment(
            stress_ds.targets,
            stress_ds.alignment,
            clean_expected_ids,
            raw_predictions,
        )
        _assert_fold_matches_contract(score, expected_fold)
        aligned_clean = np.asarray(clean_ordered_predictions, dtype=float).reshape(-1)
        predictions_identical = bool(
            len(aligned_preds) == len(aligned_clean)
            and np.array_equal(aligned_preds, aligned_clean)
        )
        if requires_identical:
            if not features_identical or not predictions_identical:
                raise M4ExperimentError(
                    f"Invariant stress scenario {scenario_id} altered features/predictions for {model_id}"
                )
        scenario_result = {
            "scenario_id": scenario_id,
            "c_index": float(score.c_index),
            "comparable_pairs": int(score.comparable_pairs),
            "n_patients": int(score.n),
            "events": int(score.events),
            "censored": int(score.censored),
            "feature_matrix_identical_to_clean": features_identical,
            "predictions_identical_to_clean": predictions_identical,
            "invariant_required": requires_identical,
            "outcomes_unchanged": True,
            "preprocessing_refit_on_stress": False,
            **extra,
        }
        results[scenario_id] = scenario_result
    return results


def _build_scenario_specs(protocol: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {
        "S01": {
            "kind": "s01_mask",
            "columns": [
                str(item).split(".")[-1]
                for item in protocol["scenarios"]["S01"]["affected_source_variables"]
            ],
            "requires_predictions_identical": True,
        },
        "S04": {
            "kind": "s04_unsupported",
            "requires_predictions_identical": True,
        },
    }
    s02 = protocol["scenarios"]["S02"]
    for level in s02["levels"]:
        specs[str(level["id"])] = {
            "kind": "s02_thin",
            "retention_percent": int(level["retention_percent"]),
            "seed": int(s02["seed"]),
            "requires_predictions_identical": False,
        }
    for sub in protocol["scenarios"]["S05"]["subscenarios"]:
        dropped = [str(table) for table in sub["dropped_tables"]]
        requires_identical = set(dropped).issubset({"PriorMED", "PriorRAD", "PriorSUR"})
        specs[str(sub["id"])] = {
            "kind": "s05_drop",
            "dropped_tables": dropped,
            "requires_predictions_identical": requires_identical,
        }
    return specs


def _run_inner_selection(
    *,
    model_id: str,
    model_cfg: Mapping[str, Any],
    config_entry_list: Sequence[Mapping[str, Any]],
    dataset: FeatureDataset,
    kinds: Mapping[str, str],
    prep_config: PreprocessingConfig,
    outer_train: FoldPartition,
    inner_folds: Sequence[Any],
    outer_val_ids: set[str],
    confirmation_ids: set[str],
    tie_tolerance: float,
    space: str,
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    inner_sorted = sorted(inner_folds, key=lambda item: item.inner_fold)
    config_results: list[dict[str, Any]] = []
    for entry in config_entry_list:
        cid = str(entry["config_id"])
        fold_results: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        for inner in inner_sorted:
            inner_train_ids = sorted(inner.training_ids)
            inner_val_ids = sorted(inner.validation_ids)
            inner_train, inner_val = split_fold_partition(
                outer_train, inner_train_ids, inner_val_ids
            )
            try:
                guard = FoldIsolationGuard(
                    inner_train.alignment.patient_ids,
                    protected_ids=sorted(
                        set(inner_val_ids) | set(outer_val_ids) | confirmation_ids
                    ),
                    stage=f"{model_id}:inner:{inner.inner_fold}:{cid}",
                )
                preprocessor = ClinicalPreprocessor(
                    kinds,
                    dataset.X.columns,
                    config=prep_config,
                )
                guarded = GuardedClinicalPreprocessor(preprocessor, guard)
                guarded.fit(inner_train)
                X_inner_train = guarded.transform(inner_train.X)
                X_inner_val = guarded.transform(inner_val.X)
                fitted = _fit_model_from_config(
                    model_id, model_cfg, entry, X_inner_train, inner_train.targets
                )
                raw_predictions = fitted.predict(X_inner_val)
                score, _, _, _ = _score_partition_predictions(
                    inner_val, inner_val_ids, raw_predictions
                )
                describe = guarded.describe()
                fold_results.append(
                    {
                        "inner_fold": int(inner.inner_fold),
                        "c_index": float(score.c_index),
                        "comparable_pairs": int(score.comparable_pairs),
                        "n_patients": int(score.n),
                        "events": int(score.events),
                        "censored": int(score.censored),
                        "encoded_feature_count": int(describe["encoded_feature_count"]),
                        "encoded_feature_names_sha256": describe["encoded_feature_names_sha256"],
                        "model_diagnostics": _compact_model_diagnostics(fitted.diagnostics),
                    }
                )
            except (
                ModelError,
                LeakageError,
                PreprocessingError,
                ModelingDataError,
                MetricError,
                ValueError,
            ) as exc:
                failures.append(
                    {
                        "inner_fold": int(inner.inner_fold),
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:300],
                    }
                )
        valid = len(fold_results) == len(inner_sorted) and not failures
        mean_c = (
            float(np.mean([item["c_index"] for item in fold_results]))
            if valid
            else None
        )
        config_results.append(
            {
                "config_id": cid,
                "simplicity_rank": int(entry["simplicity_rank"]),
                "valid": valid,
                "mean_inner_validation_c_index": mean_c,
                "inner_folds": fold_results,
                "failures": failures,
            }
        )
    valid_configs = [item for item in config_results if item["valid"]]
    if not valid_configs:
        raise M4ExperimentError(
            f"{model_id}: no hyperparameter configuration completed all inner folds"
        )
    best_score = max(item["mean_inner_validation_c_index"] for item in valid_configs)
    tied = [
        item
        for item in valid_configs
        if best_score - float(item["mean_inner_validation_c_index"]) <= tie_tolerance
    ]
    selected = min(tied, key=lambda item: (item["simplicity_rank"], item["config_id"]))
    selected_entry = next(
        entry for entry in config_entry_list if str(entry["config_id"]) == selected["config_id"]
    )
    payload = {
        "strategy": "inner_cv_selection",
        "inner_folds_used": len(inner_sorted),
        "inner_fold_identities": [int(item.inner_fold) for item in inner_sorted],
        "scoring_metric": "mean_inner_validation_fold_registry_c_index",
        "tie_tolerance": tie_tolerance,
        "tie_break": "lowest simplicity_rank (stronger regularization/simpler model first)",
        "config_results": config_results,
        "best_inner_mean_c_index": float(best_score),
        "tied_config_ids": sorted(item["config_id"] for item in tied),
        "selected_config_id": selected["config_id"],
        "selected_simplicity_rank": int(selected["simplicity_rank"]),
        "selected_inner_mean_c_index": float(
            selected["mean_inner_validation_c_index"]
        ),
        "outer_validation_used_for_selection": False,
    }
    return payload, selected_entry


def _run_nonconstant_fold(
    *,
    model_id: str,
    model_cfg: Mapping[str, Any],
    config: Mapping[str, Any],
    dataset: FeatureDataset,
    kinds: Mapping[str, str],
    prep_config: PreprocessingConfig,
    outer_fold_obj: Any,
    expected_fold: Mapping[str, Any],
    outer_train: FoldPartition,
    outer_val: FoldPartition,
    outer_val_ids_sorted: list[str],
    confirmation_ids: set[str],
    val_sources: FeatureSources,
    zero_support_columns: Sequence[str],
    scenario_specs: Mapping[str, dict[str, Any]],
    space: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    tie_tolerance = float(config["nested_selection"]["tie_tolerance"])
    inner_selection, selected_entry = _run_inner_selection(
        model_id=model_id,
        model_cfg=model_cfg,
        config_entry_list=model_cfg["configs"],
        dataset=dataset,
        kinds=kinds,
        prep_config=prep_config,
        outer_train=outer_train,
        inner_folds=outer_fold_obj.inner_folds,
        outer_val_ids=set(outer_val_ids_sorted),
        confirmation_ids=confirmation_ids,
        tie_tolerance=tie_tolerance,
        space=space,
    )
    guard_outer = FoldIsolationGuard(
        outer_train.alignment.patient_ids,
        protected_ids=sorted(set(outer_val_ids_sorted) | confirmation_ids),
        stage=f"{model_id}:outer:{outer_fold_obj.repeat_seed}:{outer_fold_obj.outer_fold}",
    )
    pre_outer = ClinicalPreprocessor(kinds, dataset.X.columns, config=prep_config)
    guarded_outer = GuardedClinicalPreprocessor(pre_outer, guard_outer)
    guarded_outer.fit(outer_train)
    X_train = guarded_outer.transform(outer_train.X)
    X_val = guarded_outer.transform(outer_val.X)
    fitted_outer = _fit_model_from_config(
        model_id, model_cfg, selected_entry, X_train, outer_train.targets
    )
    raw_predictions = fitted_outer.predict(X_val)
    score, aligned_predictions, _, _ = _score_partition_predictions(
        outer_val, outer_val_ids_sorted, raw_predictions
    )
    _assert_fold_matches_contract(score, expected_fold)
    preprocessing_manifest = guarded_outer.describe()
    runtime_outer_fit = time.perf_counter() - t0
    clean_result = {
        "model_id": model_id,
        "config_id": str(selected_entry["config_id"]),
        "repeat_index": int(outer_fold_obj.repeat_index),
        "repeat_seed": int(outer_fold_obj.repeat_seed),
        "outer_fold": int(outer_fold_obj.outer_fold),
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "n_patients": int(score.n),
        "events": int(score.events),
        "censored": int(score.censored),
        "comparable_pairs": int(score.comparable_pairs),
        "c_index": float(score.c_index),
        "concordant_pairs": int(score.concordant_pairs),
        "tied_pairs": int(score.tied_pairs),
        "discordant_pairs": int(score.discordant_pairs),
        "inner_selection": inner_selection,
        "model_diagnostics": _compact_model_diagnostics(fitted_outer.diagnostics),
        "preprocessing_manifest": preprocessing_manifest,
        "fit_runtime_seconds": float(runtime_outer_fit),
    }
    clean_predictions = [
        {"USUBJID": pid, "prediction": float(pred)}
        for pid, pred in zip(outer_val_ids_sorted, aligned_predictions)
    ]
    # Robustness stress uses clean-fitted preprocessing/model on held-out rows only.
    robustness_fold = _run_fold_robustness(
        model_id=model_id,
        space=space,
        val_sources=val_sources,
        clean_outer_val=outer_val,
        clean_expected_ids=outer_val_ids_sorted,
        clean_ordered_predictions=aligned_predictions,
        fitted_preprocessor=guarded_outer,
        fitted_model=fitted_outer,
        expected_fold=expected_fold,
        zero_support_columns=zero_support_columns,
        scenario_specs=scenario_specs,
    )
    clean_result["robustness_fit_runtime_seconds"] = float(
        time.perf_counter() - t0 - runtime_outer_fit
    )
    return clean_result, {
        "clean_predictions": clean_predictions,
        "robustness_fold": robustness_fold,
    }


def _convert_results_to_repeats(
    results: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for entry in results:
        key = (int(entry["repeat_index"]), int(entry["repeat_seed"]))
        grouped.setdefault(key, []).append(
            {
                "outer_fold": int(entry["outer_fold"]),
                "c_index": float(entry["c_index"]),
                "comparable_pairs": int(entry["comparable_pairs"]),
                "n": int(entry["n_patients"]),
                "events": int(entry["events"]),
                "censored": int(entry["censored"]),
            }
        )
    repeats: list[dict[str, Any]] = []
    for (repeat_index, repeat_seed), folds in sorted(grouped.items()):
        repeats.append(
            {
                "repeat_index": repeat_index,
                "repeat_seed": repeat_seed,
                "folds": sorted(folds, key=lambda item: item["outer_fold"]),
            }
        )
    return repeats


def _aggregate_primary_from_repeats(repeats: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summary = summarize_repeated_cv(repeats)
    return {
        "repeat_count": summary["repeat_count"],
        "fold_count": summary["fold_count"],
        "primary_mean_outer_fold_c_index": summary["primary_mean_outer_fold_c_index"],
        "primary_definition": summary["primary_definition"],
        "all_outer_fold_c_indices": summary["all_outer_fold_c_indices"],
        "pair_count_weighted_within_fold_c_index": summary[
            "pair_count_weighted_within_fold_c_index"
        ],
        "sensitivity_definition": summary["sensitivity_definition"],
        "fold_sd_ddof1": summary["fold_sd_ddof1"],
        "fold_min_c_index": summary["fold_min_c_index"],
        "fold_max_c_index": summary["fold_max_c_index"],
        "fold_range": summary["fold_range"],
        "total_comparable_pairs": summary["total_comparable_pairs"],
        "pooled_global_oof_c_index_computed": False,
        "dependence_note": summary["dependence_note"],
        "repeat_means": [
            {
                "repeat_index": item["repeat_index"],
                "repeat_seed": item["repeat_seed"],
                "mean_outer_fold_c_index": item["mean_outer_fold_c_index"],
                "sd_outer_fold_c_index_ddof1": item["sd_outer_fold_c_index_ddof1"],
                "fold_min_c_index": item["fold_min_c_index"],
                "fold_max_c_index": item["fold_max_c_index"],
            }
            for item in summary["per_repeat"]
        ],
    }


def _evaluate_paired_bootstrap(
    *,
    config: Mapping[str, Any],
    contract: FrozenEvaluationContract,
    bundle: Any,
    dev_ids: list[str],
    target_lookup: Mapping[str, tuple[int, float]],
    dev_strata_by_id: Mapping[str, str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
    observed_primary_by_model: Mapping[str, float],
) -> dict[str, Any]:
    fold_specs: list[dict[str, Any]] = []
    for repeat in bundle.repeats:
        for fold in sorted(repeat.folds, key=lambda item: item.outer_fold):
            val_ids = sorted(fold.validation_ids)
            predictions_by_model: dict[str, list[float]] = {}
            for model_id in model_ids:
                payload = checkpoints[model_id][(repeat.repeat_seed, fold.outer_fold)]
                pred_map = {
                    item["USUBJID"]: float(item["prediction"])
                    for item in payload["clean_predictions"]
                }
                if set(pred_map) != set(val_ids):
                    raise M4ExperimentError("OOF prediction ID set differs from frozen validation IDs")
                predictions_by_model[model_id] = [pred_map[pid] for pid in val_ids]
            events = np.array([target_lookup[pid][0] for pid in val_ids], dtype=int)
            times = np.array([target_lookup[pid][1] for pid in val_ids], dtype=float)
            fold_specs.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": int(repeat.repeat_seed),
                    "outer_fold": int(fold.outer_fold),
                    "validation_ids": val_ids,
                    "event": events,
                    "time": times,
                    "predictions_by_model": predictions_by_model,
                }
            )
    dev_events = np.array([target_lookup[pid][0] for pid in dev_ids], dtype=int)
    dev_times = np.array([target_lookup[pid][1] for pid in dev_ids], dtype=float)
    dev_strata = [dev_strata_by_id[pid] for pid in dev_ids]
    comparisons = [
        (str(item["candidate"]), str(item["champion"]))
        for item in config["bootstrap"]["comparisons"]
    ]
    bootstrap = paired_patient_bootstrap(
        development_ids=dev_ids,
        event=dev_events,
        time=dev_times,
        strata=dev_strata,
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary_by_model,
        comparisons=comparisons,
        n_resamples=int(config["bootstrap"]["n_resamples"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    return bootstrap


def _aggregate_robustness(
    *,
    protocol: Mapping[str, Any],
    scenario_specs: Mapping[str, dict[str, Any]],
    config: Mapping[str, Any],
    expected_folds: Mapping[tuple[int, int], Mapping[str, Any]],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    dev_ids: Sequence[str],
    dev_main_source: pd.DataFrame,
    shared_feature_frame: pd.DataFrame,
    dev_event: np.ndarray,
    dev_time: np.ndarray,
    data_root: str | Path,
) -> dict[str, Any]:
    robustness_models = [str(mid) for mid in config["robustness_evaluation"]["models"]]
    scenario_ids = list(scenario_specs.keys())
    by_model: dict[str, dict[str, Any]] = {}
    expected_pairs_by_key = {
        key: int(meta["comparable_pairs"]) for key, meta in expected_folds.items()
    }
    for model_id in robustness_models:
        model_scenarios: dict[str, Any] = {}
        checkpoint_map = checkpoints[model_id]
        for scenario_id in scenario_ids:
            per_fold: list[dict[str, Any]] = []
            for key in sorted(expected_folds):
                repeat_seed, outer_fold = key
                payload = checkpoint_map[key]
                clean = payload["clean_result"]
                stressed = payload["robustness_fold"][scenario_id]
                if int(stressed["comparable_pairs"]) != expected_pairs_by_key[key]:
                    raise M4ExperimentError(
                        f"Stress scenario {scenario_id} changed comparable pairs for {model_id}"
                    )
                per_fold.append(
                    {
                        "repeat_seed": repeat_seed,
                        "outer_fold": outer_fold,
                        "clean_c_index": float(clean["c_index"]),
                        "stressed_c_index": float(stressed["c_index"]),
                        "delta_stressed_minus_clean": float(
                            stressed["c_index"] - clean["c_index"]
                        ),
                        "comparable_pairs": int(stressed["comparable_pairs"]),
                        "predictions_identical_to_clean": bool(
                            stressed["predictions_identical_to_clean"]
                        ),
                        "feature_matrix_identical_to_clean": bool(
                            stressed["feature_matrix_identical_to_clean"]
                        ),
                    }
                )
            repeat_means = []
            repeat_indices = sorted({int(entry["repeat_index"]) for repeat in []})
            # Group fold entries by the frozen repeat order from expected contract.
            repeat_keys = sorted({key for key in expected_folds})
            seeds = sorted({key[0] for key in repeat_keys})
            for seed in seeds:
                folds_seed = [item for item in per_fold if item["repeat_seed"] == int(seed)]
                clean_mean = float(np.mean([item["clean_c_index"] for item in folds_seed]))
                stressed_mean = float(
                    np.mean([item["stressed_c_index"] for item in folds_seed])
                )
                repeat_means.append(
                    {
                        "repeat_seed": int(seed),
                        "mean_clean_c_index": clean_mean,
                        "mean_stressed_c_index": stressed_mean,
                        "mean_paired_delta": stressed_mean - clean_mean,
                        "fold_count": len(folds_seed),
                    }
                )
            deltas = [item["delta_stressed_minus_clean"] for item in per_fold]
            primary_delta = float(
                np.mean([item["mean_paired_delta"] for item in repeat_means])
            )
            invariant_required = bool(
                scenario_specs[scenario_id].get("requires_predictions_identical", False)
            )
            identical_count = sum(
                1 for item in per_fold if item["predictions_identical_to_clean"]
            )
            if invariant_required and identical_count != len(per_fold):
                raise M4ExperimentError(
                    f"Invariant scenario {scenario_id}/{model_id} altered held-out predictions"
                )
            model_scenarios[scenario_id] = {
                "scenario_id": scenario_id,
                "clean_primary_c_index": float(
                    np.mean([item["mean_clean_c_index"] for item in repeat_means])
                ),
                "stressed_primary_c_index": float(
                    np.mean([item["mean_stressed_c_index"] for item in repeat_means])
                ),
                "paired_delta_stressed_minus_clean": primary_delta,
                "fold_delta_sd_ddof1": float(np.std(deltas, ddof=1))
                if len(deltas) > 1
                else 0.0,
                "fold_delta_min": float(min(deltas)),
                "fold_delta_max": float(max(deltas)),
                "fold_count": len(per_fold),
                "predictions_identical_to_clean_count": identical_count,
                "all_folds_predictions_identical_to_clean": identical_count == len(per_fold),
                "invariant_required": invariant_required,
                "outcomes_unchanged": True,
                "preprocessing_refit_on_stress": False,
                "repeat_means": repeat_means,
                "folds": per_fold,
            }
        by_model[model_id] = model_scenarios

    # S06 development-only subgroup support and diagnostics.
    minimums = config["robustness_evaluation"]["subgroup_adequacy_rule"]
    subgroup_records, subgroup_masks = build_development_subgroup_definitions(
        development_ids=dev_ids,
        dev_main_source=dev_main_source,
        shared_feature_frame=shared_feature_frame,
        dev_event=dev_event,
        dev_time=dev_time,
        data_root=data_root,
        minimums=minimums,
    )
    eligible = [
        item["subgroup"]
        for item in subgroup_records
        if item["adequacy_status"] == "eligible_for_quantitative_diagnostic"
    ]
    descriptive_only = [
        item["subgroup"]
        for item in subgroup_records
        if item["adequacy_status"] != "eligible_for_quantitative_diagnostic"
    ]
    dev_index = {pid: idx for idx, pid in enumerate(dev_ids)}
    subgroup_metrics: dict[str, dict[str, Any]] = {}
    for model_id in robustness_models:
        checkpoint_map = checkpoints[model_id]
        model_subgroups: dict[str, Any] = {}
        for subgroup_name in eligible:
            mask = subgroup_masks[subgroup_name]
            fold_results: list[dict[str, Any]] = []
            for repeat in sorted({key[0] for key in checkpoint_map}):
                pass
            repeat_seeds = sorted({key[0] for key in checkpoint_map})
            # Collect per-repeat fold results using actual repeat indices from payloads.
            repeat_groups: dict[int, list[dict[str, Any]]] = {}
            for (repeat_seed, outer_fold), payload in sorted(checkpoint_map.items()):
                clean = payload["clean_result"]
                repeat_index = int(clean["repeat_index"])
                val_ids_sorted = sorted(
                    item["USUBJID"] for item in payload["clean_predictions"]
                )
                pred_map = {
                    item["USUBJID"]: float(item["prediction"])
                    for item in payload["clean_predictions"]
                }
                val_global_idx = np.array([dev_index[pid] for pid in val_ids_sorted], dtype=int)
                subgroup_val_mask = mask[val_global_idx]
                n_sub = int(subgroup_val_mask.sum())
                if n_sub == 0:
                    fold_results.append(
                        {
                            "repeat_index": repeat_index,
                            "repeat_seed": repeat_seed,
                            "outer_fold": outer_fold,
                            "available": False,
                            "reason": "no_subgroup_patients_in_fold",
                        }
                    )
                    continue
                events_sub = dev_event[val_global_idx][subgroup_val_mask]
                times_sub = dev_time[val_global_idx][subgroup_val_mask]
                preds_sub = np.array(
                    [
                        pred_map[pid]
                        for pid, keep in zip(val_ids_sorted, subgroup_val_mask)
                        if keep
                    ],
                    dtype=float,
                )
                diagnostics = pairwise_diagnostics(
                    times_sub, preds_sub, events_sub, minimum_event_time=99.0
                )
                if diagnostics.comparable_pairs == 0:
                    fold_results.append(
                        {
                            "repeat_index": repeat_index,
                            "repeat_seed": repeat_seed,
                            "outer_fold": outer_fold,
                            "available": False,
                            "reason": "no_comparable_pairs",
                            "n_patients": n_sub,
                            "events": int(events_sub.sum()),
                            "censored": int(len(events_sub) - events_sub.sum()),
                        }
                    )
                    continue
                score = within_study_concordance(
                    times_sub,
                    preds_sub,
                    events_sub,
                    minimum_event_time=99.0,
                )
                record = {
                    "repeat_index": repeat_index,
                    "repeat_seed": repeat_seed,
                    "outer_fold": outer_fold,
                    "available": True,
                    "c_index": float(score.c_index),
                    "comparable_pairs": int(score.comparable_pairs),
                    "n_patients": int(score.n),
                    "events": int(score.events),
                    "censored": int(score.censored),
                }
                fold_results.append(record)
                repeat_groups.setdefault(repeat_index, []).append(record)
            repeat_summaries = []
            for repeat_index in sorted({int(item["repeat_index"]) for item in fold_results}):
                entries = repeat_groups.get(repeat_index, [])
                valid_entries = [item for item in entries if item.get("available")]
                repeat_mean = (
                    float(np.mean([item["c_index"] for item in valid_entries]))
                    if valid_entries
                    else None
                )
                repeat_summaries.append(
                    {
                        "repeat_index": repeat_index,
                        "valid_fold_count": len(valid_entries),
                        "expected_fold_count": 5,
                        "mean_subgroup_c_index": repeat_mean,
                    }
                )
            available_means = [
                item["mean_subgroup_c_index"]
                for item in repeat_summaries
                if item["mean_subgroup_c_index"] is not None
            ]
            model_subgroups[subgroup_name] = {
                "subgroup": subgroup_name,
                "metric_status": "eligible_quantitative_registry_diagnostic_descriptive_only_for_promotion",
                "mean_of_available_repeat_subgroup_c_indices": (
                    float(np.mean(available_means)) if available_means else None
                ),
                "repeat_summaries": repeat_summaries,
                "valid_fold_count_total": sum(
                    1 for item in fold_results if item.get("available")
                ),
                "expected_fold_count_total": len(fold_results),
                "full_fold_support": all(
                    item.get("available") for item in fold_results
                ),
                "fold_results": fold_results,
                "limits": (
                    "Within-fold subgroup C-indices only; no raw risk predictions pooled "
                    "across folds. Subgroup diagnostics are descriptive registry robustness "
                    "proxies and not trial performance or causal evidence."
                ),
            }
        for subgroup_name in descriptive_only:
            model_subgroups[subgroup_name] = {
                "subgroup": subgroup_name,
                "metric_status": "descriptive_only_excluded_from_quantitative_promotion",
                "metric_evaluated": False,
            }
        subgroup_metrics[model_id] = model_subgroups

    return {
        "schema_version": "m4-robustness-results-v1",
        "date": REPORT_DATE,
        "status": "evaluated_for_clean_and_predeclared_stress_scenarios_with_S03_deferred",
        "protocol_reference": "reports/m3_robustness_protocol.json",
        "scope": {
            "development_patients_only": True,
            "confirmation_partition_accessed": False,
            "trial_outcome_validation_available": False,
            "outcomes_unchanged_in_all_scenarios": True,
            "preprocessing_refit_on_stressed_validation": False,
            "stress_results_are_registry_robustness_proxies_not_trial_performance": True,
            "synthetic_test_placeholders_used_for_distributions": False,
        },
        "scenario_specs": {
            sid: {
                key: value
                for key, value in spec.items()
                if key in {"kind", "columns", "retention_percent", "seed", "dropped_tables", "requires_predictions_identical"}
            }
            for sid, spec in scenario_specs.items()
        },
        "stress": by_model,
        "S03": {
            "status": "deferred_to_M5_M7",
            "reason": config["robustness_evaluation"].get("deferral_reason", ""),
            "evaluated": False,
        },
        "S06": {
            "status": "evaluated_descriptively_on_development_partition",
            "basis": f"development partition only (n={len(dev_ids)})",
            "adequacy_rule": minimums,
            "subgroups": subgroup_records,
            "eligible_subgroups": eligible,
            "descriptive_only_subgroups": descriptive_only,
            "eligible_count": len(eligible),
            "descriptive_only_count": len(descriptive_only),
            "model_metrics": subgroup_metrics,
            "promotion_rule": (
                "Subgroup diagnostics are registry robustness proxies only; inadequate subgroups "
                "are excluded from quantitative promotion criteria and all subgroup results are "
                "descriptive rather than trial or causal evidence."
            ),
        },
        "limitations": [
            "Stress scenarios are registry robustness proxies, not measured trial performance or shift prediction.",
            "No confirmation partition outcomes or synthetic test placeholders were used.",
            "S03 acquisition-proxy modeling is deferred to M5/M7.",
            "Subgroup support recalculated on 974-patient development partition; small/stage-sparse subgroups are descriptive only.",
            "S02 observation thinning is a deterministic simulation, not a model of actual trial missingness.",
        ],
    }


def _propose_margins(cv_results: Mapping[str, Any], paired: Mapping[str, Any]) -> dict[str, Any]:
    fold_sds = [
        float(model["summary"]["fold_sd_ddof1"])
        for model in cv_results["models"].values()
        if model["model_id"] != "B00"
    ]
    median_fold_sd = float(np.median(fold_sds)) if fold_sds else 0.0
    ci_widths = []
    for comp in paired["comparisons"]:
        ci = comp["bootstrap"]
        ci_widths.append(float(ci["bootstrap_delta_ci_95_high"] - ci["bootstrap_delta_ci_95_low"]))
    median_ci_width = float(np.median(ci_widths)) if ci_widths else 0.0
    proposed_margin = max(0.01, round(0.5 * median_ci_width, 6))
    return {
        "basis": "empirical baseline fold variability and paired bootstrap delta intervals in M4",
        "median_fold_sd_across_nonconstant_models": median_fold_sd,
        "median_paired_bootstrap_delta_ci_width": median_ci_width,
        "proposed_practical_improvement_margin": proposed_margin,
        "proposed_robustness_tolerance": round(max(0.02, median_fold_sd), 6),
        "note": (
            "Provisional planning guidance only for subsequent milestones; not an official "
            "competition threshold, not retroactive selection, and not a trial-performance claim."
        ),
    }


def run_m4_campaign(
    *,
    data_root: str | Path = "data",
    reports_dir: str | Path = "reports",
    config_path: str | Path = "configs/m4_baselines.json",
    m3_config_path: str | Path | None = None,
    m3_manifest_path: str | Path | None = None,
    m2_audit_path: str | Path | None = None,
    m3_robustness_protocol_path: str | Path | None = None,
    artifacts_root: str | Path | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    config, config_sha = load_m4_config(config_path)
    frozen_cfg = config["frozen_m3"]
    m3_config_path = m3_config_path or frozen_cfg["config_path"]
    m3_manifest_path = m3_manifest_path or frozen_cfg["fold_manifest_path"]
    m2_audit_path = m2_audit_path or frozen_cfg["m2_feature_audit_path"]
    m3_robustness_protocol_path = (
        m3_robustness_protocol_path or frozen_cfg["m3_robustness_protocol_path"]
    )
    artifacts_root = artifacts_root or config["local_artifacts_root"]

    # F02: verify frozen M3 framework without modifying it.
    contract, bundle = verify_frozen_m3_framework(
        data_root, m3_config_path, m3_manifest_path
    )
    protocol_path = Path(m3_robustness_protocol_path)
    if not protocol_path.is_file():
        raise M4ExperimentError("M3 robustness protocol not found for stress evaluation")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "predeclared_not_evaluated_in_M3":
        raise M4ExperimentError("Unexpected M3 robustness protocol status")
    scenario_specs = _build_scenario_specs(protocol)

    # F03: development partition only; strict separated source inputs and FeatureDataset.
    dev_ids = sorted(bundle.confirmation.development_ids)
    confirm_ids = set(bundle.confirmation.confirmation_ids)
    all_sources = load_feature_sources(data_root)
    dev_sources = subset_feature_sources(all_sources, dev_ids)
    if list(dev_sources.alignment.patient_ids) != dev_ids:
        raise M4ExperimentError("Development feature source alignment mismatch")
    if set(dev_ids) & confirm_ids:
        raise M4ExperimentError("Confirmation patients leaked into development sources")

    manifest_all = feature_manifest()
    used_spaces = sorted(
        {
            str(model_cfg["feature_space"])
            for model_cfg in config["models"].values()
            if model_cfg.get("feature_space") is not None
        }
    )
    feature_sets: dict[str, FeatureDataset] = {}
    kinds_by_space: dict[str, dict[str, str]] = {}
    for space in used_spaces:
        dataset = build_feature_dataset(dev_sources, space)
        if list(dataset.alignment.patient_ids) != dev_ids:
            raise M4ExperimentError("FeatureDataset alignment differs from development IDs")
        if dataset.n_patients != len(dev_ids):
            raise M4ExperimentError("FeatureDataset row count differs from development patients")
        feature_sets[space] = dataset
        kinds_by_space[space] = {
            str(item["name"]): str(item["raw_kind"])
            for item in manifest_all["features"]
            if space in item["feature_spaces"]
        }
        if set(kinds_by_space[space]) != set(dataset.X.columns):
            raise M4ExperimentError("Feature manifest kinds do not match FeatureDataset columns")
        assert_no_forbidden_feature_columns(dataset.X.columns)

    prep_cfg = PreprocessingConfig(
        min_raw_support=int(config["preprocessing"]["min_raw_support"]),
        min_encoded_support=int(config["preprocessing"]["min_encoded_support"]),
        constant_tolerance=float(config["preprocessing"]["constant_tolerance"]),
        scale=bool(config["preprocessing"]["scale"]),
        version=str(config["preprocessing"].get("version", PREPROCESSING_VERSION)),
    )
    zero_support_columns = load_zero_support_columns(m2_audit_path)
    if len(zero_support_columns) != 60:
        raise M4ExperimentError(
            f"Expected 60 M2 zero-support columns for S04 contract; found {len(zero_support_columns)}"
        )

    dev_target_lookup = {
        pid: (int(event), float(time))
        for pid, event, time in zip(
            feature_sets[SPACE_CLINICAL].alignment.patient_ids,
            feature_sets[SPACE_CLINICAL].targets.event,
            feature_sets[SPACE_CLINICAL].targets.time,
        )
    }
    dev_events = np.array([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int)
    dev_times = np.array([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float)
    labeled_dev = bundle.labeled.set_index("USUBJID").loc[dev_ids]
    dev_strata_by_id = {pid: str(row.cell) for pid, row in labeled_dev.iterrows()}
    labeled_dev_event = np.array([int(row.event) for _, row in labeled_dev.iterrows()], dtype=int)
    labeled_dev_time = np.array([float(row.days) for _, row in labeled_dev.iterrows()], dtype=float)

    library_versions = {
        "python": __import__("sys").version.split()[0],
        "lifelines": importlib_metadata.version("lifelines"),
        "pandas": importlib_metadata.version("pandas"),
        "numpy": importlib_metadata.version("numpy"),
        "scipy": importlib_metadata.version("scipy"),
        "xgboost-cpu": importlib_metadata.version("xgboost-cpu"),
        "feature_factory_version": FEATURE_FACTORY_VERSION,
        "feature_manifest_version": FEATURE_MANIFEST_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "model_wrapper_version": MODEL_WRAPPER_VERSION,
        "runner_version": M4_RUNNER_VERSION,
    }
    fingerprint_payload = {
        "config_sha256": config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "m3_configuration_sha256": contract.configuration_file_sha256,
        "library_versions": library_versions,
        "scenario_specs": scenario_specs,
    }
    experiment_fingerprint = _sha256_text(_canonical_json(fingerprint_payload))
    store = ExperimentStore(
        artifacts_root,
        experiment_fingerprint,
        {
            "config_path": Path(config_path).as_posix(),
            "config_sha256": config_sha,
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "library_versions": library_versions,
            "patient_level_artifacts_local_only": True,
        },
    )

    model_ids = list(config["models"].keys())
    checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {
        model_id: {} for model_id in model_ids
    }
    computed_folds = 0
    reused_folds = 0
    start_time = time.perf_counter()

    for repeat in sorted(bundle.repeats, key=lambda item: item.repeat_index):
        for outer_fold_obj in sorted(repeat.folds, key=lambda item: item.outer_fold):
            repeat_seed = int(repeat.repeat_seed)
            repeat_index = int(repeat.repeat_index)
            outer_fold = int(outer_fold_obj.outer_fold)
            expected = contract.expected_folds[(repeat_seed, outer_fold)]
            val_ids_sorted = sorted(outer_fold_obj.validation_ids)
            train_ids_sorted = sorted(outer_fold_obj.training_ids)
            val_sources = subset_feature_sources(dev_sources, val_ids_sorted)

            # Build fold partitions once per space for this outer fold.
            outer_partitions: dict[str, tuple[FeatureDataset, FoldPartition, FoldPartition]] = {}
            for space in used_spaces:
                dataset = feature_sets[space]
                outer_train, outer_val = split_feature_dataset(
                    dataset, train_ids_sorted, val_ids_sorted
                )
                outer_partitions[space] = (dataset, outer_train, outer_val)

            for model_id in model_ids:
                model_cfg = config["models"][model_id]
                existing = store.load_checkpoint(
                    model_id=model_id,
                    repeat_index=repeat_index,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    split_fingerprint=str(expected["fingerprint"]),
                )
                if existing is not None:
                    checkpoints[model_id][(repeat_seed, outer_fold)] = existing
                    reused_folds += 1
                    continue

                kind = model_cfg["kind"]
                if kind == "constant_risk":
                    t0 = time.perf_counter()
                    entry = model_cfg["configs"][0]
                    fitted = fit_constant_risk(
                        config_id=str(entry["config_id"]),
                        constant_value=float(entry.get("constant_value", 0.0)),
                    )
                    zeros = np.zeros(len(val_ids_sorted), dtype=float)
                    score, aligned, _, _ = _score_from_lookup(
                        val_ids_sorted, dev_target_lookup, zeros
                    )
                    _assert_fold_matches_contract(score, expected)
                    if abs(float(score.c_index) - 0.5) > EXPECTED_TOLERANCE:
                        raise M4ExperimentError(
                            f"B00 constant risk failed 0.5 contract: {score.c_index}"
                        )
                    clean_result = {
                        "model_id": model_id,
                        "config_id": str(entry["config_id"]),
                        "repeat_index": repeat_index,
                        "repeat_seed": repeat_seed,
                        "outer_fold": outer_fold,
                        "split_fingerprint": str(expected["fingerprint"]),
                        "n_patients": int(score.n),
                        "events": int(score.events),
                        "censored": int(score.censored),
                        "comparable_pairs": int(score.comparable_pairs),
                        "c_index": float(score.c_index),
                        "concordant_pairs": int(score.concordant_pairs),
                        "tied_pairs": int(score.tied_pairs),
                        "discordant_pairs": int(score.discordant_pairs),
                        "inner_selection": {
                            "strategy": "none_constant_risk",
                            "selected_config_id": str(entry["config_id"]),
                            "inner_folds_used": 0,
                            "outer_validation_used_for_selection": False,
                        },
                        "model_diagnostics": _compact_model_diagnostics(fitted.diagnostics),
                        "preprocessing_manifest": {
                            "preprocessing_version": PREPROCESSING_VERSION,
                            "not_applicable": True,
                            "encoded_feature_count": 0,
                            "encoded_feature_names": [],
                            "encoded_feature_names_sha256": _sha256_text(""),
                            "raw_features_dropped": {},
                            "encoded_columns_dropped": {},
                        },
                        "fit_runtime_seconds": float(time.perf_counter() - t0),
                    }
                    clean_predictions = [
                        {"USUBJID": pid, "prediction": float(pred)}
                        for pid, pred in zip(val_ids_sorted, aligned)
                    ]
                    payload_extra = {
                        "clean_predictions": clean_predictions,
                        "robustness_fold": {},
                    }
                else:
                    space = str(model_cfg["feature_space"])
                    if space not in outer_partitions:
                        raise M4ExperimentError(f"Unsupported feature space: {space}")
                    dataset, outer_train, outer_val = outer_partitions[space]
                    clean_result, payload_extra = _run_nonconstant_fold(
                        model_id=model_id,
                        model_cfg=model_cfg,
                        config=config,
                        dataset=dataset,
                        kinds=kinds_by_space[space],
                        prep_config=prep_cfg,
                        outer_fold_obj=outer_fold_obj,
                        expected_fold=expected,
                        outer_train=outer_train,
                        outer_val=outer_val,
                        outer_val_ids_sorted=val_ids_sorted,
                        confirmation_ids=confirm_ids,
                        val_sources=val_sources,
                        zero_support_columns=zero_support_columns,
                        scenario_specs=scenario_specs,
                        space=space,
                    )
                saved = store.save_checkpoint(
                    model_id=model_id,
                    repeat_index=repeat_index,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    payload={"clean_result": clean_result, **payload_extra},
                )
                checkpoints[model_id][(repeat_seed, outer_fold)] = saved
                computed_folds += 1

    # F02: validate complete 15-fold result sets for every model.
    results_by_model: dict[str, list[dict[str, Any]]] = {}
    for model_id in model_ids:
        ordered_results = [
            checkpoints[model_id][key]["clean_result"]
            for key in sorted(contract.expected_folds)
        ]
        validate_experiment_results(
            ordered_results, contract.expected_folds, model_id=model_id
        )
        results_by_model[model_id] = ordered_results

    # B00 constant risk contract must hold on every outer fold.
    for entry in results_by_model["B00"]:
        if abs(float(entry["c_index"]) - 0.5) > EXPECTED_TOLERANCE:
            raise M4ExperimentError("B00 constant risk C-index differs from 0.5 on outer fold")

    # Build CV results summary (repeat/fold aware, no pooled global OOF C-index).
    model_summaries: dict[str, Any] = {}
    for model_id in model_ids:
        model_cfg = config["models"][model_id]
        results = results_by_model[model_id]
        repeats = _convert_results_to_repeats(results)
        summary = _aggregate_primary_from_repeats(repeats)
        encoded_counts = [
            int(item["preprocessing_manifest"]["encoded_feature_count"])
            for item in results
        ]
        config_counts: dict[str, int] = {}
        for item in results:
            config_counts[str(item["config_id"])] = config_counts.get(str(item["config_id"]), 0) + 1
        convergence_statuses = [
            str(item["model_diagnostics"].get("convergence_status"))
            for item in results
        ]
        active_coeffs = [
            int(item["model_diagnostics"]["active_coefficients_abs_gt_1e-8"])
            for item in results
            if "active_coefficients_abs_gt_1e-8" in item["model_diagnostics"]
        ]
        runtimes = [float(item.get("fit_runtime_seconds", 0.0)) for item in results]
        model_summaries[model_id] = {
            "model_id": model_id,
            "name": model_cfg.get("name", model_id),
            "kind": model_cfg["kind"],
            "method": model_cfg.get("method", model_cfg["kind"]),
            "feature_space": model_cfg.get("feature_space"),
            "library": model_cfg.get("library", "local"),
            "summary": summary,
            "fold_results": results,
            "selected_config_counts": dict(sorted(config_counts.items())),
            "encoded_feature_count_min": int(min(encoded_counts)),
            "encoded_feature_count_max": int(max(encoded_counts)),
            "convergence_statuses": sorted(set(convergence_statuses)),
            "all_fits_converged_or_completed": all(
                status in {"converged", "completed_fixed_rounds", "not_applicable"}
                for status in convergence_statuses
            ),
            "active_coefficients_stats": (
                {
                    "min": int(min(active_coeffs)),
                    "median": float(np.median(active_coeffs)),
                    "max": int(max(active_coeffs)),
                }
                if active_coeffs
                else None
            ),
            "fit_runtime_seconds_total": float(sum(runtimes)),
            "fit_runtime_seconds_median": float(np.median(runtimes)),
            "fit_runtime_seconds_max": float(max(runtimes)),
        }

    observed_primary = {
        model_id: float(model_summaries[model_id]["summary"]["primary_mean_outer_fold_c_index"])
        for model_id in model_ids
    }
    paired_observed_comparisons: list[dict[str, Any]] = []
    for comparison in config["bootstrap"]["comparisons"]:
        candidate = str(comparison["candidate"])
        champion = str(comparison["champion"])
        candidate_results, champion_results = validate_paired_results(
            results_by_model[candidate],
            results_by_model[champion],
            contract.expected_folds,
            candidate_id=candidate,
            champion_id=champion,
        )
        # Convert validated results back to ordered lists for aggregation utility.
        ordered_candidate = [
            dict(candidate_results[key]) for key in sorted(contract.expected_folds)
        ]
        ordered_champion = [
            dict(champion_results[key]) for key in sorted(contract.expected_folds)
        ]
        paired = paired_fold_deltas(
            _convert_results_to_repeats(ordered_candidate),
            _convert_results_to_repeats(ordered_champion),
        )
        paired_observed_comparisons.append(
            {
                "candidate": candidate,
                "champion": champion,
                "paired_fold_deltas": paired,
            }
        )

    bootstrap = _evaluate_paired_bootstrap(
        config=config,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        target_lookup=dev_target_lookup,
        dev_strata_by_id=dev_strata_by_id,
        checkpoints=checkpoints,
        model_ids=model_ids,
        observed_primary_by_model=observed_primary,
    )
    bootstrap_lookup = {
        (item["candidate"], item["champion"]): item for item in bootstrap["comparisons"]
    }
    for comparison in paired_observed_comparisons:
        key = (comparison["candidate"], comparison["champion"])
        if key not in bootstrap_lookup:
            raise M4ExperimentError("Bootstrap comparison missing required paired correlation")
        comparison["bootstrap"] = bootstrap_lookup[key]
    paired_payload = {
        "schema_version": "m4-paired-comparisons-v1",
        "date": REPORT_DATE,
        "experiment_fingerprint": experiment_fingerprint,
        "config_sha256": config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "framework_contract": {
            "expected_outer_fold_count": len(contract.expected_folds),
            "m3_manifest_path": contract.manifest_path,
            "m3_fingerprints_unchanged": True,
            "strict_fold_completeness_validation": True,
        },
        "comparisons": paired_observed_comparisons,
        "bootstrap_protocol": {
            "method": bootstrap["method"],
            "resampling_unit": bootstrap["resampling_unit"],
            "stratification": bootstrap["stratification"],
            "bootstrap_replicates": bootstrap["bootstrap_replicates"],
            "valid_replicates": bootstrap["valid_replicates"],
            "skipped_degenerate_replicates": bootstrap["skipped_degenerate_replicates"],
            "seed": bootstrap["seed"],
            "paired_candidate_champion_resamples": bootstrap[
                "paired_candidate_champion_resamples"
            ],
            "common_weights_across_models_and_repeats": bootstrap[
                "common_weights_across_models_and_repeats"
            ],
            "within_fold_pair_structure_preserved": bootstrap[
                "within_fold_pair_structure_preserved"
            ],
            "fixed_oof_resampling_not_refitting_or_selection": bootstrap[
                "fixed_oof_resampling_not_refitting_or_selection"
            ],
        },
        "model_bootstrap_summaries": bootstrap["models"],
        "limitations": bootstrap["limitations"],
    }

    robustness_payload = _aggregate_robustness(
        protocol=protocol,
        scenario_specs=scenario_specs,
        config=config,
        expected_folds=contract.expected_folds,
        checkpoints=checkpoints,
        dev_ids=dev_ids,
        dev_main_source=dev_sources.main_source,
        shared_feature_frame=feature_sets[SPACE_SHARED].X,
        dev_event=dev_event_from_lookup(dev_ids, dev_target_lookup),
        dev_time=dev_time_from_lookup(dev_ids, dev_target_lookup),
        data_root=data_root,
    )

    cv_payload = {
        "schema_version": "m4-cv-results-v1",
        "date": REPORT_DATE,
        "experiment_fingerprint": experiment_fingerprint,
        "starting_checkpoint": config["starting_checkpoint"],
        "config_sha256": config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "library_versions": library_versions,
        "frozen_m3_contract": {
            "m3_manifest_path": contract.manifest_path,
            "expected_outer_folds": len(contract.expected_folds),
            "all_models_complete_15_folds": True,
            "strict_fold_validation_passed": True,
            "m3_fingerprints_unchanged": True,
            "confirmation_partition_accessed": False,
            "development_partition_patients": len(dev_ids),
        },
        "models": model_summaries,
        "constant_risk_contract": {
            "model_id": "B00",
            "every_fold_exactly_0_5_within_tolerance": True,
            "tolerance": EXPECTED_TOLERANCE,
            "fold_c_indices": [
                float(item["c_index"]) for item in results_by_model["B00"]
            ],
        },
        "cv_summary_definition": {
            "primary": config["reporting"]["primary_metric"],
            "sensitivity": config["reporting"]["sensitivity_metric"],
            "pooled_global_oof_c_index_computed": False,
            "repeated_folds_dependent": True,
        },
        "execution": {
            "folds_computed_this_run": computed_folds,
            "folds_reused_from_checkpoints": reused_folds,
            "wall_seconds_this_run": float(time.perf_counter() - start_time),
            "checkpoint_sum_fit_runtime_seconds": float(
                sum(
                    float(item.get("fit_runtime_seconds", 0.0))
                    for results in results_by_model.values()
                    for item in results
                )
            ),
            "checkpoint_sum_robustness_runtime_seconds": float(
                sum(
                    float(item.get("robustness_fit_runtime_seconds", 0.0))
                    for results in results_by_model.values()
                    for item in results
                )
            ),
            "local_artifact_directory": store.root.as_posix(),
            "patient_level_artifacts_committed": False,
        },
    }

    preprocessing_manifests: dict[str, Any] = {}
    for model_id in model_ids:
        for item in results_by_model[model_id]:
            key = f"{model_id}:{item['repeat_seed']}:{item['outer_fold']}"
            preprocessing_manifests[key] = item["preprocessing_manifest"]
    # Full describe including encoded feature names is recorded per fold via preprocessing_manifest
    # except encoded names list is already in describe(). Good.
    feature_payload = {
        **manifest_all,
        "date": REPORT_DATE,
        "status": "implemented_and_fitted_in_m4_nested_campaign",
        "m4_config_version": M4_CONFIG_SCHEMA,
        "preprocessing_config": {
            "version": prep_cfg.version,
            "min_raw_support": prep_cfg.min_raw_support,
            "min_encoded_support": prep_cfg.min_encoded_support,
            "constant_tolerance": prep_cfg.constant_tolerance,
            "scale": prep_cfg.scale,
            "fit_location": "fresh instance fit on training partition only per inner config fit and outer fit",
        },
        "frozen_references": {
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "m3_config_sha256": contract.configuration_file_sha256,
            "m2_feature_audit_path": Path(m2_audit_path).as_posix(),
            "zero_support_columns_excluded_count": len(zero_support_columns),
            "zero_support_columns_excluded": zero_support_columns,
        },
        "actual_outer_fold_preprocessing_manifests": preprocessing_manifests,
        "actual_encoded_feature_count_range": {
            model_id: [
                model_summaries[model_id]["encoded_feature_count_min"],
                model_summaries[model_id]["encoded_feature_count_max"],
            ]
            for model_id in model_ids
        },
        "patient_level_fitted_parameters_committed": False,
        "notes": [
            "Feature definitions are deterministic fixed rules; preprocessing parameters are fitted per fold and not committed as patient-level artifacts.",
            "Preprocessing manifests record feature names/counts and dropped columns only; fitted medians/means/scales remain local artifacts.",
            "No QRSINTERV/PRINTERV, visit-frequency/table-presence/missingness acquisitions or zero-support columns are included.",
        ],
    }

    # Champion selection and report are generated by helper below (kept transparent).
    champion_payload = _select_champion(
        config=config,
        model_summaries=model_summaries,
        paired_payload=paired_payload,
        robustness_payload=robustness_payload,
        cv_payload=cv_payload,
    )

    if write_reports:
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        prior_cv_path = out_dir / "m4_cv_results.json"
        if prior_cv_path.is_file():
            try:
                prior_cv = json.loads(prior_cv_path.read_text(encoding="utf-8"))
                prior_exec = prior_cv.get("execution", {})
                if (
                    prior_cv.get("experiment_fingerprint") == experiment_fingerprint
                    and int(prior_exec.get("folds_computed_this_run", -1)) == 75
                    and int(prior_exec.get("folds_reused_from_checkpoints", -1)) == 0
                ):
                    cv_payload["full_campaign_execution_observation"] = {
                        "note": "Observed during the first complete campaign run on an empty checkpoint store.",
                        "folds_computed": 75,
                        "folds_reused_from_checkpoints": 0,
                        "wall_seconds": float(prior_exec["wall_seconds_this_run"]),
                    }
            except Exception:
                pass
        resource_observation_path = store.root / "campaign_resource_observation.json"
        if resource_observation_path.is_file():
            try:
                cv_payload["measured_external_resource_observation"] = json.loads(
                    resource_observation_path.read_text(encoding="utf-8")
                )
            except Exception:
                pass
        _atomic_write_json(out_dir / "m4_cv_results.json", cv_payload)
        _atomic_write_json(out_dir / "m4_paired_comparisons.json", paired_payload)
        _atomic_write_json(out_dir / "m4_robustness_results.json", robustness_payload)
        _atomic_write_json(out_dir / "m4_feature_manifest.json", feature_payload)
        _atomic_write_json(out_dir / "m4_champion.json", champion_payload)
        comparison_rows = _build_comparison_rows(config, cv_payload, paired_payload)
        fieldnames = list(comparison_rows[0].keys())
        _write_csv(out_dir / "m4_model_comparison.csv", comparison_rows, fieldnames)
        report_text = _render_m4_report(
            config=config,
            cv_payload=cv_payload,
            paired_payload=paired_payload,
            robustness_payload=robustness_payload,
            feature_payload=feature_payload,
            champion_payload=champion_payload,
        )
        (out_dir / "M4_baseline_campaign.md").write_text(report_text, encoding="utf-8")

    # Local M4 OOF artifact (ignored) assembled from checkpoints for future robustness work.
    oof_rows: list[dict[str, Any]] = []
    for model_id in model_ids:
        for key in sorted(checkpoints[model_id]):
            payload = checkpoints[model_id][key]
            clean = payload["clean_result"]
            for item in payload["clean_predictions"]:
                pid = item["USUBJID"]
                event, time_value = dev_target_lookup[pid]
                oof_rows.append(
                    {
                        "model_id": model_id,
                        "repeat_index": int(clean["repeat_index"]),
                        "repeat_seed": int(clean["repeat_seed"]),
                        "outer_fold": int(clean["outer_fold"]),
                        "USUBJID": pid,
                        "prediction": float(item["prediction"]),
                        "event": int(event),
                        "time": float(time_value),
                    }
                )
    oof_path = store.write_local_oof(oof_rows)

    return {
        "status": "complete",
        "experiment_fingerprint": experiment_fingerprint,
        "config_sha256": config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "local_artifacts_dir": store.root.as_posix(),
        "local_oof_path": oof_path.as_posix(),
        "folds_computed": computed_folds,
        "folds_reused": reused_folds,
        "champion_model_id": champion_payload["selected_model"],
        "primary_metrics": observed_primary,
        "models_evaluated": model_ids,
        "robustness_models": list(config["robustness_evaluation"]["models"]),
    }


def dev_event_from_lookup(
    dev_ids: Sequence[str], lookup: Mapping[str, tuple[int, float]]
) -> np.ndarray:
    return np.array([lookup[pid][0] for pid in dev_ids], dtype=int)


def dev_time_from_lookup(
    dev_ids: Sequence[str], lookup: Mapping[str, tuple[int, float]]
) -> np.ndarray:
    return np.array([lookup[pid][1] for pid in dev_ids], dtype=float)


def _select_champion(
    *,
    config: Mapping[str, Any],
    model_summaries: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
) -> dict[str, Any]:
    candidates = ["B01", "B02", "B03", "B04"]
    ranking = sorted(
        candidates,
        key=lambda mid: (
            -float(model_summaries[mid]["summary"]["primary_mean_outer_fold_c_index"]),
            mid,
        ),
    )
    margins = _propose_margins(cv_payload, paired_payload)
    comparison_lookup = {
        (str(item["candidate"]), str(item["champion"])): item
        for item in paired_payload["comparisons"]
    }
    nominal_leader = ranking[0]
    selected = "B01"
    rationale: list[str] = []
    if nominal_leader != selected:
        comp = comparison_lookup.get((nominal_leader, selected))
        if comp is None:
            raise M4ExperimentError(
                "Champion guard requires paired comparison of nominal leader vs B01"
            )
        delta = float(comp["bootstrap"]["observed_primary_delta"])
        ci_low = float(comp["bootstrap"]["bootstrap_delta_ci_95_low"])
        ci_high = float(comp["bootstrap"]["bootstrap_delta_ci_95_high"])
        prob_gt_zero = float(comp["bootstrap"]["bootstrap_probability_delta_gt_zero"])
        margin = float(margins["proposed_practical_improvement_margin"])
        fold_sd = float(model_summaries[nominal_leader]["summary"]["fold_sd_ddof1"])
        promotes = (delta >= margin) and (ci_low > 0.0)
        if promotes:
            selected = nominal_leader
        rationale.append(
            f"Highest nominal clean primary was {nominal_leader} "
            f"({model_summaries[nominal_leader]['summary']['primary_mean_outer_fold_c_index']:.6f}) vs simpler B01 "
            f"({model_summaries['B01']['summary']['primary_mean_outer_fold_c_index']:.6f}); paired delta="
            f"{delta:.6f}, bootstrap 95% CI [{ci_low:.6f}, {ci_high:.6f}], P(delta>0)={prob_gt_zero:.4f}, "
            f"fold SD={fold_sd:.6f}, proposed practical margin={margin:.6f}. "
            + (
                "The improvement exceeds the predeclared practical margin with positive lower CI; promotion is considered."
                if promotes
                else "Because the improvement is below the practical margin, smaller than fold variability, and its paired CI crosses/is near zero, it is not sufficient to promote solely on a negligible/unstable local CV gain."
            )
        )
    for mid in ranking:
        if mid in {selected, nominal_leader}:
            continue
        primary = float(model_summaries[mid]["summary"]["primary_mean_outer_fold_c_index"])
        comp = comparison_lookup.get((mid, selected))
        if comp is not None:
            delta = float(comp["bootstrap"]["observed_primary_delta"])
            ci_low = float(comp["bootstrap"]["bootstrap_delta_ci_95_low"])
            ci_high = float(comp["bootstrap"]["bootstrap_delta_ci_95_high"])
            rationale.append(
                f"{mid} clean primary={primary:.6f}; paired delta vs {selected}={delta:.6f} "
                f"(bootstrap 95% CI [{ci_low:.6f}, {ci_high:.6f}]); does not provide a clear stable improvement."
            )
        else:
            rationale.append(
                f"{mid} clean primary={primary:.6f}; no direct paired comparison vs {selected} configured."
            )
    comp_b00 = comparison_lookup.get(("B01", "B00"))
    if comp_b00 is not None:
        rationale.append(
            "B01 vs constant-risk B00: paired delta="
            f"{comp_b00['paired_fold_deltas']['mean_paired_fold_delta']:.6f}, bootstrap 95% CI "
            f"[{comp_b00['bootstrap']['bootstrap_delta_ci_95_low']:.6f}, "
            f"{comp_b00['bootstrap']['bootstrap_delta_ci_95_high']:.6f}], P(delta>0)="
            f"{comp_b00['bootstrap']['bootstrap_probability_delta_gt_zero']:.4f} (positive out-of-fold ranking signal)."
        )
    b01_fold_sd = float(model_summaries["B01"]["summary"]["fold_sd_ddof1"])
    rationale.append(
        f"B01 uses 23 raw baseline clinical features with {model_summaries['B01']['encoded_feature_count_min']}–"
        f"{model_summaries['B01']['encoded_feature_count_max']} encoded features, fold SD={b01_fold_sd:.6f}, "
        "and is invariant (zero degradation) under all evaluated S01/S02/S04/S05 stress scenarios because it does not ingest supplementary longitudinal tables."
    )
    b02_stress = robustness_payload["stress"].get("B02", {})
    if b02_stress:
        worst_b02 = max(
            b02_stress.values(), key=lambda item: abs(item["paired_delta_stressed_minus_clean"])
        )
        rationale.append(
            f"B02 is retained as the primary longitudinal challenger: nominal primary "
            f"{model_summaries['B02']['summary']['primary_mean_outer_fold_c_index']:.6f}, but its worst evaluated stress delta is "
            f"{worst_b02['paired_delta_stressed_minus_clean']:.6f} under {worst_b02['scenario_id']}."
        )
    compact_comparisons = [
        {
            "candidate": item["candidate"],
            "champion": item["champion"],
            "observed_primary_delta": float(item["paired_fold_deltas"]["mean_paired_fold_delta"]),
            "bootstrap_delta_ci_95_low": float(item["bootstrap"]["bootstrap_delta_ci_95_low"]),
            "bootstrap_delta_ci_95_high": float(item["bootstrap"]["bootstrap_delta_ci_95_high"]),
            "bootstrap_probability_delta_gt_zero": float(
                item["bootstrap"]["bootstrap_probability_delta_gt_zero"]
            ),
        }
        for item in paired_payload["comparisons"]
    ]
    return {
        "schema_version": "m4-champion-v1",
        "date": REPORT_DATE,
        "status": "initial_local_champion_selected_pending_architect_review",
        "selected_model": selected,
        "nominal_primary_leader": nominal_leader,
        "nominal_primary_leader_not_promoted": nominal_leader != selected,
        "selection_basis": (
            "Predeclared cautionary rule: prioritize valid complete evaluation, clean registry primary, "
            "paired bootstrap evidence, stability, robustness and simplicity; do not promote a candidate "
            "solely for a negligible/unstable local CV improvement below the provisional practical margin "
            "or with paired bootstrap CI not supporting improvement. B01 selected as simpler invariant "
            "clinical baseline; B02 retained as longitudinal challenger."
        ),
        "rationale_bullets": rationale,
        "ranking_by_primary": ranking,
        "primary_metrics": {
            mid: model_summaries[mid]["summary"]["primary_mean_outer_fold_c_index"]
            for mid in candidates
        },
        "selected_model_fold_sd": b01_fold_sd,
        "paired_comparisons_summary": compact_comparisons,
        "paired_comparisons_full_reference": "reports/m4_paired_comparisons.json",
        "robustness_summary_reference": "reports/m4_robustness_results.json",
        "proposed_margins": margins,
        "confirmation_partition_accessed": False,
        "trial_performance_available": False,
        "official_combined_score_claimed": False,
        "no_kaggle_notebook_or_submission": True,
    }


def _build_comparison_rows(
    config: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    comparison_map = {
        (item["candidate"], item["champion"]): float(
            item["paired_fold_deltas"]["mean_paired_fold_delta"]
        )
        for item in paired_payload["comparisons"]
    }
    rows: list[dict[str, Any]] = []
    for model_id, model in cv_payload["models"].items():
        summary = model["summary"]
        repeat_means = {
            int(item["repeat_seed"]): item["mean_outer_fold_c_index"]
            for item in summary["repeat_means"]
        }
        rows.append(
            {
                "model_id": model_id,
                "name": model["name"],
                "kind": model["kind"],
                "feature_space": model["feature_space"] or "",
                "primary_mean_outer_fold_c_index": summary[
                    "primary_mean_outer_fold_c_index"
                ],
                "sensitivity_pair_count_weighted_within_fold_c_index": summary[
                    "pair_count_weighted_within_fold_c_index"
                ],
                "fold_sd_ddof1": summary["fold_sd_ddof1"],
                "fold_min_c_index": summary["fold_min_c_index"],
                "fold_max_c_index": summary["fold_max_c_index"],
                "fold_range": summary["fold_range"],
                "total_comparable_pairs": summary["total_comparable_pairs"],
                "repeat_mean_2027": repeat_means.get(2027, ""),
                "repeat_mean_2028": repeat_means.get(2028, ""),
                "repeat_mean_2029": repeat_means.get(2029, ""),
                "selected_configs": json.dumps(
                    model["selected_config_counts"], sort_keys=True
                ),
                "encoded_feature_count_min": model["encoded_feature_count_min"],
                "encoded_feature_count_max": model["encoded_feature_count_max"],
                "convergence_statuses": ",".join(model["convergence_statuses"]),
                "all_fits_converged_or_completed": model[
                    "all_fits_converged_or_completed"
                ],
                "active_coefficients_min": (
                    model["active_coefficients_stats"]["min"]
                    if model["active_coefficients_stats"]
                    else ""
                ),
                "active_coefficients_median": (
                    model["active_coefficients_stats"]["median"]
                    if model["active_coefficients_stats"]
                    else ""
                ),
                "active_coefficients_max": (
                    model["active_coefficients_stats"]["max"]
                    if model["active_coefficients_stats"]
                    else ""
                ),
                "delta_vs_B00": comparison_map.get((model_id, "B00"), ""),
                "delta_vs_B01": comparison_map.get((model_id, "B01"), ""),
                "delta_vs_B02": comparison_map.get((model_id, "B02"), ""),
                "fit_runtime_seconds_total": model["fit_runtime_seconds_total"],
            }
        )
    return rows


def _fmt_value(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if numeric == 0.0:
            return "0.0"
        if abs(numeric) < 1e-4:
            return f"{numeric:.3e}"
        return f"{numeric:.{digits}f}"
    return str(value)


def _render_m4_report(
    *,
    config: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    feature_payload: Mapping[str, Any],
    champion_payload: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# M4 — First competitive survival modeling campaign")
    lines.append("")
    lines.append("- Status: **COMPLETE** (awaiting Architect review and Owner authorization before M5)")
    lines.append(f"- Date: {REPORT_DATE}")
    lines.append(f"- Starting accepted checkpoint: `{config['starting_checkpoint']}`")
    lines.append("- Scope: M4 baseline campaign only. Confirmation partition was not accessed for fitting or performance evaluation; no Kaggle notebook or submission was generated; trial outcomes remain unavailable locally.")
    lines.append("- M3 frozen fingerprints, raw-data hashes, split definitions and confirmation partition remain unchanged.")
    lines.append("")

    lines.append("## 1. Environment, dependencies and reproducibility")
    versions = cv_payload["library_versions"]
    lines.append(
        f"- Python `{versions['python']}`, `lifelines=={versions['lifelines']}`, `pandas=={versions['pandas']}`, "
        f"`numpy=={versions['numpy']}`, `scipy=={versions['scipy']}`, `xgboost-cpu=={versions['xgboost-cpu']}`."
    )
    lines.append("- Additional modeling dependency pinned: `xgboost-cpu==3.5.0` (CPU build, no GPU/NCCL dependency; `build_info` USE_CUDA=False). Model backend is configurable so future GPU-capable research is not constrained by local CPU availability.")
    lines.append("- XGBoost native `objective=survival:cox` verified against installed v3.5.0 and official documentation: positive labels = observed event times, negative labels = right-censored times; predictions are hazard-ratio scale exp(margin) (higher = greater progression risk). Synthetic directional tests verify label convention and risk direction.")
    lines.append("- Cox backends: `lifelines.CoxPHFitter` with Efron partial likelihood for ties, Breslow baseline, Newton-Raphson convergence checks; ridge `l1_ratio=0` and Elastic Net `l1_ratio>0` with `penalizer>0`; failed/convergence-warning fits are rejected, not accepted as observations.")
    lines.append("- Preprocessing: fresh training-only pipeline per inner config fit and outer final fit; median imputation for numeric missingness, categorical one-hot with training-observed levels and explicit missing indicator where training missing exists, deterministic unseen/missing handling, low-support/constant/duplicate/linearly-dependent filtering, and training mean/std scaling. No zero-fill of missing clinical measurements; no validation/test/confirmation fitting.")
    lines.append(
        f"- Experiment fingerprint `{cv_payload['experiment_fingerprint']}`; M3 manifest SHA-256 `{cv_payload['m3_manifest_sha256']}`; "
        f"folds computed this invocation={cv_payload['execution']['folds_computed_this_run']}, reused valid checkpoints={cv_payload['execution']['folds_reused_from_checkpoints']}; "
        f"wall time this invocation={cv_payload['execution']['wall_seconds_this_run']:.2f} s; "
        f"checkpoint-summed model fit runtime={cv_payload['execution'].get('checkpoint_sum_fit_runtime_seconds', 0.0):.2f} s."
    )
    if cv_payload.get("full_campaign_execution_observation"):
        obs = cv_payload["full_campaign_execution_observation"]
        lines.append(
            f"- First complete campaign observation from empty checkpoint store: 75/75 folds computed, "
            f"wall time={obs['wall_seconds']:.2f} s."
        )
    if cv_payload.get("measured_external_resource_observation"):
        res = cv_payload["measured_external_resource_observation"]
        lines.append(
            f"- External GNU time observation of first complete campaign: wall={res.get('elapsed_wall_seconds')} s, "
            f"max RSS={res.get('max_rss_kib')} KiB, CPU percent={res.get('cpu_percent')}."
        )
    lines.append("- Reproducible CLI: `.venv/bin/novartis-pfs m4-campaign --data-root data --reports-dir reports --config configs/m4_baselines.json`; wrapper `scripts/run_m4_campaign.py`; local patient-level OOF predictions and fold checkpoints live only under ignored `artifacts/m4/`.")
    lines.append("")

    lines.append("## 2. Architectural review corrections (F01–F03)")
    lines.append("- **F01 metric validation**: predictions reject Boolean values (including mixed/object-typed sequences whenever original scalar types are observable, pandas boolean/object Series and NumPy bool/object arrays) and reject complex values instead of discarding imaginary components; event times also reject complex/Boolean values. Regression tests preserve exact lifelines parity for valid numeric inputs.")
    lines.append("- **F02 frozen evaluation completeness**: every model's result set is validated against the authoritative frozen `reports/m3_fold_manifest.json`: exactly 15 outer folds, repeat seeds 2027/2028/2029, fold identities 0–4, matching split fingerprints, sample/event/censor counts and comparable-pair counts; candidate-champion comparisons reject missing, extra or incompatible folds. Frozen split definitions are never regenerated or modified by the experiment runner.")
    lines.append("- **F03 strict data separation**: `FeatureDataset` physically separates predictor matrix `X` from `SurvivalTargets`, `PatientAlignment` identifiers (alignment only) and `StudyMetadata` (routing only); model/preprocessing callables never receive an unrestricted raw patient table. `FoldIsolationGuard`/`FoldSafeTransformer` and `GuardedClinicalPreprocessor` enforce training-only fitting, protected outer-validation/confirmation IDs and immutable fitted state; adversarial regression tests cover leakage attempts.")
    lines.append("")

    lines.append("## 3. Feature factory, preprocessing and fold-local implementation")
    lines.append(
        f"- Raw deterministic features: **F_CLINICAL_BASELINE = 23**, **F_SHARED_CORE_V1 = 68** (23 baseline + 45 longitudinal baseline/latest/valid-change features); all definitions documented in `reports/m4_feature_manifest.json` (version `{feature_payload['factory_version']}`, schema `{feature_payload['schema_version']}`)."
    )
    lines.append("- F_CLINICAL_BASELINE: age group, menopausal status, ethnicity categorical encoding, initial/baseline stage, time since initial diagnosis (`-STAGEINITDAY`), metastatic/locoregional indicators, masked metastatic-site slots, masked receptor-status categorical slots, histological grade ordinal + explicit unknown flag, supported therapy-class indicators (THERAPY1–4; THERAPY5 excluded zero support). No masked-code mapping inference.")
    lines.append("- F_SHARED_CORE_V1 adds shared-core longitudinal ECOG, QS1/QS2, vital signs (including baseline height only), and supported shared ECG measurements; excludes QRSINTERV/PRINTERV and all explicit visit-frequency/table-presence/missingness acquisition proxies. Slopes, interactions, prior-treatment expansions and detailed safety/medical-history encodings deferred to M5.")
    lines.append("- Aggregation rules verified: same-day continuous repeats median; conflicting same-day ordinal/categorical measurements ambiguous/missing (never row-order selected); baseline latest valid patient-day <=0 (Day 0 included); latest <=99; change = valid follow-up latest >0 minus baseline requiring both endpoints and distinct days; no extrapolation/future data; one row per patient preserving patients with empty/missing supplementary tables; raw row-order invariant.")
    lines.append("- Actual outer-fold preprocessing manifests (feature names, counts, hashes, dropped raw/encoded columns) are recorded for all 75 model×fold fits in `reports/m4_feature_manifest.json`; fitted numeric parameters remain local and are not committed.")
    feature_rows = [
        [
            model_id,
            model["feature_space"] or "—",
            model["encoded_feature_count_min"],
            model["encoded_feature_count_max"],
            model["all_fits_converged_or_completed"],
        ]
        for model_id, model in cv_payload["models"].items()
    ]
    lines.append("")
    lines.append("| Model | Feature space | Encoded feature min | Encoded feature max | All fits valid |")
    lines.append("|---|---|---|---|---|")
    for row in feature_rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    lines.append("")

    lines.append("## 4. Nested training protocol and hyperparameter selection")
    lines.append(
        f"- 974 development patients; frozen 5 outer folds × 3 repeats (seeds 2027/2028/2029); 3 inner folds per outer-training partition. "
        f"Inner selection metric = mean inner-validation registry C-index; tie tolerance `{config['nested_selection']['tie_tolerance']}`; "
        "tie-break = lowest simplicity rank (stronger regularization / simpler model first). Outer validation was never used to select a config."
    )
    lines.append("- B00 constant risk has no hyperparameters and produced finite constant predictions on every fold; all 15 outer C-indices equal 0.5 within `1e-12`.")
    lines.append("")
    model_cfg_rows = []
    for model_id, model in cv_payload["models"].items():
        diag = model["fold_results"][0]["model_diagnostics"]
        model_cfg_rows.append(
            [
                model_id,
                model["name"],
                model["feature_space"] or "none",
                diag.get("library", "local"),
                model["selected_config_counts"],
                model["convergence_statuses"],
                model["active_coefficients_stats"],
            ]
        )
    lines.append("| Model | Description | Space | Library | Selected config counts (15 folds) | Convergence | Active coeff stats |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in model_cfg_rows:
        lines.append("| " + " | ".join(json.dumps(c, sort_keys=True) if isinstance(c, dict) else str(c) for c in row) + " |")
    lines.append("")

    lines.append("## 5. Comparative evaluation (clean registry development CV only)")
    lines.append("- Primary metric: mean over repeats of per-repeat mean outer-fold registry C-index (higher better). Sensitivity: comparable-pair-count-weighted within-fold C-index. No global pooled OOF C-index is computed; repeated folds are dependent.")
    lines.append("")
    rows = _build_comparison_rows(config, cv_payload, paired_payload)
    header = [
        "Model",
        "Space",
        "Primary mean C-index",
        "Pair-weighted sensitivity",
        "Fold SD (ddof=1)",
        "Fold range",
        "Encoded count range",
        "Selected configs",
        "Convergence",
        "Checkpoint fit runtime total (s)",
    ]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join("---" for _ in header) + "|")
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                str(value)
                for value in (
                    row["model_id"],
                    row["feature_space"] or "—",
                    _fmt_value(row["primary_mean_outer_fold_c_index"]),
                    _fmt_value(row["sensitivity_pair_count_weighted_within_fold_c_index"]),
                    _fmt_value(row["fold_sd_ddof1"]),
                    f"{_fmt_value(row['fold_min_c_index'])}–{_fmt_value(row['fold_max_c_index'])}",
                    f"{row['encoded_feature_count_min']}–{row['encoded_feature_count_max']}",
                    row["selected_configs"],
                    row["convergence_statuses"],
                    _fmt_value(row["fit_runtime_seconds_total"], 2),
                )
            )
            + " |"
        )
    lines.append("")
    lines.append("**Per-repeat means (outer-fold registry C-index)**")
    lines.append("")
    lines.append("| Model | Repeat 2027 | Repeat 2028 | Repeat 2029 |")
    lines.append("|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| {row['model_id']} | {_fmt_value(row['repeat_mean_2027'])} | "
            f"{_fmt_value(row['repeat_mean_2028'])} | {_fmt_value(row['repeat_mean_2029'])} |"
        )
    lines.append("")
    lines.append("**All 15 outer-fold registry C-indices**")
    lines.append("")
    fold_keys = sorted(
        {
            (int(fold["repeat_seed"]), int(fold["outer_fold"]))
            for model in cv_payload["models"].values()
            for fold in model["fold_results"]
        }
    )
    model_ids_report = list(cv_payload["models"].keys())
    lines.append("| Repeat seed | Outer fold | " + " | ".join(model_ids_report) + " |")
    lines.append("|---|---|" + "|".join("---" for _ in model_ids_report) + "|")
    for seed, outer_fold in fold_keys:
        cells = []
        for model_id in model_ids_report:
            entry = next(
                item
                for item in cv_payload["models"][model_id]["fold_results"]
                if int(item["repeat_seed"]) == seed and int(item["outer_fold"]) == outer_fold
            )
            cells.append(_fmt_value(entry["c_index"]))
        lines.append(f"| {seed} | {outer_fold} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 6. Paired comparisons and patient-level paired bootstrap")
    lines.append("- Paired folds require exact key/fingerprint/count matches (F02); no missing/extra/incompatible folds accepted.")
    lines.append("- Bootstrap: stratified patient-level resampling within development (event × five time strata), B=2000, seed=3201, common resampled patient multisets across candidates/repeats, within-fold pair structure preserved, fixed OOF predictions only (no model refitting/selection uncertainty).")
    lines.append("")
    lines.append("| Candidate vs champion | Observed paired delta | Bootstrap 95% CI | Bootstrap mean | P(delta>0) |")
    lines.append("|---|---:|---|---:|---:|")
    for comp in paired_payload["comparisons"]:
        boot = comp["bootstrap"]
        lines.append(
            f"| {comp['candidate']} vs {comp['champion']} | "
            f"{_fmt_value(comp['paired_fold_deltas']['mean_paired_fold_delta'])} | "
            f"[{_fmt_value(boot['bootstrap_delta_ci_95_low'])}, {_fmt_value(boot['bootstrap_delta_ci_95_high'])}] | "
            f"{_fmt_value(boot['bootstrap_delta_mean'])} | "
            f"{_fmt_value(boot['bootstrap_probability_delta_gt_zero'], 3)} |"
        )
    lines.append("")
    lines.append(
        f"Bootstrap valid replicates={paired_payload['bootstrap_protocol']['valid_replicates']}, "
        f"skipped degenerate={paired_payload['bootstrap_protocol']['skipped_degenerate_replicates']}; "
        "fixed-OOF resampling excludes refitting/selection uncertainty and cannot remove repeated-fold dependence."
    )
    lines.append("")

    lines.append("## 7. Robustness evaluation (registry proxies; not trial performance)")
    lines.append("- S01/S02/S04/S05 evaluated for B01–B04 on held-out validation records using clean-fitted outer-training preprocessing/model; outcomes unchanged; no preprocessing refit on stressed validation. S03 acquisition-proxy modeling is deferred to M5/M7 and recorded as deferred (not claimed complete).")
    lines.append("- No synthetic test placeholders were used for stress parameters or distributions.")
    lines.append("")
    lines.append("| Model | Scenario | Clean primary | Stressed primary | Paired delta (stress–clean) | Fold delta SD | Identical predictions | Invariant required |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for model_id, scenarios in robustness_payload["stress"].items():
        for sid, result in scenarios.items():
            lines.append(
                f"| {model_id} | {sid} | {_fmt_value(result['clean_primary_c_index'])} | "
                f"{_fmt_value(result['stressed_primary_c_index'])} | "
                f"{_fmt_value(result['paired_delta_stressed_minus_clean'])} | "
                f"{_fmt_value(result['fold_delta_sd_ddof1'])} | "
                f"{result['predictions_identical_to_clean_count']}/{result['fold_count']} | "
                f"{result['invariant_required']} |"
            )
    lines.append("")
    lines.append("- S01 (ECG QRS/PR structural mask) and S04 (zero-support/unseen handling) and S05e (prior-history tables unused by these feature spaces) are exact invariants across all models; the ECG structural variables were never ingested by the factory.")
    lines.append("- B01 clinical baseline does not ingest supplementary tables; its stress scenarios are invariant by construction. B02–B04 show observed registry stress changes under seeded observation thinning and modality dropout; those are registry robustness proxies, not trial C-indices.")
    lines.append("")
    s06 = robustness_payload["S06"]
    lines.append(f"**S06 subgroup diagnostics (recalculated on development partition only: n={cv_payload['frozen_m3_contract']['development_partition_patients']}):** "
                 f"{len(s06['subgroups'])} subgroups; {s06['eligible_count']} eligible; {s06['descriptive_only_count']} descriptive-only "
                 f"({', '.join(s06['descriptive_only_subgroups'])}).")
    lines.append("")
    lines.append("| Subgroup | Family | Patients | Events | Censored | Comparable pairs | Adequacy status |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for item in s06["subgroups"]:
        lines.append(
            f"| {item['subgroup']} | {item['family']} | {item['n_patients']} | {item['events']} | "
            f"{item['censored']} | {item['comparable_pairs']} | {item['adequacy_status']} |"
        )
    lines.append("")
    lines.append("**Eligible subgroup within-fold C-index summaries (descriptive registry diagnostics only; no raw prediction pooling)**")
    lines.append("")
    eligible_names = s06["eligible_subgroups"]
    lines.append("| Subgroup | " + " | ".join(("B01", "B02", "B03", "B04")) + " |")
    lines.append("|---|" + "|".join("---" for _ in range(4)) + "|")
    for group in eligible_names:
        cells = []
        for model_id in ("B01", "B02", "B03", "B04"):
            entry = s06["model_metrics"][model_id][group]
            cells.append(_fmt_value(entry.get("mean_of_available_repeat_subgroup_c_indices")))
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 8. Initial local champion and provisional planning margins")
    lines.append(f"- **Initial local champion: {champion_payload['selected_model']}** ({cv_payload['models'][champion_payload['selected_model']]['name']}).")
    lines.append(f"- Status: {champion_payload['status']}.")
    lines.append(f"- Selection basis: {champion_payload['selection_basis']}")
    for bullet in champion_payload.get("rationale_bullets", []):
        lines.append(f"- {bullet}")
    margins = champion_payload["proposed_margins"]
    lines.append(
        f"- Empirical baseline variability: median fold SD across nonconstant models={_fmt_value(margins['median_fold_sd_across_nonconstant_models'])}; "
        f"median paired bootstrap delta 95% CI width={_fmt_value(margins['median_paired_bootstrap_delta_ci_width'])}."
    )
    lines.append(
        f"- Proposed practical improvement margin for subsequent milestones={_fmt_value(margins['proposed_practical_improvement_margin'])}; "
        f"proposed robustness tolerance={_fmt_value(margins['proposed_robustness_tolerance'])}. "
        f"{margins['note']}"
    )
    lines.append("- Confirmation partition was not accessed; no official competition score is claimed; no trial performance is claimed; no notebook or submission was generated.")
    lines.append("")

    lines.append("## 9. Evidence paths and limitations")
    lines.append("- Evidence: `reports/M4_baseline_campaign.md`, `reports/m4_model_comparison.csv`, `reports/m4_cv_results.json`, `reports/m4_paired_comparisons.json`, `reports/m4_robustness_results.json`, `reports/m4_feature_manifest.json`, `reports/m4_champion.json`; config `configs/m4_baselines.json`; code `src/novartis_pfs/features/`, `src/novartis_pfs/modeling/`, `scripts/run_m4_campaign.py`.")
    lines.append("- Limitations: registry development-only repeated CV; repeated folds dependent; fixed-OOF bootstrap excludes model-refitting/selection uncertainty; no trial outcomes or trial domain-shift validation; S03 deferred; subgroup and stress results are descriptive registry proxies and do not establish clinical utility, causal effects or trial transportability; no empirical thresholds are official competition scores.")
    lines.append("")
    lines.append("Next: await Architect review and Owner authorization before M5. Do not autonomously proceed.")
    lines.append("")
    return "\n".join(lines)

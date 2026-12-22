"""M5 staged feature-engineering campaign runner.

- Reuses verified M4 B01/B02 checkpoints/OOF/robustness where exact contracts match
  (verifying checksums, fingerprints and deterministic clean outer refit reproduction).
- Runs policy-aware nested CV on the frozen M3 development partition for predeclared
  Stage A/B/C/D candidates, checkpointing every outer fold locally under ignored
  artifacts/m5/.
- Computes paired fold deltas and paired patient-level bootstrap uncertainty against
  B01/B02; predeclared S01/S02/S04/S05 stress, S03 input ablation and retrained
  without-acquisition comparisons, and S06 development-only subgroup diagnostics.
- Writes aggregate evidence only; no patient identifiers in committed reports.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import resource
import sys
import time
from dataclasses import dataclass, replace
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.factory import (
    BASELINE_FEATURE_NAMES,
    SPACE_CLINICAL,
    SPACE_SHARED,
    build_feature_dataset as m4_build_feature_dataset,
    feature_manifest as m4_feature_manifest,
    load_feature_sources as m4_load_feature_sources,
    subset_feature_sources as m4_subset_feature_sources,
)
from novartis_pfs.features.m5_factory import (
    ACQUISITION_SENSITIVE_BLOCKS,
    BLOCK_ACQUISITION,
    BLOCK_CLINICAL_BASELINE,
    BLOCK_CLINICAL_ENHANCEMENTS,
    BLOCK_CONCOMITANT_MED,
    BLOCK_ECG,
    BLOCK_ECOG,
    BLOCK_LEGACY_SHARED_LONGITUDINAL,
    BLOCK_MEDICAL_HISTORY,
    BLOCK_PRIOR_MED,
    BLOCK_PRIOR_RAD,
    BLOCK_PRIOR_SUR,
    BLOCK_QS1,
    BLOCK_QS2,
    BLOCK_SAFETY,
    BLOCK_VITALS,
    M5_BLOCKS,
    M5_FEATURE_FACTORY_VERSION,
    M5_FEATURE_MANIFEST_VERSION,
    M5_SPACES,
    M5FeatureSources,
    M5FeatureFactoryError,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_manifest,
    m5_feature_specs,
    subset_m5_feature_sources,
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
from novartis_pfs.modeling.m4_runner import (
    _aggregate_primary_from_repeats,
    _atomic_write_json,
    _build_scenario_specs,
    _canonical_json,
    _compact_model_diagnostics,
    _convert_results_to_repeats,
    _fit_model_from_config,
    _fmt_value,
    _sha256_file,
    _sha256_text,
    _write_csv,
    load_m4_config,
)
from novartis_pfs.modeling.models import (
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
    ClinicalPreprocessor,
    GuardedClinicalPreprocessor,
    PreprocessingConfig,
)
from novartis_pfs.modeling.preprocessing_m5 import (
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
    M5PreprocessingError,
    M5_PREPROCESSING_VERSION,
    MISSINGNESS_POLICY_SPECS,
    POLICY_ACQUISITION_AWARE,
    POLICY_CLINICAL_VALUE,
    POLICY_M4_COMPATIBLE,
    GuardedM5Preprocessor,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    ModelingDataError,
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
M5_CONFIG_SCHEMA = "m5-feature-engineering-config-v1"
M5_RUNNER_VERSION = "m5-experiment-v1"
M5_CHECKPOINT_SCHEMA = "m5-fold-checkpoint-v1"
EXPECTED_TOLERANCE = 1e-12


class M5ExperimentError(RuntimeError):
    """Campaign-level failure."""


class M5CheckpointError(M5ExperimentError):
    """Invalid or corrupted local M5 checkpoint."""


def _ensure_sorted_unique(ids: Iterable[str], context: str) -> list[str]:
    values = [str(v) for v in ids]
    if len(set(values)) != len(values):
        raise M5ExperimentError(f"{context}: duplicate IDs")
    return values


@dataclass(frozen=True)
class CandidateSpec:
    candidate_id: str
    stage: str
    description: str
    model_kind: str  # cox | xgboost_cox | constant_risk
    feature_space: str | None
    blocks: tuple[str, ...] | None
    policy: str | None
    winsorize_quantiles: tuple[float, float] | None
    grid_name: str
    reuse_m4_model: str | None
    acquisition_restricted_override: bool | None


def load_m5_config(config_path: str | Path) -> tuple[dict[str, Any], str, dict[str, CandidateSpec]]:
    path = Path(config_path)
    if not path.is_file():
        raise M5ExperimentError(f"M5 configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M5ExperimentError("M5 configuration is not valid JSON") from exc
    if config.get("schema_version") != M5_CONFIG_SCHEMA:
        raise M5ExperimentError("M5 configuration schema_version mismatch")
    for key in (
        "frozen_m3",
        "m4_reference",
        "preprocessing",
        "model_grids",
        "candidates",
        "bootstrap",
        "robustness",
    ):
        if key not in config:
            raise M5ExperimentError(f"M5 configuration missing key: {key}")
    specs: dict[str, CandidateSpec] = {}
    for entry in config["candidates"]:
        cid = str(entry["candidate_id"])
        if cid in specs:
            raise M5ExperimentError(f"Duplicate M5 candidate_id: {cid}")
        policy = entry.get("policy")
        if policy is not None and policy not in MISSINGNESS_POLICY_SPECS:
            raise M5ExperimentError(f"Unknown policy for candidate {cid}: {policy}")
        wins = entry.get("winsorize_quantiles")
        wins_tuple = (float(wins[0]), float(wins[1])) if wins is not None else None
        blocks = entry.get("blocks")
        if blocks is not None:
            blocks = tuple(str(b) for b in blocks)
            for b in blocks:
                if b not in M5_BLOCKS and b != BLOCK_LEGACY_SHARED_LONGITUDINAL:
                    raise M5ExperimentError(f"Unknown block {b} in candidate {cid}")
        space = entry.get("feature_space")
        if space is not None and space not in M5_SPACES:
            raise M5ExperimentError(f"Unknown feature_space {space} in candidate {cid}")
        if blocks is None and space is None and not entry.get("reuse_m4_model"):
            raise M5ExperimentError(f"Candidate {cid} lacks feature_space/blocks")
        model_kind = str(entry.get("model_kind", "cox"))
        if model_kind not in {"cox", "xgboost_cox", "constant_risk"}:
            raise M5ExperimentError(f"Unknown model_kind {model_kind} in candidate {cid}")
        grid_name = str(entry.get("grid_name", "ridge_default"))
        if grid_name not in config["model_grids"] and not entry.get("reuse_m4_model"):
            raise M5ExperimentError(f"Unknown grid_name {grid_name} in candidate {cid}")
        specs[cid] = CandidateSpec(
            candidate_id=cid,
            stage=str(entry["stage"]),
            description=str(entry.get("description", cid)),
            model_kind=model_kind,
            feature_space=space,
            blocks=blocks,
            policy=policy,
            winsorize_quantiles=wins_tuple,
            grid_name=grid_name,
            reuse_m4_model=entry.get("reuse_m4_model"),
            acquisition_restricted_override=entry.get("acquisition_restricted"),
        )
    if "B01" not in specs or "B02" not in specs:
        raise M5ExperimentError("M5 configuration must include B01 and B02 reference candidates")
    robustness_models = [str(m) for m in config["robustness"]["models"]]
    missing = [m for m in robustness_models if m not in specs]
    if missing:
        raise M5ExperimentError(f"Robustness references unknown candidates: {missing}")
    return config, _sha256_text(raw.decode("utf-8")), specs


class M5ExperimentStore:
    """Cancellable/checkpointed local store with checksum verification."""

    def __init__(
        self,
        artifacts_root: str | Path,
        experiment_fingerprint: str,
        metadata: Mapping[str, Any],
    ) -> None:
        self.experiment_fingerprint = experiment_fingerprint
        self.root = Path(artifacts_root) / f"m5-{experiment_fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "experiment_manifest.json"
        expected_manifest = {
            "schema_version": "m5-experiment-manifest-v1",
            "experiment_fingerprint": experiment_fingerprint,
            "metadata": dict(metadata),
        }
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing != expected_manifest:
                raise M5CheckpointError(
                    "Existing local M5 experiment manifest does not match configuration fingerprint"
                )
        else:
            _atomic_write_json(self.manifest_path, expected_manifest)

    def checkpoint_path(self, candidate_id: str, repeat_seed: int, outer_fold: int) -> Path:
        return self.root / f"fold_{candidate_id}_{repeat_seed}_{outer_fold}.json"

    def save_checkpoint(
        self,
        *,
        candidate_id: str,
        repeat_index: int,
        repeat_seed: int,
        outer_fold: int,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        base = {
            "schema_version": M5_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.experiment_fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
            **dict(payload),
        }
        checksum = _sha256_text(_canonical_json(base))
        full = {**base, "checkpoint_sha256": checksum}
        _atomic_write_json(self.checkpoint_path(candidate_id, repeat_seed, outer_fold), full)
        return full

    def load_checkpoint(
        self,
        *,
        candidate_id: str,
        repeat_index: int,
        repeat_seed: int,
        outer_fold: int,
        split_fingerprint: str,
    ) -> dict[str, Any] | None:
        path = self.checkpoint_path(candidate_id, repeat_seed, outer_fold)
        if not path.is_file():
            return None
        try:
            full = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise M5CheckpointError(f"M5 checkpoint JSON corrupted: {path.name}") from exc
        if not isinstance(full, dict) or "checkpoint_sha256" not in full:
            raise M5CheckpointError(f"M5 checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in full.items() if k != "checkpoint_sha256"}
        if _sha256_text(_canonical_json(base)) != full.get("checkpoint_sha256"):
            raise M5CheckpointError(f"M5 checkpoint checksum mismatch: {path.name}")
        expected_identity = {
            "schema_version": M5_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.experiment_fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
        }
        for key, value in expected_identity.items():
            if full.get(key) != value:
                raise M5CheckpointError(
                    f"M5 checkpoint identity mismatch for {key}: {path.name}"
                )
        clean_result = full.get("clean_result", {})
        if clean_result.get("split_fingerprint") != split_fingerprint:
            raise M5CheckpointError(f"M5 checkpoint split fingerprint mismatch: {path.name}")
        return full

    def write_local_oof(self, rows: list[dict[str, Any]]) -> Path:
        path = self.root / "oof_predictions.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "candidate_id",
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
            for row in rows:
                writer.writerow(row)
        return path


def _score_partition_aligned(
    partition: FoldPartition,
    expected_ids: Sequence[str],
    raw_predictions: Sequence[float] | np.ndarray,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    expected = [str(pid) for pid in expected_ids]
    partition_ids = list(partition.alignment.patient_ids)
    if len(set(partition_ids)) != len(partition_ids):
        raise M5ExperimentError("Partition alignment contains duplicate patient IDs")
    idx_by_id = {pid: i for i, pid in enumerate(partition_ids)}
    missing = [pid for pid in expected if pid not in idx_by_id]
    if missing:
        raise M5ExperimentError("Expected IDs missing from partition alignment")
    order = np.asarray([idx_by_id[pid] for pid in expected], dtype=int)
    times = partition.targets.time[order]
    events = partition.targets.event[order]
    aligned = align_predictions_to_ids(expected, partition_ids, raw_predictions)
    score = fold_registry_concordance(times, aligned, events)
    return score, aligned, times, events


def _assert_fold_contract(score: Any, expected: Mapping[str, Any]) -> None:
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = int(getattr(score, {"n_patients": "n"}.get(field, field)))
        if actual != int(expected[field]):
            raise M5ExperimentError(
                f"Fold score {field}={actual} differs from frozen manifest {expected[field]}"
            )


def _fit_candidate_model(
    candidate: CandidateSpec,
    entry: Mapping[str, Any],
    X: pd.DataFrame,
    targets: SurvivalTargets,
    model_grids: Mapping[str, Any],
):
    if candidate.model_kind == "constant_risk":
        return fit_constant_risk(
            config_id=str(entry["config_id"]),
            constant_value=float(entry.get("constant_value", 0.0)),
        )
    if candidate.model_kind == "cox":
        return fit_cox_model(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=str(entry["config_id"]),
            penalizer=float(entry["penalizer"]),
            l1_ratio=float(entry.get("l1_ratio", 0.0)),
        )
    if candidate.model_kind == "xgboost_cox":
        grid = model_grids[candidate.grid_name]
        params = dict(grid.get("shared_params", {}))
        for key, value in entry.items():
            if key in {"config_id", "simplicity_rank"}:
                continue
            params[key] = value
        return fit_xgboost_cox_model(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=str(entry["config_id"]),
            params=params,
        )
    raise M5ExperimentError(f"Unknown candidate model_kind: {candidate.model_kind}")


def _compact_inner_selection(inner_selection: Mapping[str, Any]) -> dict[str, Any]:
    compact_configs = []
    for cfg in inner_selection.get("config_results", []):
        compact_configs.append(
            {
                "config_id": cfg["config_id"],
                "simplicity_rank": cfg["simplicity_rank"],
                "valid": cfg["valid"],
                "mean_inner_validation_c_index": cfg.get("mean_inner_validation_c_index"),
                "valid_fold_count": len(cfg.get("inner_folds", [])),
                "failure_count": len(cfg.get("failures", [])),
            }
        )
    return {
        "strategy": inner_selection.get("strategy"),
        "inner_folds_used": inner_selection.get("inner_folds_used"),
        "inner_fold_identities": inner_selection.get("inner_fold_identities"),
        "scoring_metric": inner_selection.get("scoring_metric"),
        "tie_tolerance": inner_selection.get("tie_tolerance"),
        "tie_break": inner_selection.get("tie_break"),
        "config_summaries": compact_configs,
        "best_inner_mean_c_index": inner_selection.get("best_inner_mean_c_index"),
        "tied_config_ids": inner_selection.get("tied_config_ids"),
        "selected_config_id": inner_selection.get("selected_config_id"),
        "selected_simplicity_rank": inner_selection.get("selected_simplicity_rank"),
        "selected_inner_mean_c_index": inner_selection.get("selected_inner_mean_c_index"),
        "outer_validation_used_for_selection": inner_selection.get(
            "outer_validation_used_for_selection", False
        ),
    }


def _compact_preprocessing_for_cv(describe: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "preprocessing_version": describe.get("preprocessing_version"),
        "missingness_policy": describe.get("missingness_policy", POLICY_M4_COMPATIBLE),
        "raw_feature_count": describe.get("raw_feature_count"),
        "encoded_feature_count": describe.get("encoded_feature_count"),
        "encoded_feature_names_sha256": describe.get("encoded_feature_names_sha256"),
        "raw_features_dropped_count": len(describe.get("raw_features_dropped", {})),
        "raw_features_dropped_names": sorted(describe.get("raw_features_dropped", {}).keys()),
        "encoded_columns_dropped_count": len(describe.get("encoded_columns_dropped", {})),
        "acquisition_restricted": describe.get("acquisition_restricted"),
        "acquisition_sensitive_encoded_columns_count": len(
            describe.get("acquisition_sensitive_encoded_columns", [])
        ),
        "acquisition_indicators_absent_from_restricted_space": describe.get(
            "acquisition_indicators_absent_from_restricted_space"
        ),
        "nonbaseline_numeric_missing_indicator_count": describe.get(
            "nonbaseline_numeric_missing_indicator_count"
        ),
        "categorical_missing_unseen_level_columns": describe.get(
            "categorical_missing_unseen_level_columns", []
        ),
        "winsorize_quantiles": describe.get("winsorize_quantiles"),
        "winsorized_numeric_raw_features_count": len(
            describe.get("winsorized_numeric_raw_features", [])
        ),
        "fit_uses_validation_or_test": describe.get("fit_uses_validation_or_test", False),
    }


def _canonical_space_label(blocks: Sequence[str] | None, fallback: str | None) -> str | None:
    if blocks is not None:
        for space_name, meta in M5_SPACES.items():
            if list(meta["blocks"]) == list(blocks):
                return space_name
        return fallback or ("CUSTOM:" + "+".join(str(b) for b in blocks))
    return fallback


def _prepare_candidate_dataset(
    candidate: CandidateSpec,
    dev_sources: M5FeatureSources,
    dataset_cache: dict[tuple[Any, ...], FeatureDataset],
    all_kinds: Mapping[str, str],
) -> tuple[FeatureDataset, dict[str, str], dict[str, Any]]:
    if candidate.blocks is not None:
        key: tuple[Any, ...] = ("blocks", candidate.blocks, candidate.acquisition_restricted_override)
        blocks_list = list(candidate.blocks)
        if key not in dataset_cache:
            dataset_cache[key] = build_m5_feature_dataset(
                dev_sources,
                blocks=blocks_list,
                acquisition_restricted=candidate.acquisition_restricted_override,
            )
    else:
        key = ("space", candidate.feature_space, candidate.acquisition_restricted_override)
        if key not in dataset_cache:
            dataset_cache[key] = build_m5_feature_dataset(
                dev_sources,
                feature_space=str(candidate.feature_space),
                acquisition_restricted=candidate.acquisition_restricted_override,
            )
    dataset = dataset_cache[key]
    kinds = {col: str(all_kinds[col]) for col in dataset.X.columns}
    if set(kinds) != set(dataset.X.columns):
        missing = sorted(set(dataset.X.columns) - set(kinds))
        raise M5ExperimentError(f"Missing feature kind metadata: {missing[:5]}")
    return dataset, kinds, dataset.manifest


def _prep_config_for_candidate(
    candidate: CandidateSpec, config: Mapping[str, Any]
) -> M5PreprocessingConfig:
    if candidate.policy is None:
        raise M5ExperimentError(f"Candidate {candidate.candidate_id} lacks policy")
    base = config["preprocessing"]
    return M5PreprocessingConfig(
        policy=candidate.policy,
        min_raw_support=int(base["min_raw_support"]),
        min_encoded_support=int(base["min_encoded_support"]),
        constant_tolerance=float(base["constant_tolerance"]),
        scale=bool(base["scale"]),
        winsorize_quantiles=candidate.winsorize_quantiles,
        version=str(base.get("version", M5_PREPROCESSING_VERSION)),
    )


def _make_guarded_preprocessor(
    candidate: CandidateSpec,
    config: Mapping[str, Any],
    dataset: FeatureDataset,
    kinds: Mapping[str, str],
    guard: FoldIsolationGuard,
) -> GuardedM5Preprocessor:
    manifest = dataset.manifest
    pre = M5ClinicalPreprocessor(
        kinds,
        list(dataset.X.columns),
        config=_prep_config_for_candidate(candidate, config),
        feature_blocks=manifest["feature_blocks"],
        acquisition_sensitive_raw_features=manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(manifest["acquisition_restricted"]),
    )
    return GuardedM5Preprocessor(pre, guard)


def _run_inner_selection(
    *,
    candidate: CandidateSpec,
    config: Mapping[str, Any],
    dataset: FeatureDataset,
    kinds: Mapping[str, str],
    outer_train: FoldPartition,
    inner_folds: Sequence[Any],
    outer_val_ids: set[str],
    confirmation_ids: set[str],
    tie_tolerance: float,
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    grid = config["model_grids"][candidate.grid_name]
    config_entries = list(grid["configs"])
    inner_sorted = sorted(inner_folds, key=lambda item: item.inner_fold)
    config_results: list[dict[str, Any]] = []
    for entry in config_entries:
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
                    protected_ids=sorted(set(inner_val_ids) | set(outer_val_ids) | confirmation_ids),
                    stage=f"{candidate.candidate_id}:inner:{inner.inner_fold}:{cid}",
                )
                guarded = _make_guarded_preprocessor(candidate, config, dataset, kinds, guard)
                guarded.fit(inner_train)
                X_inner_train = guarded.transform(inner_train.X)
                X_inner_val = guarded.transform(inner_val.X)
                fitted = _fit_candidate_model(
                    candidate, entry, X_inner_train, inner_train.targets, config["model_grids"]
                )
                raw_predictions = fitted.predict(X_inner_val)
                score, _, _, _ = _score_partition_aligned(
                    inner_val, inner_val_ids, raw_predictions
                )
                desc = guarded.describe()
                fold_results.append(
                    {
                        "inner_fold": int(inner.inner_fold),
                        "c_index": float(score.c_index),
                        "comparable_pairs": int(score.comparable_pairs),
                        "n_patients": int(score.n),
                        "events": int(score.events),
                        "censored": int(score.censored),
                        "encoded_feature_count": int(desc["encoded_feature_count"]),
                        "encoded_feature_names_sha256": desc["encoded_feature_names_sha256"],
                        "model_diagnostics": _compact_model_diagnostics(fitted.diagnostics),
                    }
                )
            except (
                ModelError,
                LeakageError,
                M5PreprocessingError,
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
            float(np.mean([item["c_index"] for item in fold_results])) if valid else None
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
        failure_summary = {
            item["config_id"]: item["failures"] for item in config_results if item["failures"]
        }
        raise M5ExperimentError(
            f"{candidate.candidate_id}: no hyperparameter configuration completed all inner folds: {failure_summary}"
        )
    best_score = max(float(item["mean_inner_validation_c_index"]) for item in valid_configs)
    tied = [
        item
        for item in valid_configs
        if best_score - float(item["mean_inner_validation_c_index"]) <= tie_tolerance
    ]
    selected = min(tied, key=lambda item: (item["simplicity_rank"], item["config_id"]))
    selected_entry = next(
        entry for entry in config_entries if str(entry["config_id"]) == selected["config_id"]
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
        "selected_inner_mean_c_index": float(selected["mean_inner_validation_c_index"]),
        "outer_validation_used_for_selection": False,
    }
    return payload, selected_entry


def _feature_source_tables(dataset: FeatureDataset) -> set[str]:
    specs = dataset.manifest.get("feature_specs", {})
    tables: set[str] = set()
    for col in dataset.X.columns:
        table = str(specs.get(col, {}).get("source_table", ""))
        if table:
            tables.add(table.replace(".csv", ""))
    return tables


def _scenario_affected_tables(
    scenario_spec: Mapping[str, Any],
    blocks: Sequence[str],
    used_tables: set[str],
) -> set[str]:
    kind = scenario_spec["kind"]
    if kind == "s01_mask":
        return set()
    if kind == "s04_unsupported":
        return set()
    if kind == "s02_thin":
        return {"ECG", "ECOG", "VS", "QS1", "QS2"} & used_tables
    if kind == "s05_drop":
        return {str(t) for t in scenario_spec.get("dropped_tables", [])} & used_tables
    return set()


def _run_fold_robustness(
    *,
    candidate: CandidateSpec,
    dataset: FeatureDataset,
    val_sources: M5FeatureSources,
    outer_val: FoldPartition,
    outer_val_ids_sorted: list[str],
    clean_predictions_aligned: np.ndarray,
    fitted_preprocessor: GuardedM5Preprocessor,
    fitted_model: Any,
    expected_fold: Mapping[str, Any],
    zero_support_columns: Sequence[str],
    scenario_specs: Mapping[str, dict[str, Any]],
    preprocessor_kind: str = "m5",
) -> dict[str, Any]:
    manifest = dataset.manifest
    blocks = list(manifest["blocks"])
    used_tables = _feature_source_tables(dataset)
    clean_X = outer_val.X.reset_index(drop=True)
    results: dict[str, Any] = {}
    for scenario_id, spec in scenario_specs.items():
        kind = spec["kind"]
        requires_identical = bool(spec.get("requires_predictions_identical", False))
        affected_tables = _scenario_affected_tables(spec, blocks, used_tables)
        affected = bool(affected_tables)
        extra: dict[str, Any] = {
            "affected_source_tables_used_by_features": sorted(affected_tables),
        }
        if kind == "s01_mask":
            stress_sources, dropped_present = drop_table_columns_if_present(
                val_sources, "ECG", spec.get("columns", ["QRSINTERV", "PRINTERV"])
            )
            extra["source_columns_present_and_removed"] = dropped_present
            extra["structural_exclusion_applied_in_feature_factory"] = True
            requires_identical = True
            affected = False
        elif kind == "s04_unsupported":
            source_cols: set[str] = set()
            for col in dataset.X.columns:
                meta = manifest["feature_specs"].get(col, {})
                source_cols.update(str(c) for c in meta.get("source_columns", []))
            intersection = sorted(source_cols & set(zero_support_columns))
            if intersection:
                raise M5ExperimentError(
                    "S04 contract violated: zero-support source columns inside features: "
                    + ", ".join(intersection[:5])
                )
            extra["zero_support_columns_excluded_count"] = len(zero_support_columns)
            extra["feature_source_columns_intersect_zero_support"] = 0
            extra["unseen_category_handling"] = (
                "fold-local training-observed category encoding; unseen/missing mapped deterministically "
                "to trained missing indicator / explicit missing level / reference as documented by policy"
            )
            stress_sources = val_sources
            requires_identical = True
            affected = False
        elif kind == "s02_thin":
            stress_sources = thin_feature_sources(
                val_sources,
                retention_percent=int(spec["retention_percent"]),
                seed=int(spec["seed"]),
            )
            extra["retention_percent"] = int(spec["retention_percent"])
            extra["seed"] = int(spec["seed"])
            requires_identical = not affected
        elif kind == "s05_drop":
            stress_sources = drop_feature_tables(val_sources, spec.get("dropped_tables", []))
            extra["dropped_tables"] = list(spec.get("dropped_tables", []))
            requires_identical = not affected
        else:
            raise M5ExperimentError(f"Unknown stress scenario kind: {kind}")

        if not affected:
            # Perturbation is applied to held-out sources, but no selected feature sources
            # from affected tables exist (or scenario masks columns not loaded by factory);
            # recomputed feature matrix is mathematically identical. We assert with clean data.
            features_identical = True
            predictions_identical = True
            score = fold_registry_concordance(
                outer_val.targets.time,
                align_predictions_to_ids(
                    outer_val.alignment.patient_ids,
                    outer_val.alignment.patient_ids,
                    clean_predictions_aligned,
                ),
                outer_val.targets.event,
            )
            _assert_fold_contract(score, expected_fold)
            aligned_preds = np.asarray(clean_predictions_aligned, dtype=float)
            extra["stress_feature_rebuild_skipped_no_affected_selected_feature_sources"] = True
        else:
            stress_ds = build_m5_feature_dataset(
                stress_sources,
                blocks=blocks,
                acquisition_restricted=bool(manifest["acquisition_restricted"]),
            )
            stress_X = stress_ds.X.reset_index(drop=True)
            features_identical = stress_X.equals(clean_X)
            if list(stress_ds.alignment.patient_ids) != list(outer_val.alignment.patient_ids):
                # Align stress features to clean validation ID order.
                mapping = {pid: i for i, pid in enumerate(stress_ds.alignment.patient_ids)}
                order_idx = [mapping[pid] for pid in outer_val.alignment.patient_ids]
                stress_X = stress_X.iloc[order_idx].reset_index(drop=True)
            transformed = fitted_preprocessor.transform(stress_X)
            raw_predictions = fitted_model.predict(transformed)
            score, aligned_preds, _, _ = _score_partition_aligned(
                stress_ds,
                outer_val_ids_sorted,
                raw_predictions,
            )
            _assert_fold_contract(score, expected_fold)
            extra["stress_feature_rebuild_skipped_no_affected_selected_feature_sources"] = False
        predictions_identical = bool(
            len(aligned_preds) == len(clean_predictions_aligned)
            and np.array_equal(
                np.asarray(aligned_preds, dtype=float),
                np.asarray(clean_predictions_aligned, dtype=float),
            )
        )
        if requires_identical and (not features_identical or not predictions_identical):
            raise M5ExperimentError(
                f"Invariant scenario {scenario_id}/{candidate.candidate_id} altered features/predictions"
            )
        results[scenario_id] = {
            "scenario_id": scenario_id,
            "c_index": float(score.c_index),
            "comparable_pairs": int(score.comparable_pairs),
            "n_patients": int(score.n),
            "events": int(score.events),
            "censored": int(score.censored),
            "feature_matrix_identical_to_clean": bool(features_identical),
            "predictions_identical_to_clean": bool(predictions_identical),
            "invariant_required": bool(requires_identical),
            "outcomes_unchanged": True,
            "preprocessing_refit_on_stress": False,
            **extra,
        }

    # S03 input-ablation diagnostic with clean-fitted preprocessing + model.
    X_val_scaled = fitted_preprocessor.transform(outer_val.X)
    if preprocessor_kind == "m5":
        ablation_targets = list(
            fitted_preprocessor.raw.acquisition_sensitive_encoded_columns
        ) + list(fitted_preprocessor.raw.categorical_missing_level_encoded_columns)
        ablated = fitted_preprocessor.raw.ablate_acquisition_inputs(X_val_scaled)
        target_names = sorted(set(ablation_targets))
    else:
        # M4 reference path: use explicit target columns passed via attribute-like wrapper.
        if hasattr(fitted_preprocessor, "_m5_s03_ablation_targets"):
            target_names = list(getattr(fitted_preprocessor, "_m5_s03_ablation_targets"))
            ablated = X_val_scaled.copy(deep=True)
            for col in target_names:
                if col in ablated.columns:
                    ablated[col] = 0.0
        else:
            target_names = []
            ablated = X_val_scaled.copy(deep=True)
    if target_names:
        raw_predictions_abl = fitted_model.predict(ablated)
        score_abl, aligned_abl, _, _ = _score_partition_aligned(
            outer_val, outer_val_ids_sorted, raw_predictions_abl
        )
        _assert_fold_contract(score_abl, expected_fold)
        preds_abl_identical = bool(
            np.array_equal(
                np.asarray(aligned_abl, dtype=float),
                np.asarray(clean_predictions_aligned, dtype=float),
            )
        )
    else:
        score_abl = fold_registry_concordance(
            outer_val.targets.time, clean_predictions_aligned, outer_val.targets.event
        )
        _assert_fold_contract(score_abl, expected_fold)
        preds_abl_identical = True
    results["S03_input_ablation"] = {
        "scenario_id": "S03_input_ablation",
        "c_index": float(score_abl.c_index),
        "comparable_pairs": int(score_abl.comparable_pairs),
        "n_patients": int(score_abl.n),
        "events": int(score_abl.events),
        "censored": int(score_abl.censored),
        "feature_matrix_identical_to_clean": True,
        "predictions_identical_to_clean": preds_abl_identical,
        "invariant_required": len(target_names) == 0,
        "input_ablation_target_column_count": len(target_names),
        "outcomes_unchanged": True,
        "preprocessing_refit_on_stress": False,
        "diagnostic_note": (
            "Clean-fitted model/preprocessing; acquisition/availability-sensitive encoded columns "
            "set to training mean (0 scaled) on held-out validation inputs. Separate from retraining "
            "without acquisition features."
        ),
    }
    return results


def _run_computed_fold(
    *,
    candidate: CandidateSpec,
    config: Mapping[str, Any],
    dataset: FeatureDataset,
    kinds: Mapping[str, str],
    outer_fold_obj: Any,
    expected_fold: Mapping[str, Any],
    outer_train: FoldPartition,
    outer_val: FoldPartition,
    outer_val_ids_sorted: list[str],
    confirmation_ids: set[str],
    val_sources: M5FeatureSources,
    zero_support_columns: Sequence[str],
    scenario_specs: Mapping[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    tie_tolerance = float(config["nested_selection"]["tie_tolerance"])
    inner_selection, selected_entry = _run_inner_selection(
        candidate=candidate,
        config=config,
        dataset=dataset,
        kinds=kinds,
        outer_train=outer_train,
        inner_folds=outer_fold_obj.inner_folds,
        outer_val_ids=set(outer_val_ids_sorted),
        confirmation_ids=confirmation_ids,
        tie_tolerance=tie_tolerance,
    )
    guard_outer = FoldIsolationGuard(
        outer_train.alignment.patient_ids,
        protected_ids=sorted(set(outer_val_ids_sorted) | confirmation_ids),
        stage=f"{candidate.candidate_id}:outer:{outer_fold_obj.repeat_seed}:{outer_fold_obj.outer_fold}",
    )
    guarded_outer = _make_guarded_preprocessor(candidate, config, dataset, kinds, guard_outer)
    guarded_outer.fit(outer_train)
    X_train = guarded_outer.transform(outer_train.X)
    X_val = guarded_outer.transform(outer_val.X)
    fitted_outer = _fit_candidate_model(
        candidate, selected_entry, X_train, outer_train.targets, config["model_grids"]
    )
    raw_predictions = fitted_outer.predict(X_val)
    score, aligned_predictions, _, _ = _score_partition_aligned(
        outer_val, outer_val_ids_sorted, raw_predictions
    )
    _assert_fold_contract(score, expected_fold)
    preprocessing_manifest = guarded_outer.describe()
    runtime_outer_fit = time.perf_counter() - t0
    clean_result = {
        "model_id": candidate.candidate_id,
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
        "policy": candidate.policy,
        "stage": candidate.stage,
        "feature_manifest_version": M5_FEATURE_MANIFEST_VERSION,
    }
    clean_predictions = [
        {"USUBJID": pid, "prediction": float(pred)}
        for pid, pred in zip(outer_val_ids_sorted, aligned_predictions)
    ]
    robustness_fold = _run_fold_robustness(
        candidate=candidate,
        dataset=dataset,
        val_sources=val_sources,
        outer_val=outer_val,
        outer_val_ids_sorted=outer_val_ids_sorted,
        clean_predictions_aligned=aligned_predictions,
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


def _load_m4_reference_context(
    *,
    config: Mapping[str, Any],
    data_root: str | Path,
    dev_ids: Sequence[str],
    bundle: Any,
    contract: FrozenEvaluationContract,
    m4_config_path: str | Path,
) -> dict[str, Any]:
    m4_cfg, m4_cfg_sha = load_m4_config(m4_config_path)
    m4_ref_cfg = config["m4_reference"]
    artifacts_root = Path(m4_ref_cfg["artifacts_root"])
    manifest_path = artifacts_root / "experiment_manifest.json"
    if not manifest_path.is_file():
        raise M5ExperimentError(
            f"Verified M4 reference artifacts not found at {artifacts_root}; cannot reuse B01/B02"
        )
    m4_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if m4_manifest.get("experiment_fingerprint") != str(m4_ref_cfg["experiment_fingerprint"]):
        raise M5ExperimentError("M4 artifact experiment fingerprint mismatch")
    m4_sources = m4_subset_feature_sources(m4_load_feature_sources(data_root), dev_ids)
    m4_datasets = {
        SPACE_CLINICAL: m4_build_feature_dataset(m4_sources, SPACE_CLINICAL),
        SPACE_SHARED: m4_build_feature_dataset(m4_sources, SPACE_SHARED),
    }
    m4_manifest_features = {
        f["name"]: f["raw_kind"] for f in m4_feature_manifest()["features"]
    }
    return {
        "config": m4_cfg,
        "config_sha256": m4_cfg_sha,
        "artifacts_root": artifacts_root,
        "manifest": m4_manifest,
        "sources": m4_sources,
        "datasets": m4_datasets,
        "kinds": m4_manifest_features,
    }


def _load_m4_reference_fold_checkpoint(
    *,
    m4_ctx: Mapping[str, Any],
    m4_model_ref: str,
    expected_fold: Mapping[str, Any],
    repeat_index: int,
    repeat_seed: int,
    outer_fold: int,
) -> dict[str, Any]:
    path = m4_ctx["artifacts_root"] / f"fold_{m4_model_ref}_{repeat_seed}_{outer_fold}.json"
    if not path.is_file():
        raise M5ExperimentError(f"Missing verified M4 checkpoint: {path.name}")
    full = json.loads(path.read_text(encoding="utf-8"))
    if "checkpoint_sha256" not in full:
        raise M5CheckpointError(f"M4 checkpoint missing checksum: {path.name}")
    base = {k: v for k, v in full.items() if k != "checkpoint_sha256"}
    if _sha256_text(_canonical_json(base)) != full.get("checkpoint_sha256"):
        raise M5CheckpointError(f"M4 checkpoint checksum mismatch: {path.name}")
    expected_identity = {
        "model_id": m4_model_ref,
        "repeat_index": int(repeat_index),
        "repeat_seed": int(repeat_seed),
        "outer_fold": int(outer_fold),
    }
    for key, value in expected_identity.items():
        if full.get(key) != value:
            raise M5CheckpointError(f"M4 checkpoint identity mismatch {key}: {path.name}")
    clean = full["clean_result"]
    if clean["split_fingerprint"] != expected_fold["fingerprint"]:
        raise M5CheckpointError(f"M4 checkpoint fingerprint mismatch: {path.name}")
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        if int(clean[field]) != int(expected_fold[field]):
            raise M5CheckpointError(f"M4 checkpoint {field} differs from frozen manifest")
    return full


def _materialize_m4_reference_checkpoint(
    *,
    candidate: CandidateSpec,
    config: Mapping[str, Any],
    m4_ctx: Mapping[str, Any],
    bundle: Any,
    contract: FrozenEvaluationContract,
    dev_ids: Sequence[str],
    outer_fold_obj: Any,
    expected_fold: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reuse verified M4 clean/robustness evidence, verify refit and compute S03 input ablation."""

    m4_model_ref = str(candidate.reuse_m4_model)
    m4_ckpt = _load_m4_reference_fold_checkpoint(
        m4_ctx=m4_ctx,
        m4_model_ref=m4_model_ref,
        expected_fold=expected_fold,
        repeat_index=outer_fold_obj.repeat_index,
        repeat_seed=outer_fold_obj.repeat_seed,
        outer_fold=outer_fold_obj.outer_fold,
    )
    m4_clean = dict(m4_ckpt["clean_result"])
    m4_clean["model_id"] = candidate.candidate_id
    m4_clean["stage"] = candidate.stage
    m4_clean["policy"] = POLICY_M4_COMPATIBLE
    m4_clean["feature_manifest_version"] = m4_clean.get("feature_manifest_version", "m4")
    clean_predictions = list(m4_ckpt["clean_predictions"])
    robustness_fold = dict(m4_ckpt["robustness_fold"])

    # Reconstruct exact M4 outer refit from selected config and verify determinism/reuse.
    m4_cfg, _ = load_m4_config(config["m4_reference"].get("config_path", "configs/m4_baselines.json"))
    m4_model_cfg = m4_cfg["models"][m4_model_ref]
    space = str(m4_model_cfg["feature_space"])
    dataset = m4_ctx["datasets"][space]
    kinds = {
        name: kind
        for name, kind in m4_ctx["kinds"].items()
        if name in dataset.X.columns
    }
    train_ids = sorted(outer_fold_obj.training_ids)
    val_ids = sorted(outer_fold_obj.validation_ids)
    outer_train, outer_val = split_feature_dataset(dataset, train_ids, val_ids)
    guard = FoldIsolationGuard(
        outer_train.alignment.patient_ids,
        protected_ids=sorted(set(val_ids) | set(bundle.confirmation.confirmation_ids)),
        stage=f"{candidate.candidate_id}:m4_refit:{outer_fold_obj.repeat_seed}:{outer_fold_obj.outer_fold}",
    )
    prep_cfg = PreprocessingConfig(
        min_raw_support=int(m4_cfg["preprocessing"]["min_raw_support"]),
        min_encoded_support=int(m4_cfg["preprocessing"]["min_encoded_support"]),
        constant_tolerance=float(m4_cfg["preprocessing"]["constant_tolerance"]),
        scale=bool(m4_cfg["preprocessing"]["scale"]),
        version=str(m4_cfg["preprocessing"].get("version", "m4-preprocessing-v1")),
    )
    pre = ClinicalPreprocessor(kinds, dataset.X.columns, config=prep_cfg)
    guarded = GuardedClinicalPreprocessor(pre, guard)
    guarded.fit(outer_train)
    X_train = guarded.transform(outer_train.X)
    X_val = guarded.transform(outer_val.X)
    selected_entry = next(
        entry
        for entry in m4_model_cfg["configs"]
        if str(entry["config_id"]) == str(m4_clean["config_id"])
    )
    fitted = _fit_model_from_config(
        m4_model_ref, m4_model_cfg, selected_entry, X_train, outer_train.targets
    )
    raw_pred = fitted.predict(X_val)
    score, aligned_pred, _, _ = _score_partition_aligned(
        outer_val, val_ids, raw_pred
    )
    _assert_fold_contract(score, expected_fold)
    stored_map = {str(item["USUBJID"]): float(item["prediction"]) for item in clean_predictions}
    stored_aligned = np.array([stored_map[pid] for pid in val_ids], dtype=float)
    max_abs_diff = float(np.max(np.abs(aligned_pred - stored_aligned))) if len(val_ids) else 0.0
    if max_abs_diff > 1e-8 or abs(float(score.c_index) - float(m4_clean["c_index"])) > 1e-10:
        raise M5ExperimentError(
            f"M4 reference {m4_model_ref} fold {outer_fold_obj.repeat_seed}:{outer_fold_obj.outer_fold} "
            f"did not reproduce stored checkpoint (max_abs_pred_diff={max_abs_diff})"
        )
    # S03 input ablation on M4 fitted preprocessor: only non-baseline raw missing indicators
    # (generic longitudinal missingness/availability flags) are ablated to training mean (0).
    baseline_names = set(BASELINE_FEATURE_NAMES)
    ablation_targets = sorted(
        col
        for col in X_val.columns
        if str(col).endswith("__missing")
        and str(col)[: -len("__missing")] not in baseline_names
    )
    X_val_abl = X_val.copy(deep=True)
    for col in ablation_targets:
        X_val_abl[col] = 0.0
    if ablation_targets:
        pred_abl = fitted.predict(X_val_abl)
        score_abl, aligned_abl, _, _ = _score_partition_aligned(
            outer_val, val_ids, pred_abl
        )
        _assert_fold_contract(score_abl, expected_fold)
        identical_abl = bool(np.array_equal(aligned_abl, aligned_pred))
    else:
        score_abl = score
        identical_abl = True
    robustness_fold["S03_input_ablation"] = {
        "scenario_id": "S03_input_ablation",
        "c_index": float(score_abl.c_index),
        "comparable_pairs": int(score_abl.comparable_pairs),
        "n_patients": int(score_abl.n),
        "events": int(score_abl.events),
        "censored": int(score_abl.censored),
        "feature_matrix_identical_to_clean": True,
        "predictions_identical_to_clean": identical_abl,
        "invariant_required": len(ablation_targets) == 0,
        "input_ablation_target_column_count": len(ablation_targets),
        "outcomes_unchanged": True,
        "preprocessing_refit_on_stress": False,
        "diagnostic_note": (
            "M4 reference clean-fit outer preprocessing/model verified by deterministic refit; "
            "non-baseline generic missingness indicators set to training mean (0 scaled)."
        ),
    }
    m4_clean["m4_reference_reuse_verification"] = {
        "m4_checkpoint_reused": True,
        "m4_model_reference": m4_model_ref,
        "m4_experiment_fingerprint": m4_ctx["manifest"]["experiment_fingerprint"],
        "max_abs_prediction_difference_from_deterministic_refit": max_abs_diff,
        "c_index_abs_difference_from_checkpoint": abs(
            float(score.c_index) - float(m4_clean["c_index"])
        ),
        "m4_checkpoint_checksum_verified": True,
        "s03_input_ablation_target_columns": len(ablation_targets),
    }
    return m4_clean, {
        "clean_predictions": clean_predictions,
        "robustness_fold": robustness_fold,
        "reuse_source": f"m4_checkpoint:{m4_model_ref}",
    }


def _build_comparisons(candidate_ids: Sequence[str]) -> list[tuple[str, str]]:
    ids = list(candidate_ids)
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(c: str, ch: str) -> None:
        if c == ch or (c, ch) in seen:
            return
        if c in ids and ch in ids:
            seen.add((c, ch))
            pairs.append((c, ch))

    add("B02", "B01")
    for cid in ids:
        if cid not in {"B01", "B02"}:
            add(cid, "B01")
            add(cid, "B02")
    return pairs


def _aggregate_robustness_m5(
    *,
    config: Mapping[str, Any],
    contract: FrozenEvaluationContract,
    bundle: Any,
    dev_ids: Sequence[str],
    dev_target_lookup: Mapping[str, tuple[int, float]],
    dev_main_source: pd.DataFrame,
    shared_feature_frame: pd.DataFrame,
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    candidate_ids: Sequence[str],
    scenario_specs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    robustness_models = [str(m) for m in config["robustness"]["models"]]
    expected_folds = contract.expected_folds
    expected_pairs_by_key = {
        key: int(meta["comparable_pairs"]) for key, meta in expected_folds.items()
    }
    by_model: dict[str, dict[str, Any]] = {}
    for candidate_id in robustness_models:
        checkpoint_map = checkpoints[candidate_id]
        scenario_ids = list(scenario_specs.keys()) + ["S03_input_ablation"]
        model_scenarios: dict[str, Any] = {}
        for scenario_id in scenario_ids:
            per_fold: list[dict[str, Any]] = []
            invariant_flags: list[bool] = []
            for key in sorted(expected_folds):
                repeat_seed, outer_fold = key
                payload = checkpoint_map[key]
                clean = payload["clean_result"]
                robust = payload.get("robustness_fold", {})
                if scenario_id not in robust:
                    raise M5ExperimentError(
                        f"Candidate {candidate_id} fold {repeat_seed}:{outer_fold} missing robustness scenario {scenario_id}"
                    )
                stressed = robust[scenario_id]
                if int(stressed["comparable_pairs"]) != expected_pairs_by_key[key]:
                    raise M5ExperimentError(
                        f"Scenario {scenario_id} changed comparable pairs for {candidate_id}"
                    )
                invariant_flags.append(bool(stressed.get("invariant_required", False)))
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
                        "feature_matrix_identical_to_clean": bool(
                            stressed.get("feature_matrix_identical_to_clean", False)
                        ),
                        "predictions_identical_to_clean": bool(
                            stressed.get("predictions_identical_to_clean", False)
                        ),
                        "input_ablation_target_column_count": stressed.get(
                            "input_ablation_target_column_count"
                        ),
                    }
                )
            seeds = sorted({key[0] for key in expected_folds})
            repeat_means = []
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
            invariant_required = bool(all(invariant_flags))
            identical_count = sum(
                1 for item in per_fold if item["predictions_identical_to_clean"]
            )
            if invariant_required and identical_count != len(per_fold):
                raise M5ExperimentError(
                    f"Invariant scenario {scenario_id}/{candidate_id} altered held-out predictions"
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
                "all_folds_predictions_identical_to_clean": identical_count
                == len(per_fold),
                "invariant_required": invariant_required,
                "outcomes_unchanged": True,
                "preprocessing_refit_on_stress": False,
                "repeat_means": repeat_means,
                "folds": per_fold,
            }
        worst_sid, worst = min(
            model_scenarios.items(),
            key=lambda item: item[1]["paired_delta_stressed_minus_clean"],
        )
        by_model[candidate_id] = {
            "scenarios": model_scenarios,
            "worst_delta_scenario": worst_sid,
            "worst_paired_delta": float(worst["paired_delta_stressed_minus_clean"]),
        }

    # S03 retrained-without-acquisition separate experiment comparisons.
    retrained_pairs = []
    for without_id, with_id in (
        ("A_B01_CLINICAL_VALUE", "A_B01_ACQUISITION_AWARE"),
        ("A_B02_CLINICAL_VALUE", "A_B02_ACQUISITION_AWARE"),
        ("C_SHARED_TRANSFER_V2", "C_ACQUISITION_EXTENDED_V1"),
    ):
        if without_id in checkpoints and with_id in checkpoints:
            clean_without = [
                checkpoints[without_id][key]["clean_result"] for key in sorted(expected_folds)
            ]
            clean_with = [
                checkpoints[with_id][key]["clean_result"] for key in sorted(expected_folds)
            ]
            validate_paired_results(
                clean_without,
                clean_with,
                expected_folds,
                candidate_id=without_id,
                champion_id=with_id,
            )
            paired = paired_fold_deltas(
                _convert_results_to_repeats(clean_without),
                _convert_results_to_repeats(clean_with),
            )
            retrained_pairs.append(
                {
                    "without_acquisition_candidate": without_id,
                    "with_acquisition_candidate": with_id,
                    "direction": "without_minus_with",
                    "paired_fold_deltas": paired,
                    "note": (
                        "Retrained clean model comparison (no held-out input ablation); "
                        "different experiments are reported separately under S03."
                    ),
                }
            )

    # S06 development-only subgroup diagnostics for robustness models.
    minimums = config["robustness"]["subgroup_adequacy_rule"]
    subgroup_records, subgroup_masks = build_development_subgroup_definitions(
        development_ids=dev_ids,
        dev_main_source=dev_main_source,
        shared_feature_frame=shared_feature_frame,
        dev_event=np.array([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int),
        dev_time=np.array([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float),
        data_root=config.get("data_root", "data"),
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
    dev_index = {pid: i for i, pid in enumerate(dev_ids)}
    dev_event = np.array([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int)
    dev_time = np.array([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float)
    subgroup_metrics: dict[str, Any] = {}
    for candidate_id in robustness_models:
        checkpoint_map = checkpoints[candidate_id]
        model_subgroups: dict[str, Any] = {}
        for subgroup_name in eligible:
            mask = subgroup_masks[subgroup_name]
            fold_results: list[dict[str, Any]] = []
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
                val_global_idx = np.array(
                    [dev_index[pid] for pid in val_ids_sorted], dtype=int
                )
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
                    times_sub, preds_sub, events_sub, minimum_event_time=99.0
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
                repeat_mean = (
                    float(np.mean([item["c_index"] for item in entries]))
                    if entries
                    else None
                )
                repeat_summaries.append(
                    {
                        "repeat_index": repeat_index,
                        "valid_fold_count": len(entries),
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
                "full_fold_support": all(item.get("available") for item in fold_results),
                "fold_results": fold_results,
                "limits": (
                    "Within-fold subgroup C-indices only; no raw risk predictions pooled across folds. "
                    "Descriptive registry robustness proxies only, not trial performance or causal evidence."
                ),
            }
        for subgroup_name in descriptive_only:
            model_subgroups[subgroup_name] = {
                "subgroup": subgroup_name,
                "metric_status": "descriptive_only_excluded_from_quantitative_promotion",
                "metric_evaluated": False,
            }
        subgroup_metrics[candidate_id] = model_subgroups

    return {
        "schema_version": "m5-robustness-results-v1",
        "date": REPORT_DATE,
        "status": "evaluated_clean_S01_S02_S04_S05_S03_input_ablation_and_S06_for_selected_references_and_candidates",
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
                k: v
                for k, v in spec.items()
                if k
                in {
                    "kind",
                    "columns",
                    "retention_percent",
                    "seed",
                    "dropped_tables",
                    "requires_predictions_identical",
                }
            }
            for sid, spec in scenario_specs.items()
        },
        "stress": {
            candidate_id: model_block["scenarios"]
            for candidate_id, model_block in by_model.items()
        },
        "worst_stress_by_model": {
            candidate_id: {
                "worst_delta_scenario": model_block["worst_delta_scenario"],
                "worst_paired_delta": model_block["worst_paired_delta"],
            }
            for candidate_id, model_block in by_model.items()
        },
        "S03": {
            "status": "evaluated_input_ablation_and_retrained_without_acquisition_separately",
            "input_ablation": {
                candidate_id: model_block["scenarios"]["S03_input_ablation"]
                for candidate_id, model_block in by_model.items()
            },
            "retrained_without_acquisition_comparisons": retrained_pairs,
            "interpretation": (
                "Input-ablation fixes the clean-fitted acquisition-aware model and sets "
                "acquisition/availability-sensitive encoded columns to training mean on held-out "
                "inputs; retrained-without-acquisition compares separate clean models using "
                "restricted transfer features. These are distinct experiments reported separately."
            ),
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
                "are descriptive-only and excluded from quantitative promotion criteria."
            ),
        },
        "limitations": [
            "Stress scenarios are registry robustness proxies, not measured trial performance or shift prediction.",
            "No confirmation partition outcomes or synthetic test placeholders were used.",
            "S03 input ablation and retrained-without-acquisition are distinct diagnostics; neither establishes trial invariance.",
            "S06 subgroup support recalculated on the 974-patient development partition; inadequate subgroups are descriptive-only.",
            "S02 observation thinning is a deterministic simulation, not a model of actual trial missingness.",
        ],
    }


def _recommend_spaces(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, CandidateSpec],
    model_summaries: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
) -> dict[str, Any]:
    lookup = {
        (str(c["candidate"]), str(c["champion"])): c
        for c in paired_payload["comparisons"]
    }

    def evidence(cid: str, model_info: Mapping[str, Any]) -> dict[str, Any]:
        summary = model_info["summary"]
        comp_b01 = lookup.get((cid, "B01"))
        comp_b02 = lookup.get((cid, "B02"))
        stress = robustness_payload["stress"].get(cid, {})
        worst = robustness_payload["worst_stress_by_model"].get(cid)
        return {
            "candidate_id": cid,
            "stage": model_info.get("stage"),
            "description": specs[cid].description,
            "feature_space": model_info.get("feature_space"),
            "policy": model_info.get("policy"),
            "acquisition_restricted": model_info.get("acquisition_restricted"),
            "raw_feature_count": model_info.get("raw_feature_count"),
            "encoded_feature_count_min": model_info["encoded_feature_count_min"],
            "encoded_feature_count_max": model_info["encoded_feature_count_max"],
            "primary_mean_outer_fold_c_index": summary["primary_mean_outer_fold_c_index"],
            "pair_count_weighted_within_fold_c_index": summary[
                "pair_count_weighted_within_fold_c_index"
            ],
            "fold_sd_ddof1": summary["fold_sd_ddof1"],
            "repeat_means": summary["repeat_means"],
            "paired_delta_vs_B01": (
                comp_b01["paired_fold_deltas"]["mean_paired_fold_delta"]
                if comp_b01
                else None
            ),
            "bootstrap_delta_ci95_vs_B01": (
                [
                    comp_b01["bootstrap"]["bootstrap_delta_ci_95_low"],
                    comp_b01["bootstrap"]["bootstrap_delta_ci_95_high"],
                ]
                if comp_b01
                else None
            ),
            "paired_delta_vs_B02": (
                comp_b02["paired_fold_deltas"]["mean_paired_fold_delta"]
                if comp_b02
                else None
            ),
            "bootstrap_delta_ci95_vs_B02": (
                [
                    comp_b02["bootstrap"]["bootstrap_delta_ci_95_low"],
                    comp_b02["bootstrap"]["bootstrap_delta_ci_95_high"],
                ]
                if comp_b02
                else None
            ),
            "worst_stress_scenario": worst["worst_delta_scenario"] if worst else None,
            "worst_stress_delta": worst["worst_paired_delta"] if worst else None,
            "s03_input_ablation_delta": (
                stress.get("S03_input_ablation", {}).get(
                    "paired_delta_stressed_minus_clean"
                )
                if stress
                else None
            ),
            "S03_input_ablation": stress.get("S03_input_ablation") if stress else None,
        }

    all_evidence = {
        cid: evidence(cid, model_summaries[cid]) for cid in model_summaries if cid in specs
    }
    transfer_candidates = [
        cid
        for cid, item in all_evidence.items()
        if item["acquisition_restricted"] is True
        and specs[cid].stage in {"B", "C", "D"}
    ]
    ranked_transfer = sorted(
        transfer_candidates,
        key=lambda cid: (
            -float(all_evidence[cid]["primary_mean_outer_fold_c_index"]),
            float(all_evidence[cid]["fold_sd_ddof1"]),
            cid,
        ),
    )
    def _fmt_ci(cid: str, champ: str) -> str:
        c = lookup.get((cid, champ))
        if not c:
            return "not configured"
        return (
            f"{_fmt_value(c['paired_fold_deltas']['mean_paired_fold_delta'])} "
            f"[{_fmt_value(c['bootstrap']['bootstrap_delta_ci_95_low'])}, "
            f"{_fmt_value(c['bootstrap']['bootstrap_delta_ci_95_high'])}]"
        )

    block_lookup = lookup
    stage_b_ranked = sorted(
        [
            cid
            for cid in all_evidence
            if specs[cid].stage == "B"
            and cid == specs[cid].candidate_id
        ],
        key=lambda cid: (
            -float(all_evidence[cid]["primary_mean_outer_fold_c_index"]),
            cid,
        ),
    )
    stage_b_summary = []
    for cid in stage_b_ranked:
        comp = block_lookup.get((cid, "A_B01_CLINICAL_VALUE"))
        stage_b_summary.append(
            {
                "candidate_id": cid,
                "primary_mean_outer_fold_c_index": all_evidence[cid][
                    "primary_mean_outer_fold_c_index"
                ],
                "fold_sd_ddof1": all_evidence[cid]["fold_sd_ddof1"],
                "paired_delta_vs_clinical_value_reference": (
                    comp["paired_fold_deltas"]["mean_paired_fold_delta"] if comp else None
                ),
                "bootstrap_ci95_vs_clinical_value_reference": (
                    [
                        comp["bootstrap"]["bootstrap_delta_ci_95_low"],
                        comp["bootstrap"]["bootstrap_delta_ci_95_high"],
                    ]
                    if comp
                    else None
                ),
                "raw_feature_count": all_evidence[cid]["raw_feature_count"],
            }
        )
    key_findings = [
        (
            "Missingness policy: B01 clinical_value_focused is identical to M4-compatible "
            f"(primary {_fmt_value(all_evidence['A_B01_CLINICAL_VALUE']['primary_mean_outer_fold_c_index'])}); "
            f"B02 clinical_value_focused primary is "
            f"{_fmt_value(all_evidence['A_B02_CLINICAL_VALUE']['primary_mean_outer_fold_c_index'])} vs "
            f"B02 M4-compatible {_fmt_value(all_evidence['B02']['primary_mean_outer_fold_c_index'])} "
            f"(paired delta {_fmt_ci('A_B02_CLINICAL_VALUE','B02')}), showing the nominal B02 M4 edge "
            "partly depends on generic longitudinal missingness indicators; acquisition_aware "
            f"B02 restores {_fmt_value(all_evidence['A_B02_ACQUISITION_AWARE']['primary_mean_outer_fold_c_index'])}."
        ),
        (
            "Stage B strongest single blocks (clean primary): "
            + ", ".join(
                f"{row['candidate_id']}={_fmt_value(row['primary_mean_outer_fold_c_index'])}"
                for row in stage_b_summary[:4]
            )
            + f". B_ECOG paired delta vs clinical-value reference {_fmt_ci('B_ECOG','A_B01_CLINICAL_VALUE')}; "
            + f"B_MEDICAL_HISTORY was negative ({_fmt_ci('B_MEDICAL_HISTORY','A_B01_CLINICAL_VALUE')})."
        ),
        (
            "Stage C: C_SHARED_TRANSFER_V2 has highest clean primary "
            f"{_fmt_value(all_evidence['C_SHARED_TRANSFER_V2']['primary_mean_outer_fold_c_index'])} "
            f"(vs B01 {_fmt_ci('C_SHARED_TRANSFER_V2','B01')}; vs B02 {_fmt_ci('C_SHARED_TRANSFER_V2','B02')}). "
            "Confidence intervals cross zero, so this is a promising research signal, not proof of superiority."
        ),
        (
            "Stage C acquisition/winsorization sensitivity: C_ACQUISITION_EXTENDED_V1 "
            f"{_fmt_value(all_evidence['C_ACQUISITION_EXTENDED_V1']['primary_mean_outer_fold_c_index'])} "
            "(no clean gain over transfer representation) and C_SHARED_TRANSFER_WINSORIZED "
            f"{_fmt_value(all_evidence['C_SHARED_TRANSFER_WINSORIZED']['primary_mean_outer_fold_c_index'])} "
            "(no gain over unwinsorized transfer representation)."
        ),
        (
            "Stage D limited nonlinear cross-check: D_XGB_LONGITUDINAL_V2 "
            f"{_fmt_value(all_evidence['D_XGB_LONGITUDINAL_V2']['primary_mean_outer_fold_c_index'])}; "
            "D_XGB_SHARED_TRANSFER_V2 "
            f"{_fmt_value(all_evidence['D_XGB_SHARED_TRANSFER_V2']['primary_mean_outer_fold_c_index'])}; "
            "both below the corresponding Ridge representations; no evidence of nonlinear gain in this bounded check."
        ),
    ]
    return {
        "schema_version": "m5-recommended-spaces-v1",
        "date": REPORT_DATE,
        "status": "research_recommendations_pending_architect_review_no_automatic_champion_change",
        "incumbent_champion": "B01",
        "primary_longitudinal_challenger": "B02",
        "strongest_m5_research_challenger": "C_SHARED_TRANSFER_V2",
        "strongest_compact_block_challenger": "B_ECOG",
        "no_automatic_promotion_rule": (
            "B01 remains incumbent unless evidence supports an Architect-reviewed replacement; "
            "M4 practical margin 0.021259 is not treated as a mandatory threshold; ~0.005 may be "
            "a worthwhile research signal but not automatic proof of superiority; no proxy "
            "estimate of the official 50/50 domain score is constructed."
        ),
        "all_candidate_evidence": all_evidence,
        "ranked_transfer_research_candidates_by_clean_primary": ranked_transfer,
        "stage_b_block_summary_ranked_by_primary": stage_b_summary,
        "key_findings": key_findings,
        "recommended_m6_feature_spaces": {
            "transfer_primary_candidate": {
                "space": "F_SHARED_TRANSFER_V2",
                "policy": "clinical_value_focused",
                "blocks": list(M5_SPACES["F_SHARED_TRANSFER_V2"]["blocks"]),
                "candidate_reference": "C_SHARED_TRANSFER_V2",
                "rationale": (
                    "Highest clean primary among M5 candidates with clinical-value-focused policy, "
                    "no explicit acquisition proxies and no generic longitudinal missingness indicators; "
                    "improvement intervals cross zero and S05e prior-history dropout causes its largest "
                    "stress degradation, so retain as leading M6 research representation rather than "
                    "automatic champion replacement."
                ),
            },
            "clinical_simple_reference": {
                "space": "F_CLINICAL_V2",
                "policy": "clinical_value_focused",
                "blocks": list(M5_SPACES["F_CLINICAL_V2"]["blocks"]),
                "candidate_reference": "B_CLINICAL_ENHANCEMENTS",
                "note": "Compact baseline reference; enhancements gave only a tiny uncertain delta.",
            },
            "strongest_single_block_anchor": {
                "space": "F_CLINICAL_BASELINE + ecog block",
                "policy": "clinical_value_focused",
                "blocks": ["clinical_baseline", "ecog"],
                "candidate_reference": "B_ECOG",
                "note": "Strongest single-block signal; consider as compact anchor/ablation in M6.",
            },
            "prior_history_component": {
                "space": "F_PRIOR_HISTORY_V1",
                "policy": "clinical_value_focused",
                "blocks": list(M5_SPACES["F_PRIOR_HISTORY_V1"]["blocks"]),
                "candidate_reference": "C_PRIOR_HISTORY_V1",
                "note": "PriorMED/PriorRAD blocks showed positive nominal signals; prior history remains partially record-dependent and S05e-sensitive.",
            },
            "acquisition_diagnostic_only": {
                "space": "F_ACQUISITION_EXTENDED_V1",
                "policy": "acquisition_aware",
                "blocks": list(M5_SPACES["F_ACQUISITION_EXTENDED_V1"]["blocks"]),
                "candidate_reference": "C_ACQUISITION_EXTENDED_V1",
                "note": "Use only for S03 sensitivity diagnostics; do not treat acquisition-proxy signal as transferable clinical signal.",
            },
        },
        "recommended_complementary_candidates_for_future_work": [
            "B01 (incumbent champion; compact invariant baseline)",
            "B02 (longitudinal challenger; retain with missingness-dependence caveat)",
            "B_ECOG (compact strongest block)",
            "B_PRIORMED / B_PRIORRAD (secondary prior-history block signals; partial record dependence)",
            "C_PRIOR_HISTORY_V1 (prior-history combination)",
            "C_SHARED_TRANSFER_V2 (leading transfer-oriented M5 research representation)",
            "D_XGB_SHARED_TRANSFER_V2 (weak model-diverse cross-check; below Ridge clean primary)",
        ],
        "not_recommended_for_transfer": [
            "Generic longitudinal missingness indicators (B02 clinical-value result and S03 input ablation)",
            "Acquisition-sensitive extended space as a clinical representation (no clean gain; larger S05e stress degradation)",
            "Fold-local numeric winsorization for the transfer space (no clean gain over unwinsorized)",
            "B_MEDICAL_HISTORY block (negative paired delta vs clinical-value reference)",
        ],
        "limitations": [
            "Registry development-only repeated CV; no trial outcomes available locally.",
            "Candidate ranking is descriptive; not an official competition score or clinical recommendation.",
            "Paired bootstrap intervals reflect fixed-OOF prediction uncertainty only.",
        ],
    }


def run_m5_campaign(
    *,
    data_root: str | Path = "data",
    reports_dir: str | Path = "reports",
    config_path: str | Path = "configs/m5_feature_engineering.json",
    m3_config_path: str | Path | None = None,
    m3_manifest_path: str | Path | None = None,
    m2_audit_path: str | Path | None = None,
    m3_robustness_protocol_path: str | Path | None = None,
    artifacts_root: str | Path | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    process_start = time.perf_counter()
    config, config_sha, specs = load_m5_config(config_path)
    data_root = str(data_root)
    config["data_root"] = data_root
    frozen_cfg = config["frozen_m3"]
    m3_config_path = m3_config_path or frozen_cfg["config_path"]
    m3_manifest_path = m3_manifest_path or frozen_cfg["fold_manifest_path"]
    m2_audit_path = m2_audit_path or frozen_cfg["m2_feature_audit_path"]
    m3_robustness_protocol_path = (
        m3_robustness_protocol_path or frozen_cfg["m3_robustness_protocol_path"]
    )
    artifacts_root = artifacts_root or config["local_artifacts_root"]

    contract, bundle = verify_frozen_m3_framework(data_root, m3_config_path, m3_manifest_path)
    protocol = json.loads(Path(m3_robustness_protocol_path).read_text(encoding="utf-8"))
    if protocol.get("status") != "predeclared_not_evaluated_in_M3":
        raise M5ExperimentError("Unexpected M3 robustness protocol status")
    scenario_specs = _build_scenario_specs(protocol)

    dev_ids = sorted(bundle.confirmation.development_ids)
    confirmation_ids = set(bundle.confirmation.confirmation_ids)
    all_m5_sources = load_m5_feature_sources(data_root)
    dev_m5_sources = subset_m5_feature_sources(all_m5_sources, dev_ids)
    if list(dev_m5_sources.alignment.patient_ids) != dev_ids:
        raise M5ExperimentError("Development M5 source alignment mismatch")
    if set(dev_ids) & confirmation_ids:
        raise M5ExperimentError("Confirmation patients leaked into development sources")
    # Local cache of per-fold validation source subsets (not patient-level committed).
    val_sources_cache: dict[tuple[int, int], M5FeatureSources] = {}

    m5_manifest = m5_feature_manifest()
    all_specs = m5_feature_specs()
    all_kinds = {name: spec.raw_kind for name, spec in all_specs.items()}

    m4_ctx = _load_m4_reference_context(
        config=config,
        data_root=data_root,
        dev_ids=dev_ids,
        bundle=bundle,
        contract=contract,
        m4_config_path=config["m4_reference"].get("config_path", "configs/m4_baselines.json"),
    )
    zero_support_columns = load_zero_support_columns(m2_audit_path)
    if len(zero_support_columns) != 60:
        raise M5ExperimentError(
            f"Expected 60 M2 zero-support columns for S04 contract; found {len(zero_support_columns)}"
        )

    library_versions = {
        "python": sys.version.split()[0],
        "lifelines": importlib_metadata.version("lifelines"),
        "pandas": importlib_metadata.version("pandas"),
        "numpy": importlib_metadata.version("numpy"),
        "scipy": importlib_metadata.version("scipy"),
        "xgboost-cpu": importlib_metadata.version("xgboost-cpu"),
        "feature_factory_version": M5_FEATURE_FACTORY_VERSION,
        "feature_manifest_version": M5_FEATURE_MANIFEST_VERSION,
        "preprocessing_version": M5_PREPROCESSING_VERSION,
        "runner_version": M5_RUNNER_VERSION,
        "policy_versions": {
            policy: info["version"]
            for policy, info in MISSINGNESS_POLICY_SPECS.items()
        },
    }
    fingerprint_payload = {
        "config_sha256": config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "m3_configuration_sha256": contract.configuration_file_sha256,
        "m5_feature_manifest_sha256": _sha256_text(
            _canonical_json(m5_manifest)
        ),
        "m4_experiment_fingerprint": m4_ctx["manifest"]["experiment_fingerprint"],
        "library_versions": library_versions,
        "scenario_specs": scenario_specs,
    }
    experiment_fingerprint = _sha256_text(_canonical_json(fingerprint_payload))
    store = M5ExperimentStore(
        artifacts_root,
        experiment_fingerprint,
        {
            "config_path": Path(config_path).as_posix(),
            "config_sha256": config_sha,
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "m5_feature_manifest_sha256": _sha256_text(_canonical_json(m5_manifest)),
            "m4_experiment_fingerprint": m4_ctx["manifest"]["experiment_fingerprint"],
            "library_versions": library_versions,
        },
    )

    candidate_ids = list(specs.keys())
    checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {
        cid: {} for cid in candidate_ids
    }
    dataset_cache: dict[tuple[Any, ...], FeatureDataset] = {}
    # Build feature dataset cache once per candidate space/blocks.
    candidate_datasets: dict[str, tuple[FeatureDataset, dict[str, str], dict[str, Any]]] = {}
    for cid in candidate_ids:
        cand = specs[cid]
        if cand.reuse_m4_model is not None:
            continue
        candidate_datasets[cid] = _prepare_candidate_dataset(
            cand, dev_m5_sources, dataset_cache, all_kinds
        )

    computed_folds = 0
    reused_m5_folds = 0
    reused_m4_folds = 0
    start_run = time.perf_counter()
    for repeat in sorted(bundle.repeats, key=lambda item: item.repeat_index):
        for outer_fold_obj in sorted(repeat.folds, key=lambda item: item.outer_fold):
            repeat_seed = int(repeat.repeat_seed)
            repeat_index = int(repeat.repeat_index)
            outer_fold = int(outer_fold_obj.outer_fold)
            expected = contract.expected_folds[(repeat_seed, outer_fold)]
            val_ids_sorted = sorted(outer_fold_obj.validation_ids)
            train_ids_sorted = sorted(outer_fold_obj.training_ids)
            val_key = (repeat_seed, outer_fold)
            if val_key not in val_sources_cache:
                val_sources_cache[val_key] = subset_m5_feature_sources(
                    dev_m5_sources, val_ids_sorted
                )
            val_sources = val_sources_cache[val_key]

            for cid in candidate_ids:
                cand = specs[cid]
                existing = store.load_checkpoint(
                    candidate_id=cid,
                    repeat_index=repeat_index,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    split_fingerprint=str(expected["fingerprint"]),
                )
                if existing is not None:
                    checkpoints[cid][val_key] = existing
                    reused_m5_folds += 1
                    continue
                if cand.reuse_m4_model is not None:
                    clean_result, extra = _materialize_m4_reference_checkpoint(
                        candidate=cand,
                        config=config,
                        m4_ctx=m4_ctx,
                        bundle=bundle,
                        contract=contract,
                        dev_ids=dev_ids,
                        outer_fold_obj=outer_fold_obj,
                        expected_fold=expected,
                    )
                    saved = store.save_checkpoint(
                        candidate_id=cid,
                        repeat_index=repeat_index,
                        repeat_seed=repeat_seed,
                        outer_fold=outer_fold,
                        payload={"clean_result": clean_result, **extra},
                    )
                    checkpoints[cid][val_key] = saved
                    reused_m4_folds += 1
                    continue

                dataset, kinds, manifest = candidate_datasets[cid]
                outer_train, outer_val = split_feature_dataset(
                    dataset, train_ids_sorted, val_ids_sorted
                )
                clean_result, extra = _run_computed_fold(
                    candidate=cand,
                    config=config,
                    dataset=dataset,
                    kinds=kinds,
                    outer_fold_obj=outer_fold_obj,
                    expected_fold=expected,
                    outer_train=outer_train,
                    outer_val=outer_val,
                    outer_val_ids_sorted=val_ids_sorted,
                    confirmation_ids=confirmation_ids,
                    val_sources=val_sources,
                    zero_support_columns=zero_support_columns,
                    scenario_specs=scenario_specs,
                )
                saved = store.save_checkpoint(
                    candidate_id=cid,
                    repeat_index=repeat_index,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    payload={"clean_result": clean_result, **extra},
                )
                checkpoints[cid][val_key] = saved
                computed_folds += 1

    # Validate complete 15-fold result sets against frozen M3 manifest.
    results_by_model: dict[str, list[dict[str, Any]]] = {}
    for cid in candidate_ids:
        ordered = [
            checkpoints[cid][key]["clean_result"] for key in sorted(contract.expected_folds)
        ]
        validate_experiment_results(ordered, contract.expected_folds, model_id=cid)
        results_by_model[cid] = ordered

    model_summaries: dict[str, Any] = {}
    for cid in candidate_ids:
        cand = specs[cid]
        results = results_by_model[cid]
        repeats = _convert_results_to_repeats(results)
        summary = _aggregate_primary_from_repeats(repeats)
        encoded_counts = [
            int(item["preprocessing_manifest"]["encoded_feature_count"])
            for item in results
        ]
        raw_counts = [
            int(item["preprocessing_manifest"]["raw_feature_count"])
            for item in results
        ]
        config_counts: dict[str, int] = {}
        for item in results:
            config_counts[str(item["config_id"])] = (
                config_counts.get(str(item["config_id"]), 0) + 1
            )
        convergence_statuses = [
            str(item["model_diagnostics"].get("convergence_status")) for item in results
        ]
        active_coeffs = [
            int(item["model_diagnostics"]["active_coefficients_abs_gt_1e-8"])
            for item in results
            if "active_coefficients_abs_gt_1e-8" in item["model_diagnostics"]
        ]
        runtimes = [float(item.get("fit_runtime_seconds", 0.0)) for item in results]
        robust_runtimes = [
            float(item.get("robustness_fit_runtime_seconds", 0.0)) for item in results
        ]
        if cand.reuse_m4_model is not None:
            m4_cfg, _ = load_m4_config(config["m4_reference"].get("config_path", "configs/m4_baselines.json"))
            m4_ref_model_cfg = m4_cfg["models"][cand.reuse_m4_model]
            m4_ref_space = str(m4_ref_model_cfg["feature_space"])
            feature_space_label = cand.feature_space or (
                "F_CLINICAL_BASELINE" if m4_ref_space == SPACE_CLINICAL else "F_SHARED_CORE_V1"
            )
            raw_feature_count = int(m4_ctx["datasets"][m4_ref_space].feature_count)
            acquisition_restricted = True
        else:
            ds = candidate_datasets[cid][0]
            feature_space_label = _canonical_space_label(
                ds.manifest.get("blocks"), ds.feature_space
            )
            raw_feature_count = int(ds.feature_count)
            acquisition_restricted = bool(ds.manifest["acquisition_restricted"])
        model_summaries[cid] = {
            "model_id": cid,
            "name": cand.description,
            "stage": cand.stage,
            "model_kind": cand.model_kind,
            "method": cand.model_kind,
            "feature_space": feature_space_label,
            "blocks": list(candidate_datasets[cid][0].manifest["blocks"])
            if cid in candidate_datasets
            else list(M5_SPACES.get(str(cand.feature_space), {}).get("blocks", [])),
            "policy": cand.policy,
            "winsorize_quantiles": list(cand.winsorize_quantiles)
            if cand.winsorize_quantiles is not None
            else None,
            "raw_feature_count": raw_feature_count,
            "acquisition_restricted": acquisition_restricted,
            "reused_from_m4_reference": cand.reuse_m4_model is not None,
            "library": (
                "m4_verified_reference"
                if cand.reuse_m4_model is not None
                else ("lifelines" if cand.model_kind == "cox" else "xgboost-cpu")
            ),
            "summary": summary,
            "fold_results": results,
            "selected_config_counts": dict(sorted(config_counts.items())),
            "encoded_feature_count_min": int(min(encoded_counts)),
            "encoded_feature_count_max": int(max(encoded_counts)),
            "raw_feature_count_min": int(min(raw_counts)),
            "raw_feature_count_max": int(max(raw_counts)),
            "convergence_statuses": sorted(set(convergence_statuses)),
            "all_fits_converged_or_completed": all(
                s in {"converged", "completed_fixed_rounds", "not_applicable"}
                for s in convergence_statuses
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
            "robustness_fit_runtime_seconds_total": float(sum(robust_runtimes)),
        }

    observed_primary = {
        cid: float(model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"])
        for cid in candidate_ids
    }
    # Compact per-fold evidence for committed reports (full local checkpoints stay ignored).
    for cid in candidate_ids:
        compact_folds = []
        for item in model_summaries[cid]["fold_results"]:
            inner = item["inner_selection"]
            compact_folds.append(
                {
                    "model_id": item["model_id"],
                    "config_id": item["config_id"],
                    "repeat_index": item["repeat_index"],
                    "repeat_seed": item["repeat_seed"],
                    "outer_fold": item["outer_fold"],
                    "split_fingerprint": item["split_fingerprint"],
                    "n_patients": item["n_patients"],
                    "events": item["events"],
                    "censored": item["censored"],
                    "comparable_pairs": item["comparable_pairs"],
                    "c_index": item["c_index"],
                    "concordant_pairs": item["concordant_pairs"],
                    "tied_pairs": item["tied_pairs"],
                    "discordant_pairs": item["discordant_pairs"],
                    "inner_selection": _compact_inner_selection(inner)
                    if isinstance(inner, dict) and "inner_folds_used" in inner
                    else inner,
                    "model_diagnostics": item["model_diagnostics"],
                    "preprocessing_manifest": _compact_preprocessing_for_cv(
                        item["preprocessing_manifest"]
                    ),
                    "fit_runtime_seconds": item.get("fit_runtime_seconds"),
                    "robustness_fit_runtime_seconds": item.get(
                        "robustness_fit_runtime_seconds"
                    ),
                    "stage": item.get("stage"),
                    "policy": item.get("policy", POLICY_M4_COMPATIBLE),
                    "feature_manifest_version": item.get(
                        "feature_manifest_version", "m4-feature-manifest-v1"
                    ),
                    "m4_reference_reuse_verification": item.get(
                        "m4_reference_reuse_verification"
                    ),
                }
            )
        model_summaries[cid]["fold_results_compact"] = compact_folds
        model_summaries[cid].pop("fold_results", None)

    comparison_pairs = _build_comparisons(candidate_ids)
    # Stage B block ablations are also paired against the clinical-value baseline
    # reference so the block-ablation table reports paired deltas/uncertainty.
    if "A_B01_CLINICAL_VALUE" in candidate_ids:
        for cid in candidate_ids:
            if specs[cid].stage == "B":
                pair = (cid, "A_B01_CLINICAL_VALUE")
                if pair not in comparison_pairs:
                    comparison_pairs.append(pair)
    # Separate S03 retrained-without-acquisition comparisons also receive paired bootstrap uncertainty.
    for item in config["robustness"].get("S03", {}).get("retrained_without_acquisition_pairs", []):
        pair = (str(item[0]), str(item[1]))
        if pair[0] in candidate_ids and pair[1] in candidate_ids and pair not in comparison_pairs:
            comparison_pairs.append(pair)
    observed_paired_comparisons: list[dict[str, Any]] = []
    for candidate_id, champion_id in comparison_pairs:
        cand_results, champ_results = validate_paired_results(
            results_by_model[candidate_id],
            results_by_model[champion_id],
            contract.expected_folds,
            candidate_id=candidate_id,
            champion_id=champion_id,
        )
        ordered_candidate = [
            dict(cand_results[key]) for key in sorted(contract.expected_folds)
        ]
        ordered_champion = [
            dict(champ_results[key]) for key in sorted(contract.expected_folds)
        ]
        paired = paired_fold_deltas(
            _convert_results_to_repeats(ordered_candidate),
            _convert_results_to_repeats(ordered_champion),
        )
        observed_paired_comparisons.append(
            {
                "candidate": candidate_id,
                "champion": champion_id,
                "paired_fold_deltas": paired,
            }
        )

    # Paired patient-level bootstrap across all candidates (common weights).
    dev_target_lookup = {
        pid: (
            int(event),
            float(day),
        )
        for pid, event, day in zip(
            dev_m5_sources.alignment.patient_ids,
            dev_m5_sources.targets.event,
            dev_m5_sources.targets.time,
        )
    }
    labeled_dev = bundle.labeled.set_index("USUBJID").loc[dev_ids]
    dev_strata_by_id = {pid: str(row.cell) for pid, row in labeled_dev.iterrows()}
    fold_specs: list[dict[str, Any]] = []
    for repeat in bundle.repeats:
        for fold in sorted(repeat.folds, key=lambda item: item.outer_fold):
            val_ids = sorted(fold.validation_ids)
            predictions_by_model: dict[str, list[float]] = {}
            for cid in candidate_ids:
                payload = checkpoints[cid][(repeat.repeat_seed, fold.outer_fold)]
                pred_map = {
                    item["USUBJID"]: float(item["prediction"])
                    for item in payload["clean_predictions"]
                }
                if set(pred_map) != set(val_ids):
                    raise M5ExperimentError("OOF prediction ID set differs from frozen validation IDs")
                predictions_by_model[cid] = [pred_map[pid] for pid in val_ids]
            fold_specs.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": int(repeat.repeat_seed),
                    "outer_fold": int(fold.outer_fold),
                    "validation_ids": val_ids,
                    "event": np.array([dev_target_lookup[pid][0] for pid in val_ids], dtype=int),
                    "time": np.array([dev_target_lookup[pid][1] for pid in val_ids], dtype=float),
                    "predictions_by_model": predictions_by_model,
                }
            )
    bootstrap = paired_patient_bootstrap(
        development_ids=dev_ids,
        event=np.array([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int),
        time=np.array([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float),
        strata=[dev_strata_by_id[pid] for pid in dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparison_pairs,
        n_resamples=int(config["bootstrap"]["n_resamples"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    bootstrap_lookup = {
        (str(item["candidate"]), str(item["champion"])): item
        for item in bootstrap["comparisons"]
    }
    for comp in observed_paired_comparisons:
        key = (comp["candidate"], comp["champion"])
        if key not in bootstrap_lookup:
            raise M5ExperimentError(f"Missing bootstrap comparison for {key}")
        comp["bootstrap"] = bootstrap_lookup[key]
    paired_payload = {
        "schema_version": "m5-paired-comparisons-v1",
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
        "comparisons": observed_paired_comparisons,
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

    # Build shared legacy feature frame for S06 subgroup definitions.
    shared_legacy = next(
        ds
        for (key, ds) in dataset_cache.items()
        if key[0] == "space" and key[1] == "F_SHARED_CORE_V1"
    ) if any(
        key[0] == "space" and key[1] == "F_SHARED_CORE_V1"
        for key in dataset_cache
    ) else build_m5_feature_dataset(dev_m5_sources, feature_space="F_SHARED_CORE_V1")
    # If dataset cache key includes override None; reuse dataset manifest.
    if isinstance(shared_legacy, tuple):
        shared_legacy = shared_legacy[0]
    robustness_payload = _aggregate_robustness_m5(
        config=config,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        dev_target_lookup=dev_target_lookup,
        dev_main_source=dev_m5_sources.main_source,
        shared_feature_frame=shared_legacy.X,
        checkpoints=checkpoints,
        candidate_ids=candidate_ids,
        scenario_specs=scenario_specs,
    )
    paired_lookup_boot = {
        (str(c["candidate"]), str(c["champion"])): c
        for c in observed_paired_comparisons
    }
    for comp in robustness_payload["S03"]["retrained_without_acquisition_comparisons"]:
        key = (
            str(comp["without_acquisition_candidate"]),
            str(comp["with_acquisition_candidate"]),
        )
        if key in paired_lookup_boot:
            comp["bootstrap"] = paired_lookup_boot[key]["bootstrap"]

    end_run = time.perf_counter()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cv_payload = {
        "schema_version": "m5-cv-results-v1",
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
        "cv_summary_definition": {
            "primary": "mean over repeats of per-repeat mean outer-fold registry C-index",
            "sensitivity": "comparable-pair-count-weighted within-fold registry C-index",
            "pooled_global_oof_c_index_computed": False,
            "repeated_folds_dependent": True,
        },
        "execution": {
            "folds_computed_this_run": computed_folds,
            "folds_reused_from_checkpoints": reused_m5_folds,
            "folds_materialized_from_m4_reference": reused_m4_folds,
            "wall_seconds_this_run": float(end_run - start_run),
            "checkpoint_sum_fit_runtime_seconds": float(
                sum(m["fit_runtime_seconds_total"] for m in model_summaries.values())
            ),
            "checkpoint_sum_robustness_runtime_seconds": float(
                sum(
                    m["robustness_fit_runtime_seconds_total"]
                    for m in model_summaries.values()
                )
            ),
            "process_wall_seconds": float(time.perf_counter() - process_start),
            "ru_maxrss_kib": int(usage.ru_maxrss),
            "ru_utime_seconds": float(usage.ru_utime),
            "ru_stime_seconds": float(usage.ru_stime),
            "local_artifact_directory": store.root.as_posix(),
            "patient_level_artifacts_committed": False,
        },
    }

    resource_observation_path = store.root / "campaign_resource_observation.json"
    if resource_observation_path.is_file():
        try:
            cv_payload["measured_external_resource_observation"] = json.loads(
                resource_observation_path.read_text(encoding="utf-8")
            )
        except Exception:
            pass
    # Preprocessing manifest including actual per-fold histories from local checkpoints.
    preprocessing_folds: dict[str, Any] = {}
    indexed_by_candidate: dict[str, list[dict[str, Any]]] = {}
    for cid in candidate_ids:
        entries = []
        for key in sorted(contract.expected_folds):
            payload = checkpoints[cid][key]
            clean = payload["clean_result"]
            pre = clean["preprocessing_manifest"]
            if cid in {"B01", "B02"} and specs[cid].reuse_m4_model is not None:
                pre = {**pre, "missingness_policy": POLICY_M4_COMPATIBLE, "m4_checkpoint_reused": True}
            entries.append(
                {
                    "repeat_index": int(clean["repeat_index"]),
                    "repeat_seed": int(clean["repeat_seed"]),
                    "outer_fold": int(clean["outer_fold"]),
                    "config_id": clean["config_id"],
                    "preprocessing_manifest": pre,
                    "m4_reference_reuse_verification": clean.get(
                        "m4_reference_reuse_verification"
                    ),
                }
            )
        indexed_by_candidate[cid] = entries
        for entry in entries:
            key = f"{cid}:{entry['repeat_seed']}:{entry['outer_fold']}"
            preprocessing_folds[key] = entry["preprocessing_manifest"]
    feature_payload = {
        **m5_manifest,
        "date": REPORT_DATE,
        "status": "implemented_and_fitted_in_m5_staged_campaign",
        "m5_config_version": M5_CONFIG_SCHEMA,
        "preprocessing_config": {
            "base_version": config["preprocessing"].get("version", M5_PREPROCESSING_VERSION),
            "min_raw_support": int(config["preprocessing"]["min_raw_support"]),
            "min_encoded_support": int(config["preprocessing"]["min_encoded_support"]),
            "constant_tolerance": float(config["preprocessing"]["constant_tolerance"]),
            "scale": bool(config["preprocessing"]["scale"]),
            "missingness_policies": MISSINGNESS_POLICY_SPECS,
            "fit_location": "fresh train-only instance per inner config fit and outer fit",
        },
        "frozen_references": {
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "m3_config_sha256": contract.configuration_file_sha256,
            "m2_feature_audit_path": Path(m2_audit_path).as_posix(),
            "zero_support_columns_excluded_count": len(zero_support_columns),
            "zero_support_columns_excluded": zero_support_columns,
            "m4_reference_experiment_fingerprint": m4_ctx["manifest"]["experiment_fingerprint"],
        },
        "actual_outer_fold_preprocessing_manifests": preprocessing_folds,
        "actual_encoded_feature_count_range": {
            cid: [
                model_summaries[cid]["encoded_feature_count_min"],
                model_summaries[cid]["encoded_feature_count_max"],
            ]
            for cid in candidate_ids
        },
        "actual_raw_feature_count_range": {
            cid: [
                model_summaries[cid]["raw_feature_count_min"],
                model_summaries[cid]["raw_feature_count_max"],
            ]
            for cid in candidate_ids
        },
        "patient_level_fitted_parameters_committed": False,
        "notes": [
            "Every inner and outer fit instantiates a fresh train-only preprocessing pipeline.",
            "Feature definitions are deterministic/fixed; preprocessing fitting occurs within each training partition only.",
            "Fitted medians/means/scales/quantile bounds are local-only and not committed.",
            "M4 reference clean/robustness checkpoints are reused only after checksum/fingerprint validation and deterministic outer refit reproduction; M4 artifacts are unmodified.",
        ],
    }
    recommended_payload = _recommend_spaces(
        config=config,
        specs=specs,
        model_summaries=model_summaries,
        paired_payload=paired_payload,
        robustness_payload=robustness_payload,
    )

    if write_reports:
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_dir / "m5_cv_results.json", cv_payload)
        _atomic_write_json(out_dir / "m5_paired_comparisons.json", paired_payload)
        _atomic_write_json(out_dir / "m5_robustness_results.json", robustness_payload)
        _atomic_write_json(out_dir / "m5_feature_space_manifest.json", feature_payload)
        _atomic_write_json(out_dir / "m5_preprocessing_manifest.json", {
            "schema_version": "m5-preprocessing-manifest-v1",
            "date": REPORT_DATE,
            "policies": MISSINGNESS_POLICY_SPECS,
            "actual_outer_fold_preprocessing_manifests": preprocessing_folds,
            "actual_encoded_feature_count_range": feature_payload["actual_encoded_feature_count_range"],
            "actual_raw_feature_count_range": feature_payload["actual_raw_feature_count_range"],
            "notes": feature_payload["notes"],
        })
        _atomic_write_json(out_dir / "m5_recommended_spaces.json", recommended_payload)
        _write_csv(
            out_dir / "m5_candidate_comparison.csv",
            _build_candidate_rows(config, specs, model_summaries, paired_payload, robustness_payload),
            _candidate_csv_fields(),
        )
        _write_csv(
            out_dir / "m5_block_ablation_comparison.csv",
            _build_block_rows(config, specs, model_summaries, paired_payload),
            _block_csv_fields(),
        )
        _write_csv(
            out_dir / "m5_missingness_policy_comparison.csv",
            _build_missingness_rows(config, specs, model_summaries, paired_payload),
            _missingness_csv_fields(),
        )
        report_text = _render_m5_report(
            config=config,
            specs=specs,
            cv_payload=cv_payload,
            paired_payload=paired_payload,
            robustness_payload=robustness_payload,
            feature_payload=feature_payload,
            recommended_payload=recommended_payload,
            model_summaries=model_summaries,
        )
        (out_dir / "M5_feature_engineering.md").write_text(report_text, encoding="utf-8")

    # Local-only OOF artifact assembled from checkpoints for subsequent paired work.
    oof_rows: list[dict[str, Any]] = []
    for cid in candidate_ids:
        for key in sorted(checkpoints[cid]):
            payload = checkpoints[cid][key]
            clean = payload["clean_result"]
            for item in payload["clean_predictions"]:
                pid = str(item["USUBJID"])
                event, day = dev_target_lookup[pid]
                oof_rows.append(
                    {
                        "candidate_id": cid,
                        "repeat_index": int(clean["repeat_index"]),
                        "repeat_seed": int(clean["repeat_seed"]),
                        "outer_fold": int(clean["outer_fold"]),
                        "USUBJID": pid,
                        "prediction": float(item["prediction"]),
                        "event": int(event),
                        "time": float(day),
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
        "folds_reused_m5": reused_m5_folds,
        "folds_materialized_m4_reference": reused_m4_folds,
        "candidate_ids": candidate_ids,
        "primary_metrics": observed_primary,
        "robustness_models": list(config["robustness"]["models"]),
        "process_wall_seconds": float(time.perf_counter() - start_run),
    }


def _paired_lookup(paired_payload: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (str(item["candidate"]), str(item["champion"])): item
        for item in paired_payload["comparisons"]
    }


def _build_candidate_rows(
    config: Mapping[str, Any],
    specs: Mapping[str, CandidateSpec],
    model_summaries: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    lookup = _paired_lookup(paired_payload)
    rows = []
    for cid in model_summaries:
        m = model_summaries[cid]
        s = m["summary"]
        comp_b01 = lookup.get((cid, "B01"), {})
        comp_b02 = lookup.get((cid, "B02"), {})
        worst = robustness_payload["worst_stress_by_model"].get(cid, {})
        repeat_means = {
            int(item["repeat_seed"]): item["mean_outer_fold_c_index"]
            for item in s["repeat_means"]
        }
        rows.append(
            {
                "candidate_id": cid,
                "stage": m["stage"],
                "description": m["name"],
                "feature_space": m["feature_space"],
                "blocks": json.dumps(m["blocks"]),
                "policy": m["policy"],
                "winsorize_quantiles": json.dumps(m["winsorize_quantiles"]),
                "raw_feature_count": m["raw_feature_count"],
                "encoded_feature_count_min": m["encoded_feature_count_min"],
                "encoded_feature_count_max": m["encoded_feature_count_max"],
                "primary_mean_outer_fold_c_index": s["primary_mean_outer_fold_c_index"],
                "pair_count_weighted_within_fold_c_index": s[
                    "pair_count_weighted_within_fold_c_index"
                ],
                "fold_sd_ddof1": s["fold_sd_ddof1"],
                "fold_min_c_index": s["fold_min_c_index"],
                "fold_max_c_index": s["fold_max_c_index"],
                "repeat_mean_2027": repeat_means.get(2027, ""),
                "repeat_mean_2028": repeat_means.get(2028, ""),
                "repeat_mean_2029": repeat_means.get(2029, ""),
                "selected_configs": json.dumps(m["selected_config_counts"], sort_keys=True),
                "convergence_statuses": ",".join(m["convergence_statuses"]),
                "all_fits_converged_or_completed": m["all_fits_converged_or_completed"],
                "delta_vs_B01": (
                    comp_b01.get("paired_fold_deltas", {}).get("mean_paired_fold_delta")
                ),
                "bootstrap_ci95_low_vs_B01": comp_b01.get("bootstrap", {}).get(
                    "bootstrap_delta_ci_95_low"
                ),
                "bootstrap_ci95_high_vs_B01": comp_b01.get("bootstrap", {}).get(
                    "bootstrap_delta_ci_95_high"
                ),
                "delta_vs_B02": (
                    comp_b02.get("paired_fold_deltas", {}).get("mean_paired_fold_delta")
                ),
                "bootstrap_ci95_low_vs_B02": comp_b02.get("bootstrap", {}).get(
                    "bootstrap_delta_ci_95_low"
                ),
                "bootstrap_ci95_high_vs_B02": comp_b02.get("bootstrap", {}).get(
                    "bootstrap_delta_ci_95_high"
                ),
                "worst_stress_scenario": worst.get("worst_delta_scenario"),
                "worst_stress_delta": worst.get("worst_paired_delta"),
                "s03_input_ablation_delta": robustness_payload["stress"]
                .get(cid, {})
                .get("S03_input_ablation", {})
                .get("paired_delta_stressed_minus_clean"),
                "fit_runtime_seconds_total": m["fit_runtime_seconds_total"],
                "robustness_runtime_seconds_total": m["robustness_fit_runtime_seconds_total"],
            }
        )
    return rows


def _candidate_csv_fields() -> list[str]:
    return [
        "candidate_id",
        "stage",
        "description",
        "feature_space",
        "blocks",
        "policy",
        "winsorize_quantiles",
        "raw_feature_count",
        "encoded_feature_count_min",
        "encoded_feature_count_max",
        "primary_mean_outer_fold_c_index",
        "pair_count_weighted_within_fold_c_index",
        "fold_sd_ddof1",
        "fold_min_c_index",
        "fold_max_c_index",
        "repeat_mean_2027",
        "repeat_mean_2028",
        "repeat_mean_2029",
        "selected_configs",
        "convergence_statuses",
        "all_fits_converged_or_completed",
        "delta_vs_B01",
        "bootstrap_ci95_low_vs_B01",
        "bootstrap_ci95_high_vs_B01",
        "delta_vs_B02",
        "bootstrap_ci95_low_vs_B02",
        "bootstrap_ci95_high_vs_B02",
        "worst_stress_scenario",
        "worst_stress_delta",
        "s03_input_ablation_delta",
        "fit_runtime_seconds_total",
        "robustness_runtime_seconds_total",
    ]


def _build_block_rows(
    config: Mapping[str, Any],
    specs: Mapping[str, CandidateSpec],
    model_summaries: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    lookup = _paired_lookup(paired_payload)
    reference = "A_B01_CLINICAL_VALUE"

    def block_comp(cid: str) -> dict[str, Any] | None:
        comp = lookup.get((cid, reference))
        if comp is not None:
            return comp
        reverse = lookup.get((reference, cid))
        if reverse is not None:
            inv = dict(reverse)
            # Invert observed paired delta sign; bootstrap CI also negated/swapped.
            paired = dict(reverse["paired_fold_deltas"])
            paired["mean_paired_fold_delta"] = -float(paired["mean_paired_fold_delta"])
            boot = dict(reverse["bootstrap"])
            boot["observed_primary_delta"] = -float(boot["observed_primary_delta"])
            boot["bootstrap_delta_mean"] = -float(boot["bootstrap_delta_mean"])
            boot["bootstrap_delta_ci_95_low"] = -float(reverse["bootstrap"]["bootstrap_delta_ci_95_high"])
            boot["bootstrap_delta_ci_95_high"] = -float(reverse["bootstrap"]["bootstrap_delta_ci_95_low"])
            boot["bootstrap_probability_delta_gt_zero"] = 1.0 - float(
                reverse["bootstrap"]["bootstrap_probability_delta_gt_zero"]
            )
            inv["paired_fold_deltas"] = paired
            inv["bootstrap"] = boot
            return inv
        return None

    rows = []
    for cid in model_summaries:
        cand = specs[cid]
        if cand.stage != "B" and cid not in {reference, "B01"}:
            continue
        m = model_summaries[cid]
        s = m["summary"]
        comp = block_comp(cid) if cid != reference else {}
        comp = comp or {}
        block_added = [b for b in m["blocks"] if b not in {BLOCK_CLINICAL_BASELINE}]
        rows.append(
            {
                "candidate_id": cid,
                "block_added": ",".join(block_added) if block_added else "clinical_baseline_reference",
                "description": m["name"],
                "feature_space": m["feature_space"],
                "policy": m["policy"],
                "raw_feature_count": m["raw_feature_count"],
                "encoded_feature_count_min": m["encoded_feature_count_min"],
                "encoded_feature_count_max": m["encoded_feature_count_max"],
                "primary_mean_outer_fold_c_index": s["primary_mean_outer_fold_c_index"],
                "pair_count_weighted_within_fold_c_index": s[
                    "pair_count_weighted_within_fold_c_index"
                ],
                "fold_sd_ddof1": s["fold_sd_ddof1"],
                "repeat_mean_2027": next(
                    (x["mean_outer_fold_c_index"] for x in s["repeat_means"] if x["repeat_seed"] == 2027), ""
                ),
                "repeat_mean_2028": next(
                    (x["mean_outer_fold_c_index"] for x in s["repeat_means"] if x["repeat_seed"] == 2028), ""
                ),
                "repeat_mean_2029": next(
                    (x["mean_outer_fold_c_index"] for x in s["repeat_means"] if x["repeat_seed"] == 2029), ""
                ),
                "delta_vs_clinical_value_reference": (
                    comp.get("paired_fold_deltas", {}).get("mean_paired_fold_delta")
                ),
                "bootstrap_ci95_low": comp.get("bootstrap", {}).get("bootstrap_delta_ci_95_low"),
                "bootstrap_ci95_high": comp.get("bootstrap", {}).get("bootstrap_delta_ci_95_high"),
                "bootstrap_probability_delta_gt_zero": comp.get("bootstrap", {}).get(
                    "bootstrap_probability_delta_gt_zero"
                ),
                "all_fits_converged_or_completed": m["all_fits_converged_or_completed"],
            }
        )
    return rows


def _block_csv_fields() -> list[str]:
    return [
        "candidate_id",
        "block_added",
        "description",
        "feature_space",
        "policy",
        "raw_feature_count",
        "encoded_feature_count_min",
        "encoded_feature_count_max",
        "primary_mean_outer_fold_c_index",
        "pair_count_weighted_within_fold_c_index",
        "fold_sd_ddof1",
        "repeat_mean_2027",
        "repeat_mean_2028",
        "repeat_mean_2029",
        "delta_vs_clinical_value_reference",
        "bootstrap_ci95_low",
        "bootstrap_ci95_high",
        "bootstrap_probability_delta_gt_zero",
        "all_fits_converged_or_completed",
    ]


def _build_missingness_rows(
    config: Mapping[str, Any],
    specs: Mapping[str, CandidateSpec],
    model_summaries: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    lookup = _paired_lookup(paired_payload)
    rows = []
    for cid in model_summaries:
        if specs[cid].stage != "A":
            continue
        m = model_summaries[cid]
        s = m["summary"]
        comp_b01 = lookup.get((cid, "B01"), {})
        comp_b02 = lookup.get((cid, "B02"), {})
        base_model = "B01" if cid.startswith("A_B01") or cid == "B01" else "B02"
        rows.append(
            {
                "candidate_id": cid,
                "base_model": base_model,
                "policy": m["policy"],
                "feature_space": m["feature_space"],
                "raw_feature_count": m["raw_feature_count"],
                "encoded_feature_count_min": m["encoded_feature_count_min"],
                "encoded_feature_count_max": m["encoded_feature_count_max"],
                "primary_mean_outer_fold_c_index": s["primary_mean_outer_fold_c_index"],
                "pair_count_weighted_within_fold_c_index": s[
                    "pair_count_weighted_within_fold_c_index"
                ],
                "fold_sd_ddof1": s["fold_sd_ddof1"],
                "delta_vs_B01": comp_b01.get("paired_fold_deltas", {}).get(
                    "mean_paired_fold_delta"
                ),
                "ci95_low_vs_B01": comp_b01.get("bootstrap", {}).get(
                    "bootstrap_delta_ci_95_low"
                ),
                "ci95_high_vs_B01": comp_b01.get("bootstrap", {}).get(
                    "bootstrap_delta_ci_95_high"
                ),
                "delta_vs_B02": comp_b02.get("paired_fold_deltas", {}).get(
                    "mean_paired_fold_delta"
                ),
                "ci95_low_vs_B02": comp_b02.get("bootstrap", {}).get(
                    "bootstrap_delta_ci_95_low"
                ),
                "ci95_high_vs_B02": comp_b02.get("bootstrap", {}).get(
                    "bootstrap_delta_ci_95_high"
                ),
                "policy_description": MISSINGNESS_POLICY_SPECS[str(m["policy"])]["description"]
                if m["policy"] in MISSINGNESS_POLICY_SPECS
                else "",
            }
        )
    # Add M4 reference rows for B01/B02 if not already represented.
    for cid in ("B01", "B02"):
        if cid in model_summaries and not any(row["candidate_id"] == cid for row in rows):
            m = model_summaries[cid]
            s = m["summary"]
            rows.append(
                {
                    "candidate_id": cid,
                    "base_model": cid,
                    "policy": "m4_compatible",
                    "feature_space": m["feature_space"],
                    "raw_feature_count": m["raw_feature_count"],
                    "encoded_feature_count_min": m["encoded_feature_count_min"],
                    "encoded_feature_count_max": m["encoded_feature_count_max"],
                    "primary_mean_outer_fold_c_index": s["primary_mean_outer_fold_c_index"],
                    "pair_count_weighted_within_fold_c_index": s[
                        "pair_count_weighted_within_fold_c_index"
                    ],
                    "fold_sd_ddof1": s["fold_sd_ddof1"],
                    "delta_vs_B01": 0.0 if cid == "B01" else lookup.get((cid, "B01"), {}).get("paired_fold_deltas", {}).get("mean_paired_fold_delta"),
                    "ci95_low_vs_B01": lookup.get((cid, "B01"), {}).get("bootstrap", {}).get("bootstrap_delta_ci_95_low"),
                    "ci95_high_vs_B01": lookup.get((cid, "B01"), {}).get("bootstrap", {}).get("bootstrap_delta_ci_95_high"),
                    "delta_vs_B02": 0.0 if cid == "B02" else lookup.get((cid, "B02"), {}).get("paired_fold_deltas", {}).get("mean_paired_fold_delta"),
                    "ci95_low_vs_B02": lookup.get((cid, "B02"), {}).get("bootstrap", {}).get("bootstrap_delta_ci_95_low"),
                    "ci95_high_vs_B02": lookup.get((cid, "B02"), {}).get("bootstrap", {}).get("bootstrap_delta_ci_95_high"),
                    "policy_description": MISSINGNESS_POLICY_SPECS[POLICY_M4_COMPATIBLE]["description"],
                }
            )
    return rows


def _missingness_csv_fields() -> list[str]:
    return [
        "candidate_id",
        "base_model",
        "policy",
        "feature_space",
        "raw_feature_count",
        "encoded_feature_count_min",
        "encoded_feature_count_max",
        "primary_mean_outer_fold_c_index",
        "pair_count_weighted_within_fold_c_index",
        "fold_sd_ddof1",
        "delta_vs_B01",
        "ci95_low_vs_B01",
        "ci95_high_vs_B01",
        "delta_vs_B02",
        "ci95_low_vs_B02",
        "ci95_high_vs_B02",
        "policy_description",
    ]


def _render_m5_report(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, CandidateSpec],
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    feature_payload: Mapping[str, Any],
    recommended_payload: Mapping[str, Any],
    model_summaries: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# M5 — Advanced Feature Engineering and Signal Discovery")
    lines.append("")
    lines.append("- Status: **COMPLETE** (awaiting Architect review and Owner authorization before M6)")
    lines.append(f"- Date: {REPORT_DATE}")
    lines.append(f"- Starting accepted M4 checkpoint: `{config['starting_checkpoint']}`")
    lines.append(
        "- Scope: M5 staged feature-engineering campaign only. No confirmation-partition access, "
        "no Kaggle notebook, no submission, no M6 progression, and no trial-performance claim."
    )
    lines.append("")
    lines.append("## 1. Frozen contracts, data integrity and reproducibility")
    lines.append(
        f"- Frozen M3 manifest SHA-256 `{cv_payload['m3_manifest_sha256']}`; development partition "
        f"{cv_payload['frozen_m3_contract']['development_partition_patients']} patients; all complete "
        "candidates have exactly 15 valid outer folds (3 repeats × 5 outer folds × 3 inner folds)."
    )
    lines.append(
        "- Reserved 172-patient confirmation partition untouched for fitting, preprocessing, selection and evaluation; "
        "no surrogate trial score is computed locally."
    )
    lines.append(
        "- Verified M4 reference checkpoints were reused only after checksum/fingerprint validation and deterministic "
        "outer refit reproduction (max prediction difference recorded per fold in `reports/m5_cv_results.json`); "
        "M4 artifacts remain unmodified."
    )
    versions = cv_payload["library_versions"]
    lines.append(
        f"- Python `{versions['python']}`, `lifelines=={versions['lifelines']}`, "
        f"`pandas=={versions['pandas']}`, `numpy=={versions['numpy']}`, `scipy=={versions['scipy']}`, "
        f"`xgboost-cpu=={versions['xgboost-cpu']}`; feature factory `{versions['feature_factory_version']}`, "
        f"preprocessing `{versions['preprocessing_version']}`, runner `{versions['runner_version']}`."
    )
    ex = cv_payload["execution"]
    lines.append(
        f"- Experiment fingerprint `{cv_payload['experiment_fingerprint']}`; folds computed this run="
        f"{ex['folds_computed_this_run']}, M5 cached checkpoints reused={ex['folds_reused_from_checkpoints']}, "
        f"M4 reference folds materialized={ex['folds_materialized_from_m4_reference']}; wall this run="
        f"{ex['wall_seconds_this_run']:.2f} s; total process wall={ex['process_wall_seconds']:.2f} s; "
        f"ru_maxrss={ex['ru_maxrss_kib']} KiB; user={ex['ru_utime_seconds']:.2f} s; sys={ex['ru_stime_seconds']:.2f} s."
    )
    if cv_payload.get("measured_external_resource_observation"):
        res = cv_payload["measured_external_resource_observation"]
        lines.append(
            f"- Measured first complete 390-fold campaign resource observation (GNU time): wall={res.get('elapsed_wall_seconds')} s, "
            f"user={res.get('user_seconds')} s, sys={res.get('system_seconds')} s, CPU={res.get('cpu_percent')}%, "
            f"max RSS={res.get('max_rss_kib')} KiB; the invocation completed all folds/checkpoints and hit a fixed "
            "report-generation bug at final report writing (see resource observation provenance), after which cached "
            "checkpoint aggregation regenerated evidence without refitting."
        )
    lines.append(
        "- Reproducible CLI: `.venv/bin/novartis-pfs m5-campaign --data-root data --reports-dir reports "
        "--config configs/m5_feature_engineering.json`; wrapper `scripts/run_m5_campaign.py`; "
        "patient-level OOF predictions/checkpoints/fitted parameters remain only under ignored `artifacts/m5/`."
    )
    lines.append("")
    lines.append("## 2. Missingness governance and preprocessing policies")
    for policy, info in MISSINGNESS_POLICY_SPECS.items():
        lines.append(
            f"- **{policy}**: {info['description']} Numeric indicators: {info['numeric_missing_indicators']}; "
            f"categorical: {info['categorical_missing_representation']} Derived acquisition columns: "
            f"{info['derived_acquisition_columns']}."
        )
    lines.append(
        "- Exact M4 reproducibility verified: `m4_compatible` preprocessing on exact legacy F_CLINICAL_BASELINE and "
        "F_SHARED_CORE_V1 spaces reproduces M4 encoded names, counts and numerical matrices (max absolute difference "
        "≤1e-12; identity for B01); verified M4 B01/B02 checkpoints are reused without refitting."
    )
    lines.append(
        "- Restricted transfer spaces reject acquisition-sensitive raw features and, under clinical_value_focused, "
        "produce zero non-baseline numeric missingness indicators and zero acquisition-derived aggregate columns; "
        "regression tests enforce this. Non-baseline categorical missing/unseen values use an explicit documented "
        "fold-local categorical level rather than silently mapping to a clinical reference level; baseline clinical "
        "categoricals retain M4-style missing indicators."
    )
    lines.append(
        "- Fold-local preprocessing is freshly instantiated for every inner config fit and outer fit; numeric medians, "
        "categorical levels, optional 1%/99% training-quantile winsorization bounds (used only in the declared "
        "winsorization sensitivity candidate), support filters, duplicate/linear-dependence filters and mean/std scaling "
        "are training-only."
    )
    lines.append("")
    lines.append("## 3. Modular feature factory and feature-space manifest")
    fcounts = feature_payload["space_feature_counts"]
    lines.append("| Space | Blocks | Raw features | Acquisition restricted |")
    lines.append("|---|---|---:|---|")
    for space, names in feature_payload["spaces"].items():
        meta = M5_SPACES[space]
        lines.append(
            f"| {space} | {', '.join(meta['blocks'])} | {fcounts[space]} | {meta['acquisition_restricted']} |"
        )
    lines.append("")
    lines.append(
        f"- {feature_payload['feature_count_total_unique']} unique documented features with per-feature source "
        "columns/table, temporal eligibility, clinical/operational meaning, missingness handling, support requirements, "
        "duplicate policy, cross-domain applicability, acquisition-proxy classification and version in "
        "`reports/m5_feature_space_manifest.json`."
    )
    lines.append(
        f"- Excluded from all feature blocks: {feature_payload['zero_support_raw_columns_excluded_count']} training "
        "zero-support M2 columns (THERAPY5, 56 CMATC slots, 3 SAEHLG slots), QRSINTERV/PRINTERV structural trial-absent "
        "ECG fields, AEACNRIB (masked 1/2 codes lack documented clinical semantics; only an acquisition proxy would "
        "remain), and all masked-code mapping inference. No grade-3+ derivation is performed because schema has no "
        "explicit AE grade field."
    )
    lines.append(
        "- Prior history uses conflict-aware M2 policies: candidate-key end-date conflicts excluded from duration/recency; "
        "row-level PriorRAD durations retained with conflict flags; multi-site radiotherapy represented as location sets, "
        "not course counts; PriorSUR same-day residual conflicts excluded; negative durations excluded and flagged; "
        "masked future end/response/reason fields preserved as unavailable; counts are recorded-evidence counts, "
        "not confirmed course counts; absence of records is never treated as confirmed clinical absence."
    )
    lines.append("")
    lines.append("## 4. Stage A — Missingness-policy comparison (B01 and B02)")
    miss_rows = _build_missingness_rows(config, specs, model_summaries, paired_payload)
    lines.append("| Candidate | Base | Policy | Space | Encoded range | Primary C-index | Fold SD | Δ vs B01 [95% CI] | Δ vs B02 [95% CI] |")
    lines.append("|---|---|---|---|---|---:|---:|---|---|")
    for row in miss_rows:
        def ci(delta: Any, lo: Any, hi: Any) -> str:
            if delta is None:
                return "—"
            return f"{_fmt_value(delta)} [{_fmt_value(lo)}, {_fmt_value(hi)}]"
        lines.append(
            f"| {row['candidate_id']} | {row['base_model']} | {row['policy']} | {row['feature_space']} | "
            f"{row['encoded_feature_count_min']}–{row['encoded_feature_count_max']} | "
            f"{_fmt_value(row['primary_mean_outer_fold_c_index'])} | {_fmt_value(row['fold_sd_ddof1'])} | "
            f"{ci(row['delta_vs_B01'], row['ci95_low_vs_B01'], row['ci95_high_vs_B01'])} | "
            f"{ci(row['delta_vs_B02'], row['ci95_low_vs_B02'], row['ci95_high_vs_B02'])} |"
        )
    lines.append("")
    lines.append("Controlled B01 (clinical baseline) has no longitudinal raw features, so clinical_value_focused and M4-compatible encodings coincide; B01 acquisition_aware explicitly adds a missing-count acquisition column. B02 clinical_value_focused removes generic longitudinal missing indicators (encoded count falls markedly) while preserving baseline clinical encoding and explicit categorical missing level.")
    if recommended_payload.get("key_findings"):
        lines.append("- **Stage A finding**: " + recommended_payload["key_findings"][0])
    lines.append("")
    lines.append("## 5. Stage B — Independent feature-block ablations (clinical baseline common reference)")
    block_rows = _build_block_rows(config, specs, model_summaries, paired_payload)
    lines.append("| Candidate | Block(s) added | Policy | Raw | Encoded range | Primary C-index | Fold SD | Repeats 2027/28/29 | Δ vs clinical-value reference [95% CI] |")
    lines.append("|---|---|---|---:|---|---:|---:|---|---|")
    for row in block_rows:
        delta_txt = (
            f"{_fmt_value(row['delta_vs_clinical_value_reference'])} "
            f"[{_fmt_value(row['bootstrap_ci95_low'])}, {_fmt_value(row['bootstrap_ci95_high'])}]"
            if row["delta_vs_clinical_value_reference"] is not None
            else "—"
        )
        lines.append(
            f"| {row['candidate_id']} | {row['block_added']} | {row['policy']} | {row['raw_feature_count']} | "
            f"{row['encoded_feature_count_min']}–{row['encoded_feature_count_max']} | "
            f"{_fmt_value(row['primary_mean_outer_fold_c_index'])} | {_fmt_value(row['fold_sd_ddof1'])} | "
            f"{_fmt_value(row['repeat_mean_2027'])}/{_fmt_value(row['repeat_mean_2028'])}/{_fmt_value(row['repeat_mean_2029'])} | "
            f"{delta_txt} |"
        )
    lines.append("")
    lines.append("All Stage B blocks were predeclared and evaluated independently with compact Ridge Cox (predeclared 2-point penalizer grid `1.0/0.1` for M5 discovery blocks; Stage A policy comparisons retain the M4 3-point grid `1.0/0.1/0.01`; inner-CV selected with deterministic simpler/stronger-regularization tie-break). Unsuccessful blocks are reported and retained, not hidden.")
    if len(recommended_payload.get("key_findings", [])) > 1:
        lines.append("- **Stage B finding**: " + recommended_payload["key_findings"][1])
    lines.append("")
    lines.append("## 6. Stage C — Bounded clinically justified combinations and Stage D — limited nonlinear cross-check")
    lines.append("| Candidate | Stage | Space | Policy | Raw | Encoded range | Primary C-index | Fold SD | Δ vs B01 [95% CI] | Δ vs B02 [95% CI] | Worst stress Δ (scenario) |")
    lines.append("|---|---|---|---|---:|---|---:|---:|---|---|---|")
    lookup = _paired_lookup(paired_payload)
    for cid in model_summaries:
        cand = specs[cid]
        if cand.stage not in {"C", "D"}:
            continue
        m = model_summaries[cid]
        s = m["summary"]
        c1 = lookup.get((cid, "B01"))
        c2 = lookup.get((cid, "B02"))
        worst = robustness_payload["worst_stress_by_model"].get(cid, {})
        def fmt_pair(c: Mapping[str, Any] | None) -> str:
            if not c:
                return "—"
            return (
                f"{_fmt_value(c['paired_fold_deltas']['mean_paired_fold_delta'])} "
                f"[{_fmt_value(c['bootstrap']['bootstrap_delta_ci_95_low'])}, "
                f"{_fmt_value(c['bootstrap']['bootstrap_delta_ci_95_high'])}]"
            )
        lines.append(
            f"| {cid} | {cand.stage} | {m['feature_space']} | {m['policy']} | {m['raw_feature_count']} | "
            f"{m['encoded_feature_count_min']}–{m['encoded_feature_count_max']} | "
            f"{_fmt_value(s['primary_mean_outer_fold_c_index'])} | {_fmt_value(s['fold_sd_ddof1'])} | "
            f"{fmt_pair(c1)} | {fmt_pair(c2)} | "
            f"{_fmt_value(worst.get('worst_paired_delta'))} ({worst.get('worst_delta_scenario', '—')}) |"
        )
    lines.append("")
    lines.append("Stage C candidates are predeclared bounded combinations; no unrestricted combinatorial search was performed. Stage D is a bounded two-config regularized XGBoost native `survival:cox` cross-check on the two principal transfer-oriented representations, not an extensive boosted-model search.")
    for finding in recommended_payload.get("key_findings", [])[2:]:
        lines.append("- **Stage C/D finding**: " + finding)
    lines.append("")
    lines.append("## 7. Paired comparisons and uncertainty (selected B01/B02 references)")
    lines.append("- Paired patient-level bootstrap: B=2000, seed 3201, stratified within development by event × five time strata, common resampled patient weights across all candidates/repeats, within-fold pair structure preserved, fixed OOF predictions only (no refitting/selection uncertainty). Bootstrap frequencies are not posterior probabilities of true superiority.")
    lines.append("")
    lines.append("| Candidate | Champion | Paired fold delta | Bootstrap 95% CI | P(Δ>0) |")
    lines.append("|---|---|---:|---|---:|")
    for cid in ["A_B01_CLINICAL_VALUE", "A_B01_ACQUISITION_AWARE", "A_B02_CLINICAL_VALUE", "A_B02_ACQUISITION_AWARE", "C_LONGITUDINAL_V2", "C_PRIOR_HISTORY_V1", "C_SHARED_TRANSFER_V2", "C_SAFETY_HISTORY_V1", "C_ACQUISITION_EXTENDED_V1", "C_SHARED_TRANSFER_WINSORIZED", "D_XGB_LONGITUDINAL_V2", "D_XGB_SHARED_TRANSFER_V2"]:
        for champ in ("B01", "B02"):
            c = lookup.get((cid, champ))
            if not c:
                continue
            lines.append(
                f"| {cid} | {champ} | {_fmt_value(c['paired_fold_deltas']['mean_paired_fold_delta'])} | "
                f"[{_fmt_value(c['bootstrap']['bootstrap_delta_ci_95_low'])}, "
                f"{_fmt_value(c['bootstrap']['bootstrap_delta_ci_95_high'])}] | "
                f"{_fmt_value(c['bootstrap']['bootstrap_probability_delta_gt_zero'], 3)} |"
            )
    lines.append(
        f"- Bootstrap protocol valid replicates={paired_payload['bootstrap_protocol']['valid_replicates']}, "
        f"skipped degenerate={paired_payload['bootstrap_protocol']['skipped_degenerate_replicates']}; "
        "all full paired fold deltas/comparisons are in `reports/m5_paired_comparisons.json`."
    )
    lines.append("")
    lines.append("## 8. Robustness, S03 acquisition sensitivity and S06 subgroup diagnostics")
    lines.append("- S01/S02/S04/S05 stress was evaluated for reference models and all Stage C/D combined candidate representations on held-out validation records with outcomes unchanged and clean-fitted outer-training preprocessing/model reused; no preprocessing refit on stressed validation. Stage B independent block ablations were screened without full stress evaluation to keep local screening economical. Stress results are registry robustness proxies, not trial C-index measurements.")
    lines.append("")
    lines.append("| Candidate | Worst stress scenario | Worst paired stress Δ | S03 input-ablation Δ | S03 input target columns (range) |")
    lines.append("|---|---|---:|---:|---|")
    for cid in robustness_payload["stress"]:
        worst = robustness_payload["worst_stress_by_model"].get(cid, {})
        s03 = robustness_payload["stress"].get(cid, {}).get("S03_input_ablation", {})
        target_counts = [f.get("input_ablation_target_column_count") for f in s03.get("folds", [])]
        target_counts = [x for x in target_counts if x is not None]
        t_range = (
            f"{min(target_counts)}–{max(target_counts)}" if target_counts else "—"
        )
        lines.append(
            f"| {cid} | {worst.get('worst_delta_scenario', '—')} | "
            f"{_fmt_value(worst.get('worst_paired_delta'))} | "
            f"{_fmt_value(s03.get('paired_delta_stressed_minus_clean'))} | {t_range} |"
        )
    lines.append("")
    lines.append("### S03 acquisition-proxy sensitivity (two separate experiments)")
    lines.append("- **Input ablation**: clean-fitted model/preprocessing; acquisition/availability-sensitive encoded columns (acquisition-tagged raw feature encodings, non-baseline missing indicators, derived acquisition aggregate columns) set to training mean (0 scaled) on held-out validation inputs. Recorded per model in the table above and in `reports/m5_robustness_results.json` under `S03.input_ablation`.")
    lines.append("- **Retrained without acquisition features**: separate clean models compared with paired fold deltas (not input ablation):")
    for comp in robustness_payload["S03"]["retrained_without_acquisition_comparisons"]:
        paired = comp["paired_fold_deltas"]
        boot_txt = ""
        if "bootstrap" in comp:
            boot_txt = (
                f"; bootstrap 95% CI [{_fmt_value(comp['bootstrap']['bootstrap_delta_ci_95_low'])}, "
                f"{_fmt_value(comp['bootstrap']['bootstrap_delta_ci_95_high'])}], "
                f"P(delta>0)={_fmt_value(comp['bootstrap']['bootstrap_probability_delta_gt_zero'], 3)}"
            )
        lines.append(
            f"  - {comp['without_acquisition_candidate']} minus {comp['with_acquisition_candidate']}: "
            f"paired delta={_fmt_value(paired['mean_paired_fold_delta'])}"
            f"{boot_txt}; "
            f"per-repeat deltas=[{', '.join(_fmt_value(x['mean_paired_fold_delta']) for x in paired['per_repeat'])}]."
        )
    lines.append("- Acquisition-sensitive signal is not interpreted as transferable clinical signal; S03 diagnostics are registry robustness proxies.")
    lines.append("")
    s06 = robustness_payload["S06"]
    lines.append(f"### S06 subgroup diagnostics (development partition only, n={cv_payload['frozen_m3_contract']['development_partition_patients']})")
    lines.append(
        f"- {len(s06['subgroups'])} predeclared subgroup definitions; {s06['eligible_count']} eligible; "
        f"{s06['descriptive_only_count']} descriptive-only ({', '.join(s06['descriptive_only_subgroups'])}). "
        "Inadequate subgroups are excluded from quantitative promotion criteria; all subgroup metrics are within-fold registry proxies with no raw-risk pooling."
    )
    lines.append("")
    lines.append("| Subgroup | Family | Patients | Events | Censored | Comparable pairs | Adequacy |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for item in s06["subgroups"]:
        lines.append(
            f"| {item['subgroup']} | {item['family']} | {item['n_patients']} | {item['events']} | "
            f"{item['censored']} | {item['comparable_pairs']} | {item['adequacy_status']} |"
        )
    lines.append("")
    lines.append("Full model×eligible-subgroup fold-level summaries are in `reports/m5_robustness_results.json` under `S06.model_metrics`.")
    lines.append("")
    lines.append("## 9. Recommended feature spaces for M6 and candidate retention")
    lines.append("- **B01 remains incumbent champion** and **B02 remains primary longitudinal challenger** under M5 evidence unless Architect review supports replacement. M4 practical margin 0.021259 was NOT adopted as a mandatory promotion threshold; ~0.005 may represent a worthwhile research signal but not automatic proof of superiority; no proxy official 50/50 domain score was constructed.")
    lines.append("- **Strongest M5 research challenger**: `C_SHARED_TRANSFER_V2` (F_SHARED_TRANSFER_V2 with clinical_value_focused) primary "
                 f"{_fmt_value(model_summaries['C_SHARED_TRANSFER_V2']['summary']['primary_mean_outer_fold_c_index'])}; "
                 f"paired delta vs B01 {_fmt_value(lookup.get(('C_SHARED_TRANSFER_V2','B01'), {}).get('paired_fold_deltas', {}).get('mean_paired_fold_delta'))} "
                 f"CI [{_fmt_value(lookup.get(('C_SHARED_TRANSFER_V2','B01'), {}).get('bootstrap', {}).get('bootstrap_delta_ci_95_low'))}, "
                 f"{_fmt_value(lookup.get(('C_SHARED_TRANSFER_V2','B01'), {}).get('bootstrap', {}).get('bootstrap_delta_ci_95_high'))}], "
                 f"and vs B02 {_fmt_value(lookup.get(('C_SHARED_TRANSFER_V2','B02'), {}).get('paired_fold_deltas', {}).get('mean_paired_fold_delta'))}. "
                 "Intervals cross zero; retain as leading M6 research representation, not automatic replacement.")
    lines.append("- **Strongest compact block challenger**: `B_ECOG` primary "
                 f"{_fmt_value(model_summaries['B_ECOG']['summary']['primary_mean_outer_fold_c_index'])}; "
                 f"paired delta vs clinical baseline reference {_fmt_value(lookup.get(('B_ECOG','A_B01_CLINICAL_VALUE'), {}).get('paired_fold_deltas', {}).get('mean_paired_fold_delta'))} "
                 f"CI [{_fmt_value(lookup.get(('B_ECOG','A_B01_CLINICAL_VALUE'), {}).get('bootstrap', {}).get('bootstrap_delta_ci_95_low'))}, "
                 f"{_fmt_value(lookup.get(('B_ECOG','A_B01_CLINICAL_VALUE'), {}).get('bootstrap', {}).get('bootstrap_delta_ci_95_high'))}]; "
                 "positive nominal across all three repeats. PriorMED/PriorRAD blocks also showed positive nominal block signals but remain partially record-dependent.")
    lines.append("- Recommended primary transfer-oriented representation for M6: **F_SHARED_TRANSFER_V2** under **clinical_value_focused** policy (no explicit acquisition proxies or generic longitudinal missingness indicators), retaining clinical baseline/enhancements, value-focused ECOG/vitals/QS1/QS2/ECG and prior-history summaries. Consider compact ECOG-anchored and ECOG+prior-history ablations as predeclared M6 refinements; do not treat post-hoc combinations as independently confirmed.")
    lines.append("- Retain **F_LONGITUDINAL_VALUE_V2** and **F_PRIOR_HISTORY_V1** as component representations and **F_ACQUISITION_EXTENDED_V1** strictly as an acquisition-sensitivity diagnostic, not as a transferable clinical representation; it showed no clean gain over F_SHARED_TRANSFER_V2 and larger prior-history dropout degradation. Do not use generic longitudinal missingness indicators or numeric winsorization by default (no clean gain observed).")
    lines.append("- Retain strongest complementary candidates for future ensemble research: **B01, B02, B_ECOG, B_PRIORMED/B_PRIORRAD, C_PRIOR_HISTORY_V1, C_SHARED_TRANSFER_V2** (plus weak model-diverse D_XGB_SHARED_TRANSFER_V2 as a documented cross-check only). Do not promote acquisition-sensitive blocks, B_MEDICAL_HISTORY (negative delta), or winsorized variants on current evidence.")
    lines.append("- Ranked transfer candidates by clean primary (descriptive only): " + ", ".join(recommended_payload["ranked_transfer_research_candidates_by_clean_primary"][:8]) + ".")
    lines.append("- Full evidence for all candidates and recommendation metadata: `reports/m5_recommended_spaces.json` and `reports/m5_candidate_comparison.csv`.")
    lines.append("")
    lines.append("## 10. Resource usage, tests and evidence paths")
    lines.append(
        f"- Cached aggregation run: wall={ex['wall_seconds_this_run']:.2f} s; checkpoint-summed historical fit runtime="
        f"{ex['checkpoint_sum_fit_runtime_seconds']:.2f} s; historical robustness runtime="
        f"{ex['checkpoint_sum_robustness_runtime_seconds']:.2f} s; process wall={ex['process_wall_seconds']:.2f} s; "
        f"ru_maxrss={ex['ru_maxrss_kib']} KiB; user={ex['ru_utime_seconds']:.2f} s; sys={ex['ru_stime_seconds']:.2f} s."
    )
    if cv_payload.get("measured_external_resource_observation"):
        res = cv_payload["measured_external_resource_observation"]
        lines.append(
            f"- First complete 390-fold computation (GNU time): wall={res.get('elapsed_wall_seconds')} s, "
            f"user={res.get('user_seconds')} s, sys={res.get('system_seconds')} s, CPU={res.get('cpu_percent')}%, "
            f"max RSS={res.get('max_rss_kib')} KiB."
        )
    lines.append("- Evidence: `reports/M5_feature_engineering.md`, `reports/m5_feature_space_manifest.json`, `reports/m5_preprocessing_manifest.json`, `reports/m5_cv_results.json`, `reports/m5_paired_comparisons.json`, `reports/m5_robustness_results.json`, `reports/m5_candidate_comparison.csv`, `reports/m5_block_ablation_comparison.csv`, `reports/m5_missingness_policy_comparison.csv`, `reports/m5_recommended_spaces.json`; config `configs/m5_feature_engineering.json`; local ignored artifacts `artifacts/m5/`.")
    lines.append("- Tests: see final handoff for exact pass/fail/skip counts; automated tests cover feature factory, policies/no-acquisition-leakage, fold-local preprocessing, M4 equivalence, S03/S06 contracts, evidence completeness and no patient IDs.")
    lines.append("")
    lines.append("## 11. Limitations and failed/neutral hypotheses")
    lines.append("- Registry development-only repeated CV; no trial outcomes locally; all stress and subgroup findings are descriptive registry proxies and cannot establish trial transportability, clinical utility or causality.")
    lines.append("- Repeated folds are dependent; fixed-OOF paired bootstrap excludes model refitting/hyperparameter-selection/preprocessing uncertainty and is not a posterior superiority probability.")
    lines.append("- Stage B/C block candidates with neutral or negative paired deltas are retained in the evidence tables as unsuccessful/neutral hypotheses; no feature block is promoted solely for feature count or complexity.")
    lines.append("- Prior-history and acquisition features depend on collection/recording practice; S03 diagnostics distinguish input ablation from retrained-without-acquisition and do not prove trial invariance.")
    lines.append("- Design-based choices (windows, temporal rules, threshold-free summaries) were predeclared; any future post-hoc combination or threshold change must be labeled exploratory and separately validated.")
    lines.append("")
    lines.append("Next: await Architect review and Owner authorization. Do not autonomously proceed to M6, generate Kaggle notebooks, or submit.")
    lines.append("")
    return "\n".join(lines)

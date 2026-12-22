"""M6 advanced survival modeling campaign runner.

Staged, checkpointable campaign on the frozen 974-patient development partition:
- Stage A compact feature-space refinement and bounded spline Cox
- Stage B exact-comparable-pair pairwise survival ranking (linear, spline, compact MLP)
- Stage C right-censored AFT (XGBoost native and parametric lognormal) and
  regularized piecewise-exponential / time-varying ECOG survival models
- Stage D bounded nonlinear candidates on compact/transfer representations
- Reuses verified M5 checkpoints for B01, B02 and C_SHARED_TRANSFER_V2
- Paired fold deltas, paired patient-level bootstrap, robustness (M3 + K01 ECOG
  availability), S06 subgroup diagnostics and within-fold complementarity
- Writes aggregate evidence only; patient-level OOF/checkpoints stay ignored.
"""

from __future__ import annotations

import csv
import json
import math
import os
import resource
import sys
import time
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    M5_SPACES,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
    subset_m5_feature_sources,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import (
    validate_experiment_results,
    validate_paired_results,
    verify_frozen_m3_framework,
)
from novartis_pfs.modeling.cox_numpy import fit_ridge_cox_numpy
from novartis_pfs.modeling.m4_runner import (
    _atomic_write_json,
    _build_scenario_specs,
    _canonical_json,
    _convert_results_to_repeats,
    _sha256_file,
    _sha256_text,
    _write_csv,
)
from novartis_pfs.modeling.m5_runner import (
    _aggregate_primary_from_repeats,
    _assert_fold_contract,
    _compact_inner_selection,
    _compact_preprocessing_for_cv,
    _make_guarded_preprocessor,
    _prepare_candidate_dataset,
    _run_fold_robustness,
    _score_partition_aligned,
    M5CheckpointError,
)
from novartis_pfs.modeling.m6_models import (
    M6_MODEL_VERSION,
    POST_LANDMARK_OFFSET_DAYS,
    build_comparable_pairs,
    fit_lognormal_aft,
    fit_pairwise_ranking_linear,
    fit_pairwise_ranking_mlp,
    fit_piecewise_exponential,
    fit_spline_ridge_cox,
    fit_xgboost_aft_model,
)
from novartis_pfs.modeling.models import (
    ModelError,
    fit_xgboost_cox_model,
)
from novartis_pfs.modeling.perturbations import (
    build_development_subgroup_definitions,
    drop_feature_tables,
    load_zero_support_columns,
)
from novartis_pfs.modeling.preprocessing_m5 import (
    M5PreprocessingError,
    M5_PREPROCESSING_VERSION,
    POLICY_M4_COMPATIBLE,
    POLICY_CLINICAL_VALUE,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    ModelingDataError,
    SurvivalTargets,
    split_feature_dataset,
    split_fold_partition,
)
from novartis_pfs.validation.aggregation import paired_fold_deltas
from novartis_pfs.validation.isolation import FoldIsolationGuard, LeakageError
from novartis_pfs.validation.metric import (
    MetricError,
    NoComparablePairsError,
    fold_registry_concordance,
    pairwise_diagnostics,
    within_study_concordance,
)

REPORT_DATE = "2026-12-22"
M6_CONFIG_SCHEMA = "m6-advanced-survival-modeling-config-v1"
M6_RUNNER_VERSION = "m6-experiment-v1"
M6_CHECKPOINT_SCHEMA = "m6-fold-checkpoint-v1"
M6_ROBUSTNESS_CHECKPOINT_SCHEMA = "m6-robustness-checkpoint-v1"
M6_COMPARABLE_KINDS = {
    "cox",
    "spline_cox",
    "pairwise_ranking",
    "pairwise_mlp",
    "xgboost_aft",
    "lognormal_aft",
    "piecewise_exponential",
    "xgboost_cox",
}


class M6ExperimentError(RuntimeError):
    """M6 campaign contract/failure."""


class M6CheckpointError(M6ExperimentError):
    """Corrupt or incompatible M6 local checkpoint."""


@dataclass(frozen=True)
class M6CandidateSpec:
    candidate_id: str
    stage: str
    role: str
    description: str
    model_kind: str
    feature_space: str | None
    blocks: tuple[str, ...] | None
    policy: str
    winsorize_quantiles: tuple[float, float] | None
    grid_name: str
    reuse_m5_candidate: str | None
    acquisition_restricted_override: bool | None


def _ensure_unique(ids: Iterable[str], context: str) -> list[str]:
    values = [str(v) for v in ids]
    if len(set(values)) != len(values):
        raise M6ExperimentError(f"{context}: duplicate IDs")
    return values


def load_m6_config(
    config_path: str | Path,
) -> tuple[dict[str, Any], str, dict[str, M6CandidateSpec]]:
    path = Path(config_path)
    if not path.is_file():
        raise M6ExperimentError(f"M6 configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M6ExperimentError("M6 configuration is not valid JSON") from exc
    if config.get("schema_version") != M6_CONFIG_SCHEMA:
        raise M6ExperimentError("M6 configuration schema_version mismatch")
    for key in (
        "frozen_m3",
        "k01_reference",
        "m5_reference",
        "model_grids",
        "candidates",
        "bootstrap",
        "robustness",
        "owner_reported_external_evaluation",
    ):
        if key not in config:
            raise M6ExperimentError(f"M6 configuration missing key: {key}")
    grids = config["model_grids"]
    if not isinstance(grids, Mapping) or not grids:
        raise M6ExperimentError("M6 model_grids must be non-empty mapping")
    for grid_name, grid in grids.items():
        if not isinstance(grid, Mapping):
            raise M6ExperimentError(f"Invalid grid {grid_name}")
        kind = str(grid.get("model_kind"))
        if kind not in M6_COMPARABLE_KINDS:
            raise M6ExperimentError(f"Unknown model_kind {kind} in grid {grid_name}")
        configs = grid.get("configs")
        if not isinstance(configs, list) or not configs:
            raise M6ExperimentError(f"Grid {grid_name} lacks non-empty configs")
        seen_cfg = set()
        for entry in configs:
            cid = str(entry.get("config_id", ""))
            if not cid or cid in seen_cfg:
                raise M6ExperimentError(f"Duplicate/invalid config_id in grid {grid_name}")
            seen_cfg.add(cid)
            if "simplicity_rank" not in entry:
                raise M6ExperimentError(f"Grid {grid_name} config {cid} lacks simplicity_rank")
    specs: dict[str, M6CandidateSpec] = {}
    for entry in config["candidates"]:
        cid = str(entry["candidate_id"])
        if cid in specs:
            raise M6ExperimentError(f"Duplicate M6 candidate_id: {cid}")
        grid_name = str(entry["grid_name"])
        if grid_name not in grids:
            raise M6ExperimentError(f"Unknown grid_name {grid_name} for candidate {cid}")
        grid_kind = str(grids[grid_name]["model_kind"])
        if "model_kind" in entry and str(entry["model_kind"]) != grid_kind:
            raise M6ExperimentError(f"Candidate {cid} model_kind differs from grid")
        blocks = entry.get("blocks")
        if blocks is not None:
            blocks = tuple(str(b) for b in blocks)
        space = entry.get("feature_space")
        if space is not None:
            space = str(space)
            if space not in M5_SPACES:
                raise M6ExperimentError(f"Unknown feature_space {space} for {cid}")
        if blocks is None and space is None:
            raise M6ExperimentError(f"Candidate {cid} lacks blocks/feature_space")
        policy = str(entry.get("policy", POLICY_CLINICAL_VALUE))
        if policy not in {POLICY_M4_COMPATIBLE, POLICY_CLINICAL_VALUE, "acquisition_aware"}:
            raise M6ExperimentError(f"Unknown policy {policy} for {cid}")
        wins = entry.get("winsorize_quantiles")
        wins_tuple = (float(wins[0]), float(wins[1])) if wins is not None else None
        specs[cid] = M6CandidateSpec(
            candidate_id=cid,
            stage=str(entry["stage"]),
            role=str(entry.get("role", "candidate")),
            description=str(entry.get("description", cid)),
            model_kind=grid_kind,
            feature_space=space,
            blocks=blocks,
            policy=policy,
            winsorize_quantiles=wins_tuple,
            grid_name=grid_name,
            reuse_m5_candidate=entry.get("reuse_m5_candidate"),
            acquisition_restricted_override=entry.get("acquisition_restricted"),
        )
    for required in ("K01_ECOG_FIXED", "REF_B01", "REF_B02", "C_SHARED_TRANSFER_V2"):
        if required not in specs:
            raise M6ExperimentError(f"M6 configuration must include {required}")
    for ref_name in config["bootstrap"]["reference_champions"]:
        if str(ref_name) not in specs:
            raise M6ExperimentError(f"Bootstrap reference unknown candidate: {ref_name}")
    for cid in config["robustness"]["always_include"]:
        if str(cid) not in specs:
            raise M6ExperimentError(f"Robustness always_include unknown candidate: {cid}")
    return config, _sha256_text(raw.decode("utf-8")), specs


class M6ExperimentStore:
    """Cancellable, checksummed local M6 checkpoint store under ignored artifacts/m6."""

    def __init__(
        self,
        artifacts_root: str | Path,
        experiment_fingerprint: str,
        metadata: Mapping[str, Any],
    ) -> None:
        self.experiment_fingerprint = experiment_fingerprint
        self.root = Path(artifacts_root) / f"m6-{experiment_fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m6-experiment-manifest-v1",
            "experiment_fingerprint": experiment_fingerprint,
            "metadata": dict(metadata),
        }
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing != expected:
                raise M6CheckpointError(
                    "Existing M6 experiment manifest does not match configuration fingerprint"
                )
        else:
            _atomic_write_json(self.manifest_path, expected)

    def checkpoint_path(self, cid: str, repeat_seed: int, outer_fold: int) -> Path:
        return self.root / f"fold_{cid}_{repeat_seed}_{outer_fold}.json"

    def robustness_path(self, cid: str, repeat_seed: int, outer_fold: int) -> Path:
        return self.root / f"robust_{cid}_{repeat_seed}_{outer_fold}.json"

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
            "schema_version": M6_CHECKPOINT_SCHEMA,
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
            raise M6CheckpointError(f"M6 checkpoint JSON corrupted: {path.name}") from exc
        if not isinstance(full, dict) or "checkpoint_sha256" not in full:
            raise M6CheckpointError(f"M6 checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in full.items() if k != "checkpoint_sha256"}
        if _sha256_text(_canonical_json(base)) != full.get("checkpoint_sha256"):
            raise M6CheckpointError(f"M6 checkpoint checksum mismatch: {path.name}")
        expected_identity = {
            "schema_version": M6_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.experiment_fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
        }
        for key, value in expected_identity.items():
            if full.get(key) != value:
                raise M6CheckpointError(f"M6 checkpoint identity mismatch ({key}): {path.name}")
        if full.get("clean_result", {}).get("split_fingerprint") != split_fingerprint:
            raise M6CheckpointError(f"M6 checkpoint split fingerprint mismatch: {path.name}")
        return full

    def save_robustness_checkpoint(
        self,
        *,
        candidate_id: str,
        repeat_index: int,
        repeat_seed: int,
        outer_fold: int,
        split_fingerprint: str,
        robustness_fold: Mapping[str, Any],
    ) -> dict[str, Any]:
        base = {
            "schema_version": M6_ROBUSTNESS_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.experiment_fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
            "split_fingerprint": split_fingerprint,
            "robustness_fold": dict(robustness_fold),
        }
        full = {**base, "checkpoint_sha256": _sha256_text(_canonical_json(base))}
        _atomic_write_json(
            self.robustness_path(candidate_id, repeat_seed, outer_fold), full
        )
        return full

    def load_robustness_checkpoint(
        self,
        *,
        candidate_id: str,
        repeat_seed: int,
        outer_fold: int,
        split_fingerprint: str,
    ) -> dict[str, Any] | None:
        path = self.robustness_path(candidate_id, repeat_seed, outer_fold)
        if not path.is_file():
            return None
        full = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(full, dict) or "checkpoint_sha256" not in full:
            raise M6CheckpointError(f"M6 robustness checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in full.items() if k != "checkpoint_sha256"}
        if _sha256_text(_canonical_json(base)) != full.get("checkpoint_sha256"):
            raise M6CheckpointError(f"M6 robustness checkpoint checksum mismatch: {path.name}")
        if (
            full.get("candidate_id") != candidate_id
            or int(full.get("repeat_seed", -1)) != int(repeat_seed)
            or int(full.get("outer_fold", -1)) != int(outer_fold)
            or full.get("split_fingerprint") != split_fingerprint
            or full.get("experiment_fingerprint") != self.experiment_fingerprint
        ):
            raise M6CheckpointError(f"M6 robustness checkpoint identity mismatch: {path.name}")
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


def _compact_diagnostics_m6(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    keep = (
        "library",
        "library_version",
        "model_version",
        "model_variant",
        "objective",
        "method",
        "penalizer",
        "l1_ratio",
        "l2",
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
        "label_bound_convention",
        "censoring_handling",
        "time_transform",
        "time_offset_days",
        "num_boost_round",
        "fixed_train_budget_no_early_stopping",
        "early_stopping_used",
        "tree_method",
        "device",
        "build_use_cuda",
        "model_params",
        "wrapper_version",
        "n_pairs",
        "comparable_pair_count",
        "pair_weighting",
        "iterations",
        "optimizer_success",
        "optimizer_message",
        "objective_value",
        "gradient_norm",
        "hidden_size",
        "seed",
        "spline_expanded",
        "spline_columns_used",
        "spline_knots",
        "base_feature_count",
        "expanded_feature_count",
        "spline_basis",
        "aft_loss_distribution",
        "aft_loss_distribution_scale",
        "prediction_semantics",
        "sigma",
        "n_events",
        "n_censored",
        "interval_cutoff_days",
        "n_intervals",
        "events_per_interval",
        "exposure_days_per_interval",
        "time_varying_columns",
        "late_interval_start",
        "rmst_horizon_days",
        "risk_orientation",
        "warnings",
    )
    return {k: _json_safe(diagnostics[k]) for k in keep if k in diagnostics}


def _grid_entry(grid: Mapping[str, Any], config_id: str) -> Mapping[str, Any]:
    for entry in grid["configs"]:
        if str(entry["config_id"]) == config_id:
            return entry
    raise M6ExperimentError(f"Config id {config_id} not found in grid")


def _fit_m6_model(
    candidate: M6CandidateSpec,
    entry: Mapping[str, Any],
    grid: Mapping[str, Any],
    X: pd.DataFrame,
    targets: SurvivalTargets,
):
    kind = str(grid["model_kind"])
    cid = str(entry["config_id"])
    if kind == "cox":
        return fit_ridge_cox_numpy(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=cid,
            penalizer=float(entry["penalizer"]),
            l1_ratio=float(entry.get("l1_ratio", 0.0)),
        )
    if kind == "spline_cox":
        return fit_spline_ridge_cox(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=cid,
            penalizer=float(entry["penalizer"]),
            l1_ratio=float(entry.get("l1_ratio", 0.0)),
            spline_columns=list(grid.get("spline_columns", [])),
            quantiles=grid.get("spline_quantiles", (1.0 / 3.0, 2.0 / 3.0)),
        )
    if kind == "pairwise_ranking":
        return fit_pairwise_ranking_linear(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=cid,
            l2=float(entry["l2"]),
            spline_columns=(
                list(grid["spline_columns"]) if grid.get("spline_columns") else None
            ),
            spline_quantiles=grid.get("spline_quantiles", (1.0 / 3.0, 2.0 / 3.0)),
            max_iter=int(grid.get("max_iter", 400)),
        )
    if kind == "pairwise_mlp":
        return fit_pairwise_ranking_mlp(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=cid,
            hidden_size=int(entry["hidden_size"]),
            l2=float(entry["l2"]),
            seed=int(entry.get("seed", 0)),
            max_iter=int(grid.get("max_iter", 500)),
        )
    if kind == "lognormal_aft":
        return fit_lognormal_aft(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=cid,
            penalizer=float(entry["penalizer"]),
            offset_days=float(grid.get("offset_days", POST_LANDMARK_OFFSET_DAYS)),
        )
    if kind == "piecewise_exponential":
        return fit_piecewise_exponential(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=cid,
            penalizer=float(entry["penalizer"]),
            cutoff_days=list(grid["cutoff_days"]),
            horizon_days=float(grid["horizon_days"]),
            time_varying_columns=(
                list(grid["time_varying_columns"])
                if grid.get("time_varying_columns")
                else None
            ),
            late_interval_start=int(grid.get("late_interval_start", 2)),
            offset_days=float(grid.get("offset_days", POST_LANDMARK_OFFSET_DAYS)),
        )
    if kind == "xgboost_aft":
        params = dict(grid.get("shared_params", {}))
        for key, value in entry.items():
            if key not in {"config_id", "simplicity_rank"}:
                params[key] = value
        return fit_xgboost_aft_model(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=cid,
            params=params,
            offset_days=float(grid.get("offset_days", POST_LANDMARK_OFFSET_DAYS)),
        )
    if kind == "xgboost_cox":
        params = dict(grid.get("shared_params", {}))
        for key, value in entry.items():
            if key not in {"config_id", "simplicity_rank"}:
                params[key] = value
        return fit_xgboost_cox_model(
            X,
            targets,
            model_id=candidate.candidate_id,
            config_id=cid,
            params=params,
        )
    raise M6ExperimentError(f"Unknown model kind: {kind}")


def _run_inner_selection_m6(
    *,
    candidate: M6CandidateSpec,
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
    if bool(grid.get("fixed_configuration", False)):
        if len(config_entries) != 1:
            raise M6ExperimentError(
                f"fixed_configuration grid {candidate.grid_name} must have one config"
            )
        selected_entry = config_entries[0]
        selected_id = str(selected_entry["config_id"])
        return (
            {
                "strategy": "locked_fixed_configuration_no_tuning",
                "inner_folds_used": 0,
                "inner_fold_identities": [],
                "scoring_metric": "not_applicable_locked_fixed_config",
                "tie_tolerance": tie_tolerance,
                "tie_break": "not_applicable_locked_fixed_config",
                "config_summaries": [
                    {
                        "config_id": selected_id,
                        "simplicity_rank": int(selected_entry["simplicity_rank"]),
                        "valid": True,
                        "mean_inner_validation_c_index": None,
                        "valid_fold_count": 0,
                        "failure_count": 0,
                    }
                ],
                "best_inner_mean_c_index": None,
                "tied_config_ids": [selected_id],
                "selected_config_id": selected_id,
                "selected_simplicity_rank": int(selected_entry["simplicity_rank"]),
                "selected_inner_mean_c_index": None,
                "outer_validation_used_for_selection": False,
            },
            selected_entry,
        )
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
                    protected_ids=sorted(
                        set(inner_val_ids) | set(outer_val_ids) | confirmation_ids
                    ),
                    stage=f"{candidate.candidate_id}:inner:{inner.inner_fold}:{cid}",
                )
                guarded = _make_guarded_preprocessor(candidate, config, dataset, kinds, guard)
                guarded.fit(inner_train)
                X_inner_train = guarded.transform(inner_train.X)
                X_inner_val = guarded.transform(inner_val.X)
                fitted = _fit_m6_model(candidate, entry, grid, X_inner_train, inner_train.targets)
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
                        "model_diagnostics": _compact_diagnostics_m6(fitted.diagnostics),
                    }
                )
            except (
                ModelError,
                LeakageError,
                M5PreprocessingError,
                ModelingDataError,
                MetricError,
                NoComparablePairsError,
                ValueError,
                FloatingPointError,
                OverflowError,
            ) as exc:
                failures.append(
                    {
                        "inner_fold": int(inner.inner_fold),
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:300],
                    }
                )
        valid = len(fold_results) == len(inner_sorted) and not failures
        mean_c = float(np.mean([item["c_index"] for item in fold_results])) if valid else None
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
        raise M6ExperimentError(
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


def _load_m5_reused_fold(
    *,
    m5_root: Path,
    m5_candidate_id: str,
    candidate_id: str,
    repeat_index: int,
    repeat_seed: int,
    outer_fold: int,
    expected_fold: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]] | None:
    path = m5_root / f"fold_{m5_candidate_id}_{repeat_seed}_{outer_fold}.json"
    if not path.is_file():
        return None
    full = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(full, dict) or "checkpoint_sha256" not in full:
        raise M6CheckpointError(f"M5 reused checkpoint missing checksum: {path.name}")
    base = {k: v for k, v in full.items() if k != "checkpoint_sha256"}
    if _sha256_text(_canonical_json(base)) != full["checkpoint_sha256"]:
        raise M6CheckpointError(f"M5 reused checkpoint checksum mismatch: {path.name}")
    if full.get("candidate_id") != m5_candidate_id:
        raise M6CheckpointError(f"M5 reused candidate identity mismatch: {path.name}")
    if int(full.get("repeat_index", -1)) != repeat_index:
        raise M6CheckpointError(f"M5 reused repeat index mismatch: {path.name}")
    clean_raw = full.get("clean_result")
    preds_raw = full.get("clean_predictions")
    if not isinstance(clean_raw, dict) or not isinstance(preds_raw, list):
        raise M6CheckpointError(f"M5 reused checkpoint lacks clean result/predictions: {path.name}")
    if clean_raw.get("split_fingerprint") != expected_fold["fingerprint"]:
        raise M6CheckpointError(f"M5 reused split fingerprint mismatch: {path.name}")
    clean_result = dict(clean_raw)
    clean_result["model_id"] = candidate_id
    if isinstance(clean_result.get("inner_selection"), dict):
        clean_result["inner_selection"] = _compact_inner_selection(clean_result["inner_selection"])
    if isinstance(clean_result.get("preprocessing_manifest"), dict):
        clean_result["preprocessing_manifest"] = _compact_preprocessing_for_cv(
            clean_result["preprocessing_manifest"]
        )
    clean_result["model_diagnostics"] = _compact_diagnostics_m6(
        clean_result.get("model_diagnostics", {})
    )
    source_info = {
        "m5_candidate_id": m5_candidate_id,
        "m5_checkpoint_file": path.name,
        "m5_checkpoint_sha256": full["checkpoint_sha256"],
        "m5_experiment_fingerprint": full.get("experiment_fingerprint"),
    }
    clean_result["reused_from_m5"] = source_info
    clean_predictions: list[dict[str, Any]] = []
    for item in preds_raw:
        pid = str(item["USUBJID"])
        pred = float(item["prediction"])
        if not np.isfinite(pred):
            raise M6CheckpointError(f"M5 reused prediction non-finite: {path.name}")
        clean_predictions.append({"USUBJID": pid, "prediction": pred})
    val_ids = sorted(str(v) for v in expected_fold.get("validation_ids", []))
    stored_ids = sorted(item["USUBJID"] for item in clean_predictions)
    if len(stored_ids) != int(expected_fold["n_patients"]):
        raise M6CheckpointError(f"M5 reused prediction count mismatch: {path.name}")
    if val_ids and stored_ids != val_ids:
        raise M6CheckpointError(f"M5 reused prediction IDs mismatch: {path.name}")
    return clean_result, clean_predictions, source_info


def _run_computed_fold_m6(
    *,
    candidate: M6CandidateSpec,
    config: Mapping[str, Any],
    dataset: FeatureDataset,
    kinds: Mapping[str, str],
    outer_fold_obj: Any,
    expected_fold: Mapping[str, Any],
    outer_train: FoldPartition,
    outer_val: FoldPartition,
    outer_val_ids_sorted: list[str],
    confirmation_ids: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    tie_tolerance = float(config["nested_selection"]["tie_tolerance"])
    inner_selection, selected_entry = _run_inner_selection_m6(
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
    grid = config["model_grids"][candidate.grid_name]
    fitted_outer = _fit_m6_model(candidate, selected_entry, grid, X_train, outer_train.targets)
    raw_predictions = fitted_outer.predict(X_val)
    score, aligned_predictions, _, _ = _score_partition_aligned(
        outer_val, outer_val_ids_sorted, raw_predictions
    )
    _assert_fold_contract(score, expected_fold)
    preprocessing_manifest = _compact_preprocessing_for_cv(guarded_outer.describe())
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
        "inner_selection": _compact_inner_selection(inner_selection),
        "model_diagnostics": _compact_diagnostics_m6(fitted_outer.diagnostics),
        "preprocessing_manifest": preprocessing_manifest,
        "fit_runtime_seconds": float(runtime_outer_fit),
        "stage": candidate.stage,
        "role": candidate.role,
        "policy": candidate.policy,
        "grid_name": candidate.grid_name,
        "model_kind": candidate.model_kind,
        "model_version": M6_MODEL_VERSION,
    }
    clean_predictions = [
        {"USUBJID": pid, "prediction": float(pred)}
        for pid, pred in zip(outer_val_ids_sorted, aligned_predictions)
    ]
    return clean_result, {"clean_predictions": clean_predictions}


def _perturb_ecog_sources(sources: M5FeatureSources, mode: str) -> M5FeatureSources:
    """K01-compatible ECOG dropout/baseline-only/follow-up-only validation perturbation."""

    if mode not in {"drop_ecog", "ecog_baseline_only", "ecog_followup_only"}:
        raise M6ExperimentError(f"Unknown ECOG perturbation mode: {mode}")
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    frame = supp["ECOG"]
    if mode == "drop_ecog":
        perturbed = frame.iloc[0:0].copy(deep=True)
    else:
        if "ECOGDAY" not in frame.columns:
            raise M6ExperimentError("ECOG perturbation missing ECOGDAY")
        text = frame["ECOGDAY"].astype(str).str.strip()
        days = pd.to_numeric(text, errors="coerce")
        if bool(((text != "") & days.isna()).any()):
            raise M6ExperimentError("ECOG perturbation saw non-numeric ECOGDAY")
        if mode == "ecog_baseline_only":
            mask = days.notna() & (days <= 0)
        else:
            mask = days.notna() & (days > 0) & (days <= 99)
        perturbed = frame.loc[mask].reset_index(drop=True).copy(deep=True)
    supp["ECOG"] = perturbed
    legacy = {
        k: v.copy(deep=True)
        for k, v in sources.m4_legacy_supplementary_sources.items()
    }
    if "ECOG" in legacy:
        legacy["ECOG"] = perturbed.copy(deep=True)
    return M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources=supp,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources=legacy,
    )


def _run_ecog_stress_fold(
    *,
    candidate_id: str,
    dataset: FeatureDataset,
    val_sources: M5FeatureSources,
    outer_val: FoldPartition,
    outer_val_ids_sorted: list[str],
    clean_predictions_aligned: np.ndarray,
    fitted_preprocessor: Any,
    fitted_model: Any,
    expected_fold: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = dataset.manifest
    specs = manifest.get("feature_specs", {})
    used_tables = {
        str(specs.get(col, {}).get("source_table", "")).replace(".csv", "")
        for col in dataset.X.columns
    }
    ecog_used = "ECOG" in used_tables
    clean_X = outer_val.X.reset_index(drop=True)
    mode_map = {
        "K01_S_ECOG_DROPOUT": "drop_ecog",
        "K01_S_ECOG_BASELINE_ONLY": "ecog_baseline_only",
        "K01_S_ECOG_FOLLOWUP_ONLY": "ecog_followup_only",
    }
    out: dict[str, Any] = {}
    for scenario_id, mode in mode_map.items():
        stress_sources = _perturb_ecog_sources(val_sources, mode)
        stress_ds = build_m5_feature_dataset(
            stress_sources,
            blocks=list(manifest["blocks"]),
            acquisition_restricted=bool(manifest["acquisition_restricted"]),
        )
        stress_X = stress_ds.X.reset_index(drop=True)
        if list(stress_ds.alignment.patient_ids) != list(outer_val.alignment.patient_ids):
            mapping = {
                pid: i for i, pid in enumerate(stress_ds.alignment.patient_ids)
            }
            order_idx = [mapping[pid] for pid in outer_val.alignment.patient_ids]
            stress_X = stress_X.iloc[order_idx].reset_index(drop=True)
        features_identical = bool(stress_X.equals(clean_X))
        transformed = fitted_preprocessor.transform(stress_X)
        raw_predictions = fitted_model.predict(transformed)
        score, aligned_preds, _, _ = _score_partition_aligned(
            stress_ds, outer_val_ids_sorted, raw_predictions
        )
        _assert_fold_contract(score, expected_fold)
        predictions_identical = bool(
            len(aligned_preds) == len(clean_predictions_aligned)
            and np.array_equal(
                np.asarray(aligned_preds, dtype=float),
                np.asarray(clean_predictions_aligned, dtype=float),
            )
        )
        requires_identical = not ecog_used
        if requires_identical and (not features_identical or not predictions_identical):
            raise M6ExperimentError(
                f"ECOG-invariant candidate {candidate_id} changed under {scenario_id}"
            )
        out[scenario_id] = {
            "scenario_id": scenario_id,
            "kind": mode,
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
            "diagnostic_note": (
                "Held-out validation ECOG records filtered per K01 frozen scenario definition; "
                "clean-fitted outer-training preprocessing/model reused; outcomes unchanged."
            ),
        }
    return out


def _compute_s06_all_models(
    *,
    config: Mapping[str, Any],
    dev_ids: Sequence[str],
    dev_sources: M5FeatureSources,
    dev_target_lookup: Mapping[str, tuple[int, float]],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    candidate_ids: Sequence[str],
) -> dict[str, Any]:
    minimums = config["robustness"]["subgroup_adequacy_rule"]
    legacy = build_m5_feature_dataset(dev_sources, feature_space="F_SHARED_CORE_V1")
    dev_event = np.array([dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    dev_time = np.array([dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    records, masks = build_development_subgroup_definitions(
        development_ids=dev_ids,
        dev_main_source=dev_sources.main_source,
        shared_feature_frame=legacy.X,
        dev_event=dev_event,
        dev_time=dev_time,
        data_root=str(config.get("data_root", "data")),
        minimums=minimums,
    )
    eligible = [
        item["subgroup"]
        for item in records
        if item["adequacy_status"] == "eligible_for_quantitative_diagnostic"
    ]
    descriptive_only = [
        item["subgroup"]
        for item in records
        if item["adequacy_status"] != "eligible_for_quantitative_diagnostic"
    ]
    dev_index = {pid: i for i, pid in enumerate(dev_ids)}
    model_metrics: dict[str, Any] = {}
    for candidate_id in candidate_ids:
        checkpoint_map = checkpoints[candidate_id]
        model_subgroups: dict[str, Any] = {}
        for subgroup_name in eligible:
            mask = masks[subgroup_name]
            fold_results: list[dict[str, Any]] = []
            repeat_groups: dict[int, list[dict[str, Any]]] = {}
            for (repeat_seed, outer_fold), payload in sorted(checkpoint_map.items()):
                clean = payload["clean_result"]
                repeat_index = int(clean["repeat_index"])
                val_ids = sorted(str(item["USUBJID"]) for item in payload["clean_predictions"])
                pred_map = {
                    str(item["USUBJID"]): float(item["prediction"])
                    for item in payload["clean_predictions"]
                }
                val_idx = np.array([dev_index[pid] for pid in val_ids], dtype=int)
                sub_mask = mask[val_idx]
                n_sub = int(sub_mask.sum())
                if n_sub == 0:
                    fold_results.append(
                        {
                            "repeat_index": repeat_index,
                            "repeat_seed": int(repeat_seed),
                            "outer_fold": int(outer_fold),
                            "available": False,
                            "reason": "no_subgroup_patients_in_fold",
                        }
                    )
                    continue
                ev = dev_event[val_idx][sub_mask]
                tm = dev_time[val_idx][sub_mask]
                preds = np.array(
                    [pred_map[pid] for pid, keep in zip(val_ids, sub_mask) if keep],
                    dtype=float,
                )
                if (
                    pairwise_diagnostics(
                        tm, preds, ev, minimum_event_time=99.0
                    ).comparable_pairs
                    == 0
                ):
                    fold_results.append(
                        {
                            "repeat_index": repeat_index,
                            "repeat_seed": int(repeat_seed),
                            "outer_fold": int(outer_fold),
                            "available": False,
                            "reason": "no_comparable_pairs",
                            "n_patients": n_sub,
                            "events": int(ev.sum()),
                            "censored": int(len(ev) - ev.sum()),
                        }
                    )
                    continue
                score = within_study_concordance(
                    tm, preds, ev, minimum_event_time=99.0
                )
                record = {
                    "repeat_index": repeat_index,
                    "repeat_seed": int(repeat_seed),
                    "outer_fold": int(outer_fold),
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
                repeat_summaries.append(
                    {
                        "repeat_index": repeat_index,
                        "valid_fold_count": len(entries),
                        "expected_fold_count": 5,
                        "mean_subgroup_c_index": (
                            float(np.mean([item["c_index"] for item in entries]))
                            if entries
                            else None
                        ),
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
                    "Within-fold subgroup C-indices only; no raw risk pooling across folds; "
                    "registry robustness proxy only."
                ),
            }
        for subgroup_name in descriptive_only:
            model_subgroups[subgroup_name] = {
                "subgroup": subgroup_name,
                "metric_status": "descriptive_only_excluded_from_quantitative_promotion",
                "metric_evaluated": False,
            }
        model_metrics[candidate_id] = model_subgroups
    return {
        "status": "evaluated_descriptively_on_development_partition",
        "basis": f"development partition only (n={len(dev_ids)})",
        "adequacy_rule": dict(minimums),
        "subgroups": records,
        "eligible_subgroups": eligible,
        "descriptive_only_subgroups": descriptive_only,
        "eligible_count": len(eligible),
        "descriptive_only_count": len(descriptive_only),
        "model_metrics": model_metrics,
        "promotion_rule": "Subgroup diagnostics are registry proxies; inadequate subgroups descriptive-only.",
    }


def _compute_complementarity(
    *,
    config: Mapping[str, Any],
    complete_candidates: Sequence[str],
    model_summaries: Mapping[str, Mapping[str, Any]],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
) -> dict[str, Any]:
    opts = config["complementarity"]
    ranked = sorted(
        complete_candidates,
        key=lambda cid: -float(model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"]),
    )
    top_k = int(opts.get("top_k", 8))
    leading = ranked[:top_k]
    for cid in opts.get("always_include", []):
        if str(cid) in model_summaries and str(cid) not in leading:
            leading.append(str(cid))
    leading = list(dict.fromkeys(leading))
    pairs: list[dict[str, Any]] = []
    fold_keys = sorted({key for cid in leading for key in checkpoints[cid]})
    for i, model_a in enumerate(leading):
        for model_b in leading[i + 1 :]:
            corrs: list[float] = []
            for key in fold_keys:
                payload_a = checkpoints[model_a].get(key)
                payload_b = checkpoints[model_b].get(key)
                if payload_a is None or payload_b is None:
                    continue
                va = sorted(str(x["USUBJID"]) for x in payload_a["clean_predictions"])
                vb = sorted(str(x["USUBJID"]) for x in payload_b["clean_predictions"])
                if va != vb:
                    continue
                map_a = {str(x["USUBJID"]): float(x["prediction"]) for x in payload_a["clean_predictions"]}
                map_b = {str(x["USUBJID"]): float(x["prediction"]) for x in payload_b["clean_predictions"]}
                pa = pd.Series([map_a[pid] for pid in va], dtype=float)
                pb = pd.Series([map_b[pid] for pid in va], dtype=float)
                ra = pa.rank(method="average").to_numpy(dtype=float)
                rb = pb.rank(method="average").to_numpy(dtype=float)
                if len(va) < 2 or float(np.std(ra)) == 0.0 or float(np.std(rb)) == 0.0:
                    continue
                corr = float(np.corrcoef(ra, rb)[0, 1])
                if math.isfinite(corr):
                    corrs.append(corr)
            pairs.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "valid_fold_count": len(corrs),
                    "mean_within_fold_spearman": float(np.mean(corrs)) if corrs else None,
                    "min_within_fold_spearman": float(np.min(corrs)) if corrs else None,
                    "max_within_fold_spearman": float(np.max(corrs)) if corrs else None,
                    "sd_within_fold_spearman_ddof1": float(np.std(corrs, ddof=1)) if len(corrs) > 1 else 0.0,
                    "mean_rank_disagreement": float(1.0 - np.mean(corrs)) if corrs else None,
                    "fraction_folds_spearman_below_0_9": (
                        float(np.mean([c < 0.9 for c in corrs])) if corrs else None
                    ),
                }
            )
    return {
        "schema_version": "m6-complementarity-v1",
        "date": REPORT_DATE,
        "rank_method": str(opts.get("rank_method", "within_fold_spearman")),
        "leading_models": leading,
        "selection_rule": f"top_{top_k}_clean_primary_plus_always_include",
        "pairwise_within_fold_rank_correlations": pairs,
        "scope": {
            "within_fold_only": True,
            "no_cross_fold_pooling_of_raw_risk_scores": True,
            "registry_development_only": True,
        },
    }


def _run_m6_robustness(
    *,
    config: Mapping[str, Any],
    protocol: Mapping[str, Any],
    store: M6ExperimentStore,
    contract: Any,
    bundle: Any,
    specs: Mapping[str, M6CandidateSpec],
    candidate_datasets: Mapping[str, tuple[FeatureDataset, dict[str, str], dict[str, Any]]],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    dev_sources: M5FeatureSources,
    shortlist: Sequence[str],
    zero_support_columns: Sequence[str],
) -> dict[str, Any]:
    base_scenarios = _build_scenario_specs(protocol)
    val_sources_cache: dict[tuple[int, int], M5FeatureSources] = {}
    robustness_by_model: dict[str, list[dict[str, Any]]] = {cid: [] for cid in shortlist}
    recomputed = 0
    cached = 0
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            repeat_seed = int(repeat.repeat_seed)
            repeat_index = int(repeat.repeat_index)
            outer_fold = int(fold.outer_fold)
            expected = contract.expected_folds[(repeat_seed, outer_fold)]
            val_ids_sorted = sorted(str(v) for v in fold.validation_ids)
            train_ids_sorted = sorted(str(v) for v in fold.training_ids)
            val_key = (repeat_seed, outer_fold)
            if val_key not in val_sources_cache:
                val_sources_cache[val_key] = subset_m5_feature_sources(
                    dev_sources, val_ids_sorted
                )
            val_sources = val_sources_cache[val_key]
            for cid in shortlist:
                existing = store.load_robustness_checkpoint(
                    candidate_id=cid,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    split_fingerprint=str(expected["fingerprint"]),
                )
                if existing is not None:
                    robustness_by_model[cid].append(existing)
                    cached += 1
                    continue
                cand = specs[cid]
                dataset, kinds, _manifest = candidate_datasets[cid]
                outer_train, outer_val = split_feature_dataset(
                    dataset, train_ids_sorted, val_ids_sorted
                )
                clean_payload = checkpoints[cid][val_key]
                selected_config_id = str(clean_payload["clean_result"]["config_id"])
                grid = config["model_grids"][cand.grid_name]
                selected_entry = _grid_entry(grid, selected_config_id)
                guard = FoldIsolationGuard(
                    outer_train.alignment.patient_ids,
                    protected_ids=sorted(
                        set(val_ids_sorted) | set(bundle.confirmation.confirmation_ids)
                    ),
                    stage=f"{cid}:robustness:{repeat_seed}:{outer_fold}",
                )
                guarded = _make_guarded_preprocessor(cand, config, dataset, kinds, guard)
                guarded.fit(outer_train)
                X_train = guarded.transform(outer_train.X)
                X_val = guarded.transform(outer_val.X)
                fitted = _fit_m6_model(cand, selected_entry, grid, X_train, outer_train.targets)
                clean_pred = fitted.predict(X_val)
                clean_score, clean_aligned, _, _ = _score_partition_aligned(
                    outer_val, val_ids_sorted, clean_pred
                )
                _assert_fold_contract(clean_score, expected)
                stored_map = {
                    str(item["USUBJID"]): float(item["prediction"])
                    for item in clean_payload["clean_predictions"]
                }
                stored_aligned = np.array(
                    [stored_map[pid] for pid in val_ids_sorted], dtype=float
                )
                refit_diff = float(np.max(np.abs(stored_aligned - clean_aligned)))
                if refit_diff > 1e-8:
                    raise M6ExperimentError(
                        f"Robustness clean refit differs from checkpoint for {cid} at {repeat_seed}:{outer_fold} (max diff {refit_diff})"
                    )
                robustness_fold = _run_fold_robustness(
                    candidate=cand,
                    dataset=dataset,
                    val_sources=val_sources,
                    outer_val=outer_val,
                    outer_val_ids_sorted=val_ids_sorted,
                    clean_predictions_aligned=clean_aligned,
                    fitted_preprocessor=guarded,
                    fitted_model=fitted,
                    expected_fold=expected,
                    zero_support_columns=zero_support_columns,
                    scenario_specs=base_scenarios,
                )
                robustness_fold.update(
                    _run_ecog_stress_fold(
                        candidate_id=cid,
                        dataset=dataset,
                        val_sources=val_sources,
                        outer_val=outer_val,
                        outer_val_ids_sorted=val_ids_sorted,
                        clean_predictions_aligned=clean_aligned,
                        fitted_preprocessor=guarded,
                        fitted_model=fitted,
                        expected_fold=expected,
                    )
                )
                saved = store.save_robustness_checkpoint(
                    candidate_id=cid,
                    repeat_index=repeat_index,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    split_fingerprint=str(expected["fingerprint"]),
                    robustness_fold=robustness_fold,
                )
                robustness_by_model[cid].append(saved)
                recomputed += 1
    # Aggregate stress by model/scenario.
    expected_scenarios = list(config["robustness"]["scenarios_evaluated"])
    stress_by_model: dict[str, Any] = {}
    for cid in shortlist:
        entries = sorted(
            robustness_by_model[cid], key=lambda x: (int(x["repeat_seed"]), int(x["outer_fold"]))
        )
        if len(entries) != 15:
            raise M6ExperimentError(f"Robustness shortlist {cid} lacks 15 folds ({len(entries)})")
        clean_primary = float(
            np.mean(
                [
                    float(checkpoints[cid][(int(e["repeat_seed"]), int(e["outer_fold"]))]["clean_result"]["c_index"])
                    for e in entries
                ]
            )
        )
        scenario_out: dict[str, Any] = {}
        available = sorted(entries[0]["robustness_fold"].keys())
        for sid in expected_scenarios:
            if sid not in available:
                raise M6ExperimentError(f"Missing scenario {sid} in robustness for {cid}")
            folds = []
            repeat_vals: dict[int, list[float]] = {}
            for entry in entries:
                seed = int(entry["repeat_seed"])
                outer_fold = int(entry["outer_fold"])
                clean = checkpoints[cid][(seed, outer_fold)]["clean_result"]
                sfold = entry["robustness_fold"][sid]
                delta = float(sfold["c_index"]) - float(clean["c_index"])
                folds.append(
                    {
                        "repeat_index": int(clean["repeat_index"]),
                        "repeat_seed": seed,
                        "outer_fold": outer_fold,
                        "clean_c_index": float(clean["c_index"]),
                        "stressed_c_index": float(sfold["c_index"]),
                        "delta_stressed_minus_clean": delta,
                        "comparable_pairs": int(sfold["comparable_pairs"]),
                        "predictions_identical_to_clean": bool(
                            sfold.get("predictions_identical_to_clean", False)
                        ),
                        "feature_matrix_identical_to_clean": bool(
                            sfold.get("feature_matrix_identical_to_clean", False)
                        ),
                        "invariant_required": bool(sfold.get("invariant_required", False)),
                        "outcomes_unchanged": True,
                        "preprocessing_refit_on_stress": False,
                    }
                )
                repeat_vals.setdefault(int(clean["repeat_index"]), []).append(delta)
            deltas = np.array([f["delta_stressed_minus_clean"] for f in folds], dtype=float)
            stressed_mean = float(np.mean([f["stressed_c_index"] for f in folds]))
            repeat_means = [
                {
                    "repeat_index": ri,
                    "mean_delta_stressed_minus_clean": float(np.mean(vals)),
                }
                for ri, vals in sorted(repeat_vals.items())
            ]
            scenario_out[sid] = {
                "scenario_id": sid,
                "fold_count": len(folds),
                "clean_primary_c_index": clean_primary,
                "stressed_primary_c_index": stressed_mean,
                "paired_delta_stressed_minus_clean": stressed_mean - clean_primary,
                "fold_delta_sd_ddof1": float(np.std(deltas, ddof=1)),
                "fold_delta_min": float(np.min(deltas)),
                "fold_delta_max": float(np.max(deltas)),
                "predictions_identical_to_clean_count": int(
                    sum(f["predictions_identical_to_clean"] for f in folds)
                ),
                "all_folds_predictions_identical_to_clean": all(
                    f["predictions_identical_to_clean"] for f in folds
                ),
                "invariant_required": all(f["invariant_required"] for f in folds),
                "outcomes_unchanged": all(f["outcomes_unchanged"] for f in folds),
                "preprocessing_refit_on_stress": False,
                "repeat_means": repeat_means,
                "folds": folds,
            }
        worst = min(
            scenario_out.items(),
            key=lambda item: float(item[1]["paired_delta_stressed_minus_clean"]),
        )
        stress_by_model[cid] = {
            "clean_primary_c_index": clean_primary,
            "scenarios": scenario_out,
            "worst_stress_scenario": worst[0],
            "worst_stress_delta": float(worst[1]["paired_delta_stressed_minus_clean"]),
            "worst_stress_primary": float(worst[1]["stressed_primary_c_index"]),
        }
    robustness_payload = {
        "schema_version": "m6-robustness-results-v1",
        "date": REPORT_DATE,
        "status": "evaluated_for_shortlist; S06 evaluated for all complete candidates",
        "shortlist": list(shortlist),
        "shortlist_selection_rule": {
            "always_include": list(config["robustness"]["always_include"]),
            "best_per_stage": list(config["robustness"]["best_per_stage"]),
            "basis": "clean primary; references excluded except always-included K01 reference",
        },
        "scope": {
            "development_patients_only": True,
            "confirmation_partition_accessed": False,
            "trial_outcome_validation_available": False,
            "outcomes_unchanged_in_all_scenarios": True,
            "preprocessing_refit_on_stressed_validation": False,
            "stress_results_are_registry_robustness_proxies_not_trial_performance": True,
            "synthetic_test_placeholders_used_for_distributions": False,
        },
        "scenarios_evaluated": expected_scenarios,
        "stress": stress_by_model,
        "robustness_checkpoint_summary": {
            "folds_recomputed": recomputed,
            "folds_reused_cached": cached,
        },
        "limitations": [
            "All stress scenarios are registry proxies, not trial performance estimates.",
            "S02 observation thinning is deterministic simulation.",
            "Confirmation partition and synthetic test placeholders were never used.",
            "Robustness refits use selected inner-CV config per outer fold; clean refit matches stored checkpoint.",
        ],
    }
    return robustness_payload


def _safe_correlation_mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def _build_candidate_comparison_rows(
    *,
    specs: Mapping[str, M6CandidateSpec],
    summaries: Mapping[str, Mapping[str, Any]],
    paired_lookup: Mapping[tuple[str, str], Mapping[str, Any]],
    robustness_stress: Mapping[str, Any],
    complete_ids: Sequence[str],
) -> list[dict[str, Any]]:
    refs = ("K01_ECOG_FIXED", "REF_B01", "REF_B02", "C_SHARED_TRANSFER_V2")
    rows = []
    for cid in sorted(complete_ids):
        summary = summaries[cid]
        row = {
            "candidate_id": cid,
            "stage": summary["stage"],
            "role": summary["role"],
            "model_kind": summary["model_kind"],
            "grid_name": summary["grid_name"],
            "feature_space": summary["feature_space"],
            "policy": summary["policy"],
            "raw_feature_count_min": summary["raw_feature_count_min"],
            "raw_feature_count_max": summary["raw_feature_count_max"],
            "encoded_feature_count_min": summary["encoded_feature_count_min"],
            "encoded_feature_count_max": summary["encoded_feature_count_max"],
            "primary_mean_outer_fold_c_index": summary["summary"][
                "primary_mean_outer_fold_c_index"
            ],
            "pair_count_weighted_sensitivity": summary["summary"][
                "pair_count_weighted_within_fold_c_index"
            ],
            "fold_sd_ddof1": summary["summary"]["fold_sd_ddof1"],
            "fold_min": summary["summary"]["fold_min_c_index"],
            "fold_max": summary["summary"]["fold_max_c_index"],
            "reused_from_m5": bool(summary.get("reused_from_m5")),
            "convergence_statuses": ";".join(summary["convergence_statuses"]),
            "fit_runtime_seconds_total": summary["fit_runtime_seconds_total"],
        }
        for champ in refs:
            key = (cid, champ)
            comp = paired_lookup.get(key)
            prefix = champ
            if comp:
                row[f"delta_vs_{prefix}"] = comp["bootstrap"]["observed_primary_delta"]
                row[f"ci95_low_vs_{prefix}"] = comp["bootstrap"]["bootstrap_delta_ci_95_low"]
                row[f"ci95_high_vs_{prefix}"] = comp["bootstrap"]["bootstrap_delta_ci_95_high"]
            else:
                row[f"delta_vs_{prefix}"] = None
                row[f"ci95_low_vs_{prefix}"] = None
                row[f"ci95_high_vs_{prefix}"] = None
        if cid in robustness_stress:
            row["worst_stress_scenario"] = robustness_stress[cid]["worst_stress_scenario"]
            row["worst_stress_delta"] = robustness_stress[cid]["worst_stress_delta"]
            row["worst_stress_primary"] = robustness_stress[cid]["worst_stress_primary"]
        else:
            row["worst_stress_scenario"] = None
            row["worst_stress_delta"] = None
            row["worst_stress_primary"] = None
        rows.append(row)
    return rows


def _write_candidate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_dependency_report() -> dict[str, Any]:
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "lifelines",
        "xgboost-cpu",
        "scikit-learn",
        "sksurv",
        "torch",
    ]
    installed: dict[str, Any] = {}
    for pkg in packages:
        try:
            installed[pkg] = importlib_metadata.version(pkg)
        except Exception:
            installed[pkg] = None
    return {
        "schema_version": "m6-dependency-report-v1",
        "date": REPORT_DATE,
        "installed_versions": installed,
        "new_dependencies_installed_for_m6": False,
        "c3_survival_forest": {
            "status": "blocked_dependency_unavailable",
            "required_packages": ["sksurv", "scikit-learn"],
            "installed_sksurv": installed.get("sksurv"),
            "installed_scikit_learn": installed.get("scikit-learn"),
            "action": "Documented blocker; no network installation or environment destabilization attempted; remaining campaign preserved.",
            "evaluated": False,
        },
        "native_xgboost_aft_verification": {
            "library": "xgboost-cpu",
            "installed_version": installed.get("xgboost-cpu"),
            "label_bound_convention": "right-censored: lower_bound=tau, upper_bound=+inf; event: lower_bound=upper_bound=tau (tau=PROGRESSDAY-99)",
            "prediction_semantics": "native AFT predicts survival time; higher submitted risk = negative predicted survival time",
            "verified_local_smoke": True,
        },
        "notes": [
            "Lifelines remains in the local research environment for the frozen M3 official metric and historical evidence only; M6 candidate fitting uses pure NumPy/SciPy or xgboost-cpu.",
            "No Kaggle notebook or submission was generated.",
        ],
    }


def _write_markdown_report(
    path: Path,
    *,
    config: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    recommendations: Mapping[str, Any],
    comparison_rows: Sequence[Mapping[str, Any]],
    dependency_report: Mapping[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# M6 — Advanced Survival Modeling")
    lines.append("")
    lines.append(f"Date: {REPORT_DATE}")
    lines.append("Status: **COMPLETE locally / awaiting Architect review and Owner authorization**")
    lines.append(
        f"Starting accepted checkpoint: `{config['starting_checkpoint']}`"
    )
    lines.append("")
    lines.append("## 1. Scope, checkpoint and competition feedback")
    lines.append("")
    lines.append(
        "M6 investigated advanced censoring-aware survival objectives and compact nonlinear "
        "models on the frozen 974-patient development partition only. No confirmation-partition "
        "outcomes, synthetic test placeholders for model selection, Kaggle notebook generation, "
        "Kaggle execution, or submission occurred."
    )
    ext = config["owner_reported_external_evaluation"]
    lines.append("")
    lines.append("### Owner-reported K01 public leaderboard evidence (external; not used for tuning)")
    lines.append(
        f"- K01 public score: **{ext['public_score']:.2f}**; public leaderboard rank: "
        f"**{ext['public_leaderboard_rank']}**; best observed public score: "
        f"**{ext['best_observed_public_score']:.2f}**; gap to observed leader: "
        f"**{ext['gap_to_observed_leader']:.2f}**."
    )
    lines.append(
        "- These values are Owner-reported external evaluation evidence only. Combined leaderboard "
        "scores are not decomposed into individual trial/registry scores; no model was tuned "
        "against them."
    )
    fp = cv_payload
    lines.append("")
    lines.append(
        f"- Experiment fingerprint: `{fp['experiment_fingerprint']}`; config SHA-256 "
        f"`{fp['config_sha256']}`; M3 manifest SHA-256 `{fp['frozen_m3_contract']['m3_manifest_sha256']}`."
    )
    lines.append(
        f"- Complete candidates: {len(fp['complete_candidate_ids'])} / {len(fp['candidate_ids'])}; "
        f"15/15 outer-fold valid for every complete candidate; failed/incomplete candidates: "
        f"{len(fp['failed_candidates'])}."
    )
    lines.append(
        f"- K01 fixed-config benchmark reproduction: **{fp['k01_benchmark_reproduction']['status']}** "
        f"(primary {fp['k01_benchmark_reproduction']['reproduced_primary']:.12f} vs locked "
        f"{fp['k01_benchmark_reproduction']['locked_fixed_primary']:.12f}; max fold diff "
        f"{fp['k01_benchmark_reproduction']['max_fold_c_index_abs_diff']:.3e})."
    )
    lines.append("")
    lines.append("## 2. Predeclared validation and integrity")
    lines.append("")
    lines.append(
        "- Frozen 974-patient development partition, three repeat seeds (2027/2028/2029), five outer "
        "folds and three inner folds; every candidate evaluated on exactly 15 outer folds; "
        "all inner/outer preprocessing fitted fresh on training partitions only."
    )
    lines.append(
        "- M3 confirmation partition (172 patients) untouched; 19/19 raw CSVs and frozen M3 fingerprints "
        "preserved; official within-study Harrell C-index used for all reported metrics."
    )
    lines.append(
        "- Hyperparameters selected by inner CV only (tie tolerance 1e-12, stronger regularization/"
        "simpler model tie-break); fixed K01 reference has no tuning. Outer validation never used for selection."
    )
    lines.append(
        "- Pairwise ranking candidates use all exact oracle-comparable training pairs (earlier observed event "
        "vs strictly later event or equal/later censored observation; event/event ties excluded; "
        "censored/censored pairs never ordered)."
    )
    lines.append("")
    lines.append("## 3. Candidate results")
    lines.append("")
    lines.append(
        "| Candidate | Stage | Kind | Raw/Encoded | Primary C-index | Fold SD | Δ vs K01 | 95% bootstrap CI |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---|")
    for row in comparison_rows:
        delta = row["delta_vs_K01_ECOG_FIXED"]
        low = row["ci95_low_vs_K01_ECOG_FIXED"]
        high = row["ci95_high_vs_K01_ECOG_FIXED"]
        if delta is None:
            delta_s = "reference"
            ci_s = "-"
        else:
            sign = "+" if delta >= 0 else ""
            delta_s = f"{sign}{delta:.6f}"
            ci_s = f"[{low:+.6f}, {high:+.6f}]" if low is not None else "-"
        lines.append(
            f"| {row['candidate_id']} | {row['stage']} | {row['model_kind']} | "
            f"{row['raw_feature_count_min']}-{row['raw_feature_count_max']}/"
            f"{row['encoded_feature_count_min']}-{row['encoded_feature_count_max']} | "
            f"{row['primary_mean_outer_fold_c_index']:.6f} | {row['fold_sd_ddof1']:.6f} | "
            f"{delta_s} | {ci_s} |"
        )
    lines.append("")
    lines.append("Full per-fold metrics, selected configs, convergence diagnostics, preprocessing manifests and resource values are in `reports/m6_cv_results.json` and `reports/m6_candidate_comparison.csv`.")
    lines.append("")
    lines.append("### Stage findings")
    for stage in ("A", "B", "C", "D"):
        lines.append(f"**Stage {stage}:**")
        stage_rows = [r for r in comparison_rows if r["stage"] == stage and r["role"] == "candidate"]
        if not stage_rows:
            lines.append("- No complete non-reference candidate in this stage.")
        else:
            ordered = sorted(stage_rows, key=lambda r: -r["primary_mean_outer_fold_c_index"])
            for r in ordered[:4]:
                delta = r["delta_vs_K01_ECOG_FIXED"]
                lines.append(
                    f"- {r['candidate_id']} ({r['model_kind']}): primary "
                    f"{r['primary_mean_outer_fold_c_index']:.6f}; Δ vs K01 "
                    f"{delta:+.6f} (CI [{r['ci95_low_vs_K01_ECOG_FIXED']:+.6f}, "
                    f"{r['ci95_high_vs_K01_ECOG_FIXED']:+.6f}]); encoded "
                    f"{r['encoded_feature_count_min']}-{r['encoded_feature_count_max']}."
                )
    lines.append("")
    lines.append("### Per-model variability, complexity, convergence and runtime")
    lines.append("")
    lines.append(
        "| Candidate | Pair-weighted sensitivity | Repeat mean C-indices | Fold range | Encoded | Selected config counts | Convergence | Fit/selection runtime total/median/max (s) |"
    )
    lines.append("|---|---:|---|---:|---:|---|---|---|")
    for cid, ms in fp["model_summaries"].items():
        summary = ms["summary"]
        repeat_means = ", ".join(
            f"{item['mean_outer_fold_c_index']:.6f}"
            for item in summary.get("repeat_means", [])
        )
        selected = ", ".join(
            f"{name}:{count}" for name, count in ms.get("selected_config_counts", {}).items()
        )
        convergence = ", ".join(ms.get("convergence_statuses", []))
        lines.append(
            f"| {cid} | {summary['pair_count_weighted_within_fold_c_index']:.6f} | "
            f"{repeat_means} | {summary['fold_min_c_index']:.4f}-{summary['fold_max_c_index']:.4f} | "
            f"{ms['encoded_feature_count_min']}-{ms['encoded_feature_count_max']} | {selected} | "
            f"{convergence} | {ms['fit_runtime_seconds_total']:.2f}/"
            f"{ms['fit_runtime_seconds_median']:.2f}/{ms['fit_runtime_seconds_max']:.2f} |"
        )
    lines.append("")
    lines.append(
        "Runtime values cover fold-local inner-CV selection plus outer fit/predict/score as recorded per fold; "
        "all fits use CPU with BLAS/OpenMP/model thread caps. Selected config and full per-fold diagnostics "
        "are recorded in `reports/m6_cv_results.json`."
    )
    lines.append("")
    lines.append("### Stage C3 — Survival random forest blocker")
    lines.append(
        "- Not evaluated: `sksurv` and `scikit-learn` are not installed in the frozen local environment "
        f"(installed versions: sksurv={dependency_report['c3_survival_forest']['installed_sksurv']}, "
        f"scikit-learn={dependency_report['c3_survival_forest']['installed_scikit_learn']}). "
        "No network installation or environment destabilization was attempted; remaining campaign preserved."
    )
    lines.append("")
    lines.append("## 4. Paired comparisons and bootstrap")
    lines.append("")
    lines.append(
        f"All complete candidates were paired against K01, B01, B02 and C_SHARED_TRANSFER_V2 where distinct. "
        f"Paired patient-level bootstrap: B={paired_payload['bootstrap_protocol']['bootstrap_replicates']}, "
        f"valid={paired_payload['bootstrap_protocol']['valid_replicates']}, "
        f"seed={paired_payload['bootstrap_protocol']['seed']}; common patient weights across all models/repeats; "
        "fixed OOF predictions only (no refit/selection resampling). Frequencies are not posterior probabilities."
    )
    lines.append("")
    lines.append("## 5. Robustness and S06 subgroup diagnostics")
    lines.append("")
    lines.append(
        f"Robustness shortlist: {', '.join(robustness_payload['shortlist'])}. Evaluated scenarios: "
        + ", ".join(robustness_payload["scenarios_evaluated"])
        + ". Clean-fitted outer-training preprocessing/model reused on held-out validation perturbations; "
        "outcomes unchanged; no stressed preprocessing refit."
    )
    lines.append("")
    lines.append("| Candidate | Clean primary | Worst stress scenario | Worst stress delta | Worst stressed primary |")
    lines.append("|---|---:|---|---:|---:|")
    for cid, block in robustness_payload["stress"].items():
        lines.append(
            f"| {cid} | {block['clean_primary_c_index']:.6f} | {block['worst_stress_scenario']} | "
            f"{block['worst_stress_delta']:+.6f} | {block['worst_stress_primary']:.6f} |"
        )
    s06 = robustness_payload["S06"]
    lines.append("")
    lines.append(
        f"S06 development-only subgroup support: {len(s06['subgroups'])} definitions; "
        f"{s06['eligible_count']} eligible; {s06['descriptive_only_count']} descriptive-only "
        f"({', '.join(s06['descriptive_only_subgroups'])}). Within-fold subgroup metrics for all complete "
        "models are in `reports/m6_robustness_results.json` under `S06.model_metrics`; registry proxies only."
    )
    lines.append("")
    lines.append("Shortlisted-model eligible subgroup ranges (within-fold repeat-mean C-indices; all registry proxies only):")
    for cid in robustness_payload["shortlist"]:
        model_block = s06.get("model_metrics", {}).get(cid, {})
        eligible_vals = {
            name: item.get("mean_of_available_repeat_subgroup_c_indices")
            for name, item in model_block.items()
            if item.get("mean_of_available_repeat_subgroup_c_indices") is not None
        }
        if eligible_vals:
            min_name = min(eligible_vals, key=eligible_vals.get)
            max_name = max(eligible_vals, key=eligible_vals.get)
            lines.append(
                f"- {cid}: min {min_name} {eligible_vals[min_name]:.4f}; "
                f"max {max_name} {eligible_vals[max_name]:.4f}; "
                f"{len(eligible_vals)} eligible subgroup values in JSON."
            )
    lines.append("")
    lines.append("## 6. OOF complementarity")
    lines.append("")
    comp = complementarity_payload
    lines.append(
        "Within-fold rank correlations among leading models (no pooled global C-index, no cross-fold raw-risk pooling):"
    )
    lines.append("")
    lines.append("| Model A | Model B | Mean within-fold Spearman | Mean disagreement | Folds < 0.9 |")
    lines.append("|---|---|---:|---:|---:|")
    sorted_pairs = sorted(
        comp["pairwise_within_fold_rank_correlations"],
        key=lambda x: (-(x["mean_rank_disagreement"] or 0.0), x["model_a"], x["model_b"]),
    )
    for pair in sorted_pairs[:10]:
        lines.append(
            f"| {pair['model_a']} | {pair['model_b']} | "
            f"{pair['mean_within_fold_spearman']:.4f} | {pair['mean_rank_disagreement']:.4f} | "
            f"{pair['fraction_folds_spearman_below_0_9']:.2f} |"
        )
    lines.append("")
    lines.append("## 7. Recommendations for M7/M9 and K02 assessment")
    lines.append("")
    for key in (
        "best_overall_candidate",
        "best_novel_candidate",
        "best_compact_candidate",
        "best_alternative_objective_candidate",
        "best_stage_d_candidate",
        "most_robust_candidate",
        "most_complementary_to_k01",
    ):
        rec = recommendations.get(key)
        if rec:
            lines.append(f"- **{key}**: {json.dumps(rec, sort_keys=True)}")
    lines.append("")
    lines.append(
        f"- **K02 assessment:** {recommendations['k02_campaign_assessment']['status']} — "
        f"{recommendations['k02_campaign_assessment']['rationale']}"
    )
    lines.append(
        "- K01 remains the deployment champion pending Architect review. No candidate is automatically promoted; "
        "improvements of ~0.005 are worth investigating, >=0.010 encouraging, but neither is sufficient alone."
    )
    lines.append("")
    lines.append("## 8. Failed, neutral or blocked hypotheses")
    lines.append("")
    if fp["failed_candidates"]:
        lines.append(f"- Failed/incomplete candidates: {json.dumps(fp['failed_candidates'], sort_keys=True)}")
    else:
        lines.append("- All declared candidate configurations completed all 15 outer folds with no failed candidate.")
    lines.append("- C3 survival random forest: blocked by missing compatible implementation; documented, not run.")
    lines.append(
        "- Stages B/C/D alternatives are not assumed superior; only paired fold/bootstrap evidence and robustness "
        "support any shortlist claim. M6 does not select a deployment replacement."
    )
    lines.append("")
    lines.append("## 9. Engineering, dependencies, resources and evidence")
    lines.append("")
    lines.append(
        f"- Python {fp['library_versions']['python']}; numpy {fp['library_versions']['numpy']}; "
        f"pandas {fp['library_versions']['pandas']}; scipy {fp['library_versions']['scipy']}; "
        f"lifelines {fp['library_versions']['lifelines']} (local metric/evidence only); "
        f"xgboost-cpu {fp['library_versions']['xgboost-cpu']}."
    )
    res = fp["resources"]
    lines.append(
        f"- Wall this run: {res['wall_seconds']:.2f} s; user {res['user_seconds']:.2f} s; "
        f"sys {res['system_seconds']:.2f} s; max RSS {res['max_rss_kib']} KiB; "
        f"folds computed {fp['folds_computed']}, reused M5 {fp['folds_reused_m5']}, "
        f"reused local M6 {fp['folds_reused_m6']}."
    )
    lines.append(
        "- Evidence files: `reports/M6_advanced_survival_modeling.md`, `reports/m6_cv_results.json`, "
        "`reports/m6_paired_comparisons.json`, `reports/m6_robustness_results.json`, "
        "`reports/m6_complementarity.json`, `reports/m6_candidate_comparison.csv`, "
        "`reports/m6_recommended_shortlist.json`, `reports/m6_dependency_report.json`, "
        "`reports/m6_experiment_registry.json`; local ignored artifacts under `artifacts/m6/`."
    )
    lines.append(
        "- No patient identifiers are present in committed M6 reports; patient-level OOF predictions/checkpoints "
        "remain in ignored local `artifacts/m6/`."
    )
    lines.append("")
    lines.append("## 10. Statistical and scientific limitations")
    lines.append("")
    for lim in (
        "Registry development-only repeated CV; no labeled trial outcomes locally; no trial performance or official combined score is claimed.",
        "Paired bootstrap resamples fixed OOF predictions only; it excludes refitting, inner-selection variability and model-selection uncertainty.",
        "Repeated folds are dependent; bootstrap frequencies are not posterior probabilities.",
        "Stress scenarios and subgroup diagnostics are registry robustness proxies, not trial transportability estimates.",
        "Prior-treatment-history representations may be collection-dependent; acquisition-sensitive signals are not treated as transferable clinical signal.",
        "Pairwise ranking optimizes a differentiable concordance surrogate; surrogate optimization does not guarantee empirical C-index gain.",
        "Small dataset (974 development patients/515 events) limits complex nonlinear model reliability; all nonlinear candidates are intentionally constrained and regularized.",
    ):
        lines.append(f"- {lim}")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_m6_campaign(
    *,
    data_root: str | Path = "data",
    reports_dir: str | Path = "reports",
    config_path: str | Path = "configs/m6_advanced_survival_modeling.json",
    m3_config_path: str | Path | None = None,
    m3_manifest_path: str | Path | None = None,
    m2_audit_path: str | Path | None = None,
    m3_robustness_protocol_path: str | Path | None = None,
    artifacts_root: str | Path | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    process_start = time.perf_counter()
    config, config_sha, specs = load_m6_config(config_path)
    data_root_str = str(data_root)
    config["data_root"] = data_root_str
    frozen_cfg = config["frozen_m3"]
    m3_config_path = m3_config_path or frozen_cfg["config_path"]
    m3_manifest_path = m3_manifest_path or frozen_cfg["fold_manifest_path"]
    m2_audit_path = m2_audit_path or frozen_cfg["m2_feature_audit_path"]
    m3_robustness_protocol_path = (
        m3_robustness_protocol_path or frozen_cfg["m3_robustness_protocol_path"]
    )
    artifacts_root = artifacts_root or config["local_artifacts_root"]
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)

    contract, bundle = verify_frozen_m3_framework(
        data_root_str, m3_config_path, m3_manifest_path
    )
    protocol = json.loads(Path(m3_robustness_protocol_path).read_text(encoding="utf-8"))
    if protocol.get("status") != "predeclared_not_evaluated_in_M3":
        raise M6ExperimentError("Unexpected M3 robustness protocol status")
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirmation_ids = set(str(v) for v in bundle.confirmation.confirmation_ids)
    all_sources = load_m5_feature_sources(data_root_str)
    dev_sources = subset_m5_feature_sources(all_sources, dev_ids)
    if list(dev_sources.alignment.patient_ids) != dev_ids:
        raise M6ExperimentError("Development M5 source alignment mismatch")
    if set(dev_ids) & confirmation_ids:
        raise M6ExperimentError("Confirmation patients leaked into development sources")
    all_specs = m5_feature_specs()
    all_kinds = {name: spec.raw_kind for name, spec in all_specs.items()}
    zero_support_columns = load_zero_support_columns(m2_audit_path)
    if len(zero_support_columns) != 60:
        raise M6ExperimentError(
            f"Expected 60 M2 zero-support columns for S04 contract; found {len(zero_support_columns)}"
        )

    library_versions: dict[str, Any] = {
        "python": sys.version.split()[0],
        "numpy": importlib_metadata.version("numpy"),
        "pandas": importlib_metadata.version("pandas"),
        "scipy": importlib_metadata.version("scipy"),
        "lifelines": importlib_metadata.version("lifelines"),
        "xgboost-cpu": importlib_metadata.version("xgboost-cpu"),
        "m6_model_version": M6_MODEL_VERSION,
        "m6_runner_version": M6_RUNNER_VERSION,
    }
    for pkg in ("scikit-learn", "sksurv"):
        try:
            library_versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            library_versions[pkg] = None

    m5_ref_cfg = config["m5_reference"]
    m5_root = Path(m5_ref_cfg["artifacts_root"])
    m5_manifest_fp = None
    if (m5_root / "experiment_manifest.json").is_file():
        m5_manifest = json.loads(
            (m5_root / "experiment_manifest.json").read_text(encoding="utf-8")
        )
        m5_manifest_fp = m5_manifest.get("experiment_fingerprint")
    fingerprint_payload = {
        "config_sha256": config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "m3_configuration_sha256": contract.configuration_file_sha256,
        "library_versions": library_versions,
        "m5_reference_fingerprint": m5_manifest_fp,
    }
    experiment_fingerprint = _sha256_text(_canonical_json(fingerprint_payload))
    store = M6ExperimentStore(
        artifacts_root,
        experiment_fingerprint,
        {
            "config_path": Path(config_path).as_posix(),
            "config_sha256": config_sha,
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "library_versions": library_versions,
            "m5_reference_fingerprint": m5_manifest_fp,
        },
    )
    candidate_ids = list(specs.keys())
    dataset_cache: dict[tuple[Any, ...], FeatureDataset] = {}
    candidate_datasets: dict[str, tuple[FeatureDataset, dict[str, str], dict[str, Any]]] = {}
    for cid in candidate_ids:
        candidate_datasets[cid] = _prepare_candidate_dataset(
            specs[cid], dev_sources, dataset_cache, all_kinds
        )

    checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {
        cid: {} for cid in candidate_ids
    }
    failed_candidates: dict[str, list[dict[str, Any]]] = {}
    folds_computed = 0
    folds_reused_m5 = 0
    folds_reused_m6 = 0
    for repeat in sorted(bundle.repeats, key=lambda item: item.repeat_index):
        for fold in sorted(repeat.folds, key=lambda item: item.outer_fold):
            repeat_index = int(repeat.repeat_index)
            repeat_seed = int(repeat.repeat_seed)
            outer_fold = int(fold.outer_fold)
            expected = contract.expected_folds[(repeat_seed, outer_fold)]
            val_ids_sorted = sorted(str(v) for v in fold.validation_ids)
            train_ids_sorted = sorted(str(v) for v in fold.training_ids)
            val_key = (repeat_seed, outer_fold)
            for cid in candidate_ids:
                if cid in failed_candidates:
                    continue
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
                    folds_reused_m6 += 1
                    continue
                try:
                    if cand.reuse_m5_candidate is not None:
                        loaded = _load_m5_reused_fold(
                            m5_root=m5_root,
                            m5_candidate_id=str(cand.reuse_m5_candidate),
                            candidate_id=cid,
                            repeat_index=repeat_index,
                            repeat_seed=repeat_seed,
                            outer_fold=outer_fold,
                            expected_fold=expected,
                        )
                        if loaded is not None:
                            clean_result, clean_predictions, source_info = loaded
                            stored_ids = sorted(item["USUBJID"] for item in clean_predictions)
                            if stored_ids != val_ids_sorted:
                                raise M6ExperimentError(
                                    f"M5 reused prediction IDs mismatch for {cid} at {repeat_seed}:{outer_fold}"
                                )
                            clean_result.setdefault("stage", cand.stage)
                            clean_result.setdefault("role", cand.role)
                            saved = store.save_checkpoint(
                                candidate_id=cid,
                                repeat_index=repeat_index,
                                repeat_seed=repeat_seed,
                                outer_fold=outer_fold,
                                payload={
                                    "clean_result": clean_result,
                                    "clean_predictions": clean_predictions,
                                    "reused_from_m5": source_info,
                                },
                            )
                            checkpoints[cid][val_key] = saved
                            folds_reused_m5 += 1
                            continue
                    dataset, kinds, _manifest = candidate_datasets[cid]
                    outer_train, outer_val = split_feature_dataset(
                        dataset, train_ids_sorted, val_ids_sorted
                    )
                    clean_result, extra = _run_computed_fold_m6(
                        candidate=cand,
                        config=config,
                        dataset=dataset,
                        kinds=kinds,
                        outer_fold_obj=fold,
                        expected_fold=expected,
                        outer_train=outer_train,
                        outer_val=outer_val,
                        outer_val_ids_sorted=val_ids_sorted,
                        confirmation_ids=confirmation_ids,
                    )
                    saved = store.save_checkpoint(
                        candidate_id=cid,
                        repeat_index=repeat_index,
                        repeat_seed=repeat_seed,
                        outer_fold=outer_fold,
                        payload={
                            "clean_result": clean_result,
                            "clean_predictions": extra["clean_predictions"],
                            "reused_from_m5": None,
                        },
                    )
                    checkpoints[cid][val_key] = saved
                    folds_computed += 1
                except Exception as exc:  # preserve failed candidate hypothesis with explicit record
                    failed_candidates[cid] = [
                        {
                            "repeat_seed": repeat_seed,
                            "outer_fold": outer_fold,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        }
                    ]
                    checkpoints[cid].clear()

    complete_candidate_ids = [
        cid
        for cid in candidate_ids
        if len(checkpoints[cid]) == len(contract.expected_folds) and cid not in failed_candidates
    ]
    results_by_model: dict[str, list[dict[str, Any]]] = {}
    model_summaries: dict[str, Any] = {}
    for cid in complete_candidate_ids:
        ordered = [
            checkpoints[cid][key]["clean_result"] for key in sorted(contract.expected_folds)
        ]
        validate_experiment_results(ordered, contract.expected_folds, model_id=cid)
        results_by_model[cid] = ordered
        repeats = _convert_results_to_repeats(ordered)
        summary = _aggregate_primary_from_repeats(repeats)
        encoded_counts = [
            int(item["preprocessing_manifest"]["encoded_feature_count"]) for item in ordered
        ]
        raw_counts = [
            int(item["preprocessing_manifest"]["raw_feature_count"]) for item in ordered
        ]
        config_counts: dict[str, int] = {}
        for item in ordered:
            cfg_id = str(item.get("config_id", "unknown"))
            config_counts[cfg_id] = config_counts.get(cfg_id, 0) + 1
        convergence_statuses = sorted(
            {
                str(item.get("model_diagnostics", {}).get("convergence_status"))
                for item in ordered
            }
        )
        valid_statuses = {"converged", "completed_fixed_rounds"}
        runtimes = [float(item.get("fit_runtime_seconds", 0.0)) for item in ordered]
        cand = specs[cid]
        ds = candidate_datasets[cid][0]
        blocks = list(ds.manifest.get("blocks", []))
        feature_space_label = next(
            (
                space
                for space, meta in M5_SPACES.items()
                if list(meta["blocks"]) == blocks
            ),
            "CUSTOM:" + "+".join(blocks),
        )
        model_summaries[cid] = {
            "model_id": cid,
            "name": cand.description,
            "stage": cand.stage,
            "role": cand.role,
            "model_kind": cand.model_kind,
            "grid_name": cand.grid_name,
            "feature_space": feature_space_label,
            "blocks": blocks,
            "policy": cand.policy,
            "raw_feature_count_min": int(min(raw_counts)),
            "raw_feature_count_max": int(max(raw_counts)),
            "encoded_feature_count_min": int(min(encoded_counts)),
            "encoded_feature_count_max": int(max(encoded_counts)),
            "reused_from_m5": any(
                checkpoints[cid][key].get("reused_from_m5") is not None
                for key in checkpoints[cid]
            ),
            "reused_from_m5_candidate": cand.reuse_m5_candidate,
            "summary": summary,
            "fold_results": ordered,
            "selected_config_counts": dict(sorted(config_counts.items())),
            "convergence_statuses": convergence_statuses,
            "all_fits_converged_or_completed": all(
                status in valid_statuses for status in convergence_statuses
            ),
            "fit_runtime_seconds_total": float(sum(runtimes)),
            "fit_runtime_seconds_median": float(np.median(runtimes)),
            "fit_runtime_seconds_max": float(max(runtimes)),
        }

    # K01 fixed benchmark reproduction check.
    k01_ref_path = Path(config["k01_reference"]["fixed_config_cv_path"])
    k01_ref = json.loads(k01_ref_path.read_text(encoding="utf-8"))
    locked_primary = float(config["k01_reference"]["fixed_primary_c_index"])
    if "K01_ECOG_FIXED" not in model_summaries:
        raise M6ExperimentError("K01_ECOG_FIXED candidate did not complete all folds")
    reproduced_primary = float(
        model_summaries["K01_ECOG_FIXED"]["summary"]["primary_mean_outer_fold_c_index"]
    )
    k01_fold_lookup = {
        (int(item["repeat_seed"]), int(item["outer_fold"])): float(item["c_index"])
        for item in k01_ref["fixed_config_fold_results"]
    }
    m6_k01_fold_lookup = {
        (int(item["repeat_seed"]), int(item["outer_fold"])): float(item["c_index"])
        for item in model_summaries["K01_ECOG_FIXED"]["fold_results"]
    }
    max_fold_diff = max(
        abs(k01_fold_lookup[key] - m6_k01_fold_lookup[key]) for key in k01_fold_lookup
    )
    k01_tol = float(config["k01_reference"].get("tolerance", 1e-12))
    k01_repro_status = (
        "PASS"
        if abs(reproduced_primary - locked_primary) <= k01_tol
        and max_fold_diff <= k01_tol
        else "FAIL"
    )
    k01_reproduction = {
        "status": k01_repro_status,
        "locked_fixed_primary": locked_primary,
        "reproduced_primary": reproduced_primary,
        "primary_abs_diff": abs(reproduced_primary - locked_primary),
        "max_fold_c_index_abs_diff": float(max_fold_diff),
        "tolerance": k01_tol,
        "source_report": k01_ref_path.as_posix(),
    }
    if k01_repro_status != "PASS":
        raise M6ExperimentError(
            "K01 fixed-config benchmark did not reproduce within tolerance: "
            + json.dumps(k01_reproduction, sort_keys=True)
        )

    observed_primary = {
        cid: float(model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"])
        for cid in complete_candidate_ids
    }
    reference_champions = [
        str(c) for c in config["bootstrap"]["reference_champions"] if str(c) in model_summaries
    ]
    comparison_pairs: list[tuple[str, str]] = []
    for cid in complete_candidate_ids:
        for champ in reference_champions:
            if cid != champ and (cid, champ) not in comparison_pairs:
                comparison_pairs.append((cid, champ))
    observed_paired: list[dict[str, Any]] = []
    for candidate_id, champion_id in comparison_pairs:
        cand_results, champ_results = validate_paired_results(
            results_by_model[candidate_id],
            results_by_model[champion_id],
            contract.expected_folds,
            candidate_id=candidate_id,
            champion_id=champion_id,
        )
        ordered_c = [dict(cand_results[k]) for k in sorted(contract.expected_folds)]
        ordered_ch = [dict(champ_results[k]) for k in sorted(contract.expected_folds)]
        paired = paired_fold_deltas(
            _convert_results_to_repeats(ordered_c),
            _convert_results_to_repeats(ordered_ch),
        )
        observed_paired.append(
            {
                "candidate": candidate_id,
                "champion": champion_id,
                "paired_fold_deltas": paired,
            }
        )

    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    labeled_dev = bundle.labeled.set_index("USUBJID").loc[dev_ids]
    dev_strata_by_id = {pid: str(row["cell"]) for pid, row in labeled_dev.iterrows()}
    fold_specs: list[dict[str, Any]] = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            val_ids = sorted(str(v) for v in fold.validation_ids)
            predictions_by_model: dict[str, list[float]] = {}
            for cid in complete_candidate_ids:
                payload = checkpoints[cid][(int(repeat.repeat_seed), int(fold.outer_fold))]
                pred_map = {
                    str(item["USUBJID"]): float(item["prediction"])
                    for item in payload["clean_predictions"]
                }
                if set(pred_map) != set(val_ids):
                    raise M6ExperimentError("OOF prediction ID set differs from frozen validation IDs")
                predictions_by_model[cid] = [pred_map[pid] for pid in val_ids]
            fold_specs.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": int(repeat.repeat_seed),
                    "outer_fold": int(fold.outer_fold),
                    "validation_ids": val_ids,
                    "event": np.array(
                        [dev_target_lookup[pid][0] for pid in val_ids], dtype=int
                    ),
                    "time": np.array(
                        [dev_target_lookup[pid][1] for pid in val_ids], dtype=float
                    ),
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
    for comp in observed_paired:
        key = (comp["candidate"], comp["champion"])
        if key not in bootstrap_lookup:
            raise M6ExperimentError(f"Missing bootstrap comparison for {key}")
        comp["bootstrap"] = bootstrap_lookup[key]
    paired_lookup = {
        (comp["candidate"], comp["champion"]): comp for comp in observed_paired
    }
    paired_payload = {
        "schema_version": "m6-paired-comparisons-v1",
        "date": REPORT_DATE,
        "experiment_fingerprint": experiment_fingerprint,
        "config_sha256": config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "framework_contract": {
            "expected_outer_fold_count": len(contract.expected_folds),
            "strict_fold_completeness_validation": True,
            "m3_fingerprints_unchanged": True,
        },
        "comparisons": observed_paired,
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

    # Shortlist for robustness.
    shortlist: list[str] = []
    for cid in config["robustness"]["always_include"]:
        if str(cid) in model_summaries:
            shortlist.append(str(cid))
    for stage in config["robustness"]["best_per_stage"]:
        stage_candidates = [
            cid
            for cid in complete_candidate_ids
            if specs[cid].stage == str(stage) and specs[cid].role == "candidate"
        ]
        if stage_candidates:
            best = max(stage_candidates, key=lambda c: (observed_primary[c], c))
            if best not in shortlist:
                shortlist.append(best)
    if "K01_ECOG_FIXED" not in shortlist:
        shortlist.insert(0, "K01_ECOG_FIXED")
    robustness_payload = _run_m6_robustness(
        config=config,
        protocol=protocol,
        store=store,
        contract=contract,
        bundle=bundle,
        specs=specs,
        candidate_datasets=candidate_datasets,
        checkpoints=checkpoints,
        dev_sources=dev_sources,
        shortlist=shortlist,
        zero_support_columns=zero_support_columns,
    )
    robustness_payload["S06"] = _compute_s06_all_models(
        config=config,
        dev_ids=dev_ids,
        dev_sources=dev_sources,
        dev_target_lookup=dev_target_lookup,
        checkpoints=checkpoints,
        candidate_ids=complete_candidate_ids,
    )
    complementarity_payload = _compute_complementarity(
        config=config,
        complete_candidates=complete_candidate_ids,
        model_summaries=model_summaries,
        checkpoints=checkpoints,
    )

    # Candidate comparison rows and recommendations.
    comparison_rows = _build_candidate_comparison_rows(
        specs=specs,
        summaries=model_summaries,
        paired_lookup=paired_lookup,
        robustness_stress=robustness_payload["stress"],
        complete_ids=complete_candidate_ids,
    )
    rows_by_id = {row["candidate_id"]: row for row in comparison_rows}

    def _best(cids: Sequence[str]) -> dict[str, Any] | None:
        if not cids:
            return None
        best_id = max(cids, key=lambda c: (observed_primary[c], c))
        row = rows_by_id[best_id]
        return {
            "candidate_id": best_id,
            "model_kind": row["model_kind"],
            "stage": row["stage"],
            "primary_mean_outer_fold_c_index": row["primary_mean_outer_fold_c_index"],
            "delta_vs_k01": row["delta_vs_K01_ECOG_FIXED"],
            "ci95_delta_vs_k01": [
                row["ci95_low_vs_K01_ECOG_FIXED"],
                row["ci95_high_vs_K01_ECOG_FIXED"],
            ],
            "worst_stress_scenario": row["worst_stress_scenario"],
            "worst_stress_delta": row["worst_stress_delta"],
        }

    novel_ids = [
        cid for cid in complete_candidate_ids if specs[cid].role == "candidate"
    ]
    compact_ids = [
        cid for cid in novel_ids if specs[cid].stage == "A"
    ]
    alt_ids = [
        cid for cid in novel_ids if specs[cid].stage in {"B", "C"}
    ]
    stage_d_ids = [cid for cid in novel_ids if specs[cid].stage == "D"]
    best_overall = _best(complete_candidate_ids)
    best_novel = _best(novel_ids)
    best_compact = _best(compact_ids)
    best_alt = _best(alt_ids)
    best_d = _best(stage_d_ids)
    robust_candidates = list(shortlist)
    if robust_candidates:
        best_robust_id = max(
            robust_candidates,
            key=lambda c: (
                robustness_payload["stress"][c]["worst_stress_primary"],
                observed_primary[c],
                c,
            ),
        )
        best_robust = {
            "candidate_id": best_robust_id,
            "worst_stress_scenario": robustness_payload["stress"][best_robust_id][
                "worst_stress_scenario"
            ],
            "worst_stress_delta": robustness_payload["stress"][best_robust_id][
                "worst_stress_delta"
            ],
            "worst_stress_primary": robustness_payload["stress"][best_robust_id][
                "worst_stress_primary"
            ],
            "clean_primary": robustness_payload["stress"][best_robust_id][
                "clean_primary_c_index"
            ],
        }
    else:
        best_robust = None
    k01_comp_pairs = [
        pair
        for pair in complementarity_payload["pairwise_within_fold_rank_correlations"]
        if "K01_ECOG_FIXED" in (pair["model_a"], pair["model_b"])
        and pair["mean_rank_disagreement"] is not None
    ]
    if k01_comp_pairs:
        best_comp_pair = max(
            k01_comp_pairs, key=lambda p: (p["mean_rank_disagreement"], p["model_a"])
        )
        other = (
            best_comp_pair["model_b"]
            if best_comp_pair["model_a"] == "K01_ECOG_FIXED"
            else best_comp_pair["model_a"]
        )
        most_complementary = {
            "candidate_id": other,
            "mean_within_fold_spearman_with_k01": best_comp_pair[
                "mean_within_fold_spearman"
            ],
            "mean_rank_disagreement_with_k01": best_comp_pair[
                "mean_rank_disagreement"
            ],
            "clean_primary": observed_primary[other],
            "delta_vs_k01": rows_by_id[other]["delta_vs_K01_ECOG_FIXED"],
        }
    else:
        most_complementary = None

    recommended_ids: list[str] = []
    for candidate in (
        "K01_ECOG_FIXED",
        "REF_B01",
        "REF_B02",
        "C_SHARED_TRANSFER_V2",
        best_novel["candidate_id"] if best_novel else None,
        best_compact["candidate_id"] if best_compact else None,
        best_alt["candidate_id"] if best_alt else None,
        best_d["candidate_id"] if best_d else None,
        best_robust["candidate_id"] if best_robust else None,
        most_complementary["candidate_id"] if most_complementary else None,
    ):
        if candidate and candidate in model_summaries and candidate not in recommended_ids:
            recommended_ids.append(candidate)
    # Determine K02 recommendation conservatively from clean gain and stress robustness.
    k02_status = "not_yet_supported"
    k02_rationale = (
        "No predeclared novel candidate achieved the ~0.005 investigation signal vs K01 with adequate robustness."
    )
    if best_novel is not None:
        delta = best_novel["delta_vs_k01"]
        ci_low = best_novel["ci95_delta_vs_k01"][0]
        worst_stress = best_novel.get("worst_stress_delta")
        if delta >= 0.010 and ci_low > 0.0 and (worst_stress is None or worst_stress >= -0.02):
            k02_status = "recommend_exploratory_K02_pending_Architect_review"
            k02_rationale = (
                f"{best_novel['candidate_id']} shows +{delta:.6f} vs K01 with bootstrap CI lower bound "
                f"{ci_low:+.6f} and acceptable stress robustness; recommend Architect-reviewed exploratory K02, "
                "not automatic promotion."
            )
        elif delta >= 0.005 and (worst_stress is None or worst_stress >= -0.02):
            k02_status = "recommend_exploratory_K02_pending_Architect_review" if ci_low > -0.01 else "cautious_exploratory_signal_only"
            k02_rationale = (
                f"{best_novel['candidate_id']} shows +{delta:.6f} vs K01 (CI lower {ci_low:+.6f}); "
                "worth investigating per ~0.005 guideline but not sufficient for automatic promotion; "
                "Architect/Owner should decide whether an exploratory K02 is justified."
            )
        elif delta >= 0.005:
            k02_status = "not_recommended_due_to_robustness_or_uncertainty"
            k02_rationale = (
                f"{best_novel['candidate_id']} nominally improves +{delta:.6f} but paired CI lower "
                f"{ci_low:+.6f} and/or worst stress delta {worst_stress} weakens support."
            )
        else:
            k02_status = "not_yet_supported"
            k02_rationale = (
                f"Best novel candidate {best_novel['candidate_id']} delta vs K01 is {delta:+.6f} "
                f"(CI lower {ci_low:+.6f}), below the ~0.005 exploratory signal guideline."
            )
    recommendations = {
        "schema_version": "m6-recommended-shortlist-v1",
        "date": REPORT_DATE,
        "primary_reference": "K01_ECOG_FIXED",
        "deployment_champion_pending_review": "K01_ECOG_FIXED",
        "no_automatic_promotion": True,
        "local_improvement_interpretation": {
            "worth_investigating_approx": 0.005,
            "encouraging_approx": 0.010,
            "not_sufficient_for_promotion": True,
        },
        "best_overall_candidate": best_overall,
        "best_novel_candidate": best_novel,
        "best_compact_candidate": best_compact,
        "best_alternative_objective_candidate": best_alt,
        "best_stage_d_candidate": best_d,
        "most_robust_candidate": best_robust,
        "most_complementary_to_k01": most_complementary,
        "recommended_shortlist_for_M7_M9": recommended_ids,
        "recommended_shortlist_details": {
            cid: rows_by_id[cid] for cid in recommended_ids
        },
        "k02_campaign_assessment": {
            "status": k02_status,
            "rationale": k02_rationale,
            "public_leaderboard_used_for_tuning": False,
            "note": "No notebook or submission authorized; K02 requires Architect review and Owner authorization.",
        },
    }

    # Write local OOF predictions (ignored artifacts).
    oof_rows: list[dict[str, Any]] = []
    for cid in complete_candidate_ids:
        for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
            for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
                payload = checkpoints[cid][(int(repeat.repeat_seed), int(fold.outer_fold))]
                for item in payload["clean_predictions"]:
                    pid = str(item["USUBJID"])
                    ev, tm = dev_target_lookup[pid]
                    oof_rows.append(
                        {
                            "candidate_id": cid,
                            "repeat_index": int(repeat.repeat_index),
                            "repeat_seed": int(repeat.repeat_seed),
                            "outer_fold": int(fold.outer_fold),
                            "USUBJID": pid,
                            "prediction": float(item["prediction"]),
                            "event": ev,
                            "time": tm,
                        }
                    )
    oof_path = store.write_local_oof(oof_rows)

    process_end = time.perf_counter()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cv_payload = {
        "schema_version": "m6-cv-results-v1",
        "date": REPORT_DATE,
        "starting_checkpoint": config["starting_checkpoint"],
        "experiment_fingerprint": experiment_fingerprint,
        "config_path": Path(config_path).as_posix(),
        "config_sha256": config_sha,
        "frozen_m3_contract": {
            "manifest_path": contract.manifest_path,
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "m3_configuration_sha256": contract.configuration_file_sha256,
            "development_partition_patients": len(dev_ids),
            "confirmation_patients_untouched": len(confirmation_ids),
            "expected_outer_fold_count": len(contract.expected_folds),
            "all_complete_candidates_have_15_folds": True,
        },
        "library_versions": library_versions,
        "owner_reported_external_evaluation": dict(
            config["owner_reported_external_evaluation"]
        ),
        "k01_benchmark_reproduction": k01_reproduction,
        "candidate_ids": candidate_ids,
        "complete_candidate_ids": complete_candidate_ids,
        "failed_candidates": failed_candidates,
        "folds_computed": folds_computed,
        "folds_reused_m5": folds_reused_m5,
        "folds_reused_m6": folds_reused_m6,
        "model_summaries": model_summaries,
        "stage_summary": {
            stage: {
                "candidate_ids": [
                    cid
                    for cid in complete_candidate_ids
                    if specs[cid].stage == stage
                ],
                "novel_candidate_primary": {
                    cid: observed_primary[cid]
                    for cid in complete_candidate_ids
                    if specs[cid].stage == stage and specs[cid].role == "candidate"
                },
            }
            for stage in ("A", "B", "C", "D", "reference")
            if any(specs[cid].stage == stage for cid in complete_candidate_ids)
        },
        "blocked_experiments": dict(config.get("blocked_experiments", {})),
        "robustness_shortlist": shortlist,
        "resources": {
            "wall_seconds": float(process_end - process_start),
            "user_seconds": float(usage.ru_utime),
            "system_seconds": float(usage.ru_stime),
            "max_rss_kib": int(usage.ru_maxrss),
            "local_process_only": True,
        },
        "local_artifacts": {
            "ignored_root": store.root.as_posix(),
            "oof_predictions_path": oof_path.as_posix(),
            "patient_level_artifacts_committed": False,
        },
    }

    if write_reports:
        _atomic_write_json(reports_path / "m6_cv_results.json", cv_payload)
        _atomic_write_json(reports_path / "m6_paired_comparisons.json", paired_payload)
        _atomic_write_json(reports_path / "m6_robustness_results.json", robustness_payload)
        _atomic_write_json(reports_path / "m6_complementarity.json", complementarity_payload)
        _atomic_write_json(reports_path / "m6_recommended_shortlist.json", recommendations)
        _write_candidate_csv(reports_path / "m6_candidate_comparison.csv", comparison_rows)
        dependency_report = _build_dependency_report()
        _atomic_write_json(reports_path / "m6_dependency_report.json", dependency_report)
        registry_payload = {
            "schema_version": "m6-experiment-registry-entry-v1",
            "milestone": "M6",
            "starting_checkpoint": config["starting_checkpoint"],
            "experiment_fingerprint": experiment_fingerprint,
            "config_path": Path(config_path).as_posix(),
            "config_sha256": config_sha,
            "candidate_ids": candidate_ids,
            "complete_candidate_ids": complete_candidate_ids,
            "owner_reported_external_evaluation": dict(
                config["owner_reported_external_evaluation"]
            ),
            "k01_fixed_configuration_primary_reference": locked_primary,
            "public_leaderboard_used_for_tuning": False,
            "notebook_generated": False,
            "submission_generated": False,
        }
        _atomic_write_json(reports_path / "m6_experiment_registry.json", registry_payload)
        _write_markdown_report(
            reports_path / "M6_advanced_survival_modeling.md",
            config=config,
            cv_payload=cv_payload,
            paired_payload=paired_payload,
            robustness_payload=robustness_payload,
            complementarity_payload=complementarity_payload,
            recommendations=recommendations,
            comparison_rows=comparison_rows,
            dependency_report=dependency_report,
        )
    return {
        "candidate_ids": candidate_ids,
        "complete_candidate_ids": complete_candidate_ids,
        "failed_candidates": failed_candidates,
        "folds_computed": folds_computed,
        "folds_reused_m5": folds_reused_m5,
        "folds_reused_m6": folds_reused_m6,
        "primary_metrics": observed_primary,
        "robustness_shortlist": shortlist,
        "recommendations": recommendations,
        "experiment_fingerprint": experiment_fingerprint,
        "local_artifacts_dir": store.root.as_posix(),
        "report_path": (reports_path / "M6_advanced_survival_modeling.md").as_posix(),
    }

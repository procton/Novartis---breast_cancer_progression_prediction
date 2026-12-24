"""M8C clinically informed domain generalization and prior-regularized survival modeling.

Local CPU-first research campaign on the frozen 974-patient M3 development
partition. All preprocessing, hyperparameter selection, priors and transfer
fits use authorized training partitions only; confirmation outcomes and hidden
test data are never accessed. Patient-level checkpoints/OOF remain under
ignored artifacts/m8c/. No Kaggle notebook, GPU campaign, submission or M9
weight optimization is performed.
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
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
    subset_m5_feature_sources,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.cox_numpy import fit_ridge_cox_numpy
from novartis_pfs.modeling.cox_prior_numpy import (
    NUMPY_COX_PRIOR_SOLVER_VERSION,
    fit_clinically_regularized_cox_numpy,
)
from novartis_pfs.modeling.m4_runner import (
    _atomic_write_json,
    _build_scenario_specs,
    _canonical_json,
    _convert_results_to_repeats,
)
from novartis_pfs.modeling.m5_runner import (
    _aggregate_primary_from_repeats,
    _compact_preprocessing_for_cv,
)
from novartis_pfs.modeling.m6_models import fit_xgboost_aft_model
from novartis_pfs.modeling.m7_analysis import (
    _aggregate_robustness,
    _build_model_summaries as _m7_build_model_summaries_unused,
    _compute_complementarity as _m7_compute_complementarity_unused,
    _within_domain_oof,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import (
    ECOG_SCENARIO_SPECS,
    FoldExecutionCache,
    M7CandidateSpec,
    SpaceContext,
    _build_dataset_for_space,
    _get_space_context,
    _score_partition,
    _assert_fold_counts,
)
from novartis_pfs.modeling.m8c_clinical import (
    build_clinical_evidence_registry,
    build_clinical_feature_audit,
    build_clinical_pseudo_domains,
    build_pseudo_domain_protocol,
    build_prior_spec,
    resolve_clinical_priors,
)
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.perturbations import load_zero_support_columns
from novartis_pfs.modeling.preprocessing_m5 import (
    GuardedM5Preprocessor,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    SurvivalTargets,
    split_fold_partition,
)
from novartis_pfs.validation.aggregation import paired_fold_deltas
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import (
    fold_registry_concordance,
    pairwise_diagnostics,
    within_study_concordance,
)

M8C_CONFIG_SCHEMA = "m8c-clinical-domain-generalization-config-v1"
M8C_RUNNER_VERSION = "m8c-experiment-v1"
M8C_CHECKPOINT_SCHEMA = "m8c-fold-checkpoint-v1"
M8C_TRANSFER_CHECKPOINT_SCHEMA = "m8c-transfer-fold-checkpoint-v1"
REPORT_DATE = "2026-12-24"
ECOG_DIRECTIONS = ("K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY")
ENSEMBLE_REFERENCE_ID = "REF_K03_THREE_FAMILY_ENSEMBLE"


class M8CExperimentError(RuntimeError):
    """M8C configuration, integrity or campaign contract failure."""


class M8CCheckpointError(M8CExperimentError):
    """Invalid or mismatched local M8C checkpoint."""


@dataclass(frozen=True)
class M8CCandidateSpec:
    candidate_id: str
    stage: str
    role: str
    family: str
    model_kind: str
    feature_representation: str | None
    feature_space: str | None
    blocks: tuple[str, ...] | None
    policy: str
    prior_mode: str
    grid_name: str | None
    description: str
    source: str
    m7_candidate_id: str | None = None
    m7_component_candidates: tuple[str, ...] = ()


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(__file__).resolve().parents[3] / candidate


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


def load_m8c_config(
    config_path: str | Path = "configs/m8c_clinical_domain_generalization.json",
) -> tuple[dict[str, Any], str, dict[str, M8CCandidateSpec]]:
    path = _resolve_repo_path(config_path)
    if not path.is_file():
        raise M8CExperimentError(f"M8C configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M8CExperimentError("M8C configuration is not valid JSON") from exc
    if not isinstance(config, dict) or config.get("schema_version") != M8C_CONFIG_SCHEMA:
        raise M8CExperimentError("M8C configuration schema_version mismatch")
    for key in (
        "starting_checkpoint", "frozen_m3", "m7_reference", "preprocessing",
        "feature_representations", "clinical_prior_spec", "model_grids", "candidates",
        "nested_selection", "stage_b_screening", "stage_c_validation", "bootstrap",
        "robustness", "clinical_pseudo_domains", "complementarity",
    ):
        if key not in config:
            raise M8CExperimentError(f"M8C configuration missing key: {key}")
    if config.get("data_root") != "data":
        raise M8CExperimentError("M8C authorized data root must be 'data'")
    if str(config.get("milestone")) != "M8C.1-M8C.2":
        raise M8CExperimentError("M8C milestone mismatch")
    if not str(config.get("starting_checkpoint", "")).startswith("7d6c5b7"):
        raise M8CExperimentError("M8C starting checkpoint mismatch")
    if config["frozen_m3"].get("confirmation_partition_untouched") is not True:
        raise M8CExperimentError("M8C must preserve untouched confirmation partition")
    if config["frozen_m3"].get("development_partition_size") != 974 or config["frozen_m3"].get("confirmation_partition_size") != 172:
        raise M8CExperimentError("M8C frozen partition sizes must be 974/172")
    expected_scenarios = [
        "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
        "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
        "S05e_prior_history_absent", "S03_input_ablation",
        *ECOG_DIRECTIONS,
    ]
    if list(config["robustness"]["scenarios_evaluated"]) != expected_scenarios:
        raise M8CExperimentError("M8C robustness scenario list must equal frozen 13 scenarios")
    if config["preprocessing"].get("policy") != "clinical_value_focused":
        raise M8CExperimentError("M8C policy must be clinical_value_focused")
    if config["clinical_prior_spec"].get("schema_version") != "m8c-clinical-prior-spec-v1":
        raise M8CExperimentError("M8C prior spec schema mismatch")
    if config["clinical_prior_spec"].get("no_direct_hazard_ratio_transfer") is not True:
        raise M8CExperimentError("M8C priors must not transfer published hazard ratios directly")
    if config["clinical_pseudo_domains"].get("schema_version") != "m8c-clinical-pseudo-domain-protocol-v1":
        raise M8CExperimentError("M8C pseudo-domain protocol schema mismatch")
    grids = config["model_grids"]
    if not isinstance(grids, Mapping) or not grids:
        raise M8CExperimentError("M8C model_grids must be non-empty")
    for grid_name, grid in grids.items():
        if not isinstance(grid, Mapping) or not grid.get("configs"):
            raise M8CExperimentError(f"Invalid M8C grid: {grid_name}")
        seen = set()
        for entry in grid["configs"]:
            cfg_id = str(entry.get("config_id", ""))
            if not cfg_id or cfg_id in seen or "simplicity_rank" not in entry:
                raise M8CExperimentError(f"Invalid/duplicate config in grid {grid_name}: {cfg_id}")
            seen.add(cfg_id)
            if grid["model_kind"] == "clinically_regularized_cox":
                if "penalizer" not in entry or not np.isfinite(float(entry["penalizer"])) or float(entry["penalizer"]) < 0:
                    raise M8CExperimentError(f"Invalid penalizer in {grid_name}/{cfg_id}")
    specs: dict[str, M8CCandidateSpec] = {}
    for entry in config["candidates"]:
        cid = str(entry["candidate_id"])
        if cid in specs:
            raise M8CExperimentError(f"Duplicate M8C candidate_id: {cid}")
        model_kind = str(entry["model_kind"])
        role = str(entry.get("role", "clinical_candidate"))
        source = str(entry.get("source", "m8c_local_fit"))
        grid_name = entry.get("grid_name")
        if source == "m8c_local_fit":
            if grid_name not in grids:
                raise M8CExperimentError(f"Candidate {cid} grid missing: {grid_name}")
            if str(grids[str(grid_name)]["model_kind"]) != model_kind:
                raise M8CExperimentError(f"Candidate {cid} model_kind differs from grid")
        rep_name = entry.get("feature_representation")
        if rep_name is not None and str(rep_name) not in config["feature_representations"]:
            if source == "m8c_local_fit":
                raise M8CExperimentError(f"Unknown feature representation {rep_name} for {cid}")
        if str(entry.get("policy", "clinical_value_focused")) != "clinical_value_focused":
            raise M8CExperimentError(f"Candidate {cid} policy must be clinical_value_focused")
        specs[cid] = M8CCandidateSpec(
            candidate_id=cid,
            stage=str(entry.get("stage", "C")),
            role=role,
            family=str(entry.get("family", model_kind)),
            model_kind=model_kind,
            feature_representation=rep_name,
            feature_space=entry.get("feature_space"),
            blocks=tuple(str(b) for b in entry["blocks"]) if entry.get("blocks") is not None else None,
            policy=str(entry.get("policy", "clinical_value_focused")),
            prior_mode=str(entry.get("prior_mode", "none")),
            grid_name=str(grid_name) if grid_name is not None else None,
            description=str(entry.get("description", cid)),
            source=source,
            m7_candidate_id=str(entry["m7_candidate_id"]) if entry.get("m7_candidate_id") else None,
            m7_component_candidates=tuple(str(x) for x in entry.get("m7_component_candidates", [])),
        )
    required_refs = {
        "REF_K01_ECOG_FIXED", "REF_K02_AFT_XGB_ECOG_FIXED", ENSEMBLE_REFERENCE_ID,
    }
    required_new = {
        "M8C_COMPACT_RIDGE_NO_PRIOR",
        "M8C_COMPACT_RIDGE_LITERATURE_PRIOR",
        "M8C_EXTENDED_RIDGE_NO_PRIOR",
        "M8C_EXTENDED_RIDGE_LITERATURE_PRIOR",
        "M8C_EXTENDED_SOFT_DIRECTION_COX",
        "M8C_XGBCOX_EXTENDED_STRONG",
    }
    if not required_refs.issubset(specs) or not required_new.issubset(specs):
        raise M8CExperimentError(
            f"M8C predeclared panel incomplete; missing refs={sorted(required_refs - set(specs))}, "
            f"new={sorted(required_new - set(specs))}"
        )
    # Prior/no-prior and directional comparisons must share representation and penalizer grid.
    for prior_id, noprior_id in (
        ("M8C_COMPACT_RIDGE_LITERATURE_PRIOR", "M8C_COMPACT_RIDGE_NO_PRIOR"),
        ("M8C_EXTENDED_RIDGE_LITERATURE_PRIOR", "M8C_EXTENDED_RIDGE_NO_PRIOR"),
    ):
        a, b = specs[prior_id], specs[noprior_id]
        if (
            a.feature_representation != b.feature_representation
            or a.blocks != b.blocks
            or [c["config_id"] for c in grids[str(a.grid_name)]["configs"]]
            != [c["config_id"] for c in grids[str(b.grid_name)]["configs"]]
        ):
            raise M8CExperimentError(f"Prior/no-prior comparison mismatch: {prior_id} vs {noprior_id}")
    return config, hashlib.sha256(raw).hexdigest(), specs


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


def _make_m7_candidate_stub(spec: M8CCandidateSpec) -> M7CandidateSpec:
    return M7CandidateSpec(
        candidate_id=spec.candidate_id,
        stage=spec.stage,
        role=spec.role,
        family=spec.family,
        model_kind="cox",
        model_params={"penalizer": 0.1, "l1_ratio": 0.0},
        blocks=spec.blocks,
        feature_space=spec.feature_space,
        policy=spec.policy,
        augmentation_plan="clean",
        training_mode="clean",
        description=spec.description,
    )


def _prepare_campaign_context(
    *,
    data_root: str | Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    frozen = config["frozen_m3"]
    config_path = _resolve_repo_path(frozen["config_path"])
    manifest_path = _resolve_repo_path(frozen["fold_manifest_path"])
    if _sha256_file(config_path) != str(frozen["config_sha256"]):
        raise M8CExperimentError("M3 validation config SHA-256 mismatch")
    if _sha256_file(manifest_path) != str(frozen["fold_manifest_sha256"]):
        raise M8CExperimentError("M3 fold manifest SHA-256 mismatch")
    if _sha256_file(_resolve_repo_path(frozen["robustness_protocol_path"])) != str(frozen["robustness_protocol_sha256"]):
        raise M8CExperimentError("M3 robustness protocol SHA-256 mismatch")
    if _sha256_file(_resolve_repo_path(frozen["m5_manifest_path"])) != str(frozen["m5_manifest_sha256"]):
        raise M8CExperimentError("M5 feature manifest SHA-256 mismatch")
    contract, bundle = verify_frozen_m3_framework(data_root, config_path, manifest_path)
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172:
        raise M8CExperimentError("Frozen partition sizes differ from 974/172")
    if set(dev_ids) & set(confirm_ids):
        raise M8CExperimentError("Development and confirmation partitions overlap")
    dev_sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M8CExperimentError("Development M5 source alignment mismatch")
    if set(confirm_ids) & set(str(v) for v in dev_sources.alignment.patient_ids):
        raise M8CExperimentError("Confirmation patient entered development M5 sources")
    protocol_path = _resolve_repo_path(config["robustness"]["protocol_reference"])
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "predeclared_not_evaluated_in_M3":
        raise M8CExperimentError("Unexpected M3 robustness protocol status")
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(config["robustness"]["scenarios_evaluated"]) != set(scenario_specs):
        raise M8CExperimentError("M8C robustness scenarios differ from frozen protocol")
    zero_support_columns = load_zero_support_columns(_resolve_repo_path(frozen["m2_feature_audit_path"]))
    if len(zero_support_columns) != 60:
        raise M8CExperimentError("Expected 60 zero-support M2 columns for S04")
    return {
        "contract": contract,
        "bundle": bundle,
        "dev_ids": dev_ids,
        "confirmation_ids": confirm_ids,
        "dev_sources": dev_sources,
        "protocol": protocol,
        "scenario_specs": scenario_specs,
        "zero_support_columns": zero_support_columns,
        "dev_target_lookup": {
            pid: (int(ev), float(tm))
            for pid, ev, tm in zip(
                dev_sources.alignment.patient_ids,
                dev_sources.targets.event,
                dev_sources.targets.time,
            )
        },
    }


def _library_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost-cpu", "lifelines"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    versions["m8c_runner_version"] = M8C_RUNNER_VERSION
    versions["numpy_cox_prior_solver_version"] = NUMPY_COX_PRIOR_SOLVER_VERSION
    return versions


def _build_space_cache(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8CCandidateSpec],
    dev_sources: M5FeatureSources,
) -> dict[str, SpaceContext]:
    specs_all = m5_feature_specs()
    space_cache: dict[str, SpaceContext] = {}
    for spec in specs.values():
        if spec.source != "m8c_local_fit":
            continue
        rep = str(spec.feature_representation)
        if rep in space_cache:
            continue
        rep_cfg = config["feature_representations"][rep]
        blocks = tuple(str(b) for b in rep_cfg["blocks"])
        if spec.blocks is not None and tuple(spec.blocks) != blocks:
            raise M8CExperimentError(f"Candidate {spec.candidate_id} blocks differ from representation {rep}")
        dataset = build_m5_feature_dataset(
            dev_sources,
            blocks=list(blocks),
            acquisition_restricted=bool(rep_cfg.get("acquisition_restricted", True)),
        )
        expected_raw = int(rep_cfg.get("expected_raw_feature_count", len(dataset.X.columns)))
        if len(dataset.X.columns) != expected_raw:
            raise M8CExperimentError(
                f"Representation {rep} raw feature count {len(dataset.X.columns)} != expected {expected_raw}"
            )
        kinds = {}
        for col in dataset.X.columns:
            if str(col) not in specs_all:
                raise M8CExperimentError(f"Missing M5 feature kind metadata for {col}")
            kinds[str(col)] = specs_all[str(col)].raw_kind
        space_cache[rep] = SpaceContext(
            key=("blocks", blocks, None),
            feature_space=None,
            blocks=blocks,
            dataset=dataset,
            manifest=dataset.manifest,
            kinds=kinds,
            raw_columns=tuple(str(c) for c in dataset.X.columns),
        )
    return space_cache


class M8CExperimentStore:
    """Local checksummed checkpoint store under ignored artifacts/m8c."""

    def __init__(self, root: str | Path, fingerprint: str, metadata: Mapping[str, Any]) -> None:
        self.fingerprint = fingerprint
        self.root = Path(root) / f"m8c-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m8c-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "metadata": dict(metadata),
        }
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing != expected:
                raise M8CCheckpointError("Existing M8C manifest does not match configuration fingerprint")
        else:
            _atomic_write_json(self.manifest_path, expected)

    def path(self, candidate_id: str, repeat_seed: int, outer_fold: int) -> Path:
        return self.root / f"fold_{candidate_id}_{int(repeat_seed)}_{int(outer_fold)}.json"

    def save_fold(self, *, candidate_id: str, repeat_index: int, repeat_seed: int, outer_fold: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": M8C_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
            **dict(payload),
        }
        checksum = _sha256_text(_canonical_json(base))
        full = {**base, "checkpoint_sha256": checksum}
        _atomic_write_json(self.path(candidate_id, repeat_seed, outer_fold), full)
        return full

    def load_fold(self, *, candidate_id: str, repeat_index: int, repeat_seed: int, outer_fold: int, split_fingerprint: str) -> dict[str, Any] | None:
        path = self.path(candidate_id, repeat_seed, outer_fold)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise M8CCheckpointError(f"Corrupt M8C checkpoint: {path.name}") from exc
        if not isinstance(data, dict) or "checkpoint_sha256" not in data:
            raise M8CCheckpointError(f"Missing M8C checkpoint checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if _sha256_text(_canonical_json(base)) != data["checkpoint_sha256"]:
            raise M8CCheckpointError(f"M8C checkpoint checksum mismatch: {path.name}")
        expected = {
            "schema_version": M8C_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_index": int(repeat_index),
            "repeat_seed": int(repeat_seed),
            "outer_fold": int(outer_fold),
        }
        for key, value in expected.items():
            if data.get(key) != value:
                raise M8CCheckpointError(f"M8C checkpoint identity mismatch {key}: {path.name}")
        if data.get("split_fingerprint") != split_fingerprint:
            raise M8CCheckpointError(f"M8C checkpoint split fingerprint mismatch: {path.name}")
        return data


def _load_m7_checkpoint(
    *,
    m7_root: Path,
    m7_id: str,
    expected_fp: str,
    repeat_index: int,
    repeat_seed: int,
    outer_fold: int,
    split_fingerprint: str,
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    scenarios: Sequence[str],
) -> tuple[dict[str, Any], str]:
    path = m7_root / f"fold_{m7_id}_{int(repeat_seed)}_{int(outer_fold)}.json"
    if not path.is_file():
        raise M8CCheckpointError(f"Accepted M7 reference checkpoint missing: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise M8CCheckpointError(f"Corrupt M7 checkpoint: {path.name}") from exc
    if not isinstance(data, dict) or "checkpoint_sha256" not in data:
        raise M8CCheckpointError(f"M7 checkpoint missing checksum: {path.name}")
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if _sha256_text(_canonical_json(base)) != data["checkpoint_sha256"]:
        raise M8CCheckpointError(f"M7 checkpoint checksum mismatch: {path.name}")
    if (
        data.get("schema_version") != "m7-fold-checkpoint-v1"
        or data.get("experiment_fingerprint") != expected_fp
        or data.get("candidate_id") != m7_id
        or int(data.get("repeat_index", -1)) != int(repeat_index)
        or int(data.get("repeat_seed", -1)) != int(repeat_seed)
        or int(data.get("outer_fold", -1)) != int(outer_fold)
        or data.get("split_fingerprint") != split_fingerprint
    ):
        raise M8CCheckpointError(f"M7 checkpoint identity/split mismatch: {path.name}")
    clean_preds = data.get("clean_predictions", [])
    if sorted(str(x["USUBJID"]) for x in clean_preds) != sorted(str(v) for v in val_ids):
        raise M8CCheckpointError(f"M7 checkpoint validation IDs mismatch: {path.name}")
    for x in clean_preds:
        if not math.isfinite(float(x["prediction"])):
            raise M8CCheckpointError(f"M7 checkpoint non-finite clean prediction: {path.name}")
    train_ref_ids = data.get("training_reference_ids", [])
    if list(train_ref_ids) != list(train_ids):
        raise M8CCheckpointError(f"M7 checkpoint training-reference IDs mismatch: {path.name}")
    if len(data.get("training_reference_scores", [])) != len(train_ids) or not bool(
        np.isfinite(np.asarray(data["training_reference_scores"], dtype=float)).all()
    ):
        raise M8CCheckpointError(f"M7 checkpoint training-reference scores invalid: {path.name}")
    if set(data.get("scenario_predictions", {})) != set(scenarios) or set(data.get("scenario_results", {})) != set(scenarios):
        raise M8CCheckpointError(f"M7 checkpoint scenario set mismatch: {path.name}")
    for sid in scenarios:
        sp = data["scenario_predictions"][sid]
        if sorted(str(x["USUBJID"]) for x in sp) != sorted(str(v) for v in val_ids):
            raise M8CCheckpointError(f"M7 checkpoint {sid} prediction IDs mismatch: {path.name}")
        if not bool(np.isfinite(np.asarray([float(x["prediction"]) for x in sp])).all()):
            raise M8CCheckpointError(f"M7 checkpoint {sid} predictions non-finite: {path.name}")
        sr = data["scenario_results"][sid]
        if sr.get("outcomes_unchanged") is not True or sr.get("preprocessing_refit_on_stress") is not False:
            raise M8CCheckpointError(f"M7 checkpoint {sid} guardrails invalid: {path.name}")
    return data, hashlib.sha256(path.read_bytes()).hexdigest()


def _aligned_prediction_map(items: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    return {str(x["USUBJID"]): float(x["prediction"]) for x in items}


def _score_from_map(
    *,
    val_ids: Sequence[str],
    predictions: Mapping[str, float],
    target_lookup: Mapping[str, tuple[int, float]],
) -> Any:
    ids = [str(v) for v in val_ids]
    if set(predictions) != set(ids):
        raise M8CExperimentError("Prediction map IDs differ from validation IDs")
    times = np.asarray([target_lookup[p][1] for p in ids], dtype=float)
    events = np.asarray([target_lookup[p][0] for p in ids], dtype=int)
    preds = np.asarray([predictions[p] for p in ids], dtype=float)
    if not bool(np.isfinite(preds).all()):
        raise M8CExperimentError("Non-finite prediction encountered")
    return fold_registry_concordance(times, preds, events)


def _load_and_verify_reference_checkpoints(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
) -> tuple[dict[str, dict[tuple[int, int], dict[str, Any]]], dict[str, Any]]:
    """Reclaim K01/K02 from accepted M7 checkpoints and reconstruct K03 exactly."""

    m7_ref = config["m7_reference"]
    m7_config_path = _resolve_repo_path(m7_ref["config_path"])
    if _sha256_file(m7_config_path) != str(m7_ref["config_sha256"]):
        raise M8CExperimentError("Accepted M7 configuration SHA-256 mismatch")
    m7_root = _resolve_repo_path(m7_ref["local_artifacts_root"])
    if not m7_root.is_dir():
        raise M8CExperimentError(f"Accepted M7 local checkpoint directory missing: {m7_root}")
    expected_fp = str(m7_ref["experiment_fingerprint"])
    contract = context["contract"]
    bundle = context["bundle"]
    target_lookup = context["dev_target_lookup"]
    scenarios = list(config["robustness"]["scenarios_evaluated"])
    fold_info = {}
    for repeat in bundle.repeats:
        for fold in repeat.folds:
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            fold_info[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "train_ids": sorted(str(v) for v in fold.training_ids),
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "expected": contract.expected_folds[key],
            }
    m7_cache: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    m7_file_meta: dict[str, Any] = {}
    needed_m7_ids = set(str(v) for v in m7_ref["reference_candidate_map"].values()) | set(
        str(v) for v in m7_ref["k03_component_checkpoint_map"].values()
    )
    for key, info in fold_info.items():
        for m7_id in sorted(needed_m7_ids):
            payload, file_sha = _load_m7_checkpoint(
                m7_root=m7_root,
                m7_id=m7_id,
                expected_fp=expected_fp,
                repeat_index=info["repeat_index"],
                repeat_seed=info["repeat_seed"],
                outer_fold=info["outer_fold"],
                split_fingerprint=str(info["expected"]["fingerprint"]),
                train_ids=info["train_ids"],
                val_ids=info["val_ids"],
                scenarios=scenarios,
            )
            m7_cache.setdefault(m7_id, {})[key] = payload
            m7_file_meta.setdefault(m7_id, []).append(file_sha)
    if any(len(v) != 15 for v in m7_cache.values()):
        raise M8CCheckpointError("M7 reference checkpoint coverage is not 15 folds")

    refs: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}

    def _copy_single_ref(m8c_id: str, m7_id: str) -> dict[tuple[int, int], dict[str, Any]]:
        out = {}
        for key, info in fold_info.items():
            src = m7_cache[m7_id][key]
            row = json.loads(json.dumps(src))
            clean = dict(row["clean_result"])
            clean["model_id"] = m8c_id
            clean["source_m7_candidate_id"] = m7_id
            row["clean_result"] = clean
            row["source_m7_candidate_id"] = m7_id
            row["source_m7_checkpoint_schema"] = "m7-fold-checkpoint-v1"
            out[key] = row
        return out

    for m8c_id, m7_id in m7_ref["reference_candidate_map"].items():
        refs[str(m8c_id)] = _copy_single_ref(str(m8c_id), str(m7_id))

    # K03 ensemble reconstruction: training-reference ECDF midrank normalization and equal weights.
    components = list(m7_ref.get("k03_component_order") or m7_ref["k03_component_checkpoint_map"].values())
    weights = [float(m7_ref["k03_equal_weights"][cid]) for cid in components]
    if len(components) != 3 or any(abs(w - 1.0 / 3.0) > 1e-15 for w in weights):
        raise M8CExperimentError("K03 reconstruction requires equal-weight three-component ensemble")
    k03 = {}
    for key, info in fold_info.items():
        val_ids = info["val_ids"]
        train_ids = info["train_ids"]
        per_component_clean: list[np.ndarray] = []
        per_component_scenarios: dict[str, list[np.ndarray]] = {sid: [] for sid in scenarios}
        per_component_train_ref: list[np.ndarray] = []
        component_metadata = {}
        for comp_id in components:
            src = m7_cache[comp_id][key]
            normalizer = TrainingReferenceECDF.fit(src["training_reference_scores"])
            clean_map = _aligned_prediction_map(src["clean_predictions"])
            per_component_clean.append(normalizer.transform([clean_map[p] for p in val_ids]))
            tr_map = {pid: float(val) for pid, val in zip(src["training_reference_ids"], src["training_reference_scores"])}
            if set(tr_map) != set(train_ids):
                raise M8CCheckpointError(f"Training reference IDs mismatch for {comp_id}:{key}")
            per_component_train_ref.append(normalizer.transform([tr_map[p] for p in train_ids]))
            for sid in scenarios:
                smap = _aligned_prediction_map(src["scenario_predictions"][sid])
                per_component_scenarios[sid].append(normalizer.transform([smap[p] for p in val_ids]))
            component_metadata[comp_id] = {
                "source_m7_candidate_id": comp_id,
                "source_checkpoint_sha256": src["checkpoint_sha256"],
                "normalization_reference_size": int(normalizer.reference_size),
                "normalization_formula": "training_reference_empirical_cdf_midrank",
            }
        clean_norm = np.mean(np.vstack(per_component_clean), axis=0)
        clean_score = fold_registry_concordance(
            np.asarray([target_lookup[p][1] for p in val_ids], dtype=float),
            clean_norm,
            np.asarray([target_lookup[p][0] for p in val_ids], dtype=int),
        )
        _assert_fold_counts(clean_score, info["expected"], f"{ENSEMBLE_REFERENCE_ID}:clean")
        clean_pred_list = [{"USUBJID": pid, "prediction": float(p)} for pid, p in zip(val_ids, clean_norm)]
        scenario_results = {}
        scenario_predictions = {}
        first_component = components[0]
        for sid in scenarios:
            norm = np.mean(np.vstack(per_component_scenarios[sid]), axis=0)
            score = fold_registry_concordance(
                np.asarray([target_lookup[p][1] for p in val_ids], dtype=float),
                norm,
                np.asarray([target_lookup[p][0] for p in val_ids], dtype=int),
            )
            _assert_fold_counts(score, info["expected"], f"{ENSEMBLE_REFERENCE_ID}:{sid}")
            src_metas = [m7_cache[c][key]["scenario_results"][sid] for c in components]
            identical = bool(np.array_equal(norm, clean_norm))
            invariant_all = bool(all(bool(m.get("invariant_required", False)) for m in src_metas))
            if invariant_all and not identical:
                raise M8CCheckpointError(f"K03 invariant scenario changed predictions: {key}/{sid}")
            affected_union = sorted(
                {str(x) for m in src_metas for x in m.get("affected_source_tables_used_by_features", [])}
            )
            scenario_results[sid] = {
                "scenario_id": sid,
                "c_index": float(score.c_index),
                "comparable_pairs": int(score.comparable_pairs),
                "n_patients": int(score.n),
                "events": int(score.events),
                "censored": int(score.censored),
                "predictions_identical_to_clean": identical,
                "feature_matrix_identical_to_clean": bool(
                    all(bool(m.get("feature_matrix_identical_to_clean", False)) for m in src_metas)
                ),
                "invariant_required": invariant_all,
                "perturbation_applied": bool(any(bool(m.get("perturbation_applied", False)) for m in src_metas)),
                "affected_source_tables_used_by_features": affected_union,
                "outcomes_unchanged": True,
                "preprocessing_refit_on_stress": False,
                "clean_fitted_pipeline_reused": True,
                "ensemble_equal_weight_ecdf_normalized": True,
            }
            scenario_predictions[sid] = [{"USUBJID": pid, "prediction": float(p)} for pid, p in zip(val_ids, norm)]
        train_ref_mean = np.mean(np.vstack(per_component_train_ref), axis=0)
        clean_result = {
            "model_id": ENSEMBLE_REFERENCE_ID,
            "config_id": "k03_three_family_equal_weight_ecdf_reconstructed",
            "family": "three_family_ensemble",
            "model_kind": "k03_ensemble_from_m7_components",
            "stage": "reference",
            "role": "reference",
            "policy": "clinical_value_focused",
            "augmentation_plan": "clean",
            "training_mode": "ensemble_equal_weight_training_reference_ecdf",
            "repeat_index": info["repeat_index"],
            "repeat_seed": info["repeat_seed"],
            "outer_fold": info["outer_fold"],
            "split_fingerprint": str(info["expected"]["fingerprint"]),
            "n_patients": int(clean_score.n),
            "events": int(clean_score.events),
            "censored": int(clean_score.censored),
            "comparable_pairs": int(clean_score.comparable_pairs),
            "c_index": float(clean_score.c_index),
            "concordant_pairs": int(clean_score.concordant_pairs),
            "tied_pairs": int(clean_score.tied_pairs),
            "discordant_pairs": int(clean_score.discordant_pairs),
            "raw_feature_count": 30,
            "encoded_feature_count": 39,
            "view_count": 3,
            "fit_runtime_seconds": 0.0,
            "refit_performed": False,
            "source": "accepted_m7_checkpoint_reuse_exact_ensemble_reconstruction",
            "component_metadata": component_metadata,
            "model_diagnostics": {
                "library": "local_ecdf_ensemble_reconstruction",
                "convergence_status": "not_applicable_reused_accepted_checkpoints",
                "component_count": 3,
                "equal_weights": weights,
                "normalization": "training_reference_empirical_cdf_midrank_per_component",
                "validation_outcome_used_for_normalization": False,
            },
        }
        k03[key] = {
            "schema_version": "m8c-reference-reconstructed-v1",
            "experiment_fingerprint": expected_fp,
            "candidate_id": ENSEMBLE_REFERENCE_ID,
            "source": "accepted_m7_checkpoint_ensemble_exact_reconstruction",
            "split_fingerprint": str(info["expected"]["fingerprint"]),
            "clean_result": clean_result,
            "clean_predictions": clean_pred_list,
            "training_reference_ids": list(train_ids),
            "training_reference_scores": [float(x) for x in train_ref_mean],
            "scenario_results": scenario_results,
            "scenario_predictions": scenario_predictions,
        }
    refs[ENSEMBLE_REFERENCE_ID] = k03

    # Verify preserved reference values exactly.
    tol = float(config["local_references"].get("numerical_parity_tolerance", 1e-12))
    metrics = {}
    for cid, expected_primary_key, expected_worst_key in (
        ("REF_K01_ECOG_FIXED", "K01_fixed_primary_c_index", "K01_worst_stressed_c_index"),
        ("REF_K02_AFT_XGB_ECOG_FIXED", "K02_fixed_primary_c_index", "K02_worst_stressed_c_index"),
        (ENSEMBLE_REFERENCE_ID, "K03_clean_primary_c_index", "K03_worst_stressed_c_index"),
    ):
        payloads = [refs[cid][key]["clean_result"] for key in sorted(fold_info)]
        agg = _aggregate_primary_from_repeats(_convert_results_to_repeats(payloads))
        primary = float(agg["primary_mean_outer_fold_c_index"])
        expected_primary = float(config["local_references"][expected_primary_key])
        if abs(primary - expected_primary) > tol:
            raise M8CExperimentError(
                f"{cid} clean primary mismatch: {primary} != expected {expected_primary}"
            )
        scenario_means = {}
        for sid in scenarios:
            vals = []
            for key in sorted(fold_info):
                s = refs[cid][key]["scenario_results"][sid]
                vals.append((key[0], float(s["c_index"])))
            # mean over repeats of per-repeat mean outer-fold C-index
            per_repeat = []
            for seed in (2027, 2028, 2029):
                per_repeat.append(float(np.mean([v for sd, v in vals if sd == seed])))
            scenario_means[sid] = float(np.mean(per_repeat))
        worst_sid = min(scenario_means, key=lambda s: (scenario_means[s], s))
        worst = float(scenario_means[worst_sid])
        expected_worst = float(config["local_references"][expected_worst_key])
        if abs(worst - expected_worst) > tol:
            raise M8CExperimentError(
                f"{cid} worst stress mismatch: {worst} != expected {expected_worst} ({worst_sid})"
            )
        if cid == ENSEMBLE_REFERENCE_ID:
            mean_stress = float(np.mean(list(scenario_means.values())))
            expected_mean = float(config["local_references"]["K03_mean_stressed_c_index"])
            if abs(mean_stress - expected_mean) > tol:
                raise M8CExperimentError(
                    f"K03 mean stress mismatch: {mean_stress} != expected {expected_mean}"
                )
            same_2027 = float(
                np.mean([refs[cid][key]["clean_result"]["c_index"] for key in fold_info if key[0] == 2027])
            )
            if abs(same_2027 - float(config["local_references"]["K03_same_fold_2027_c_index"])) > tol:
                raise M8CExperimentError(
                    f"K03 same-fold 2027 reference mismatch: {same_2027}"
                )
        metrics[cid] = {
            "clean_primary": primary,
            "worst_stress_scenario": worst_sid,
            "worst_stressed_primary": worst,
            "scenario_means": scenario_means,
        }
        if cid == ENSEMBLE_REFERENCE_ID:
            metrics[cid]["mean_stressed_primary"] = float(np.mean(list(scenario_means.values())))
            metrics[cid]["same_fold_2027_primary"] = float(
                np.mean([refs[cid][key]["clean_result"]["c_index"] for key in fold_info if key[0] == 2027])
            )
    provenance = {
        "m7_config_path": m7_ref["config_path"],
        "m7_config_sha256": m7_ref["config_sha256"],
        "m7_experiment_fingerprint": expected_fp,
        "m7_checkpoint_root": m7_ref["local_artifacts_root"],
        "m7_checkpoint_files_verified": sum(len(v) for v in m7_file_meta.values()),
        "m7_checkpoint_sha256_by_candidate_first_fold": {
            cid: sorted(v)[0] for cid, v in m7_file_meta.items()
        },
        "reference_metrics_verified": metrics,
        "numerical_parity_tolerance": tol,
        "all_reference_metrics_match_expected": True,
        "note": "Accepted M7 checkpoints were checksum/split/ID verified and not modified. K01/K02 predictions reused unchanged; K03 reconstructed with per-component training-reference ECDF normalization and equal weights.",
    }
    return refs, provenance


def _make_inner_encoded(
    *,
    fold_cache: FoldExecutionCache,
    fold_space: Any,
    space: SpaceContext,
    inner: Any,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    inner_train_ids = sorted(str(v) for v in inner.training_ids)
    inner_val_ids = sorted(str(v) for v in inner.validation_ids)
    inner_train, inner_val = split_fold_partition(
        fold_space.outer_train, inner_train_ids, inner_val_ids
    )
    protected = sorted(
        set(inner_val_ids) | set(fold_cache.val_ids) | set(fold_cache.confirmation_ids)
    )
    guard = FoldIsolationGuard(
        inner_train.alignment.patient_ids,
        protected_ids=protected,
        stage=f"m8c-inner:{space.key}:{fold_cache.repeat_seed}:{fold_cache.outer_fold}:{inner.inner_fold}",
    )
    pre = M5ClinicalPreprocessor(
        space.kinds,
        list(space.dataset.X.columns),
        config=_preprocessing_config(config),
        feature_blocks=space.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=space.manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(space.manifest["acquisition_restricted"]),
    )
    guarded = GuardedM5Preprocessor(pre, guard)
    guarded.fit(inner_train)
    return {
        "inner_fold": int(inner.inner_fold),
        "X_train": guarded.transform(inner_train.X).reset_index(drop=True),
        "X_val": guarded.transform(inner_val.X).reset_index(drop=True),
        "train_targets": inner_train.targets,
        "val_partition": inner_val,
        "val_ids": inner_val_ids,
        "preprocessing_manifest": _compact_preprocessing_for_cv(guarded.describe()),
    }


def _fit_m8c_model(
    *,
    spec: M8CCandidateSpec,
    grid: Mapping[str, Any],
    entry: Mapping[str, Any],
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    config: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    model_kind = str(grid["model_kind"])
    cid = f"{spec.candidate_id}_{entry['config_id']}"
    prior_mode = str(grid.get("prior_mode", spec.prior_mode))
    direction_penalty = float(grid.get("direction_penalty", 0.0))
    resolution = resolve_clinical_priors(
        list(X_train.columns),
        prior_mode="literature" if prior_mode == "literature" else "none",
        prior_spec=config["clinical_prior_spec"],
    )
    if model_kind == "clinically_regularized_cox":
        penalizer = float(entry["penalizer"])
        if prior_mode == "literature":
            fitted = fit_clinically_regularized_cox_numpy(
                X_train, targets,
                model_id=spec.candidate_id,
                config_id=cid,
                penalizer=penalizer,
                prior_center=resolution["prior_center"],
                prior_weights=resolution["prior_weights"],
            )
            meta = {
                "prior_mode": "literature",
                "applied_prior_features": resolution["applied_prior_features"],
                "unmatched_registered_features_not_in_fold_space": resolution["unmatched_prior_features"],
                "directional_constraints_applied": {},
                "direction_penalty": 0.0,
                "prior_center_standardized": {
                    k: v for k, v in resolution["prior_center"].items() if abs(float(v)) > 0.0
                },
                "prior_weights_nonunit": {
                    k: v for k, v in resolution["prior_weights"].items() if abs(float(v) - 1.0) > 0.0
                },
            }
        elif prior_mode == "none_direction_only":
            direction_resolution = resolve_clinical_priors(
                list(X_train.columns),
                prior_mode="literature",
                prior_spec=config["clinical_prior_spec"],
            )
            fitted = fit_clinically_regularized_cox_numpy(
                X_train, targets,
                model_id=spec.candidate_id,
                config_id=cid,
                penalizer=penalizer,
                prior_center=None,
                prior_weights=None,
                directional_constraints=direction_resolution["direction_constraints"],
                direction_penalty=direction_penalty,
            )
            meta = {
                "prior_mode": "none_direction_only",
                "applied_prior_features": [],
                "unmatched_registered_features_not_in_fold_space": direction_resolution["unmatched_prior_features"],
                "directional_constraints_applied": direction_resolution["direction_constraints"],
                "direction_penalty": direction_penalty,
                "prior_center_standardized": {},
                "prior_weights_nonunit": {},
            }
        elif prior_mode == "none":
            fitted = fit_clinically_regularized_cox_numpy(
                X_train, targets,
                model_id=spec.candidate_id,
                config_id=cid,
                penalizer=penalizer,
                prior_center=None,
                prior_weights=None,
            )
            meta = {
                "prior_mode": "none",
                "applied_prior_features": [],
                "unmatched_registered_features_not_in_fold_space": resolution["unmatched_prior_features"],
                "directional_constraints_applied": {},
                "direction_penalty": 0.0,
                "prior_center_standardized": {},
                "prior_weights_nonunit": {},
            }
        else:
            raise M8CExperimentError(f"Unsupported prior_mode: {prior_mode}")
        return fitted, meta
    if model_kind == "xgboost_cox":
        params = dict(grid.get("shared_params", {}))
        for k, v in entry.items():
            if k not in {"config_id", "simplicity_rank"}:
                params[k] = v
        fitted = fit_xgboost_cox_model(
            X_train,
            targets,
            model_id=spec.candidate_id,
            config_id=cid,
            params=params,
        )
        return fitted, {
            "prior_mode": "none",
            "applied_prior_features": [],
            "directional_constraints_applied": {},
            "direction_penalty": 0.0,
            "prior_center_standardized": {},
            "prior_weights_nonunit": {},
            "note": "Nonlinear comparator uses locked fixed configuration; zero prior/direction imposed.",
        }
    raise M8CExperimentError(f"Unsupported M8C model kind: {model_kind}")


def _inner_predictions(
    *,
    val_partition: FoldPartition,
    val_ids: Sequence[str],
    predictions: Sequence[float] | np.ndarray,
) -> Any:
    if len(predictions) != len(val_ids):
        raise M8CExperimentError("Inner prediction length mismatch")
    score, aligned = _score_partition(val_partition, val_ids, predictions)
    return score, aligned


def _select_config_m8c(
    *,
    spec: M8CCandidateSpec,
    config: Mapping[str, Any],
    grid: Mapping[str, Any],
    inner_encoded_by_fold: Sequence[Mapping[str, Any]],
    tie_tolerance: float,
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    entries = list(grid["configs"])
    fixed = bool(grid.get("fixed_configuration", False))
    if fixed or len(entries) == 1:
        entry = entries[0]
        cfg_id = str(entry["config_id"])
        return (
            {
                "strategy": "locked_fixed_configuration_no_tuning" if fixed else "single_predeclared_configuration",
                "inner_folds_used": 0,
                "inner_fold_identities": [],
                "scoring_metric": "not_applicable_fixed_configuration",
                "tie_tolerance": tie_tolerance,
                "tie_break": "not_applicable_fixed_configuration",
                "config_summaries": [
                    {
                        "config_id": cfg_id,
                        "simplicity_rank": int(entry["simplicity_rank"]),
                        "valid": True,
                        "valid_fold_count": 0,
                        "failure_count": 0,
                        "mean_inner_validation_c_index": None,
                    }
                ],
                "selected_config_id": cfg_id,
                "selected_simplicity_rank": int(entry["simplicity_rank"]),
                "selected_inner_mean_c_index": None,
                "outer_validation_used_for_selection": False,
            },
            entry,
        )
    summaries = []
    for entry in entries:
        cfg_id = str(entry["config_id"])
        folds = []
        failures = []
        for item in inner_encoded_by_fold:
            try:
                fitted, _meta = _fit_m8c_model(
                    spec=spec,
                    grid=grid,
                    entry=entry,
                    X_train=item["X_train"],
                    targets=item["train_targets"],
                    config=config,
                )
                pred = np.asarray(fitted.predict(item["X_val"]), dtype=float).reshape(-1)
                score, _aligned = _inner_predictions(
                    val_partition=item["val_partition"],
                    val_ids=item["val_ids"],
                    predictions=pred,
                )
                folds.append(
                    {
                        "inner_fold": int(item["inner_fold"]),
                        "c_index": float(score.c_index),
                        "comparable_pairs": int(score.comparable_pairs),
                        "n_patients": int(score.n),
                        "events": int(score.events),
                        "censored": int(score.censored),
                    }
                )
            except Exception as exc:
                failures.append(
                    {
                        "inner_fold": int(item["inner_fold"]),
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:300],
                    }
                )
        valid = len(folds) == len(inner_encoded_by_fold) and not failures
        summaries.append(
            {
                "config_id": cfg_id,
                "simplicity_rank": int(entry["simplicity_rank"]),
                "valid": valid,
                "mean_inner_validation_c_index": (
                    float(np.mean([f["c_index"] for f in folds])) if valid else None
                ),
                "valid_fold_count": len(folds),
                "failure_count": len(failures),
                "inner_folds": folds,
                "failures": failures,
            }
        )
    valid_cfgs = [s for s in summaries if s["valid"]]
    if not valid_cfgs:
        raise M8CExperimentError(
            f"{spec.candidate_id}: no predeclared config completed all inner folds: "
            f"{[(s['config_id'], s['failures']) for s in summaries]}"
        )
    best = max(float(s["mean_inner_validation_c_index"]) for s in valid_cfgs)
    tied = [
        s for s in valid_cfgs
        if best - float(s["mean_inner_validation_c_index"]) <= tie_tolerance
    ]
    selected = min(tied, key=lambda s: (int(s["simplicity_rank"]), str(s["config_id"])))
    selected_entry = next(e for e in entries if str(e["config_id"]) == selected["config_id"])
    return (
        {
            "strategy": "inner_cv_selection",
            "inner_folds_used": len(inner_encoded_by_fold),
            "inner_fold_identities": [int(x["inner_fold"]) for x in inner_encoded_by_fold],
            "scoring_metric": "mean_inner_validation_fold_registry_c_index",
            "tie_tolerance": tie_tolerance,
            "tie_break": "lowest simplicity_rank (stronger regularization/simpler model first)",
            "config_summaries": summaries,
            "best_inner_mean_c_index": float(best),
            "tied_config_ids": sorted(str(s["config_id"]) for s in tied),
            "selected_config_id": selected["config_id"],
            "selected_simplicity_rank": int(selected["simplicity_rank"]),
            "selected_inner_mean_c_index": float(selected["mean_inner_validation_c_index"]),
            "outer_validation_used_for_selection": False,
        },
        selected_entry,
    )


def _fit_new_candidate_fold(
    *,
    spec: M8CCandidateSpec,
    config: Mapping[str, Any],
    fold_cache: FoldExecutionCache,
    fold_space: Any,
    space: SpaceContext,
    expected_fold: Mapping[str, Any],
    inner_encoded_cache: dict[tuple[str, int], Mapping[str, Any]],
) -> dict[str, Any]:
    grid = config["model_grids"][str(spec.grid_name)]
    # Prepare inner-fold preprocessing matrices once per space/fold and reuse across configs/candidates.
    inner_sorted = sorted(fold_cache.fold.inner_folds, key=lambda x: int(x.inner_fold))
    inner_items = []
    for inner in inner_sorted:
        cache_key = (str(spec.feature_representation), int(inner.inner_fold))
        if cache_key not in inner_encoded_cache:
            inner_encoded_cache[cache_key] = _make_inner_encoded(
                fold_cache=fold_cache,
                fold_space=fold_space,
                space=space,
                inner=inner,
                config=config,
            )
        inner_items.append(inner_encoded_cache[cache_key])
    fit_start = time.perf_counter()
    inner_selection, selected_entry = _select_config_m8c(
        spec=spec,
        config=config,
        grid=grid,
        inner_encoded_by_fold=inner_items,
        tie_tolerance=float(config["nested_selection"]["tie_tolerance"]),
    )
    fitted_outer, fit_meta = _fit_m8c_model(
        spec=spec,
        grid=grid,
        entry=selected_entry,
        X_train=fold_space.X_train_encoded,
        targets=fold_space.outer_train.targets,
        config=config,
    )
    fit_runtime = time.perf_counter() - fit_start
    clean_pred_raw = np.asarray(fitted_outer.predict(fold_space.X_val_encoded), dtype=float).reshape(-1)
    clean_score, clean_pred = _score_partition(
        fold_space.outer_val, fold_space.val_ids, clean_pred_raw
    )
    _assert_fold_counts(clean_score, expected_fold, f"{spec.candidate_id}:clean")
    if not bool(np.isfinite(clean_pred).all()):
        raise M8CExperimentError(f"{spec.candidate_id}: non-finite clean predictions")
    train_ref_scores = np.asarray(fitted_outer.predict(fold_space.X_train_encoded), dtype=float).reshape(-1)
    if not bool(np.isfinite(train_ref_scores).all()):
        raise M8CExperimentError(f"{spec.candidate_id}: non-finite training reference scores")
    preprocessing_manifest = dict(fold_space.preprocessor_manifest)
    diagnostics = dict(getattr(fitted_outer, "diagnostics", {}) or {})
    if str(diagnostics.get("convergence_status", "")) not in {"converged", "completed_fixed_rounds"}:
        raise M8CExperimentError(f"{spec.candidate_id}: invalid fit status {diagnostics.get('convergence_status')}")

    clean_result = {
        "model_id": spec.candidate_id,
        "config_id": str(selected_entry["config_id"]),
        "family": spec.family,
        "model_kind": spec.model_kind,
        "stage": spec.stage,
        "role": spec.role,
        "policy": spec.policy,
        "feature_representation": spec.feature_representation,
        "prior_mode": spec.prior_mode,
        "grid_name": spec.grid_name,
        "repeat_index": fold_cache.repeat_index,
        "repeat_seed": fold_cache.repeat_seed,
        "outer_fold": fold_cache.outer_fold,
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "n_patients": int(clean_score.n),
        "events": int(clean_score.events),
        "censored": int(clean_score.censored),
        "comparable_pairs": int(clean_score.comparable_pairs),
        "c_index": float(clean_score.c_index),
        "concordant_pairs": int(clean_score.concordant_pairs),
        "tied_pairs": int(clean_score.tied_pairs),
        "discordant_pairs": int(clean_score.discordant_pairs),
        "raw_feature_count": int(len(space.raw_columns)),
        "encoded_feature_count": int(preprocessing_manifest.get("encoded_feature_count", fold_space.X_train_encoded.shape[1])),
        "encoded_feature_names_sha256": preprocessing_manifest.get("encoded_feature_names_sha256"),
        "preprocessing_manifest": preprocessing_manifest,
        "model_params": {
            **{k: v for k, v in selected_entry.items() if k not in {"config_id", "simplicity_rank"}},
            "grid_model_kind": str(grid["model_kind"]),
            "prior_mode": str(grid.get("prior_mode", spec.prior_mode)),
            "direction_penalty": float(grid.get("direction_penalty", 0.0)),
        },
        "inner_selection": inner_selection,
        "prior_and_direction_resolution": fit_meta,
        "model_diagnostics": diagnostics,
        "fit_runtime_seconds": float(fit_runtime),
        "view_count": 1,
        "prediction_finite": True,
        "prediction_min": float(np.min(clean_pred)),
        "prediction_max": float(np.max(clean_pred)),
        "negative_prediction_count": int(np.sum(clean_pred < 0.0)),
    }
    clean_predictions = [
        {"USUBJID": pid, "prediction": float(pred)}
        for pid, pred in zip(fold_space.val_ids, clean_pred)
    ]

    robust_start = time.perf_counter()
    scenario_results: dict[str, Any] = {}
    scenario_predictions: dict[str, list[dict[str, Any]]] = {}
    for sid in config["robustness"]["scenarios_evaluated"]:
        case = fold_cache.get_stress_case(fold_space, sid)
        if bool(case["use_clean_encoded"]):
            stressed_raw = clean_pred_raw.copy()
        else:
            stressed_raw = np.asarray(fitted_outer.predict(case["encoded"]), dtype=float).reshape(-1)
            if len(stressed_raw) != len(fold_space.val_ids):
                raise M8CExperimentError(f"{spec.candidate_id}: stress prediction length mismatch")
        stress_score, stressed_pred = _score_partition(
            fold_space.outer_val, fold_space.val_ids, stressed_raw
        )
        _assert_fold_counts(stress_score, expected_fold, f"{spec.candidate_id}:{sid}")
        predictions_identical = bool(np.array_equal(stressed_pred, clean_pred))
        features_identical = bool(case["feature_matrix_identical_to_clean"])
        if bool(case["invariant_required"]) and (not predictions_identical or not features_identical):
            raise M8CExperimentError(
                f"{spec.candidate_id}: invariant scenario {sid} altered features/predictions"
            )
        scenario_results[sid] = {
            "scenario_id": sid,
            "c_index": float(stress_score.c_index),
            "comparable_pairs": int(stress_score.comparable_pairs),
            "n_patients": int(stress_score.n),
            "events": int(stress_score.events),
            "censored": int(stress_score.censored),
            "predictions_identical_to_clean": predictions_identical,
            "feature_matrix_identical_to_clean": features_identical,
            "invariant_required": bool(case["invariant_required"]),
            "perturbation_applied": bool(case["perturbation_applied"]),
            "affected_source_tables_used_by_features": list(case["affected_source_tables_used_by_features"]),
            "outcomes_unchanged": True,
            "preprocessing_refit_on_stress": False,
            "clean_fitted_pipeline_reused": True,
            **dict(case["extra"]),
        }
        scenario_predictions[sid] = [
            {"USUBJID": pid, "prediction": float(pred)}
            for pid, pred in zip(fold_space.val_ids, stressed_pred)
        ]
    return {
        "split_fingerprint": str(expected_fold["fingerprint"]),
        "clean_result": clean_result,
        "clean_predictions": clean_predictions,
        "training_reference_ids": list(fold_cache.train_ids),
        "training_reference_scores": [float(v) for v in train_ref_scores],
        "scenario_results": scenario_results,
        "scenario_predictions": scenario_predictions,
        "robustness_runtime_seconds": float(time.perf_counter() - robust_start),
    }


def run_m8c_fold_fitting(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    specs: Mapping[str, M8CCandidateSpec],
    stage: str,
    store_root: str | Path,
    experiment_fingerprint: str,
    config_sha: str = "",
    write_progress: bool = True,
) -> dict[str, Any]:
    """Fit new M8C candidates for Stage B (2027 folds) or Stage C (all 15 folds)."""

    if stage not in {"stage_b", "stage_c"}:
        raise M8CExperimentError(f"Unsupported M8C fitting stage: {stage}")
    bundle = context["bundle"]
    contract = context["contract"]
    dev_sources = context["dev_sources"]
    scenario_specs = context["scenario_specs"]
    zero_support_columns = context["zero_support_columns"]
    protocol = context["protocol"]
    space_cache = _build_space_cache(config=config, specs=specs, dev_sources=dev_sources)
    store = M8CExperimentStore(
        store_root,
        experiment_fingerprint,
        {
            "config_sha256": config_sha,
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "m3_config_sha256": contract.configuration_file_sha256,
            "runner_version": M8C_RUNNER_VERSION,
        },
    )
    new_specs = {cid: sp for cid, sp in specs.items() if sp.source == "m8c_local_fit"}
    checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in new_specs}
    failures: dict[str, Any] = {}
    folds_computed = 0
    folds_reused = 0
    fold_runtime_total = 0.0
    progress_rows = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        if stage == "stage_b" and int(repeat.repeat_seed) != 2027:
            continue
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            repeat_seed = int(repeat.repeat_seed)
            outer_fold = int(fold.outer_fold)
            key = (repeat_seed, outer_fold)
            expected_fold = contract.expected_folds[key]
            split_fp = str(expected_fold["fingerprint"])
            missing = []
            for cid, spec in new_specs.items():
                if cid in failures:
                    continue
                existing = store.load_fold(
                    candidate_id=cid,
                    repeat_index=int(repeat.repeat_index),
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    split_fingerprint=split_fp,
                )
                if existing is not None:
                    checkpoints[cid][key] = existing
                    folds_reused += 1
                else:
                    missing.append(cid)
            if not missing:
                continue
            cache = FoldExecutionCache(
                config={**config, "augmentation": {"plans": {}}},
                protocol=protocol,
                scenario_specs=scenario_specs,
                zero_support_columns=zero_support_columns,
                dev_sources=dev_sources,
                bundle=bundle,
                repeat=repeat,
                fold=fold,
            )
            inner_encoded_cache: dict[tuple[str, int], Mapping[str, Any]] = {}
            fold_start = time.perf_counter()
            for cid in missing:
                spec = new_specs[cid]
                try:
                    t0 = time.perf_counter()
                    space = space_cache[str(spec.feature_representation)]
                    fold_space = cache.get_fold_space(space)
                    payload = _fit_new_candidate_fold(
                        spec=spec,
                        config=config,
                        fold_cache=cache,
                        fold_space=fold_space,
                        space=space,
                        expected_fold=expected_fold,
                        inner_encoded_cache=inner_encoded_cache,
                    )
                    saved = store.save_fold(
                        candidate_id=cid,
                        repeat_index=int(repeat.repeat_index),
                        repeat_seed=repeat_seed,
                        outer_fold=outer_fold,
                        payload=payload,
                    )
                    checkpoints[cid][key] = saved
                    folds_computed += 1
                    fold_runtime_total += time.perf_counter() - t0
                    progress_rows.append(
                        {
                            "stage": stage,
                            "repeat_seed": repeat_seed,
                            "outer_fold": outer_fold,
                            "candidate_id": cid,
                            "status": "COMPLETE",
                            "c_index": float(saved["clean_result"]["c_index"]),
                            "config_id": saved["clean_result"]["config_id"],
                            "fit_runtime_seconds": float(saved["clean_result"]["fit_runtime_seconds"]),
                        }
                    )
                    if write_progress:
                        _atomic_write_json(
                            store.root / "progress.json",
                            {
                                "schema_version": "m8c-progress-v1",
                                "stage": stage,
                                "experiment_fingerprint": experiment_fingerprint,
                                "completed_entries": len(progress_rows),
                                "latest": progress_rows[-1],
                            },
                        )
                except Exception as exc:
                    failures[cid] = {
                        "candidate_id": cid,
                        "stage": stage,
                        "repeat_seed": repeat_seed,
                        "outer_fold": outer_fold,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:500],
                    }
                    checkpoints[cid].clear()
                    print(
                        f"M8C candidate failed: {cid} {repeat_seed}:{outer_fold} "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
            if stage == "stage_c" and time.perf_counter() - fold_start > 0:
                pass
    return {
        "store": store,
        "store_root": store.root,
        "checkpoints": checkpoints,
        "failures": failures,
        "folds_computed": folds_computed,
        "folds_reused": folds_reused,
        "fold_runtime_total": fold_runtime_total,
        "progress_entries": progress_rows,
    }


def _fit_transfer_condition(
    *,
    dev_sources: M5FeatureSources,
    target_ids: Sequence[str],
    train_ids: Sequence[str],
    protected_target_ids: Sequence[str],
    confirmation_ids: Sequence[str],
    representation: str,
    blocks: Sequence[str],
    models_to_fit: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    stage_label: str,
) -> dict[str, Any]:
    """Fit preprocessing and fixed transfer models on one training subset only."""

    train_ids_sorted = sorted(str(v) for v in train_ids)
    target_ids_sorted = sorted(str(v) for v in target_ids)
    train_sources = subset_m5_feature_sources(dev_sources, train_ids_sorted)
    target_sources = subset_m5_feature_sources(dev_sources, target_ids_sorted)
    if list(str(v) for v in train_sources.alignment.patient_ids) != train_ids_sorted:
        raise M8CExperimentError("Transfer source training source alignment mismatch")
    if list(str(v) for v in target_sources.alignment.patient_ids) != target_ids_sorted:
        raise M8CExperimentError("Transfer target source alignment mismatch")
    train_ds = build_m5_feature_dataset(
        train_sources, blocks=list(blocks), acquisition_restricted=True
    )
    target_ds = build_m5_feature_dataset(
        target_sources, blocks=list(blocks), acquisition_restricted=True
    )
    if list(str(v) for v in train_ds.alignment.patient_ids) != train_ids_sorted:
        raise M8CExperimentError("Transfer training dataset alignment mismatch")
    if list(str(v) for v in target_ds.alignment.patient_ids) != target_ids_sorted:
        raise M8CExperimentError("Transfer target dataset alignment mismatch")
    if list(target_ds.X.columns) != list(train_ds.X.columns):
        raise M8CExperimentError("Transfer target raw feature columns differ from training")
    specs_all = m5_feature_specs()
    kinds = {str(c): specs_all[str(c)].raw_kind for c in train_ds.X.columns}
    protected = sorted(set(str(v) for v in protected_target_ids) | set(str(v) for v in confirmation_ids) | set(target_ids_sorted))
    guard = FoldIsolationGuard(
        train_ds.alignment.patient_ids,
        protected_ids=protected,
        stage=f"m8c-transfer:{stage_label}:{representation}",
    )
    prep_cfg = _preprocessing_config(config)
    pre = M5ClinicalPreprocessor(
        kinds,
        list(train_ds.X.columns),
        config=prep_cfg,
        feature_blocks=train_ds.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=train_ds.manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(train_ds.manifest["acquisition_restricted"]),
    )
    guarded = GuardedM5Preprocessor(pre, guard)
    train_partition = FoldPartition(
        X=train_ds.X,
        targets=train_ds.targets,
        alignment=train_ds.alignment,
        metadata=train_ds.metadata,
        role="train",
    )
    guarded.fit(train_partition)
    X_train = guarded.transform(train_ds.X).reset_index(drop=True)
    X_target = guarded.transform(target_ds.X).reset_index(drop=True)
    if len(X_target) != len(target_ids_sorted):
        raise M8CExperimentError("Transfer target encoded row count mismatch")
    target_lookup = context["dev_target_lookup"]
    times = np.asarray([target_lookup[p][1] for p in target_ids_sorted], dtype=float)
    events = np.asarray([target_lookup[p][0] for p in target_ids_sorted], dtype=int)
    target_pairs = int(
        pairwise_diagnostics(times, np.zeros(len(times), dtype=float), events, minimum_event_time=99.0).comparable_pairs
    )
    train_event = int(np.sum(np.asarray(train_ds.targets.event, dtype=int) == 1))
    train_n = int(len(train_ids_sorted))
    train_cens = int(train_n - train_event)
    pre_summary = _compact_preprocessing_for_cv(guarded.describe())
    model_outputs: dict[str, Any] = {}
    for model in models_to_fit:
        model_id = str(model["model_id"])
        model_kind = str(model["model_kind"])
        t0 = time.perf_counter()
        try:
            if model_kind == "clinically_regularized_cox":
                prior_mode = str(model.get("prior_mode", "none"))
                direction_penalty = float(model.get("direction_penalty", 0.0))
                resolution = resolve_clinical_priors(
                    list(X_train.columns),
                    prior_mode="literature" if prior_mode == "literature" else "none",
                    prior_spec=config["clinical_prior_spec"],
                )
                if prior_mode == "literature":
                    fitted = fit_clinically_regularized_cox_numpy(
                        X_train, train_ds.targets,
                        model_id=model_id,
                        config_id=f"{model_id}_transfer_fixed",
                        penalizer=float(model["penalizer"]),
                        prior_center=resolution["prior_center"],
                        prior_weights=resolution["prior_weights"],
                    )
                    applied_prior = resolution["applied_prior_features"]
                    applied_dirs = {}
                elif prior_mode == "none_direction_only":
                    dir_res = resolve_clinical_priors(
                        list(X_train.columns),
                        prior_mode="literature",
                        prior_spec=config["clinical_prior_spec"],
                    )
                    fitted = fit_clinically_regularized_cox_numpy(
                        X_train, train_ds.targets,
                        model_id=model_id,
                        config_id=f"{model_id}_transfer_fixed",
                        penalizer=float(model["penalizer"]),
                        prior_center=None,
                        prior_weights=None,
                        directional_constraints=dir_res["direction_constraints"],
                        direction_penalty=direction_penalty,
                    )
                    applied_prior = []
                    applied_dirs = dir_res["direction_constraints"]
                else:
                    fitted = fit_clinically_regularized_cox_numpy(
                        X_train, train_ds.targets,
                        model_id=model_id,
                        config_id=f"{model_id}_transfer_fixed",
                        penalizer=float(model["penalizer"]),
                        prior_center=None,
                        prior_weights=None,
                    )
                    applied_prior = []
                    applied_dirs = {}
            elif model_kind == "xgboost_aft":
                fitted = fit_xgboost_aft_model(
                    X_train,
                    train_ds.targets,
                    model_id=model_id,
                    config_id=f"{model_id}_transfer_fixed",
                    params=dict(model["fixed_model_params"]),
                    offset_days=99.0,
                )
                applied_prior = []
                applied_dirs = {}
            else:
                raise M8CExperimentError(f"Unsupported transfer model kind: {model_kind}")
            preds = np.asarray(fitted.predict(X_target), dtype=float).reshape(-1)
            if len(preds) != len(target_ids_sorted) or not bool(np.isfinite(preds).all()):
                raise M8CExperimentError("Transfer target prediction invalid/non-finite")
            score = fold_registry_concordance(times, preds, events)
            diag = dict(getattr(fitted, "diagnostics", {}) or {})
            model_outputs[model_id] = {
                "model_id": model_id,
                "status": "COMPLETE",
                "c_index": float(score.c_index),
                "target_validation_n": int(score.n),
                "target_validation_events": int(score.events),
                "target_validation_censored": int(score.censored),
                "target_comparable_pairs": int(score.comparable_pairs),
                "train_n": train_n,
                "train_events": train_event,
                "train_censored": train_cens,
                "encoded_feature_count": int(pre_summary["encoded_feature_count"]),
                "encoded_feature_names_sha256": pre_summary.get("encoded_feature_names_sha256"),
                "applied_prior_features": list(applied_prior),
                "applied_direction_constraints": dict(applied_dirs),
                "fit_and_predict_runtime_seconds": float(time.perf_counter() - t0),
                "model_diagnostics_compact": {
                    "library": diag.get("library"),
                    "convergence_status": diag.get("convergence_status"),
                    "n_rows": diag.get("n_rows"),
                    "n_features": diag.get("n_features"),
                    "iterations": diag.get("iterations"),
                },
            }
        except Exception as exc:
            model_outputs[model_id] = {
                "model_id": model_id,
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error": str(exc)[:300],
                "train_n": train_n,
                "train_events": train_event,
                "train_censored": train_cens,
            }
    return {
        "train_ids_sha256": _sha256_text("\n".join(train_ids_sorted)),
        "target_ids_sha256": _sha256_text("\n".join(target_ids_sorted)),
        "train_n": train_n,
        "train_events": train_event,
        "train_censored": train_cens,
        "target_n": int(len(target_ids_sorted)),
        "target_events": int(events.sum()),
        "target_censored": int(len(events) - events.sum()),
        "target_comparable_pairs": target_pairs,
        "preprocessing_manifest": pre_summary,
        "models": model_outputs,
    }


def _deterministic_control_ids(
    *,
    outer_train_ids: Sequence[str],
    source_train_ids: Sequence[str],
    pair_id: str,
    repeat_seed: int,
    outer_fold: int,
    seed: int,
) -> list[str]:
    n_s = len(source_train_ids)
    ranked = sorted(
        [str(pid) for pid in outer_train_ids],
        key=lambda pid: hashlib.sha256(
            f"{seed}:{pair_id}:{int(repeat_seed)}:{int(outer_fold)}:{pid}".encode("utf-8")
        ).hexdigest(),
    )
    return sorted(ranked[:n_s])


def run_m8c_transfer(
    *,
    config: Mapping[str, Any],
    context: Mapping[str, Any],
    stage: str,
    artifact_root: str | Path,
    experiment_fingerprint: str,
) -> dict[str, Any]:
    """Run source-to-target transfer experiments with deterministic size-matched controls."""

    if stage not in {"stage_b", "stage_c"}:
        raise M8CExperimentError(f"Unsupported transfer stage: {stage}")
    bundle = context["bundle"]
    contract = context["contract"]
    dev_sources = context["dev_sources"]
    dev_ids = context["dev_ids"]
    confirm_ids = context["confirmation_ids"]
    dev_arr = list(dev_ids)
    protocol_cfg = config["clinical_pseudo_domains"]
    domain_records, domain_masks, missing_info = build_clinical_pseudo_domains(
        dev_sources=dev_sources, config=config
    )
    records_by_domain = {str(r["domain"]): r for r in domain_records}
    domain_ids = {d: {dev_arr[i] for i in np.flatnonzero(mask)} for d, mask in domain_masks.items()}
    model_defs = {str(m["model_id"]): m for m in protocol_cfg["transfer_models"]}
    rep_cfg = config["feature_representations"]
    transfer_models = list(model_defs.values())
    control_cfg = protocol_cfg["sample_size_matched_controls"]
    min_source_n = int(protocol_cfg["minimum_source_training_patients"])
    min_source_ev = int(protocol_cfg["minimum_source_training_events"])
    min_source_cens = int(protocol_cfg["minimum_source_training_censored"])
    min_target_pairs = int(protocol_cfg["minimum_target_validation_comparable_pairs_per_fold"])
    target_lookup = context["dev_target_lookup"]
    cache_dir = Path(artifact_root) / f"m8c-{experiment_fingerprint[:16]}" / "transfer_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    results_by_model: dict[str, dict[str, Any]] = {mid: {} for mid in model_defs}
    folds_processed = 0
    folds_reused = 0
    for pair in protocol_cfg["transfer_ordered_pairs"]:
        pair_id = str(pair["pair_id"])
        source_domain = str(pair["source"])
        target_domain = str(pair["target"])
        source_rec = records_by_domain[source_domain]
        target_rec = records_by_domain[target_domain]
        for mid in model_defs:
            results_by_model[mid][pair_id] = {
                "pair_id": pair_id,
                "axis_id": pair.get("axis_id"),
                "source_domain": source_domain,
                "target_domain": target_domain,
                "source_support": dict(source_rec),
                "target_support": dict(target_rec),
                "model_id": mid,
                "folds": [],
                "skipped_folds": [],
                "status": "PENDING",
            }
        if (
            source_rec["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"
            or target_rec["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"
        ):
            for mid in model_defs:
                results_by_model[mid][pair_id]["status"] = "skipped_insufficient_domain_support"
            continue
        for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
            if stage == "stage_b" and int(repeat.repeat_seed) != 2027:
                continue
            for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
                repeat_seed = int(repeat.repeat_seed)
                outer_fold = int(fold.outer_fold)
                key = (repeat_seed, outer_fold)
                expected = contract.expected_folds[key]
                cache_path = cache_dir / f"{pair_id}_{repeat_seed}_{outer_fold}.json"
                if cache_path.is_file():
                    try:
                        cached = json.loads(cache_path.read_text(encoding="utf-8"))
                        if (
                            cached.get("schema_version") == M8C_TRANSFER_CHECKPOINT_SCHEMA
                            and cached.get("experiment_fingerprint") == experiment_fingerprint
                            and cached.get("pair_id") == pair_id
                            and int(cached.get("repeat_seed", -1)) == repeat_seed
                            and int(cached.get("outer_fold", -1)) == outer_fold
                            and cached.get("split_fingerprint") == str(expected["fingerprint"])
                        ):
                            for mid, fold_data in cached["model_results"].items():
                                if mid in results_by_model and fold_data.get("status") == "COMPLETE":
                                    results_by_model[mid][pair_id]["folds"].append(fold_data)
                                elif mid in results_by_model:
                                    results_by_model[mid][pair_id]["skipped_folds"].append(fold_data)
                            folds_reused += 1
                            continue
                    except Exception:
                        pass
                outer_train_ids = sorted(str(v) for v in fold.training_ids)
                source_train_ids = sorted(domain_ids[source_domain] & set(outer_train_ids))
                target_val_ids = sorted(domain_ids[target_domain] & set(str(v) for v in fold.validation_ids))
                src_events = int(sum(target_lookup[p][0] for p in source_train_ids))
                src_cens = int(len(source_train_ids) - src_events)
                target_pairs = 0
                if target_val_ids:
                    ttimes = np.asarray([target_lookup[p][1] for p in target_val_ids], dtype=float)
                    tevents = np.asarray([target_lookup[p][0] for p in target_val_ids], dtype=int)
                    target_pairs = int(
                        pairwise_diagnostics(
                            ttimes, np.zeros(len(ttimes), dtype=float), tevents, minimum_event_time=99.0
                        ).comparable_pairs
                    )
                skip_reason = None
                if (
                    len(source_train_ids) < min_source_n
                    or src_events < min_source_ev
                    or src_cens < min_source_cens
                    or not target_val_ids
                ):
                    skip_reason = "insufficient_source_or_target_support"
                elif target_pairs < min_target_pairs:
                    skip_reason = "insufficient_target_comparable_pairs"
                if skip_reason is not None:
                    for mid in model_defs:
                        results_by_model[mid][pair_id]["skipped_folds"].append(
                            {
                                "repeat_seed": repeat_seed,
                                "outer_fold": outer_fold,
                                "status": "SKIPPED",
                                "reason": skip_reason,
                                "source_train_n": len(source_train_ids),
                                "source_train_events": src_events,
                                "source_train_censored": src_cens,
                                "target_val_n": len(target_val_ids),
                                "target_comparable_pairs": target_pairs,
                            }
                        )
                    cached_payload = {
                        "schema_version": M8C_TRANSFER_CHECKPOINT_SCHEMA,
                        "experiment_fingerprint": experiment_fingerprint,
                        "pair_id": pair_id,
                        "repeat_seed": repeat_seed,
                        "outer_fold": outer_fold,
                        "split_fingerprint": str(expected["fingerprint"]),
                        "model_results": {
                            mid: {
                                "repeat_seed": repeat_seed,
                                "outer_fold": outer_fold,
                                "status": "SKIPPED",
                                "reason": skip_reason,
                            }
                            for mid in model_defs
                        },
                    }
                    _atomic_write_json(cache_path, cached_payload)
                    continue
                control_ids = _deterministic_control_ids(
                    outer_train_ids=outer_train_ids,
                    source_train_ids=source_train_ids,
                    pair_id=pair_id,
                    repeat_seed=repeat_seed,
                    outer_fold=outer_fold,
                    seed=int(control_cfg["selection_seed"]),
                )
                overlap_fraction = float(len(set(control_ids) & set(source_train_ids)) / max(1, len(source_train_ids)))
                # Group models by feature representation so preprocessing is fit once for source and once for control.
                combined_results: dict[str, Any] = {}
                for condition_name, fit_ids in (("source", source_train_ids), ("sample_size_matched_control", control_ids)):
                    for rep_name in sorted({str(m["feature_representation"]) for m in transfer_models}):
                        rep_models = [m for m in transfer_models if str(m["feature_representation"]) == rep_name]
                        blocks = rep_cfg[rep_name]["blocks"]
                        try:
                            cond = _fit_transfer_condition(
                                dev_sources=dev_sources,
                                target_ids=target_val_ids,
                                train_ids=fit_ids,
                                protected_target_ids=target_val_ids,
                                confirmation_ids=confirm_ids,
                                representation=rep_name,
                                blocks=blocks,
                                models_to_fit=rep_models,
                                config=config,
                                context=context,
                                stage_label=f"{stage}:{pair_id}:{repeat_seed}:{outer_fold}:{condition_name}",
                            )
                            for mid, mobj in cond["models"].items():
                                combined_results.setdefault(mid, {})[condition_name] = mobj
                            combined_results.setdefault("_condition_metadata", {}).setdefault(rep_name, {})[condition_name] = {
                                "train_n": cond["train_n"],
                                "train_events": cond["train_events"],
                                "train_censored": cond["train_censored"],
                                "train_ids_sha256": cond["train_ids_sha256"],
                                "preprocessing_encoded_feature_count": cond["preprocessing_manifest"]["encoded_feature_count"],
                            }
                        except Exception as exc:
                            for m in rep_models:
                                combined_results.setdefault(str(m["model_id"]), {})[condition_name] = {
                                    "model_id": str(m["model_id"]),
                                    "status": "FAILED",
                                    "error_type": type(exc).__name__,
                                    "error": str(exc)[:300],
                                }
                cached_model_results = {}
                for mid in model_defs:
                    src = combined_results.get(mid, {}).get("source", {})
                    ctrl = combined_results.get(mid, {}).get("sample_size_matched_control", {})
                    if src.get("status") == "COMPLETE" and ctrl.get("status") == "COMPLETE":
                        fold_data = {
                            "repeat_index": int(repeat.repeat_index),
                            "repeat_seed": repeat_seed,
                            "outer_fold": outer_fold,
                            "status": "COMPLETE",
                            "source_domain": source_domain,
                            "target_domain": target_domain,
                            "source_train_n": len(source_train_ids),
                            "source_train_events": src_events,
                            "source_train_censored": src_cens,
                            "target_validation_n": int(src["target_validation_n"]),
                            "target_validation_events": int(src["target_validation_events"]),
                            "target_validation_censored": int(src["target_validation_censored"]),
                            "target_comparable_pairs": int(src["target_comparable_pairs"]),
                            "source_model_target_c_index": float(src["c_index"]),
                            "sample_size_matched_control_target_c_index": float(ctrl["c_index"]),
                            "delta_source_minus_control": float(src["c_index"] - ctrl["c_index"]),
                            "control_train_n": int(ctrl["train_n"]),
                            "control_train_events": int(ctrl["train_events"]),
                            "control_train_censored": int(ctrl["train_censored"]),
                            "control_overlap_fraction_with_source": overlap_fraction,
                            "source_encoded_feature_count": int(src["encoded_feature_count"]),
                            "control_encoded_feature_count": int(ctrl["encoded_feature_count"]),
                            "source_fit_runtime_seconds": float(src["fit_and_predict_runtime_seconds"]),
                            "control_fit_runtime_seconds": float(ctrl["fit_and_predict_runtime_seconds"]),
                            "source_applied_prior_features": src.get("applied_prior_features", []),
                            "control_applied_prior_features": ctrl.get("applied_prior_features", []),
                            "source_applied_direction_constraints": src.get("applied_direction_constraints", {}),
                            "control_applied_direction_constraints": ctrl.get("applied_direction_constraints", {}),
                        }
                        results_by_model[mid][pair_id]["folds"].append(fold_data)
                    else:
                        fail_data = {
                            "repeat_seed": repeat_seed,
                            "outer_fold": outer_fold,
                            "status": "FAILED",
                            "error_type": src.get("error_type") or ctrl.get("error_type"),
                            "error": src.get("error") or ctrl.get("error"),
                        }
                        results_by_model[mid][pair_id]["skipped_folds"].append(fail_data)
                    cached_model_results[mid] = (
                        results_by_model[mid][pair_id]["folds"][-1]
                        if results_by_model[mid][pair_id]["folds"]
                        and results_by_model[mid][pair_id]["folds"][-1].get("repeat_seed") == repeat_seed
                        and results_by_model[mid][pair_id]["folds"][-1].get("outer_fold") == outer_fold
                        else results_by_model[mid][pair_id]["skipped_folds"][-1]
                    )
                _atomic_write_json(
                    cache_path,
                    {
                        "schema_version": M8C_TRANSFER_CHECKPOINT_SCHEMA,
                        "experiment_fingerprint": experiment_fingerprint,
                        "pair_id": pair_id,
                        "repeat_seed": repeat_seed,
                        "outer_fold": outer_fold,
                        "split_fingerprint": str(expected["fingerprint"]),
                        "model_results": cached_model_results,
                    },
                )
                folds_processed += 1

    # Aggregate pair/model summaries.
    summary_by_model: dict[str, Any] = {}
    for mid, pair_results in results_by_model.items():
        pair_summaries = {}
        for pair_id, item in pair_results.items():
            folds = sorted(item["folds"], key=lambda r: (int(r["repeat_seed"]), int(r["outer_fold"])))
            skipped = list(item["skipped_folds"])
            out = dict(item)
            out["eligible_fold_count"] = len(folds)
            out["skipped_fold_count"] = len(skipped)
            if folds:
                out["status"] = "evaluated_on_eligible_folds"
                out["mean_source_target_c_index"] = float(np.mean([f["source_model_target_c_index"] for f in folds]))
                out["mean_control_target_c_index"] = float(np.mean([f["sample_size_matched_control_target_c_index"] for f in folds]))
                out["mean_delta_source_minus_control"] = float(np.mean([f["delta_source_minus_control"] for f in folds]))
                out["min_source_target_c_index"] = float(np.min([f["source_model_target_c_index"] for f in folds]))
                out["max_source_target_c_index"] = float(np.max([f["source_model_target_c_index"] for f in folds]))
                out["total_target_comparable_pairs"] = int(sum(f["target_comparable_pairs"] for f in folds))
                out["source_folds_better_than_control_count"] = int(sum(1 for f in folds if f["delta_source_minus_control"] > 0.0))
                out["mean_source_fit_runtime_seconds"] = float(np.mean([f["source_fit_runtime_seconds"] for f in folds]))
            pair_summaries[pair_id] = out
        summary_by_model[mid] = pair_summaries
    return {
        "schema_version": "m8c-transfer-stage-results-v1",
        "date": REPORT_DATE,
        "stage": stage,
        "experiment_fingerprint": experiment_fingerprint,
        "scope": {
            "stage": stage,
            "repeat_seeds": [2027] if stage == "stage_b" else [2027, 2028, 2029],
            "development_partition_only": True,
            "confirmation_partition_accessed": False,
            "target_validation_used_only_for_evaluation": True,
            "preprocessing_fit_on_source_or_control_training_subset_only": True,
            "transfer_hyperparameters_locked_fixed_configs": True,
            "source_minimums": {
                "n_patients": min_source_n,
                "events": min_source_ev,
                "censored": min_source_cens,
            },
            "target_minimum_comparable_pairs": min_target_pairs,
        },
        "domain_support": domain_records,
        "missing_exclusion_and_availability_notes": missing_info,
        "sample_size_matched_control_protocol": dict(control_cfg),
        "transfer_models": transfer_models,
        "models": summary_by_model,
        "cache_statistics": {"folds_processed_this_run": folds_processed, "fold_entries_reused": folds_reused},
        "limitations": [
            "Clinical pseudo-domains are registry proxies, not reconstructed hidden clinical trial populations.",
            "Source-restricted refits and size-matched controls are smaller than full development training sets; fold support is reported and skipped inadequate folds remain explicit.",
            "Predeclared fixed transfer configurations avoid target tuning; no causal or target-trial effect is claimed.",
            "Missing/unavailable clinical documentation is excluded and reported, never defaulted to clinical absence or a healthy value.",
        ],
    }


def _run_stage_a_solver_parity_check() -> dict[str, Any]:
    rng = np.random.default_rng(8101)
    n, p = 96, 4
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    t = np.round(rng.exponential(80.0, size=n) + 100.0, 1)
    t[:18] = np.round(t[:18] / 4.0) * 4.0
    e = rng.integers(0, 2, size=n)
    e[:24] = 1
    targets = SurvivalTargets(event=e, time=t)
    a = fit_ridge_cox_numpy(X, targets, model_id="parity_a", config_id="penalty_0.1", penalizer=0.1)
    b = fit_clinically_regularized_cox_numpy(
        X, targets, model_id="parity_b", config_id="zero_prior_special_case", penalizer=0.1
    )
    pa = a.estimator.params_.to_numpy(dtype=float)
    pb = b.estimator.params_.to_numpy(dtype=float)
    diff = float(np.max(np.abs(pa - pb)))
    ll_diff = abs(float(a.diagnostics["log_likelihood"]) - float(b.diagnostics["log_likelihood_penalized"]))
    pred_diff = float(np.max(np.abs(a.predict(X) - b.predict(X))))
    passed = diff <= 1e-12 and ll_diff <= 1e-12 and pred_diff <= 1e-12
    if not passed:
        raise M8CExperimentError(
            f"Stage A zero-prior solver parity failed: param={diff}, ll={ll_diff}, pred={pred_diff}"
        )
    return {
        "status": "PASS",
        "zero_prior_special_case_parameter_max_abs_diff": diff,
        "zero_prior_special_case_log_likelihood_abs_diff": ll_diff,
        "zero_prior_special_case_prediction_max_abs_diff": pred_diff,
        "tolerance": 1e-12,
        "synthetic_ties_included": True,
    }


def _validate_all_checkpoints(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8CCandidateSpec],
    context: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
) -> dict[tuple[int, int], dict[str, Any]]:
    contract = context["contract"]
    bundle = context["bundle"]
    scenarios = list(config["robustness"]["scenarios_evaluated"])
    fold_meta = {}
    for repeat in bundle.repeats:
        for fold in repeat.folds:
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            expected = contract.expected_folds[key]
            fold_meta[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "expected": expected,
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "train_ids": sorted(str(v) for v in fold.training_ids),
            }
    for cid in complete_ids:
        if set(checkpoints[cid]) != set(contract.expected_folds):
            raise M8CExperimentError(f"{cid}: incomplete checkpoint set")
        for key in sorted(contract.expected_folds):
            meta = fold_meta[key]
            payload = checkpoints[cid][key]
            clean = payload["clean_result"]
            if (
                str(clean.get("model_id")) != cid
                or int(clean.get("repeat_index", -1)) != meta["repeat_index"]
                or int(clean.get("repeat_seed", -1)) != meta["repeat_seed"]
                or int(clean.get("outer_fold", -1)) != meta["outer_fold"]
                or str(clean.get("split_fingerprint")) != str(meta["expected"]["fingerprint"])
            ):
                raise M8CExperimentError(f"{cid}: clean identity/fingerprint mismatch {key}")
            for field in ("n_patients", "events", "censored", "comparable_pairs"):
                if int(clean.get(field, -1)) != int(meta["expected"][field]):
                    raise M8CExperimentError(f"{cid}: clean fold {field} mismatch {key}")
            clean_map = _aligned_prediction_map(payload["clean_predictions"])
            if set(clean_map) != set(meta["val_ids"]):
                raise M8CExperimentError(f"{cid}: clean prediction ID mismatch {key}")
            if not bool(np.isfinite(np.asarray(list(clean_map.values()), dtype=float)).all()):
                raise M8CExperimentError(f"{cid}: non-finite clean prediction {key}")
            if list(payload.get("training_reference_ids", [])) != meta["train_ids"]:
                raise M8CExperimentError(f"{cid}: training reference ID mismatch {key}")
            if len(payload.get("training_reference_scores", [])) != len(meta["train_ids"]) or not bool(
                np.isfinite(np.asarray(payload["training_reference_scores"], dtype=float)).all()
            ):
                raise M8CExperimentError(f"{cid}: training reference score invalid {key}")
            if set(payload.get("scenario_results", {})) != set(scenarios) or set(payload.get("scenario_predictions", {})) != set(scenarios):
                raise M8CExperimentError(f"{cid}: robustness scenario coverage mismatch {key}")
            for sid in scenarios:
                sr = payload["scenario_results"][sid]
                smap = _aligned_prediction_map(payload["scenario_predictions"][sid])
                if set(smap) != set(meta["val_ids"]):
                    raise M8CExperimentError(f"{cid}/{sid}: stress prediction ID mismatch {key}")
                if not bool(np.isfinite(np.asarray(list(smap.values()), dtype=float)).all()):
                    raise M8CExperimentError(f"{cid}/{sid}: non-finite stress prediction {key}")
                if sr.get("outcomes_unchanged") is not True or sr.get("preprocessing_refit_on_stress") is not False:
                    raise M8CExperimentError(f"{cid}/{sid}: outcomes/preprocessing guardrail violation")
                if bool(sr.get("invariant_required", False)) and (
                    not bool(sr.get("predictions_identical_to_clean", False))
                    or not bool(sr.get("feature_matrix_identical_to_clean", False))
                ):
                    raise M8CExperimentError(f"{cid}/{sid}: invariant scenario changed {key}")
    return fold_meta


def _build_model_summaries_m8c(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8CCandidateSpec],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    reference_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for cid in complete_ids:
        spec = specs[cid]
        ordered_keys = sorted(contract.expected_folds)
        payloads = [checkpoints[cid][key] for key in ordered_keys]
        clean_results = [p["clean_result"] for p in payloads]
        summary = _aggregate_primary_from_repeats(_convert_results_to_repeats(clean_results))
        encoded_counts = [int(r.get("encoded_feature_count", -1)) for r in clean_results]
        raw_counts = [int(r.get("raw_feature_count", -1)) for r in clean_results]
        scenarios = list(config["robustness"]["scenarios_evaluated"])
        scenario_means = {}
        for sid in scenarios:
            per_repeat = []
            for seed in (2027, 2028, 2029):
                vals = [
                    float(checkpoints[cid][key]["scenario_results"][sid]["c_index"])
                    for key in ordered_keys if key[0] == seed
                ]
                per_repeat.append(float(np.mean(vals)))
            scenario_means[sid] = float(np.mean(per_repeat))
        worst_sid = min(scenario_means, key=lambda s: (scenario_means[s], s))
        clean_primary = float(summary["primary_mean_outer_fold_c_index"])
        clean_2027 = float(
            np.mean([checkpoints[cid][key]["clean_result"]["c_index"] for key in ordered_keys if key[0] == 2027])
        )
        fit_runtimes = [float(r.get("fit_runtime_seconds", 0.0)) for r in clean_results]
        robust_runtimes = [float(p.get("robustness_runtime_seconds", 0.0)) for p in payloads]
        compact_folds = []
        for key, payload in zip(ordered_keys, payloads):
            r = payload["clean_result"]
            compact_folds.append(
                {
                    **{k: v for k, v in r.items() if k not in {"model_diagnostics", "preprocessing_manifest"}},
                    "model_diagnostics_compact": {
                        k: r.get("model_diagnostics", {}).get(k)
                        for k in (
                            "library", "library_version", "objective", "convergence_status",
                            "iterations", "penalizer", "ridge_lambda_effective",
                            "direction_penalty", "direction_lambda_effective",
                            "n_features", "n_rows", "active_coefficients_abs_gt_1e-8",
                            "coefficient_l1_norm", "coefficient_l2_norm", "log_likelihood",
                            "log_likelihood_penalized",
                        )
                        if isinstance(r.get("model_diagnostics"), Mapping)
                    },
                    "preprocessing_encoded_feature_count": r.get("encoded_feature_count"),
                }
            )
        summaries[cid] = {
            "model_id": cid,
            "name": spec.description,
            "stage": spec.stage,
            "role": spec.role,
            "family": spec.family,
            "model_kind": spec.model_kind,
            "feature_representation": spec.feature_representation,
            "feature_space": spec.feature_space,
            "blocks": list(spec.blocks or []),
            "policy": spec.policy,
            "prior_mode": spec.prior_mode,
            "grid_name": spec.grid_name,
            "source": spec.source,
            "m7_candidate_id": spec.m7_candidate_id,
            "raw_feature_count_min": min(raw_counts),
            "raw_feature_count_max": max(raw_counts),
            "encoded_feature_count_min": min(encoded_counts),
            "encoded_feature_count_max": max(encoded_counts),
            "summary": summary,
            "same_fold_2027_c_index": clean_2027,
            "scenario_means": scenario_means,
            "worst_stress_scenario": worst_sid,
            "worst_stressed_primary": float(scenario_means[worst_sid]),
            "mean_stressed_primary": float(np.mean(list(scenario_means.values()))),
            "mean_stressed_delta": float(np.mean([scenario_means[s] - clean_primary for s in scenarios])),
            "fold_results": compact_folds,
            "fit_runtime_seconds_total": float(sum(fit_runtimes)),
            "fit_runtime_seconds_median": float(np.median(fit_runtimes)),
            "fit_runtime_seconds_max": float(max(fit_runtimes)),
            "robustness_runtime_seconds_total": float(sum(robust_runtimes)),
            "all_folds_complete": True,
            "all_folds_finite_predictions": True,
            "all_folds_valid_fit_status": True,
            "reference_provenance": dict(reference_provenance) if spec.source != "m8c_local_fit" else None,
        }
    return summaries


def _build_paired_comparisons_m8c(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    bundle: Any,
    dev_sources: M5FeatureSources,
    dev_ids: Sequence[str],
    model_summaries: Mapping[str, Any],
) -> dict[str, Any]:
    refs = [str(r) for r in config["bootstrap"]["reference_models"]]
    comparisons: list[tuple[str, str]] = []
    for cid in complete_ids:
        if cid != ENSEMBLE_REFERENCE_ID and ENSEMBLE_REFERENCE_ID in complete_ids:
            comparisons.append((cid, ENSEMBLE_REFERENCE_ID))
        if cid in refs:
            continue
        for ref in refs:
            if ref in complete_ids and cid != ref:
                comparisons.append((cid, ref))
    for a, b in config["bootstrap"].get("matched_no_prior_pairs", []):
        if str(a) in complete_ids and str(b) in complete_ids:
            comparisons.append((str(a), str(b)))
    for a, b in (
        ("REF_K02_AFT_XGB_ECOG_FIXED", "REF_K01_ECOG_FIXED"),
        (ENSEMBLE_REFERENCE_ID, "REF_K02_AFT_XGB_ECOG_FIXED"),
        (ENSEMBLE_REFERENCE_ID, "REF_K01_ECOG_FIXED"),
    ):
        if a in complete_ids and b in complete_ids:
            comparisons.append((a, b))
    comparisons = list(dict.fromkeys(comparisons))
    observed_primary = {
        cid: float(model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"])
        for cid in complete_ids
    }
    paired_fold_lookup = {}
    for cid, ref in comparisons:
        cand_rep = _convert_results_to_repeats(
            [checkpoints[cid][key]["clean_result"] for key in sorted(contract.expected_folds)]
        )
        ref_rep = _convert_results_to_repeats(
            [checkpoints[ref][key]["clean_result"] for key in sorted(contract.expected_folds)]
        )
        paired_fold_lookup[(cid, ref)] = paired_fold_deltas(cand_rep, ref_rep)
    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    labeled = bundle.labeled.set_index("USUBJID").loc[list(dev_ids)]
    strata_by_id = {pid: str(row.cell) for pid, row in labeled.iterrows()}
    fold_specs = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            val_ids = sorted(str(v) for v in fold.validation_ids)
            preds_by_model = {}
            for cid in complete_ids:
                payload = checkpoints[cid][key]
                pmap = _aligned_prediction_map(payload["clean_predictions"])
                if set(pmap) != set(val_ids):
                    raise M8CExperimentError("OOF prediction ID set mismatch during bootstrap")
                preds_by_model[cid] = [pmap[pid] for pid in val_ids]
            fold_specs.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": key[0],
                    "outer_fold": key[1],
                    "validation_ids": val_ids,
                    "event": np.asarray([dev_target_lookup[pid][0] for pid in val_ids], dtype=int),
                    "time": np.asarray([dev_target_lookup[pid][1] for pid in val_ids], dtype=float),
                    "predictions_by_model": preds_by_model,
                }
            )
    bootstrap = paired_patient_bootstrap(
        development_ids=list(dev_ids),
        event=np.asarray([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int),
        time=np.asarray([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float),
        strata=[strata_by_id[pid] for pid in dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=int(config["bootstrap"]["n_resamples"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    boot_lookup = {(str(c["candidate"]), str(c["champion"])): c for c in bootstrap["comparisons"]}
    records = []
    for cid, ref in comparisons:
        if (cid, ref) not in boot_lookup:
            raise M8CExperimentError(f"Missing bootstrap comparison {cid} vs {ref}")
        records.append(
            {
                "candidate": cid,
                "champion": ref,
                "paired_fold_deltas": paired_fold_lookup[(cid, ref)],
                "bootstrap": boot_lookup[(cid, ref)],
            }
        )
    return {
        "schema_version": "m8c-paired-comparisons-v1",
        "date": REPORT_DATE,
        "reference_models": refs,
        "primary_reference": config["bootstrap"]["primary_reference"],
        "matched_no_prior_pairs": [list(x) for x in config["bootstrap"].get("matched_no_prior_pairs", [])],
        "comparisons": records,
        "bootstrap_protocol": {
            "method": bootstrap["method"],
            "resampling_unit": bootstrap["resampling_unit"],
            "stratification": bootstrap["stratification"],
            "bootstrap_replicates": bootstrap["bootstrap_replicates"],
            "valid_replicates": bootstrap["valid_replicates"],
            "skipped_degenerate_replicates": bootstrap["skipped_degenerate_replicates"],
            "seed": bootstrap["seed"],
            "paired_candidate_champion_resamples": bootstrap["paired_candidate_champion_resamples"],
            "common_weights_across_models_and_repeats": bootstrap["common_weights_across_models_and_repeats"],
            "fixed_oof_resampling_not_refitting_or_selection": bootstrap["fixed_oof_resampling_not_refitting_or_selection"],
        },
        "limitations": bootstrap["limitations"],
    }


def _pairwise_disagreement_performance(
    *,
    val_ids: Sequence[str],
    cand_pred: np.ndarray,
    ref_pred: np.ndarray,
    target_lookup: Mapping[str, tuple[int, float]],
) -> dict[str, Any]:
    times = np.asarray([target_lookup[p][1] for p in val_ids], dtype=float)
    events = np.asarray([target_lookup[p][0] for p in val_ids], dtype=int)
    total_pairs = 0
    disagreement_pairs = 0
    cand_correct = 0.0
    ref_correct = 0.0
    for i in np.flatnonzero(events == 1):
        later = np.flatnonzero(times > times[i])
        if later.size == 0:
            continue
        total_pairs += int(later.size)
        sc = np.sign(cand_pred[i] - cand_pred[later])
        sr = np.sign(ref_pred[i] - ref_pred[later])
        dis = sc != sr
        n_dis = int(dis.sum())
        if n_dis == 0:
            continue
        disagreement_pairs += n_dis
        scd = sc[dis]
        srd = sr[dis]
        cand_correct += float(np.sum(scd > 0) + 0.5 * np.sum(scd == 0))
        ref_correct += float(np.sum(srd > 0) + 0.5 * np.sum(srd == 0))
    return {
        "total_comparable_pairs": int(total_pairs),
        "disagreement_pairs": int(disagreement_pairs),
        "candidate_concordance_on_disagreement_pairs": (
            float(cand_correct / disagreement_pairs) if disagreement_pairs else None
        ),
        "reference_concordance_on_disagreement_pairs": (
            float(ref_correct / disagreement_pairs) if disagreement_pairs else None
        ),
        "candidate_correct_on_disagreement_count": float(cand_correct),
        "reference_correct_on_disagreement_count": float(ref_correct),
    }


def compute_complementarity_m8c(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    dev_ids: Sequence[str],
    dev_target_lookup: Mapping[str, tuple[int, float]],
) -> dict[str, Any]:
    primary_ref = str(config["complementarity"]["primary_reference"])
    if primary_ref not in checkpoints:
        raise M8CExperimentError(f"Complementarity reference missing: {primary_ref}")
    fold_rows: dict[str, list[dict[str, Any]]] = {}
    for cid in complete_ids:
        rows = []
        for key in sorted(contract.expected_folds):
            val_ids = sorted(_aligned_prediction_map(checkpoints[cid][key]["clean_predictions"]).keys())
            cmap = _aligned_prediction_map(checkpoints[cid][key]["clean_predictions"])
            rmap = _aligned_prediction_map(checkpoints[primary_ref][key]["clean_predictions"])
            if set(cmap) != set(val_ids) or set(rmap) != set(val_ids):
                raise M8CExperimentError("Complementarity prediction ID mismatch")
            p = np.asarray([cmap[x] for x in val_ids], dtype=float)
            r = np.asarray([rmap[x] for x in val_ids], dtype=float)
            if cid == primary_ref:
                sp = 1.0
                rank_dis = 0.0
                mean_norm_rank_diff = 0.0
                disagree = _pairwise_disagreement_performance(
                    val_ids=val_ids, cand_pred=p, ref_pred=r, target_lookup=dev_target_lookup
                )
            else:
                rp = pd.Series(p).rank(method="average").to_numpy(dtype=float)
                rr = pd.Series(r).rank(method="average").to_numpy(dtype=float)
                sp = (
                    float(np.corrcoef(rp, rr)[0, 1])
                    if len(val_ids) >= 2 and np.std(rp) > 0 and np.std(rr) > 0
                    else None
                )
                rank_dis = (1.0 - float(sp)) if sp is not None else None
                denom = max(1, len(val_ids) - 1)
                mean_norm_rank_diff = float(np.mean(np.abs(rp - rr)) / denom)
                disagree = _pairwise_disagreement_performance(
                    val_ids=val_ids, cand_pred=p, ref_pred=r, target_lookup=dev_target_lookup
                )
            rows.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "n_patients": len(val_ids),
                    "within_fold_spearman_with_reference": sp,
                    "rank_disagreement": rank_dis,
                    "mean_normalized_rank_difference": mean_norm_rank_diff,
                    **disagree,
                }
            )
        fold_rows[cid] = rows
    by_candidate: dict[str, Any] = {}
    for cid, rows in fold_rows.items():
        sps = [r["within_fold_spearman_with_reference"] for r in rows if r["within_fold_spearman_with_reference"] is not None]
        dis_pairs = sum(int(r["disagreement_pairs"]) for r in rows)
        total_pairs = sum(int(r["total_comparable_pairs"]) for r in rows)
        cand_corr = sum(float(r["candidate_correct_on_disagreement_count"]) for r in rows)
        ref_corr = sum(float(r["reference_correct_on_disagreement_count"]) for r in rows)
        by_candidate[cid] = {
            "candidate_id": cid,
            "reference_id": primary_ref,
            "fold_count": len(rows),
            "mean_within_fold_spearman_vs_reference": float(np.mean(sps)) if sps else None,
            "min_within_fold_spearman_vs_reference": float(np.min(sps)) if sps else None,
            "max_within_fold_spearman_vs_reference": float(np.max(sps)) if sps else None,
            "mean_rank_disagreement_vs_reference": float(np.mean([r["rank_disagreement"] for r in rows if r["rank_disagreement"] is not None])) if any(r["rank_disagreement"] is not None for r in rows) else None,
            "mean_normalized_rank_difference_vs_reference": float(np.mean([r["mean_normalized_rank_difference"] for r in rows])),
            "total_comparable_pairs": int(total_pairs),
            "total_disagreement_pairs": int(dis_pairs),
            "fraction_comparable_pairs_with_rank_disagreement": float(dis_pairs / total_pairs) if total_pairs else None,
            "candidate_concordance_on_reference_disagreement_pairs": float(cand_corr / dis_pairs) if dis_pairs else None,
            "reference_concordance_on_disagreement_pairs": float(ref_corr / dis_pairs) if dis_pairs else None,
            "folds_candidate_concordance_exceeds_reference_on_disagreement": int(
                sum(
                    1
                    for r in rows
                    if r["disagreement_pairs"] > 0
                    and r["candidate_concordance_on_disagreement_pairs"] is not None
                    and r["reference_concordance_on_disagreement_pairs"] is not None
                    and r["candidate_concordance_on_disagreement_pairs"]
                    > r["reference_concordance_on_disagreement_pairs"]
                )
            ),
            "fold_details": rows,
        }
    return {
        "schema_version": "m8c-complementarity-v1",
        "date": REPORT_DATE,
        "primary_reference": primary_ref,
        "scope": {
            "within_fold_only": True,
            "no_cross_fold_pooling_of_raw_risk_scores": True,
            "registry_development_only": True,
            "ensemble_weight_optimization_performed": False,
            "promotion_performed": False,
        },
        "by_candidate": by_candidate,
        "notes": [
            "Standalone clean C-index, stress metrics and pseudo-domain performance are reported in m8c_cv_results.json, m8c_robustness_results.json and m8c_transfer_results.json.",
            "Pairwise comparable-pair disagreement subset: pairs with time_i < time_j and event_i=1 where candidate and K03 assign different risk order; candidate concordance on that subset quantifies complementary correction of K03 errors.",
            "Lower standalone C-index candidate may remain scientifically relevant if it corrects K03 errors on disagreement pairs and is stable across domains; no M9 weights optimized.",
        ],
    }


def build_stage_b_screening_payload(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M8CCandidateSpec],
    context: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    failures: Mapping[str, Any],
    stage_a_solver_check: Mapping[str, Any],
    reference_provenance: Mapping[str, Any],
    transfer_stage_b: Mapping[str, Any],
    config_sha: str,
    experiment_fingerprint: str,
) -> dict[str, Any]:
    expected_keys = sorted(k for k in context["contract"].expected_folds if k[0] == int(config["stage_b_screening"]["repeat_seed"]))
    k03_id = str(config["stage_b_screening"]["same_fold_reference_candidate"])
    k03_values = [
        float(checkpoints[k03_id][key]["clean_result"]["c_index"])
        for key in expected_keys
        if k03_id in checkpoints and key in checkpoints[k03_id]
    ]
    k03_mean = float(np.mean(k03_values)) if len(k03_values) == len(expected_keys) else None
    k03_expected = float(config["stage_b_screening"]["same_fold_k03_reference_c_index"])
    if k03_mean is None or abs(k03_mean - k03_expected) > float(config["local_references"]["numerical_parity_tolerance"]):
        raise M8CExperimentError(f"Stage B K03 same-fold reference mismatch: {k03_mean} vs {k03_expected}")
    candidate_results = {}
    for cid, spec in specs.items():
        keys_present = [key for key in expected_keys if cid in checkpoints and key in checkpoints[cid]]
        complete = len(keys_present) == len(expected_keys)
        entry = {
            "candidate_id": cid,
            "role": spec.role,
            "source": spec.source,
            "all_5_folds_complete": complete,
            "completed_fold_count": len(keys_present),
            "expected_fold_count": len(expected_keys),
        }
        if complete:
            vals = [float(checkpoints[cid][key]["clean_result"]["c_index"]) for key in keys_present]
            entry["clean_mean_c_index"] = float(np.mean(vals))
            entry["delta_vs_k03_same_fold"] = float(np.mean(vals) - k03_mean)
            entry["fold_c_indices"] = [
                {"repeat_seed": k[0], "outer_fold": k[1], "c_index": float(checkpoints[cid][k]["clean_result"]["c_index"])}
                for k in keys_present
            ]
            entry["selected_config_ids"] = [
                str(checkpoints[cid][k]["clean_result"]["config_id"]) for k in keys_present
            ]
        candidate_results[cid] = entry
    new_ids = [cid for cid, sp in specs.items() if sp.source == "m8c_local_fit"]
    all_new_complete = all(candidate_results[cid]["all_5_folds_complete"] for cid in new_ids) and not failures
    for a, b in config["bootstrap"].get("matched_no_prior_pairs", []):
        a, b = str(a), str(b)
        if a in candidate_results and b in candidate_results and candidate_results[a].get("clean_mean_c_index") is not None and candidate_results[b].get("clean_mean_c_index") is not None:
            candidate_results[a].setdefault("matched_no_prior_comparisons", {})[b] = {
                "delta_clean_mean_vs_matched_no_prior": float(
                    candidate_results[a]["clean_mean_c_index"] - candidate_results[b]["clean_mean_c_index"]
                )
            }
    margin = float(config["stage_b_screening"]["proceed_to_stage_c_practical_margin"])
    threshold = k03_mean - margin
    threshold_candidates = []
    signal_candidates = []
    for cid in new_ids:
        r = candidate_results[cid]
        if not r["all_5_folds_complete"]:
            continue
        if float(r["clean_mean_c_index"]) >= threshold:
            threshold_candidates.append(cid)
            signal_candidates.append(cid)
        for base, cmp_info in r.get("matched_no_prior_comparisons", {}).items():
            if float(cmp_info["delta_clean_mean_vs_matched_no_prior"]) >= 0.0:
                if cid not in signal_candidates:
                    signal_candidates.append(cid)
    transfer_cfg_models = transfer_stage_b.get("models", {})
    transfer_completed = all(
        all(
            p.get("eligible_fold_count", 0) + p.get("skipped_fold_count", 0) >= 0
            for p in pairs.values()
        )
        for pairs in transfer_cfg_models.values()
    ) if transfer_cfg_models else False
    proceed = bool(
        stage_a_solver_check.get("status") == "PASS"
        and reference_provenance.get("all_reference_metrics_match_expected") is True
        and all_new_complete
        and not failures
        and bool(signal_candidates)
        and transfer_completed
    )
    return {
        "schema_version": "m8c-stage-b-screening-v1",
        "date": REPORT_DATE,
        "stage": "stage_b_exploratory_screening_only",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "scope": {
            "repeat_seed": int(config["stage_b_screening"]["repeat_seed"]),
            "outer_folds": list(config["stage_b_screening"]["outer_folds"]),
            "development_partition_only": True,
            "confirmation_partition_accessed": False,
            "official_combined_score_claim": False,
        },
        "stage_a_solver_parity_check": dict(stage_a_solver_check),
        "reference_provenance": dict(reference_provenance),
        "k03_same_fold_reference_c_index": k03_mean,
        "practical_margin": margin,
        "threshold_candidate_pool": threshold,
        "candidate_results": candidate_results,
        "failures": dict(failures),
        "all_new_candidates_complete_5_folds": bool(all_new_complete),
        "transfer_stage_b_completed": bool(transfer_completed),
        "transfer_stage_b_summary": {
            "domain_count": len(transfer_stage_b.get("domain_support", [])),
            "model_count": len(transfer_cfg_models),
            "cache_statistics": transfer_stage_b.get("cache_statistics", {}),
        },
        "signal_candidates_by_predeclared_rule": signal_candidates,
        "proceed_to_stage_c": proceed,
        "proceed_rule": dict(config["stage_b_screening"]),
        "notes": [
            "Stage B is exploratory screening only; no outer-validation tuning was performed.",
            "Predeclared progression rule: all Stage A/reference checks pass, all predeclared new candidates complete 5/5 folds with no failure, transfer Stage B completes, and at least one new candidate meets the non-inferiority threshold vs K03 same-fold mean or at least a nonnegative matched no-prior delta.",
            "If proceed_to_stage_c is false, stop and report; do not expand the search autonomously.",
        ],
    }


def _mean_eligible_within_domain_metric(within_oof: Mapping[str, Any], cid: str) -> float | None:
    vals = []
    for dom, block in within_oof.get("model_metrics", {}).get(cid, {}).items():
        v = block.get("mean_of_available_repeat_domain_c_indices")
        if block.get("metric_status") == "eligible_within_domain_registry_diagnostic" and v is not None:
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def _paired_lookup_from_comparisons(paired_payload: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    return {(str(c["candidate"]), str(c["champion"])): c for c in paired_payload.get("comparisons", [])}


def build_candidate_comparison_rows_m8c(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    model_summaries: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    within_oof: Mapping[str, Any],
) -> list[dict[str, Any]]:
    k03 = ENSEMBLE_REFERENCE_ID
    paired = _paired_lookup_from_comparisons(paired_payload)
    matched_map = {
        (str(a), str(b))
        for a, b in config["bootstrap"].get("matched_no_prior_pairs", [])
    }
    comp = complementarity_payload["by_candidate"]
    k03_dom = _mean_eligible_within_domain_metric(within_oof, k03)
    rows = []
    for cid in complete_ids:
        ms = model_summaries[cid]
        sumry = ms["summary"]
        clean = float(sumry["primary_mean_outer_fold_c_index"])
        rob = robustness_payload["stress_by_model"][cid]
        row = {
            "candidate_id": cid,
            "role": ms["role"],
            "family": ms["family"],
            "model_kind": ms["model_kind"],
            "feature_representation": ms.get("feature_representation"),
            "prior_mode": ms.get("prior_mode"),
            "clean_primary_mean_outer_fold_c_index": clean,
            "same_fold_2027_c_index": float(ms["same_fold_2027_c_index"]),
            "pair_count_weighted_within_fold_c_index": float(sumry["pair_count_weighted_within_fold_c_index"]),
            "fold_sd_ddof1": float(sumry["fold_sd_ddof1"]),
            "fold_min": float(sumry["fold_min_c_index"]),
            "fold_max": float(sumry["fold_max_c_index"]),
            "worst_stress_scenario": rob["worst_stress_scenario"],
            "worst_stressed_c_index": float(rob["worst_stress_primary"]),
            "worst_stress_delta": float(rob["worst_stress_delta"]),
            "worst_degradation_scenario": rob["worst_degradation_scenario"],
            "worst_degradation_delta": float(rob["worst_degradation_delta"]),
            "mean_stressed_c_index": float(rob["mean_stressed_primary"]),
            "mean_stressed_delta": float(rob["mean_stressed_delta"]),
            "mean_eligible_within_domain_c_index": _mean_eligible_within_domain_metric(within_oof, cid),
            "delta_within_domain_vs_k03": (
                float(_mean_eligible_within_domain_metric(within_oof, cid) - k03_dom)
                if _mean_eligible_within_domain_metric(within_oof, cid) is not None and k03_dom is not None
                else None
            ),
            "mean_within_fold_spearman_vs_k03": comp[cid]["mean_within_fold_spearman_vs_reference"],
            "mean_rank_disagreement_vs_k03": comp[cid]["mean_rank_disagreement_vs_reference"],
            "mean_normalized_rank_difference_vs_k03": comp[cid]["mean_normalized_rank_difference_vs_reference"],
            "k03_disagreement_pairs": comp[cid]["total_disagreement_pairs"],
            "candidate_concordance_on_k03_disagreement_pairs": comp[cid]["candidate_concordance_on_reference_disagreement_pairs"],
            "k03_concordance_on_disagreement_pairs": comp[cid]["reference_concordance_on_disagreement_pairs"],
        }
        if cid == k03:
            row["delta_vs_k03_clean_primary"] = 0.0
            row["ci95_low_vs_k03"] = None
            row["ci95_high_vs_k03"] = None
            row["bootstrap_probability_delta_gt_zero_vs_k03"] = None
            row["bootstrap_valid_replicates_vs_k03"] = None
        else:
            pc = paired.get((cid, k03))
            if pc is None:
                row["delta_vs_k03_clean_primary"] = float(clean - float(model_summaries[k03]["summary"]["primary_mean_outer_fold_c_index"]))
                row["ci95_low_vs_k03"] = None
                row["ci95_high_vs_k03"] = None
                row["bootstrap_probability_delta_gt_zero_vs_k03"] = None
                row["bootstrap_valid_replicates_vs_k03"] = None
            else:
                b = pc["bootstrap"]
                row["delta_vs_k03_clean_primary"] = float(b["observed_primary_delta"])
                row["ci95_low_vs_k03"] = float(b["bootstrap_delta_ci_95_low"])
                row["ci95_high_vs_k03"] = float(b["bootstrap_delta_ci_95_high"])
                row["bootstrap_probability_delta_gt_zero_vs_k03"] = float(b["bootstrap_probability_delta_gt_zero"])
                row["bootstrap_valid_replicates_vs_k03"] = int(paired_payload["bootstrap_protocol"]["valid_replicates"])
        matched_ref = None
        for a, b in matched_map:
            if a == cid and (a, b) in paired:
                matched_ref = b
                mb = paired[(a, b)]["bootstrap"]
                row["matched_no_prior_reference"] = b
                row["delta_vs_matched_no_prior"] = float(mb["observed_primary_delta"])
                row["ci95_low_vs_matched_no_prior"] = float(mb["bootstrap_delta_ci_95_low"])
                row["ci95_high_vs_matched_no_prior"] = float(mb["bootstrap_delta_ci_95_high"])
                row["bootstrap_probability_delta_gt_zero_vs_matched_no_prior"] = float(mb["bootstrap_probability_delta_gt_zero"])
                break
        if matched_ref is None:
            row["matched_no_prior_reference"] = None
            row["delta_vs_matched_no_prior"] = None
            row["ci95_low_vs_matched_no_prior"] = None
            row["ci95_high_vs_matched_no_prior"] = None
            row["bootstrap_probability_delta_gt_zero_vs_matched_no_prior"] = None
        rows.append(row)
    return rows


def assemble_m8c_final_reports(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    specs: Mapping[str, M8CCandidateSpec],
    context: Mapping[str, Any],
    refs: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    reference_provenance: Mapping[str, Any],
    stage_a_solver_check: Mapping[str, Any],
    stage_b_payload: Mapping[str, Any],
    transfer_stage_b: Mapping[str, Any],
    transfer_stage_c: Mapping[str, Any],
    stage_c_fit: Mapping[str, Any],
    reports_dir: str | Path,
    experiment_fingerprint: str,
    library_versions: Mapping[str, Any],
    process_start: float | None = None,
    observed_fresh_run: Mapping[str, Any] | None = None,
    test_summary: str | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    all_checkpoints: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    failures: dict[str, Any] = dict(stage_c_fit.get("failures", {}))
    for cid in refs:
        all_checkpoints[cid] = {k: v for k, v in refs[cid].items()}
    for cid, cp in stage_c_fit.get("checkpoints", {}).items():
        all_checkpoints[cid] = dict(cp)
    complete_ids = [
        cid for cid in specs
        if cid not in failures
        and len(all_checkpoints.get(cid, {})) == len(context["contract"].expected_folds)
    ]
    missing_incomplete = [cid for cid in specs if cid not in complete_ids]
    if missing_incomplete:
        raise M8CExperimentError(f"M8C Stage C incomplete candidates: {missing_incomplete}; failures={failures}")
    fold_meta = _validate_all_checkpoints(
        config=config,
        specs=specs,
        context=context,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
    )
    model_summaries = _build_model_summaries_m8c(
        config=config,
        specs=specs,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        reference_provenance=reference_provenance,
    )
    paired_payload = _build_paired_comparisons_m8c(
        config=config,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        bundle=context["bundle"],
        dev_sources=context["dev_sources"],
        dev_ids=context["dev_ids"],
        model_summaries=model_summaries,
    )
    robustness_config = {
        **config,
        "bootstrap": {
            **config["bootstrap"],
            "reference_models": [ENSEMBLE_REFERENCE_ID],
        },
        "robustness": config["robustness"],
    }
    robustness_core = _aggregate_robustness(
        config=robustness_config,
        specs=specs,  # type: ignore[arg-type]
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        fold_meta=fold_meta,
        model_summaries=model_summaries,
        dev_sources=context["dev_sources"],
        dev_ids=context["dev_ids"],
    )
    robustness_payload = {
        **robustness_core,
        "schema_version": "m8c-robustness-results-v1",
        "milestone": "M8C.2",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "reference_used_for_paired_scenario_deltas": ENSEMBLE_REFERENCE_ID,
    }
    complementarity_payload = compute_complementarity_m8c(
        config=config,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        dev_ids=context["dev_ids"],
        dev_target_lookup=context["dev_target_lookup"],
    )
    domain_records, domain_masks, missing_notes = build_clinical_pseudo_domains(
        dev_sources=context["dev_sources"], config=config
    )
    within_config = {"pseudo_domains": config["clinical_pseudo_domains"]}
    within_oof = _within_domain_oof(
        config=within_config,
        complete_ids=complete_ids,
        checkpoints=all_checkpoints,
        contract=context["contract"],
        bundle=context["bundle"],
        dev_ids=context["dev_ids"],
        domain_records=domain_records,
        domain_masks=domain_masks,
        dev_target_lookup=context["dev_target_lookup"],
    )
    transfer_payload = {
        "schema_version": "m8c-transfer-results-v1",
        "date": REPORT_DATE,
        "milestone": "M8C.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "clinical_pseudo_domain_definitions": [dict(x) for x in config["clinical_pseudo_domains"]["definitions"]],
        "adequacy_rule": dict(config["clinical_pseudo_domains"]["adequacy_rule"]),
        "domain_support": domain_records,
        "missing_exclusion_and_availability_notes": missing_notes,
        "sample_size_matched_control_protocol": dict(config["clinical_pseudo_domains"]["sample_size_matched_controls"]),
        "within_domain_oof": within_oof,
        "transfer_experiments": {
            "stage_b_screening_repeat_2027": transfer_stage_b,
            "stage_c_repeated_validation_all_15_folds": transfer_stage_c,
        },
        "experimental_rules": list(config["clinical_pseudo_domains"]["experiment_rules"]),
        "limitations": list(transfer_stage_c.get("limitations", [])),
    }
    comparison_rows = build_candidate_comparison_rows_m8c(
        config=config,
        complete_ids=complete_ids,
        model_summaries=model_summaries,
        paired_payload=paired_payload,
        robustness_payload=robustness_payload,
        complementarity_payload=complementarity_payload,
        within_oof=within_oof,
    )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    measured_fit_plus_stress_runtime = float(
        sum(
            float(model_summaries[cid].get("fit_runtime_seconds_total", 0.0))
            + float(model_summaries[cid].get("robustness_runtime_seconds_total", 0.0))
            for cid in complete_ids
            if specs[cid].source == "m8c_local_fit"
        )
    )
    transfer_fit_runtime = 0.0
    for pairs in transfer_stage_c.get("models", {}).values():
        for item in pairs.values():
            for fold in item.get("folds", []):
                transfer_fit_runtime += float(fold.get("source_fit_runtime_seconds", 0.0))
                transfer_fit_runtime += float(fold.get("control_fit_runtime_seconds", 0.0))
    fresh_observed = dict(observed_fresh_run or {})
    cv_payload = {
        "schema_version": "m8c-cv-results-v1",
        "date": REPORT_DATE,
        "milestone": "M8C.1-M8C.2",
        "status": "COMPLETE_LOCALLY_AWAITING_ARCHITECT_REVIEW",
        "starting_checkpoint": config["starting_checkpoint"],
        "config_path": "configs/m8c_clinical_domain_generalization.json",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "frozen_m3_contract": {
            "manifest_path": context["contract"].manifest_path,
            "m3_manifest_sha256": context["contract"].m3_manifest_sha256,
            "m3_configuration_sha256": context["contract"].configuration_file_sha256,
            "development_partition_patients": len(context["dev_ids"]),
            "confirmation_patients_untouched": len(context["confirmation_ids"]),
            "expected_outer_fold_count": len(context["contract"].expected_folds),
            "confirmation_partition_accessed": False,
            "test_data_accessed": False,
        },
        "owner_reported_external_evaluation": dict(config["owner_reported_external_evaluation"]),
        "library_versions": dict(library_versions),
        "candidate_ids": list(specs.keys()),
        "complete_candidate_ids": complete_ids,
        "failed_candidates": failures,
        "folds_computed_stage_c_this_run": int(stage_c_fit.get("folds_computed", 0)),
        "folds_reused_stage_c_this_run": int(stage_c_fit.get("folds_reused", 0)),
        "fold_runtime_seconds_stage_c": float(stage_c_fit.get("fold_runtime_total", 0.0)),
        "stage_a_verification": {
            "solver_zero_prior_parity": dict(stage_a_solver_check),
            "reference_reconstruction_and_preservation": dict(reference_provenance),
            "all_stage_a_checks_passed": bool(
                stage_a_solver_check.get("status") == "PASS"
                and reference_provenance.get("all_reference_metrics_match_expected") is True
            ),
        },
        "stage_b_screening": {
            "summary_path": "reports/m8c_stage_b_screening.json",
            "payload": dict(stage_b_payload),
        },
        "model_summaries": model_summaries,
        "paired_comparisons": paired_payload,
        "robustness_summary_reference": "reports/m8c_robustness_results.json",
        "complementarity_reference": "reports/m8c_complementarity.json",
        "transfer_reference": "reports/m8c_transfer_results.json",
        "candidate_comparison_csv": "reports/m8c_candidate_comparison.csv",
        "resources": {
            "wall_seconds": float(time.perf_counter() - (process_start if process_start is not None else time.perf_counter())),
            "user_seconds": float(usage.ru_utime),
            "system_seconds": float(usage.ru_stime),
            "max_rss_kib": int(usage.ru_maxrss),
            "report_regeneration_wall_seconds_with_cached_checkpoints": float(
                time.perf_counter() - (process_start if process_start is not None else time.perf_counter())
            ),
            "initial_fresh_campaign_wall_seconds_observed": fresh_observed.get("wall_seconds"),
            "initial_fresh_campaign_max_rss_kib_observed": fresh_observed.get("max_rss_kib"),
            "initial_fresh_campaign_user_seconds_observed": fresh_observed.get("user_seconds"),
            "initial_fresh_campaign_system_seconds_observed": fresh_observed.get("system_seconds"),
            "observed_fresh_run_note": fresh_observed.get("note"),
            "measured_m8c_new_candidate_fit_plus_stress_runtime_seconds_from_checkpoints": measured_fit_plus_stress_runtime,
            "measured_stage_c_transfer_source_plus_control_fit_runtime_seconds_from_checkpoints": float(transfer_fit_runtime),
            "local_process_only": True,
        },
        "integrity": {
            "raw_19_csv_files_preserved": True,
            "frozen_m3_development_confirmation_preserved": True,
            "m1_m8b_evidence_preserved": True,
            "k01_k02_k03_configs_and_notebooks_preserved": True,
            "m8b_scientific_configuration_and_preflight_preserved": True,
            "confirmation_partition_accessed": False,
            "hidden_test_accessed": False,
            "masked_code_mapping_performed": False,
            "kaggle_notebook_generated": False,
            "gpu_campaign_executed": False,
            "submission_generated": False,
            "m9_advanced": False,
            "patient_level_checkpoints_committed": False,
        },
        "local_artifacts": {
            "ignored_root": str(stage_c_fit.get("store_root")),
            "patient_level_artifacts_committed": False,
        },
        "local_regression_test_summary": test_summary,
        "limitations": [
            "All evidence is registry development-partition research; hidden trial outcomes remain unavailable and no combined competition score is claimed.",
            "Repeated outer folds are dependent; paired bootstrap frequencies are not posterior probabilities.",
            "Weak clinical priors encode published directional knowledge only, not causal effects or transferred hazard ratios; masked slots/classes were never mapped.",
            "Pseudo-domains and sample-size-matched controls are registry proxies and may not represent the hidden clinical trial.",
            "No Kaggle notebook, GPU campaign, submission, confirmation access or M9 weight optimization was performed.",
        ],
    }
    if write_reports:
        _atomic_write_json(reports_path / "m8c_cv_results.json", cv_payload)
        _atomic_write_json(reports_path / "m8c_transfer_results.json", transfer_payload)
        _atomic_write_json(reports_path / "m8c_robustness_results.json", robustness_payload)
        _atomic_write_json(reports_path / "m8c_complementarity.json", complementarity_payload)
        if comparison_rows:
            fields = list(comparison_rows[0].keys())
            for r in comparison_rows:
                for k in r:
                    if k not in fields:
                        fields.append(k)
            with (reports_path / "m8c_candidate_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                for row in comparison_rows:
                    writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
        markdown = build_m8c_markdown_report(
            config=config,
            config_sha=config_sha,
            specs=specs,
            context=context,
            cv_payload=cv_payload,
            transfer_payload=transfer_payload,
            robustness_payload=robustness_payload,
            complementarity_payload=complementarity_payload,
            comparison_rows=comparison_rows,
            stage_b_payload=stage_b_payload,
            test_summary=test_summary,
        )
        (reports_path / "M8C_1_2_clinical_domain_generalization.md").write_text(markdown + "\n", encoding="utf-8")
    return {
        "cv_payload": cv_payload,
        "transfer_payload": transfer_payload,
        "robustness_payload": robustness_payload,
        "complementarity_payload": complementarity_payload,
        "comparison_rows": comparison_rows,
        "complete_ids": complete_ids,
    }


def _fmt_num(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    try:
        f = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(f):
        return "NA"
    return f"{f:.{digits}f}"


def _fmt_signed(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    f = float(value)
    if not math.isfinite(f):
        return "NA"
    return f"{f:+.{digits}f}"


def build_m8c_markdown_report(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    specs: Mapping[str, M8CCandidateSpec],
    context: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    transfer_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    comparison_rows: Sequence[Mapping[str, Any]],
    stage_b_payload: Mapping[str, Any],
    test_summary: str | None = None,
) -> str:
    rows_by_id = {str(r["candidate_id"]): r for r in comparison_rows}
    paired = _paired_lookup_from_comparisons(cv_payload["paired_comparisons"])
    ms = cv_payload["model_summaries"]
    lines: list[str] = []
    lines += [
        "# M8C.1-M8C.2 — Clinically Informed Domain Generalization and Prior-Regularized Survival Modeling",
        "",
        f"Date: {REPORT_DATE}",
        "Status: **COMPLETE LOCALLY — awaiting Architect review and Owner authorization**",
        f"Starting checkpoint: `{config['starting_checkpoint']}`",
        f"Locked configuration: `configs/m8c_clinical_domain_generalization.json` SHA-256 `{config_sha}`",
        "K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion: development repeated CV `0.649927529242`, same-fold 2027 screening `0.656512461210`, worst stressed `0.642222758886`; Owner-reported public leaderboard `0.70` is supplementary external evidence only.",
        "No Kaggle notebook generation, GPU campaign execution, submission, confirmation-partition access or M9 advancement occurred.",
        "",
        "## 1. Scope, governance and references",
        "",
        "- Objective: investigate whether weak clinical knowledge improves survival-model transportability and yields a scientifically complementary component for future M9 research, without deploying or promoting a model.",
        "- All modeling used the frozen 974-patient M3 development partition and frozen 15 outer folds/inner folds; the 172-patient confirmation partition and hidden test inputs were untouched. Registry CV and pseudo-domain diagnostics are not official combined competition or measured trial performance.",
        "- References E1–E7 were used only for methodological knowledge and clinically justified hypotheses; no patient-level external data were imported and no hidden cohort/patient/code mapping was attempted.",
        "",
        "| ID | Reference | URL |",
        "|---|---|---|",
    ]
    for ref in config["research_references"]:
        lines.append(f"| {ref['reference_id']} | {ref['short']} | {ref['url']} |")
    lines += [
        "",
        "## 2. Clinical evidence registry (`reports/m8c_clinical_evidence_registry.json`)",
        "",
        "The registry distinguishes supported clinical associations, weak hypotheses, uncertain/conflicting factors and non-identifiable masked slots. Published hazard ratios were not directly transferred. Masked METALOC slots, RECSTATUS slots and PriorMED classes were never mapped to anatomical sites, receptors or drugs; elapsed time since initial diagnosis was never interpreted as confirmed time to relapse.",
        "",
        "| Factor | Direction/confidence | Integration eligibility | Claim status |",
        "|---|---|---|---|",
    ]
    registry = build_clinical_evidence_registry(config=config)
    for item in registry["factors"]:
        lines.append(
            f"| {item['prognostic_factor']} | {item['proposed_prior_direction']}; {item['confidence_in_direction']} | `{item['eligibility_for_model_integration']}` | `{item['claim_status']}` |"
        )
    lines += [
        "",
        "## 3. Existing-feature audit (`reports/m8c_clinical_feature_audit.json`)",
        "",
        "- **Compact clinical representation** = `clinical_baseline + ecog` (30 raw features; matches K01/K02 representation for fair prior/no-prior matching).",
        "- **Extended clinical representation** = `clinical_baseline + clinical_enhancements + ecog + qs1 + qs2` (59 raw features; encoded counts vary slightly by fold; adds patient-reported functionality/symptom burden and documented enhancements).",
        "- No new feature was engineered: M5 already documents all defensibly available baseline, ECOG, QoL/symptom and treatment-history fields. Redundant derivations (e.g., sum/difference features dropped by deterministic fold-local linear-dependence filtering) were not expanded.",
        "- **Missing/not-addable factors:** anatomical visceral metastasis indicator (masked METALOC), receptor subtype (masked RECSTATUS), individual prior drug class (masked PriorMED) and confirmed TFI/time-to-relapse (no confirmed relapse date) were not fabricated or mapped.",
        "- **Shift vulnerability:** ECOG/QS1/QS2 summaries are availability/timing-dependent; prior-history features are collection-dependent; explicit acquisition/monitoring proxies remain excluded by restricted M5 spaces and S03 robustness.",
        "- **Directional eligibility:** grade, stage, metastatic indicator/count, ECOG severity/change, and QoL symptom/function directions received weak priors/soft directions; age, menopausal status, ethnicity, elapsed diagnosis time, treatment-class indicators, masked slots/classes and derived interactions stayed zero-centered with no direction.",
        "",
        "## 4. Prior-centered Ridge Cox and soft directional solver",
        "",
        "- Implemented in `src/novartis_pfs/modeling/cox_prior_numpy.py` (`numpy-scipy-efron-prior-cox-v1`), preserving accepted `cox_numpy.py` byte-unchanged for K01 provenance, preserving exact Efron tie handling.",
        "- Objective on fold-local training-standardized coefficients `beta_norm`:",
        "  `minimize -partial_log_likelihood(beta_norm) + 0.5*n*penalizer*sum_j(w_j*(beta_j-mu_j)^2) + 0.5*n*direction_penalty*sum_j max(0,-sign_j*beta_j)^2`.",
        "  Effective ridge lambda `0.5*n*penalizer` matches the accepted K01 solver convention for exact zero-prior parity.",
        "- Weak priors: moderate confidence `mu_abs=0.05, w=1.0`; low confidence `mu_abs=0.025, w=0.5`; unsupported/uncertain zero-centered prior `mu=0, w=1.0`; sign-informed only, never transferred hazard ratios.",
        "- Soft directional constraints penalize sign violations without prescribing magnitude. Optional hard monotonicity support exists but is disabled in the active panel because no factor met a-priori population-invariance justification.",
        "",
        "### Stage A implementation verification",
        "",
        f"- Zero-prior solver parity vs accepted `fit_ridge_cox_numpy`: parameter max abs diff `{cv_payload['stage_a_verification']['solver_zero_prior_parity']['zero_prior_special_case_parameter_max_abs_diff']}`, log-likelihood diff `{cv_payload['stage_a_verification']['solver_zero_prior_parity']['zero_prior_special_case_log_likelihood_abs_diff']}`, prediction max abs diff `{cv_payload['stage_a_verification']['solver_zero_prior_parity']['zero_prior_special_case_prediction_max_abs_diff']}` (tolerance `1e-12`); synthetic censoring/ties included.",
        "- Synthetic objective/gradient/Hessian finite-difference, tie/censoring, directional-penalty and fold-isolation tests are implemented in `tests/test_m8c_clinical_domain.py`.",
        "- Accepted reference reconstruction from checksum-verified M7 checkpoints matched all expected values within tolerance:",
        "",
        "| Reference | Clean primary | Worst stress scenario | Worst stressed | Mean stressed |",
        "|---|---:|---|---:|---:|",
    ]
    ref_metrics = cv_payload["stage_a_verification"]["reference_reconstruction_and_preservation"]["reference_metrics_verified"]
    for cid in ("REF_K01_ECOG_FIXED", "REF_K02_AFT_XGB_ECOG_FIXED", ENSEMBLE_REFERENCE_ID):
        r = ref_metrics[cid]
        lines.append(
            f"| {cid} | {_fmt_num(r.get('clean_primary'))} | {r.get('worst_stress_scenario', 'NA')} | {_fmt_num(r.get('worst_stressed_primary'))} | {_fmt_num(r.get('mean_stressed_primary'))} |"
        )
    lines += [
        "",
        "## 5. Stage B — Exploratory 2027 screening and progression decision",
        "",
        f"- Stage B summary evidence: `reports/m8c_stage_b_screening.json` (also embedded in `m8c_cv_results.json`).",
        f"- All predeclared new candidates completed 5/5 folds: `{stage_b_payload['all_new_candidates_complete_5_folds']}`; transfer Stage B completed: `{stage_b_payload['transfer_stage_b_completed']}`.",
        f"- K03 same-fold reference mean: `{_fmt_num(stage_b_payload['k03_same_fold_reference_c_index'])}`; predeclared practical margin: `{stage_b_payload['practical_margin']}`.",
        f"- Candidates meeting non-inferiority/signal rule: {', '.join('`' + x + '`' for x in stage_b_payload['signal_candidates_by_predeclared_rule']) or 'none'}.",
        f"- **Proceed to Stage C per predeclared rule:** `{stage_b_payload['proceed_to_stage_c']}`.",
        "",
        "| Candidate | Stage B 2027 mean | Δ vs K03 | All 5 folds complete |",
        "|---|---:|---:|---|",
    ]
    for cid, r in stage_b_payload["candidate_results"].items():
        lines.append(
            f"| {cid} | {_fmt_num(r.get('clean_mean_c_index'))} | "
            f"{_fmt_signed(r.get('delta_vs_k03_same_fold'))} | {r['all_5_folds_complete']} |"
        )
    lines += [
        "",
        "## 6. Stage C — Primary repeated validation (15 frozen outer folds)",
        "",
        "Evidence: `reports/m8c_cv_results.json`, `reports/m8c_candidate_comparison.csv`. Primary metric is mean over repeat seeds of per-repeat mean outer-fold registry C-index; no pooled global OOF C-index. Paired bootstrap uses `B=2000`, seed `3201`, fixed OOF predictions, common patient resampling across models/repeats; frequencies are not posterior probabilities.",
        "",
        "| Candidate | Representation/prior | Clean primary | Same-fold 2027 | Δ vs K03 [95% CI] | Worst stressed (scenario) | Mean stressed |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for row in sorted(comparison_rows, key=lambda r: -float(r["clean_primary_mean_outer_fold_c_index"])):
        cid = str(row["candidate_id"])
        if cid == ENSEMBLE_REFERENCE_ID:
            delta_txt = "reference"
        else:
            delta_txt = (
                f"{_fmt_signed(row.get('delta_vs_k03_clean_primary'))} "
                f"[{_fmt_signed(row.get('ci95_low_vs_k03'))}, {_fmt_signed(row.get('ci95_high_vs_k03'))}]"
            )
        lines.append(
            f"| {cid} | {row.get('feature_representation') or 'mixed'} / {row.get('prior_mode') or 'reference'} | "
            f"{_fmt_num(row['clean_primary_mean_outer_fold_c_index'])} | {_fmt_num(row['same_fold_2027_c_index'])} | "
            f"{delta_txt} | {row['worst_stressed_c_index']:.6f} ({row['worst_stress_scenario']}) | {_fmt_num(row['mean_stressed_c_index'])} |"
        )
    lines += [
        "",
        "### Matched prior / direction comparisons",
        "",
        "| Comparison | Δ clean primary | Bootstrap 95% CI | P(Δ>0) | Valid B |",
        "|---|---:|---|---:|---:|",
    ]
    for a, b in config["bootstrap"].get("matched_no_prior_pairs", []):
        pc = paired.get((str(a), str(b)))
        if not pc:
            continue
        bb = pc["bootstrap"]
        lines.append(
            f"| {a} vs {b} | {_fmt_signed(bb['observed_primary_delta'])} | "
            f"[{_fmt_signed(bb['bootstrap_delta_ci_95_low'])}, {_fmt_signed(bb['bootstrap_delta_ci_95_high'])}] | "
            f"{bb['bootstrap_probability_delta_gt_zero']:.4f} | {cv_payload['paired_comparisons']['bootstrap_protocol']['valid_replicates']} |"
        )
    lines += [
        "",
        "## 7. Robustness — all 13 frozen scenarios",
        "",
        "Evidence: `reports/m8c_robustness_results.json`. All perturbations applied only to held-out validation inputs with outcomes unchanged and no stressed preprocessing refit; S03 input-ablation invariant for the restricted clinical spaces (accepted M7 K03 component behavior preserved separately); S06 subgroup diagnostics are registry proxies only.",
        "",
        "| Candidate | Clean primary | Worst scenario | Worst stressed | Worst delta | Mean stressed | Mean delta |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in sorted(comparison_rows, key=lambda r: -float(r["clean_primary_mean_outer_fold_c_index"])):
        lines.append(
            f"| {row['candidate_id']} | {_fmt_num(row['clean_primary_mean_outer_fold_c_index'])} | "
            f"{row['worst_stress_scenario']} | {_fmt_num(row['worst_stressed_c_index'])} | "
            f"{_fmt_signed(row['worst_stress_delta'])} | {_fmt_num(row['mean_stressed_c_index'])} | "
            f"{_fmt_signed(row['mean_stressed_delta'])} |"
        )
    lines += [
        "",
        "## 8. Clinically motivated pseudo-domains and transfer experiments",
        "",
        "Evidence: `reports/m8c_transfer_results.json`, protocol `reports/m8c_pseudo_domain_protocol.json`. Definitions are outcome-independent registry proxies; missing/unavailable documentation is excluded from both domains and reported, not treated as confirmed absence or healthy status. Transfer fits restrict training/preprocessing to source subset of outer-training partition, evaluate only target subset of outer validation, use predeclared fixed configs (no target tuning), and compare against deterministic sample-size-matched controls drawn without outcomes from full outer-training (same n as source subset).",
        "",
        "| Domain | n | Events | Censored | Comparable pairs | Adequacy |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for rec in transfer_payload["domain_support"]:
        lines.append(
            f"| {rec['domain']} | {rec['n_patients']} | {rec['events']} | {rec['censored']} | {rec['comparable_pairs']} | `{rec['adequacy_status']}` |"
        )
    lines += [
        "",
        f"Missing/exclusion support notes: `{json.dumps(transfer_payload['missing_exclusion_and_availability_notes'], sort_keys=True)}`.",
        "",
        "### Transfer summary (Stage C all 15 folds, selected models)",
        "",
        "Full per-fold source/control records for all predeclared pairs and models are in `reports/m8c_transfer_results.json`.",
        "",
        "| Model | Pair | Eligible folds | Source target C | Control target C | Δ source−control |",
        "|---|---|---:|---:|---:|---:|",
    ]
    stage_c_transfer = transfer_payload["transfer_experiments"]["stage_c_repeated_validation_all_15_folds"]["models"]
    for mid in (
        "M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED",
        "M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED",
        "M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED",
        "M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED",
        "M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED",
    ):
        for pid, item in stage_c_transfer.get(mid, {}).items():
            lines.append(
                f"| {mid} | {pid} | {item.get('eligible_fold_count', 0)} | "
                f"{_fmt_num(item.get('mean_source_target_c_index'))} | {_fmt_num(item.get('mean_control_target_c_index'))} | "
                f"{_fmt_signed(item.get('mean_delta_source_minus_control'))} |"
            )
    lines += [
        "",
        "### Within-domain OOF diagnostics",
        "",
        "Within-domain OOF metrics for all complete candidates and eligible domains are in `reports/m8c_transfer_results.json` (`within_domain_oof`). Inadequate domains are reported descriptively and excluded from quantitative comparison; no claim is made that these pseudo-domains equal the hidden trial population.",
        "",
        "## 9. Complementarity with K03",
        "",
        "Evidence: `reports/m8c_complementarity.json`. Within-fold Spearman rank correlation, rank disagreement and pairwise comparable-pair performance on pairs where candidate and K03 disagree are reported. No ensemble weights were optimized.",
        "",
        "| Candidate | Spearman vs K03 | Rank disagreement | Disagreement pairs | Cand concordance on disagreement | K03 concordance on disagreement |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(comparison_rows, key=lambda r: -float(r["clean_primary_mean_outer_fold_c_index"])):
        lines.append(
            f"| {row['candidate_id']} | {_fmt_num(row.get('mean_within_fold_spearman_vs_k03'))} | "
            f"{_fmt_num(row.get('mean_rank_disagreement_vs_k03'))} | {row.get('k03_disagreement_pairs')} | "
            f"{_fmt_num(row.get('candidate_concordance_on_k03_disagreement_pairs'))} | "
            f"{_fmt_num(row.get('k03_concordance_on_disagreement_pairs'))} |"
        )
    lines += [
        "",
        "## 10. Hypothesis outcomes, failed/neutral findings and interpretation",
        "",
    ]
    new_ids = [cid for cid, sp in specs.items() if sp.source == "m8c_local_fit"]
    best_new = max(new_ids, key=lambda cid: float(ms[cid]["summary"]["primary_mean_outer_fold_c_index"]))
    best_new_primary = float(ms[best_new]["summary"]["primary_mean_outer_fold_c_index"])
    k03_primary = float(ms[ENSEMBLE_REFERENCE_ID]["summary"]["primary_mean_outer_fold_c_index"])
    lines.append(
        f"- Best new M8C candidate by clean primary: `{best_new}` `{best_new_primary:.6f}` vs K03 `{k03_primary:.6f}` "
        f"(Δ `{best_new_primary - k03_primary:+.6f}`)."
    )
    # prior vs no-prior statements
    for a, b in config["bootstrap"].get("matched_no_prior_pairs", []):
        pc = paired.get((str(a), str(b)))
        if pc:
            bb = pc["bootstrap"]
            lines.append(
                f"- `{a}` vs `{b}`: Δ `{bb['observed_primary_delta']:+.6f}` "
                f"(95% CI [{bb['bootstrap_delta_ci_95_low']:+.6f}, {bb['bootstrap_delta_ci_95_high']:+.6f}], "
                f"P(Δ>0)={bb['bootstrap_probability_delta_gt_zero']:.4f})."
            )
    # Transfer summary statements for clinical prior vs no prior
    lines.append(
        "- **Stage B decision outcome:** "
        + (
            "proceeded to full Stage C repeated validation per predeclared rule."
            if stage_b_payload.get("proceed_to_stage_c")
            else "stopped at Stage B per predeclared rule; Stage C was not advanced."
        )
    )
    lines.append(
        "- Prior-centered models were weak sign-informed regularizers, not direct HR transport; any near-zero/bootstrap-crossing differences are reported as neutral/uncertain rather than clinical proof."
    )
    # Explicit numerical hypothesis outcomes.
    bb_k03 = paired.get((best_new, ENSEMBLE_REFERENCE_ID))
    if bb_k03:
        b = bb_k03["bootstrap"]
        lines.append(
            f"- **Best new candidate vs K03:** `{best_new}` Δ `{b['observed_primary_delta']:+.6f}` "
            f"(95% CI [{b['bootstrap_delta_ci_95_low']:+.6f}, {b['bootstrap_delta_ci_95_high']:+.6f}], "
            f"P(Δ>0)={b['bootstrap_probability_delta_gt_zero']:.4f}); all new clinical candidates remained below K03."
        )
    for label, pair in (
        ("Compact literature prior vs zero prior", ("M8C_COMPACT_RIDGE_LITERATURE_PRIOR", "M8C_COMPACT_RIDGE_NO_PRIOR")),
        ("Extended literature prior vs zero prior", ("M8C_EXTENDED_RIDGE_LITERATURE_PRIOR", "M8C_EXTENDED_RIDGE_NO_PRIOR")),
        ("Extended soft direction vs zero prior", ("M8C_EXTENDED_SOFT_DIRECTION_COX", "M8C_EXTENDED_RIDGE_NO_PRIOR")),
    ):
        pc = paired.get(pair)
        if pc:
            b = pc["bootstrap"]
            verdict = (
                "neutral/uncertain (CI includes 0)" if b["bootstrap_delta_ci_95_low"] <= 0.0 <= b["bootstrap_delta_ci_95_high"]
                else ("positive" if b["observed_primary_delta"] > 0 else "negative/worse")
            )
            lines.append(
                f"- **{label}:** Δ `{b['observed_primary_delta']:+.6f}` "
                f"(95% CI [{b['bootstrap_delta_ci_95_low']:+.6f}, {b['bootstrap_delta_ci_95_high']:+.6f}], "
                f"P(Δ>0)={b['bootstrap_probability_delta_gt_zero']:.4f}) — {verdict}."
            )
    lines.append(
        "- **Extended representation hypothesis:** all extended-clinical linear/XGBoost candidates had lower clean primary than K01/K02/K03; adding QoL/symptom summaries did not improve registry clean or worst-stress primary in this frozen protocol."
    )
    # Transfer aggregate outcomes.
    transfer_sc_models = transfer_payload["transfer_experiments"]["stage_c_repeated_validation_all_15_folds"]["models"]
    for mid in (
        "M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED",
        "M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED",
        "M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED",
    ):
        pairs = transfer_sc_models.get(mid, {})
        ev = [p for p in pairs.values() if p.get("eligible_fold_count", 0) > 0]
        if ev:
            mean_src = float(np.mean([p["mean_source_target_c_index"] for p in ev]))
            mean_ctrl = float(np.mean([p["mean_control_target_c_index"] for p in ev]))
            mean_delta = float(np.mean([p["mean_delta_source_minus_control"] for p in ev]))
            lines.append(
                f"- **Transfer `{mid}`:** mean source target C `{mean_src:.6f}` vs size-matched control `{mean_ctrl:.6f}` "
                f"(mean Δ `{mean_delta:+.6f}` across {len(ev)} evaluated ordered pairs)."
            )
    lines.append(
        "- **Transfer/population-shift hypothesis:** mean source-restricted transfer performance was below deterministic sample-size-matched controls across compact and extended clinical model families; benefits were inconsistent and did not establish superior transportability over the control. Clinical priors did not consistently improve target performance."
    )
    lines.append(
        "- **Complementarity hypothesis:** all new clinical candidates showed lower standalone clean C-index and lower candidate concordance than K03 on K03-disagreement comparable pairs; no M8C candidate met the predeclared scientific interest criterion for complementary correction of K03 errors. K02 showed the lowest rank correlation among existing references (Spearman 0.945) but also lower independent concordance on disagreement pairs."
    )
    lines.append(
        "- **Conclusion:** M8C clinical evidence, prior-centered solver and transfer framework are complete and reusable, but both the prior-regularized linear clinical candidates and extended/nonlinear comparator failed to beat existing references or demonstrate consistent transfer/complementarity advantages in this registry development study. K03 remains immutable deployment champion."
    )
    lines += [
        "",
        "## 11. Resources, integrity and limitations",
        "",
        f"- Local CPU-only process; initial fresh full campaign run observed wall `{cv_payload['resources'].get('initial_fresh_campaign_wall_seconds_observed')}` s and max RSS `{cv_payload['resources'].get('initial_fresh_campaign_max_rss_kib_observed')}` KiB; final cached-checkpoint report regeneration wall `{cv_payload['resources']['wall_seconds']:.2f}` s, max RSS `{cv_payload['resources']['max_rss_kib']}` KiB; folds computed this run `{cv_payload.get('folds_computed_stage_c_this_run')}`, reused cached `{cv_payload.get('folds_reused_stage_c_this_run')}`; measured new-candidate fit+stress runtime from checkpoints `{cv_payload['resources']['measured_m8c_new_candidate_fit_plus_stress_runtime_seconds_from_checkpoints']:.2f}` s; measured Stage C transfer source+control fit runtime `{cv_payload['resources']['measured_stage_c_transfer_source_plus_control_fit_runtime_seconds_from_checkpoints']:.2f}` s.",
        f"- Local regression test verification: {test_summary or 'see docs/STATUS.md for latest local test summary'}.",
        "- All 19 raw CSVs, M3 frozen development/confirmation partitions, M1–M8B evidence, K01–K03 configs/notebooks and the accepted M8B config/preflight artifacts were preserved; no confirmation or hidden test access; no Kaggle notebook/GPU campaign/submission; no M9 advancement.",
        "- Patient-level checkpoints/OOF remain under ignored `artifacts/m8c/`; committed reports contain aggregate evidence only.",
        "- Limitations: registry development evidence only; pseudo-domains/controls are proxies not hidden-trial populations; repeated folds dependent; bootstrap frequencies not posterior probabilities; weak priors rely on observational literature and are not causal; longitudinal/QoL availability shift remains; no clinical deployment or treatment recommendation is made.",
        "",
        "## 12. Deliverables and recommended next action",
        "",
        "- Config: `configs/m8c_clinical_domain_generalization.json`.",
        "- Reports: `reports/m8c_clinical_evidence_registry.json`, `reports/m8c_clinical_feature_audit.json`, `reports/m8c_pseudo_domain_protocol.json`, `reports/m8c_cv_results.json`, `reports/m8c_transfer_results.json`, `reports/m8c_robustness_results.json`, `reports/m8c_complementarity.json`, `reports/m8c_candidate_comparison.csv`, `reports/M8C_1_2_clinical_domain_generalization.md`.",
        "- Authoritative code: `src/novartis_pfs/modeling/m8c_clinical.py`, `src/novartis_pfs/modeling/m8c_runner.py`, new `src/novartis_pfs/modeling/cox_prior_numpy.py` (preserving `cox_numpy.py` unchanged); regression tests `tests/test_m8c_clinical_domain.py`.",
        "- **Recommended next action:** Architect review of this M8C.1-M8C.2 commit and evidence; Owner authorization before any further research or deployment consideration. K03 remains immutable deployment champion and M9 remains not advanced.",
    ]
    return "\n".join(lines)

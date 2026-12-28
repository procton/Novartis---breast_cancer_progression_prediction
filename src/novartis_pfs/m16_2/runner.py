"""M16.2 CPU-only nonlinear kernel survival learning and multi-view inference runner."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import platform
import resource
import sys
import time as _time
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from novartis_pfs.deployment.k03_pipeline import development_membership_sha256, load_k03_config
from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    load_migration_registry,
)
from novartis_pfs.features.m5_factory import build_m5_feature_dataset, load_m5_feature_sources
from novartis_pfs.features.m8c4_schedule import schedule_stress_catalog
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.m14b.k03 import slice_by_ids
from novartis_pfs.m16_2.config import (
    ALLOWED_STOP_CONDITIONS,
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    BALANCED_L2,
    BALANCED_MAX_ITER,
    BALANCED_RANK,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    COMPONENT_C_SCENARIOS,
    CTRL_COX_GAUSS,
    CTRL_COX_STD,
    CTRL_RANK_GAUSS,
    CTRL_RANK_STD,
    ENSEMBLE_IDS,
    ENSEMBLE_MAP,
    EXPECTED_DELIVERABLES,
    EXPECTED_K03_REFERENCE,
    FEATURE_BLOCK_STRESSES,
    FROZEN_ROBUSTNESS,
    K03_COMPONENTS,
    KERNEL_COX,
    KERNEL_L2_COX,
    KERNEL_L2_RANK,
    KERNEL_MAX_ITER,
    KERNEL_RANK,
    M16_2_IMPLEMENTATION_VERSION,
    M16_2_MILESTONE,
    M16_2_REPORT_SCHEMA,
    M16_2_STARTING_CHECKPOINT,
    MARTINGALE_XGB,
    MATCHED_CONTROL,
    MULTIVIEW_K03,
    MULTIVIEW_VIEWS,
    NEW_STANDALONE_IDS,
    OPPONENT_COX,
    PANEL_ORDER,
    PRIOR_STRESSES,
    PROMOTION_CANDIDATE_IDS,
    PUBLIC_NOTEBOOK_FILENAME,
    PUBLIC_NOTEBOOK_SHA256,
    REFERENCE_ID,
    SCHEDULE_STRESSES,
    canonical_json,
    load_m16_2_config,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m16_2.kernels import (
    BalancedLinearRankingModel,
    KernelCoxModel,
    KernelEigenBasis,
    KernelRankingModel,
    fit_kernel_basis,
    make_opponent_event_weights,
    make_uniform_event_weights,
    pair_weight_diagnostics,
    pair_degree_weights,
)
from novartis_pfs.m16_2.models import MartingaleXGBModel
from novartis_pfs.m16_2.multiview import (
    K03MultiViewState,
    MultiViewError,
    aggregate_multiview_views,
    fit_k03_multiview_state,
    predict_k03_views_for_label,
)
from novartis_pfs.m16_2.preprocessing import (
    PreprocessingError,
    build_fold_encoded_matrices,
)
from novartis_pfs.m16_2.reference import (
    ReferenceError,
    component_c_for_scenario,
    ensure_component_c,
    load_reference_folds,
    primary_from_rows,
    score_fold_preds,
)
from novartis_pfs.m16_2.store import M16_2CheckpointError, M16_2Store, atomic_write_json, atomic_write_text, load_json
from novartis_pfs.m16_2.verification import run_m16_2_verification
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import _build_scenario_specs
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.m9.support import pair_complementarity_metrics
from novartis_pfs.validation.metric import fold_registry_concordance, within_study_concordance

REPORT_DATE = "2026-12-28"


class M16_2ExperimentError(RuntimeError):
    """Invalid M16.2 experiment execution or integrity failure."""


class M16_2IntegrityError(M16_2ExperimentError):
    """Protected evidence, reference or isolation integrity failure."""


class M16_2BudgetStop(M16_2ExperimentError):
    """Campaign wall budget exceeded; checkpoints remain resumable."""


@dataclass
class M16_2Context:
    repo_root: Path
    data_root: Path
    artifacts_root: Path
    config: dict[str, Any]
    config_sha: str
    fingerprint: str
    k03_config: dict[str, Any]
    k03_config_sha: str
    contract: Any
    bundle: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    targets_lookup: dict[str, tuple[int, float]]
    strata_by_id: dict[str, str]
    dev_sources: Any
    stress_sources: dict[str, Any]
    transfer_raw_frames: dict[str, pd.DataFrame]
    compact_raw_frames: dict[str, pd.DataFrame]
    transfer_columns: list[str]
    compact_columns: list[str]
    transfer_blocks: dict[str, str]
    compact_blocks: dict[str, str]
    reference_folds: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    reference_metrics: dict[str, Any] = field(default_factory=dict)
    component_c_ready: set[tuple[int, int]] = field(default_factory=set)
    multiview_transfer_frame_cache: dict[tuple[int, str], pd.DataFrame] = field(default_factory=dict)
    store: M16_2Store | None = None
    timings: dict[str, float] = field(default_factory=dict)
    cache_hits: list[str] = field(default_factory=list)
    cache_misses: list[str] = field(default_factory=list)
    pseudo_records: list[dict[str, Any]] | None = None
    pseudo_masks: dict[str, np.ndarray] | None = None


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _library_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "xgboost-cpu", "xgboost"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    versions["m16_2_implementation_version"] = M16_2_IMPLEMENTATION_VERSION
    return versions


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            raise M16_2ExperimentError("Non-finite numeric value in aggregate report")
        return float(value)
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    raise M16_2ExperimentError(f"Unsupported report value type: {type(value).__name__}")


def _base_report(context: M16_2Context) -> dict[str, Any]:
    return {
        "schema_version": M16_2_REPORT_SCHEMA,
        "milestone": M16_2_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M16_2_STARTING_CHECKPOINT,
        "experiment_fingerprint": context.fingerprint,
        "aggregate_only_no_patient_identifiers": True,
    }


def verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    integ = config["integrity_requirements"]
    mismatches: list[str] = []
    try:
        migration_entries = {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        migration_entries = {}
    for rel, expected in dict(integ["preserved_tracked_files_sha256"]).items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            mismatches.append(rel)
    for section in ("raw_csv_files_sha256", "m16_1_reports_sha256", "private_reference_artifacts_sha256"):
        for rel, expected in dict(integ.get(section, {})).items():
            p = root / rel
            if not p.is_file() or sha256_file(p) != expected:
                mismatches.append(rel)
    for rel in (
        "configs/m16_1_independent_eb_survival.json", "configs/m3_validation.json",
        "configs/k03_calibration.json", "configs/m8c_clinical_domain_generalization.json",
    ):
        if not (root / rel).is_file():
            mismatches.append(rel)
    if mismatches:
        raise M16_2IntegrityError(f"Protected evidence integrity failure ({len(mismatches)} files), first: {mismatches[:5]}")
    if bool(integ.get("submission_csv_must_be_absent", True)) and (root / "submission.csv").exists():
        raise M16_2IntegrityError("Repository-root submission.csv must be absent")
    return {
        "protected_tracked_files_verified": len(integ["preserved_tracked_files_sha256"]),
        "raw_csv_files_verified": len(integ["raw_csv_files_sha256"]),
        "m16_1_reports_verified": len(integ["m16_1_reports_sha256"]),
        "private_reference_artifacts_verified": len(integ.get("private_reference_artifacts_sha256", {})),
    }


def prepare_context(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m16_2_kernel_multiview_survival.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m16_2",
) -> M16_2Context:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m16_2_config(cfg_path)
    verify_protected_evidence(root, config)
    fingerprint = hashlib.sha256((config_sha + "|" + M16_2_STARTING_CHECKPOINT).encode("utf-8")).hexdigest()
    art = Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root
    store = M16_2Store(art, fingerprint, config_sha)
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    contract, bundle = verify_frozen_m3_framework(
        data, root / config["validation"]["m3_config_path"], root / config["validation"]["m3_fold_manifest_path"]
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M16_2ExperimentError("Frozen development/confirmation partition mismatch")
    if development_membership_sha256(dev_ids) != config["validation"]["development_membership_sha256"]:
        raise M16_2IntegrityError("Development membership SHA mismatch")
    for path_key, sha_key in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        if sha256_file(root / config["validation"][path_key]) != config["validation"][sha_key]:
            raise M16_2IntegrityError(f"M3 validation file hash mismatch: {path_key}")
    k03_config, k03_sha = load_k03_config(root / config["reference_k03"]["config_path"])
    if k03_sha != config["reference_k03"]["config_sha256"]:
        raise M16_2IntegrityError("K03 config hash mismatch")
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(bundle.repeats, key=lambda x: int(x.repeat_index)):
        for fold in sorted(repeat.folds, key=lambda x: int(x.outer_fold)):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0], "outer_fold": key[1],
                "train_ids": sorted(str(v) for v in fold.training_ids),
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "expected": contract.expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M16_2IntegrityError("Frozen fold count mismatch")
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M16_2IntegrityError("Development source alignment mismatch")
    raw_main = pd.read_csv(data / "train.csv", dtype=str)
    raw_main["USUBJID"] = raw_main["USUBJID"].astype(str)
    raw_map = {str(r["USUBJID"]): r for r in raw_main.to_dict("records")}
    raw_main_clean = pd.DataFrame([raw_map[p] for p in dev_ids], columns=list(raw_main.columns))
    targets_lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(dev_sources.alignment.patient_ids, dev_sources.targets.event, dev_sources.targets.time)
    }
    strata_by_id = {str(row["USUBJID"]): str(row["cell"]) for _, row in bundle.labeled.iterrows()}
    protocol = load_json(root / config["validation"]["m3_robustness_protocol_path"])
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(FROZEN_ROBUSTNESS) != set(scenario_specs):
        raise M16_2IntegrityError("Frozen robustness scenario set mismatch")
    schedule_defs = schedule_stress_catalog()
    if tuple(schedule_defs.keys()) != tuple(SCHEDULE_STRESSES):
        raise M16_2IntegrityError("Frozen schedule scenario set mismatch")
    stress_sources: dict[str, Any] = {"clean": dev_sources}
    for sid in ALL_SCENARIOS:
        stressed_sources, _raw, _meta = apply_m12c_stress(
            dev_sources=dev_sources, raw_main_clean=raw_main_clean,
            scenario_id=sid, scenario_specs=scenario_specs, schedule_defs=schedule_defs,
        )
        stress_sources[sid] = stressed_sources
    # Transfer F_SHARED_TRANSFER_V2 raw frames for clean + all 26 scenarios.
    probe_transfer = build_m5_feature_dataset(
        dev_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
    )
    transfer_columns = list(probe_transfer.X.columns)
    transfer_blocks = {str(k): str(v) for k, v in probe_transfer.manifest["feature_blocks"].items()}
    transfer_raw_frames: dict[str, pd.DataFrame] = {"clean": probe_transfer.X.reset_index(drop=True)}
    for sid in ALL_SCENARIOS:
        ds = build_m5_feature_dataset(
            stress_sources[sid], feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
        )
        if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(dev_ids):
            raise M16_2IntegrityError(f"Transfer stress alignment mismatch: {sid}")
        if list(ds.X.columns) != transfer_columns:
            raise M16_2IntegrityError(f"Transfer stress column order mismatch: {sid}")
        transfer_raw_frames[sid] = ds.X.reset_index(drop=True)
    # Compact clinical_baseline + ecog raw frames are exactly the matching feature columns in transfer frames.
    probe_compact = build_m5_feature_dataset(
        dev_sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
    )
    compact_columns = list(probe_compact.X.columns)
    compact_blocks = {str(k): str(v) for k, v in probe_compact.manifest["feature_blocks"].items()}
    if not transfer_raw_frames["clean"][compact_columns].reset_index(drop=True).equals(
        probe_compact.X.reset_index(drop=True)
    ):
        raise M16_2IntegrityError("Compact transfer column derivation mismatch")
    compact_raw_frames = {
        label: frame[compact_columns].reset_index(drop=True)
        for label, frame in transfer_raw_frames.items()
    }
    context = M16_2Context(
        repo_root=root, data_root=data, artifacts_root=art, config=config, config_sha=config_sha,
        fingerprint=fingerprint, k03_config=k03_config, k03_config_sha=k03_sha, contract=contract,
        bundle=bundle, dev_ids=dev_ids, confirm_ids=confirm_ids, fold_index=fold_index,
        targets_lookup=targets_lookup, strata_by_id=strata_by_id, dev_sources=dev_sources,
        stress_sources=stress_sources, transfer_raw_frames=transfer_raw_frames,
        compact_raw_frames=compact_raw_frames, transfer_columns=transfer_columns,
        compact_columns=compact_columns, transfer_blocks=transfer_blocks, compact_blocks=compact_blocks,
        store=store,
    )
    load_reference_folds(context)
    return context


# ---------------------------------------------------------------------------
# Fold preparation and candidate model fitting
# ---------------------------------------------------------------------------

def _validate_candidate_payload(payload: Mapping[str, Any], expected_n: int, cid: str, key: tuple[int, int]) -> None:
    clean = np.asarray(payload.get("clean_predictions", []), dtype=float)
    if len(clean) != expected_n or not bool(np.isfinite(clean).all()):
        raise M16_2CheckpointError(f"Invalid clean predictions: {cid}:{key}")
    if clean.min() < -1e-12 or clean.max() > 1.0 + 1e-12:
        raise M16_2CheckpointError(f"Clean prediction outside [0,1]: {cid}:{key}")
    sc = payload.get("scenario_predictions", {})
    if set(sc) != set(ALL_SCENARIOS):
        raise M16_2CheckpointError(f"Scenario keys mismatch: {cid}:{key}")
    for sid in ALL_SCENARIOS:
        arr = np.asarray(sc[sid], dtype=float)
        if len(arr) != expected_n or not bool(np.isfinite(arr).all()):
            raise M16_2CheckpointError(f"Invalid scenario prediction: {cid}:{sid}:{key}")
        if arr.min() < -1e-12 or arr.max() > 1.0 + 1e-12:
            raise M16_2CheckpointError(f"Scenario prediction outside [0,1]: {cid}:{sid}:{key}")


def _to_list(arr: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(arr, dtype=float).reshape(-1)]


def _prepare_fold_encoded(context: M16_2Context, key: tuple[int, int]) -> dict[str, Any]:
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    labels = ["clean"] + list(ALL_SCENARIOS)
    t0 = _time.perf_counter()
    transfer_train_raw = slice_by_ids(context.transfer_raw_frames["clean"], train_ids, context.dev_ids)[context.transfer_columns]
    transfer_val_raw = {
        label: slice_by_ids(context.transfer_raw_frames[label], val_ids, context.dev_ids)[context.transfer_columns]
        for label in labels
    }
    compact_train_raw = slice_by_ids(context.compact_raw_frames["clean"], train_ids, context.dev_ids)[context.compact_columns]
    compact_val_raw = {
        label: slice_by_ids(context.compact_raw_frames[label], val_ids, context.dev_ids)[context.compact_columns]
        for label in labels
    }
    out: dict[str, Any] = {}
    for name, policy, cols, blocks, tr_raw, va_raw in (
        ("transfer_standard", "standard", context.transfer_columns, context.transfer_blocks, transfer_train_raw, transfer_val_raw),
        ("transfer_rank_gaussian", "rank_gaussian", context.transfer_columns, context.transfer_blocks, transfer_train_raw, transfer_val_raw),
        ("compact_standard", "standard", context.compact_columns, context.compact_blocks, compact_train_raw, compact_val_raw),
    ):
        pre, X_train, encoded = build_fold_encoded_matrices(
            policy=policy, feature_columns=cols, feature_blocks=blocks,
            train_raw=tr_raw, raw_by_label=va_raw,
        )
        summary = {
            "policy": policy,
            "encoded_feature_count": int(X_train.shape[1]),
            "encoded_feature_names_sha256": hashlib.sha256(("\n".join(list(X_train.columns)) + "\n").encode()).hexdigest(),
            "fit_uses_validation_or_test": False,
        }
        if policy == "rank_gaussian":
            summary.update({
                "rank_gaussian_continuous_columns": list(pre.continuous_columns),
                "rank_gaussian_continuous_count": len(pre.continuous_columns),
                "rank_gaussian_reference_n_per_column": {c: int(len(pre.reference_values[c])) for c in pre.continuous_columns},
                "rank_gaussian_validation_reference_forbidden": True,
            })
        out[name] = {
            "preprocessor": pre, "X_train": X_train, "encoded": encoded,
            "summary": summary,
        }
    out["raw_clean_train"] = {"transfer": transfer_train_raw, "compact": compact_train_raw}
    out["raw_clean_val"] = {"transfer": transfer_val_raw["clean"], "compact": compact_val_raw["clean"]}
    out["timing_seconds"] = float(_time.perf_counter() - t0)
    return out


def _fit_and_predict_kernel_candidate(
    *,
    cid: str,
    kernel_kind: str,
    basis: KernelEigenBasis,
    X_train_df: pd.DataFrame,
    X_by_label: Mapping[str, pd.DataFrame],
    event: np.ndarray,
    time: np.ndarray,
    l2: float,
    event_weights: np.ndarray | None = None,
    pre_summary: Mapping[str, Any],
) -> dict[str, Any]:
    t_fit = _time.perf_counter()
    if kernel_kind == "cox":
        model = KernelCoxModel.fit(
            X_train_df.to_numpy(dtype=float), event, time,
            kernel_type=basis.kernel_type, l2=l2, event_weights=event_weights,
            max_iter=KERNEL_MAX_ITER, basis=basis,
            polynomial_coefficient=0.3,
        )
        raw_train = np.asarray(model.basis.Z_train @ model.beta, dtype=float)
    elif kernel_kind == "rank":
        model = KernelRankingModel.fit(
            X_train_df.to_numpy(dtype=float), event, time,
            kernel_type=basis.kernel_type, l2=l2, max_iter=KERNEL_MAX_ITER,
            basis=basis, polynomial_coefficient=0.3,
        )
        raw_train = np.asarray(model.basis.Z_train @ model.beta, dtype=float)
    else:
        raise M16_2ExperimentError(f"Unknown kernel model kind: {kernel_kind}")
    fit_seconds = float(_time.perf_counter() - t_fit)
    ecdf = TrainingReferenceECDF.fit(raw_train)
    t_inf = _time.perf_counter()
    preds: dict[str, np.ndarray] = {}
    for label, X_df in X_by_label.items():
        raw = model.predict_raw(X_df.to_numpy(dtype=float))
        norm = np.asarray(ecdf.transform(raw), dtype=float)
        if not bool(np.isfinite(norm).all()):
            raise M16_2ExperimentError(f"Non-finite normalized prediction: {cid}:{label}")
        preds[label] = norm
    inference_seconds = float(_time.perf_counter() - t_inf)
    return {
        "clean": preds["clean"],
        "scenarios": {sid: preds[sid] for sid in ALL_SCENARIOS},
        "diagnostics": {
            "model_diagnostics": dict(model.diagnostics),
            "preprocessing_summary": dict(pre_summary),
            "normalization_reference": ecdf.metadata(),
            "fit_seconds": fit_seconds,
            "inference_seconds_all_27_labels": inference_seconds,
            "n_prediction_labels": len(preds),
            "model_fingerprint": model.basis.state_fingerprint() + "|" + hashlib.sha256(np.asarray(model.beta, dtype=float).tobytes()).hexdigest(),
        },
    }


def _fit_balanced_rank(
    *,
    X_train_df: pd.DataFrame,
    X_by_label: Mapping[str, pd.DataFrame],
    event: np.ndarray,
    time: np.ndarray,
    pre_summary: Mapping[str, Any],
) -> dict[str, Any]:
    t_fit = _time.perf_counter()
    model = BalancedLinearRankingModel.fit(
        X_train_df.to_numpy(dtype=float), event, time,
        l2=BALANCED_L2, max_iter=BALANCED_MAX_ITER,
    )
    fit_seconds = float(_time.perf_counter() - t_fit)
    X_train = X_train_df.to_numpy(dtype=float)
    raw_train = np.asarray(X_train @ model.beta, dtype=float)
    ecdf = TrainingReferenceECDF.fit(raw_train)
    t_inf = _time.perf_counter()
    preds: dict[str, np.ndarray] = {}
    for label, X_df in X_by_label.items():
        raw = model.predict_raw(X_df.to_numpy(dtype=float))
        norm = np.asarray(ecdf.transform(raw), dtype=float)
        if not bool(np.isfinite(norm).all()):
            raise M16_2ExperimentError(f"Non-finite balanced ranking prediction: {label}")
        preds[label] = norm
    inference_seconds = float(_time.perf_counter() - t_inf)
    a_idx, b_idx = build_comparable_pairs(event, time)
    diag_pair = pair_weight_diagnostics(len(event), a_idx, b_idx, event, time)
    return {
        "clean": preds["clean"],
        "scenarios": {sid: preds[sid] for sid in ALL_SCENARIOS},
        "diagnostics": {
            "model_diagnostics": dict(model.diagnostics),
            "preprocessing_summary": dict(pre_summary),
            "normalization_reference": ecdf.metadata(),
            "pair_weight_diagnostics": diag_pair,
            "fit_seconds": fit_seconds,
            "inference_seconds_all_27_labels": inference_seconds,
            "model_fingerprint": hashlib.sha256(np.asarray(model.beta, dtype=float).tobytes()).hexdigest(),
        },
    }


def _fit_martingale(
    *,
    X_train_df: pd.DataFrame,
    X_by_label: Mapping[str, pd.DataFrame],
    event: np.ndarray,
    time: np.ndarray,
    pre_summary: Mapping[str, Any],
) -> dict[str, Any]:
    t_fit = _time.perf_counter()
    X_train = X_train_df.to_numpy(dtype=float)
    model = MartingaleXGBModel.fit(X_train, event, time)
    fit_seconds = float(_time.perf_counter() - t_fit)
    raw_train = model.predict_raw(X_train)
    ecdf = TrainingReferenceECDF.fit(raw_train)
    t_inf = _time.perf_counter()
    preds: dict[str, np.ndarray] = {}
    for label, X_df in X_by_label.items():
        raw = model.predict_raw(X_df.to_numpy(dtype=float))
        norm = np.asarray(ecdf.transform(raw), dtype=float)
        if not bool(np.isfinite(norm).all()):
            raise M16_2ExperimentError(f"Non-finite martingale prediction: {label}")
        preds[label] = norm
    inference_seconds = float(_time.perf_counter() - t_inf)
    nd = dict(model.diagnostics)
    nd.update({
        "objective_value": None,
        "iterations": None,
        "n_comparable_pairs": None,
        "n_features": int(X_train.shape[1]),
        "l2": None,
    })
    return {
        "clean": preds["clean"],
        "scenarios": {sid: preds[sid] for sid in ALL_SCENARIOS},
        "diagnostics": {
            "model_diagnostics": nd,
            "preprocessing_summary": dict(pre_summary),
            "normalization_reference": ecdf.metadata(),
            "fit_seconds": fit_seconds,
            "inference_seconds_all_27_labels": inference_seconds,
            "model_fingerprint": sha256_text(model.state_fingerprint()),
        },
    }


def _fit_multiview(
    *,
    context: M16_2Context,
    key: tuple[int, int],
    policy_data: Mapping[str, Any],
    event: np.ndarray,
    time: np.ndarray,
) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    ref_fold = context.reference_folds[key]
    t0 = _time.perf_counter()
    compact_train = policy_data["raw_clean_train"]["compact"]
    transfer_train = policy_data["raw_clean_train"]["transfer"]
    state = fit_k03_multiview_state(
        reference_fold=ref_fold, compact_train_raw=compact_train,
        transfer_train_raw=transfer_train, compact_blocks=context.compact_blocks,
        transfer_blocks=context.transfer_blocks, train_event=event, train_time=time,
    )
    # Verify clean validation component parity against accepted M7 checkpoints.
    Xc_val = state.pre_compact.transform(policy_data["raw_clean_val"]["compact"])
    Xt_val = state.pre_transfer.transform(policy_data["raw_clean_val"]["transfer"])
    clean_norms = {}
    clean_raws = {}
    for comp, model, pre_obj, Xval, ecdf in (
        ("component_a_aft_ecog", state.model_a, state.pre_compact, Xc_val, state.ecdf_a),
        ("component_b_xgbcox_ecog", state.model_b, state.pre_compact, Xc_val, state.ecdf_b),
        ("component_c_rank_transfer", state.model_c, state.pre_transfer, Xt_val, state.ecdf_c),
    ):
        raw = np.asarray(model.predict(Xval), dtype=float)
        norm = np.asarray(ecdf.transform(raw), dtype=float)
        clean_raws[comp] = raw
        clean_norms[comp] = norm
        acc_raw = np.asarray(ref_fold["component_raw_clean"][comp], dtype=float)
        acc_norm = np.asarray(ref_fold["component_norm_clean"][comp], dtype=float)
        state.parity[f"{comp}_clean_raw_max_abs_diff"] = float(np.max(np.abs(raw - acc_raw)))
        state.parity[f"{comp}_clean_norm_max_abs_diff"] = float(np.max(np.abs(norm - acc_norm)))
    parity_max = max(v for k, v in state.parity.items() if k.endswith("_max_abs_diff"))
    state.parity["clean_validation_parity_tolerance"] = 1e-9
    if parity_max > 1e-9:
        raise MultiViewError(f"K03 multi-view clean validation parity failed: {state.parity}")
    fp_before = state.fingerprint
    view_preds_clean: dict[str, np.ndarray] = {}
    clean_view_components: dict[str, np.ndarray] = {}
    scenario_predictions: dict[str, np.ndarray] = {}
    invariance_checks: dict[str, Any] = {}
    no_omit_parity: dict[str, float] = {}
    total_built_new = 0
    total_already_empty = 0
    labels = ["clean"] + list(ALL_SCENARIOS)
    for label in labels:
        views, details = predict_k03_views_for_label(context=context, state=state, sid=label, val_ids=val_ids)
        total_built_new += len(details["built_new_transfer_frames"])
        total_already_empty += len(details["already_empty_views"])
        base_source = context.dev_sources if label == "clean" else context.stress_sources[label]
        inv = {}
        for view in MULTIVIEW_VIEWS:
            vid = str(view["view_id"])
            omitted = view["omitted_table"]
            if omitted is not None and int(len(base_source.supplementary_sources[str(omitted)])) == 0:
                d = float(np.max(np.abs(views[vid] - views["clean"])))
                inv[vid] = {"omitted_table_already_empty": True, "max_abs_diff_vs_no_omission_view": d, "exact_equal": bool(d <= 1e-12)}
                if d > 1e-12:
                    raise MultiViewError(f"Unused-modality invariance failed: {label}:{vid}:{d}")
        if inv:
            invariance_checks[label] = inv
        agg = aggregate_multiview_views(views)
        if label == "clean":
            view_preds_clean = {k: np.asarray(v, dtype=float) for k, v in views.items()}
            clean_view_components = {k: np.asarray(v, dtype=float) for k, v in views.items()}
            # Clean no-omission view is accepted K03 clean reference.
            no_omit_parity[label] = float(np.max(np.abs(views["clean"] - np.asarray(ref_fold["clean"], dtype=float))))
            if no_omit_parity[label] > 1e-9:
                raise MultiViewError(f"K03 multi-view clean no-omission parity failed: {no_omit_parity[label]}")
            mv_clean = agg
        else:
            scenario_predictions[label] = agg
            ref_s = np.asarray(ref_fold["scenario_predictions"][label], dtype=float)
            no_omit_parity[label] = float(np.max(np.abs(views["clean"] - ref_s)))
    fp_after = state.fingerprint
    state_fp_unchanged = bool(fp_before == fp_after)
    if not state_fp_unchanged:
        raise MultiViewError("Multi-view inference mutated model state fingerprint")
    inference_seconds = float(_time.perf_counter() - t0 - state.fit_seconds)
    max_no_omit_parity = max(no_omit_parity.values())
    if max_no_omit_parity > 1e-7:
        raise MultiViewError(f"Multi-view no-omission scenario parity failed: {max_no_omit_parity}")
    # Verify K03 component models/preprocessors were not refit (single fit state).
    diagnostics = {
        "components": list(K03_COMPONENTS),
        "view_definitions": [dict(v) for v in MULTIVIEW_VIEWS],
        "fixed_equal_component_weights": [1.0 / 3.0] * 3,
        "model_fingerprint_before": fp_before,
        "model_fingerprint_after": fp_after,
        "model_fingerprint_unchanged": state_fp_unchanged,
        "retraining_during_views": False,
        "component_fit_seconds": state.fit_seconds,
        "multiview_inference_seconds": inference_seconds,
        "parity": state.parity,
        "no_omission_reference_parity_max_abs_diff_by_label": no_omit_parity,
        "unused_modality_invariance_checks": invariance_checks,
        "unused_modality_invariance_all_exact": True,
        "built_new_transfer_frames_count": int(total_built_new),
        "already_empty_view_uses_base_frame_count": int(total_already_empty),
        "view_clean_predictions": {k: _to_list(v) for k, v in view_preds_clean.items()},
    }
    return {
        "clean": mv_clean,
        "scenarios": {sid: scenario_predictions[sid] for sid in ALL_SCENARIOS},
        "diagnostics": {
            "multiview_diagnostics": diagnostics,
            "fit_seconds": float(state.fit_seconds),
            "inference_seconds_all_27_labels": inference_seconds,
            "model_fingerprint": fp_before,
            "view_clean_predictions": {k: _to_list(v) for k, v in view_preds_clean.items()},
        },
    }


def _candidate_payload_from_arrays(
    cid: str,
    clean: np.ndarray,
    scenarios: Mapping[str, np.ndarray],
    diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "clean_predictions": _to_list(clean),
        "scenario_predictions": {sid: _to_list(scenarios[sid]) for sid in ALL_SCENARIOS},
        "diagnostics": dict(diagnostics),
    }


def compute_fold_candidates(
    context: M16_2Context,
    key: tuple[int, int],
    candidate_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    val_ids = list(meta["val_ids"])
    train_ids = list(meta["train_ids"])
    expected_n = len(val_ids)
    # Dependency closure: ensembles require their standalone source; REF for ensemble K03 reference.
    requested = list(dict.fromkeys(str(c) for c in candidate_ids))
    for cid in list(requested):
        if cid in ENSEMBLE_MAP.values():
            src = next(k for k, v in ENSEMBLE_MAP.items() if v == cid)
            if src not in requested:
                requested.append(src)
    if REFERENCE_ID not in requested:
        requested.append(REFERENCE_ID)
    for cid in requested:
        if cid not in PANEL_ORDER:
            raise M16_2ExperimentError(f"Unknown M16.2 candidate: {cid}")
    payloads: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for cid in requested:
        cached = context.store.load_candidate(cid, key, split_fp)
        if cached is not None:
            _validate_candidate_payload(cached, expected_n, cid, key)
            payloads[cid] = cached
            context.cache_hits.append(f"candidate:{cid}:{key[0]}:{key[1]}")
        else:
            missing.append(cid)
    if not missing:
        return payloads
    for cid in missing:
        context.cache_misses.append(f"candidate:{cid}:{key[0]}:{key[1]}")
    ensure_component_c(context, key)
    # REF_K03 payload
    if REFERENCE_ID in missing:
        rf = context.reference_folds[key]
        clean = np.asarray(rf["clean"], dtype=float)
        scen = {}
        for sid in ALL_SCENARIOS:
            arr = rf["scenario_predictions"][sid]
            if arr is None:
                raise M16_2ExperimentError(f"Reference scenario missing: {sid}:{key}")
            scen[sid] = np.asarray(arr, dtype=float)
        payload = _candidate_payload_from_arrays(
            REFERENCE_ID, clean, scen,
            {
                "family": "unchanged_accepted_k03_reference",
                "reference_reconstruction": "accepted M7 component checkpoints and accepted K03 schedule cache; accepted component C refit for schedule/prior stresses",
                "fit_seconds": 0.0, "inference_seconds_all_27_labels": 0.0,
            },
        )
        _validate_candidate_payload(payload, expected_n, REFERENCE_ID, key)
        saved = context.store.save_candidate(REFERENCE_ID, key, split_fp, payload)
        payloads[REFERENCE_ID] = saved
        # Remove from missing handled
    # CTRL_LINEAR_RANK_STANDARD is component C accepted model predictions.
    if CTRL_RANK_STD in missing:
        rf = context.reference_folds[key]
        clean = np.asarray(rf["component_norm_clean"]["component_c_rank_transfer"], dtype=float)
        scen = {sid: component_c_for_scenario(context, key, sid) for sid in ALL_SCENARIOS}
        payload = _candidate_payload_from_arrays(
            CTRL_RANK_STD, clean, scen,
            {
                "family": "accepted_k03_component_c_uniform_linear_pairwise_ranking",
                "feature_space": "F_SHARED_TRANSFER_V2", "preprocessing": "standard_clinical_value_focused",
                "component_c_parity": context.store.load_component_c(key, split_fp)["component_c_parity"],
                "uniform_linear_ranking_diagnostics": context.reference_folds[key].get("component_c_diagnostics", {}),
                "fit_seconds": 0.0, "inference_seconds_all_27_labels": 0.0,
            },
        )
        _validate_candidate_payload(payload, expected_n, CTRL_RANK_STD, key)
        saved = context.store.save_candidate(CTRL_RANK_STD, key, split_fp, payload)
        payloads[CTRL_RANK_STD] = saved

    model_missing = [c for c in missing if c not in (REFERENCE_ID, CTRL_RANK_STD, *ENSEMBLE_IDS)]
    if model_missing:
        policy_data = _prepare_fold_encoded(context, key)
        train_event = np.asarray([context.targets_lookup[p][0] for p in train_ids], dtype=int)
        train_time = np.asarray([context.targets_lookup[p][1] for p in train_ids], dtype=float)
        std_data = policy_data["transfer_standard"]
        gauss_data = policy_data["transfer_rank_gaussian"]
        compact_data = policy_data["compact_standard"]
        X_train_std = std_data["X_train"].to_numpy(dtype=float)
        X_train_gauss = gauss_data["X_train"].to_numpy(dtype=float)
        bases: dict[str, KernelEigenBasis] = {}
        basis_times: dict[str, float] = {}

        def get_basis(name: str) -> KernelEigenBasis:
            if name in bases:
                return bases[name]
            t0 = _time.perf_counter()
            if name == "linear_standard":
                b = fit_kernel_basis(X_train_std, kernel_type="linear")
            elif name == "linear_gaussian":
                b = fit_kernel_basis(X_train_gauss, kernel_type="linear")
            elif name == "polynomial_gaussian":
                b = fit_kernel_basis(X_train_gauss, kernel_type="polynomial", polynomial_coefficient=0.3)
            else:
                raise M16_2ExperimentError(f"Unknown basis: {name}")
            basis_times[name] = float(_time.perf_counter() - t0)
            bases[name] = b
            return b

        def X_labels(data: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
            return {label: data["encoded"][label] for label in ["clean"] + list(ALL_SCENARIOS)}

        def save_result(cid: str, res: Mapping[str, Any]) -> None:
            payload = _candidate_payload_from_arrays(cid, res["clean"], res["scenarios"], res["diagnostics"])
            _validate_candidate_payload(payload, expected_n, cid, key)
            saved = context.store.save_candidate(cid, key, split_fp, payload)
            payloads[cid] = saved

        def kernel_candidate(cid: str, basis_name: str, kind: str, l2: float, event_weights: np.ndarray | None, base_data: Mapping[str, Any], weight_scheme: str) -> None:
            if cid not in model_missing:
                return
            basis = get_basis(basis_name)
            res = _fit_and_predict_kernel_candidate(
                cid=cid, kernel_kind=kind, basis=basis, X_train_df=base_data["X_train"],
                X_by_label=X_labels(base_data), event=train_event, time=train_time, l2=l2,
                event_weights=event_weights, pre_summary={**base_data["summary"], "weight_scheme": weight_scheme},
            )
            res["diagnostics"]["basis_name"] = basis_name
            res["diagnostics"]["basis_fit_seconds"] = basis_times[basis_name]
            res["diagnostics"]["basis_fitted_once_reused_across_matching_models"] = True
            save_result(cid, res)

        uniform_weights = make_uniform_event_weights(train_event)
        opponent_weights, opponent_counts = make_opponent_event_weights(train_event, train_time)
        if OPPONENT_COX in model_missing:
            opp_pairs = build_comparable_pairs(train_event, train_time)
            opp_counts = np.bincount(opp_pairs[0], minlength=len(train_event)).astype(float)
            opp_counts[train_event != 1] = 0.0
        kernel_candidate(CTRL_COX_STD, "linear_standard", "cox", KERNEL_L2_COX, None, std_data, "uniform_1_over_n_events")
        kernel_candidate(OPPONENT_COX, "linear_standard", "cox", KERNEL_L2_COX, opponent_weights, std_data, "opponent_event_weights_sum_one")
        kernel_candidate(CTRL_COX_GAUSS, "linear_gaussian", "cox", KERNEL_L2_COX, None, gauss_data, "uniform_1_over_n_events")
        kernel_candidate(KERNEL_COX, "polynomial_gaussian", "cox", KERNEL_L2_COX, None, gauss_data, "uniform_1_over_n_events")
        kernel_candidate(CTRL_RANK_GAUSS, "linear_gaussian", "rank", KERNEL_L2_RANK, None, gauss_data, "uniform_comparable_pairs")
        kernel_candidate(KERNEL_RANK, "polynomial_gaussian", "rank", KERNEL_L2_RANK, None, gauss_data, "uniform_comparable_pairs")

        if BALANCED_RANK in model_missing:
            res = _fit_balanced_rank(
                X_train_df=std_data["X_train"], X_by_label=X_labels(std_data),
                event=train_event, time=train_time, pre_summary=std_data["summary"],
            )
            save_result(BALANCED_RANK, res)
        if MARTINGALE_XGB in model_missing:
            res = _fit_martingale(
                X_train_df=compact_data["X_train"], X_by_label=X_labels(compact_data),
                event=train_event, time=train_time, pre_summary=compact_data["summary"],
            )
            save_result(MARTINGALE_XGB, res)
        if MULTIVIEW_K03 in model_missing:
            res = _fit_multiview(
                context=context, key=key, policy_data=policy_data,
                event=train_event, time=train_time,
            )
            save_result(MULTIVIEW_K03, res)
        # Store policy timing diagnostics? Candidate diagnostics store per-model timing; fold timing recorded in runner.
        context.timings[f"fold_{key[0]}_{key[1]}_policy_prep_seconds"] = float(policy_data["timing_seconds"])
    # Ensembles
    for ens_cid, src_cid in ((v, k) for k, v in ENSEMBLE_MAP.items()):
        if ens_cid not in missing:
            continue
        if src_cid not in payloads:
            # ensure computed (should have been in requested dependency closure)
            payloads.update(compute_fold_candidates(context, key, [src_cid]))
        ref = payloads[REFERENCE_ID]
        src = payloads[src_cid]
        ref_clean = np.asarray(ref["clean_predictions"], dtype=float)
        ref_scen = {sid: np.asarray(ref["scenario_predictions"][sid], dtype=float) for sid in ALL_SCENARIOS}
        src_clean = np.asarray(src["clean_predictions"], dtype=float)
        src_scen = {sid: np.asarray(src["scenario_predictions"][sid], dtype=float) for sid in ALL_SCENARIOS}
        clean = (2.0 / 3.0) * ref_clean + (1.0 / 3.0) * src_clean
        scenarios = {sid: (2.0 / 3.0) * ref_scen[sid] + (1.0 / 3.0) * src_scen[sid] for sid in ALL_SCENARIOS}
        payload = _candidate_payload_from_arrays(
            ens_cid, clean, scenarios,
            {
                "family": "fixed_complementary_k03_plus_new_model_ensemble",
                "formula": "ensemble = (2/3) * normalized_K03 + (1/3) * normalized_new_model",
                "reference_candidate": REFERENCE_ID,
                "source_new_model": src_cid,
                "weights": {"REF_K03": 2.0 / 3.0, src_cid: 1.0 / 3.0},
                "reuse_fitted_states_from_standalone_checkpoint": True,
                "normalization_note": "standalone model normalized via outer-training-reference ECDF; K03 reference uses accepted training-reference normalized ensemble",
                "fit_seconds": 0.0, "inference_seconds_all_27_labels": 0.0,
            },
        )
        _validate_candidate_payload(payload, expected_n, ens_cid, key)
        payloads[ens_cid] = context.store.save_candidate(ens_cid, key, split_fp, payload)
    return payloads


# ---------------------------------------------------------------------------
# Panel aggregation, routes and bootstrap
# ---------------------------------------------------------------------------

def _fold_key_str(key: tuple[int, int]) -> str:
    return f"{int(key[0])}:{int(key[1])}"


def _load_candidate_payload(context: M16_2Context, cid: str, key: tuple[int, int]) -> dict[str, Any]:
    split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
    payload = context.store.load_candidate(cid, key, split_fp)
    if payload is None:
        raise M16_2CheckpointError(f"Missing candidate checkpoint: {cid}:{key}")
    _validate_candidate_payload(payload, len(context.fold_index[key]["val_ids"]), cid, key)
    return payload


def _score_candidate_scenario(context: M16_2Context, cid: str, key: tuple[int, int], sid: str) -> float:
    payload = _load_candidate_payload(context, cid, key)
    if sid == "clean":
        arr = np.asarray(payload["clean_predictions"], dtype=float)
    else:
        arr = np.asarray(payload["scenario_predictions"][sid], dtype=float)
    return float(score_fold_preds(context, key, arr, f"{cid}:{sid}:{key}")["c_index"])


def aggregate_panel(
    context: M16_2Context,
    keys: Sequence[tuple[int, int]],
    panel_ids: Sequence[str],
) -> dict[str, Any]:
    keys = list(keys)
    panel_ids = [str(c) for c in panel_ids]
    if REFERENCE_ID not in panel_ids:
        raise M16_2ExperimentError("REF_K03 must be included in panel aggregation")
    # Scores cached per (key,cid,sid) to avoid recomputation between C1/C2 panels.
    cache: dict[tuple[tuple[int, int], str, str], float] = getattr(context, "_score_cache", {})
    context._score_cache = cache
    def sc(key: tuple[int, int], cid: str, sid: str) -> float:
        k = (key, cid, sid)
        if k not in cache:
            cache[k] = _score_candidate_scenario(context, cid, key, sid)
        return float(cache[k])
    ref_clean_rows = []
    ref_scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
    for key in keys:
        ref_clean_rows.append((key, sc(key, REFERENCE_ID, "clean")))
        for sid in ALL_SCENARIOS:
            ref_scen_rows[sid].append((key, sc(key, REFERENCE_ID, sid)))
    ref_clean_primary, ref_rep = primary_from_rows(ref_clean_rows)
    ref_scen_primary = {sid: primary_from_rows(ref_scen_rows[sid])[0] for sid in ALL_SCENARIOS}
    reference = {
        "clean_primary_c_index": float(ref_clean_primary),
        "clean_repeat_means": {str(k): v for k, v in sorted(ref_rep.items())},
        "clean_fold_scores": {_fold_key_str(k): float(v) for k, v in ref_clean_rows},
        "scenario_primaries": {sid: float(v) for sid, v in ref_scen_primary.items()},
        "scenario_fold_scores": {sid: {_fold_key_str(k): float(v) for k, v in rows} for sid, rows in ref_scen_rows.items()},
    }
    base: dict[str, dict[str, Any]] = {}
    for cid in panel_ids:
        clean_rows = [(key, sc(key, cid, "clean")) for key in keys]
        clean_primary, repeat_means = primary_from_rows(clean_rows)
        clean_folds = {_fold_key_str(k): float(v) for k, v in clean_rows}
        clean_deltas = {k: float(v - reference["clean_fold_scores"][k]) for k, v in clean_folds.items()}
        scen_prim: dict[str, float] = {}
        scen_fold: dict[str, dict[str, float]] = {}
        for sid in ALL_SCENARIOS:
            rows = [(key, sc(key, cid, sid)) for key in keys]
            prim = float(primary_from_rows(rows)[0])
            scen_prim[sid] = prim
            scen_fold[sid] = {_fold_key_str(k): float(v) for k, v in rows}
        scen_deltas = {sid: float(scen_prim[sid] - ref_scen_primary[sid]) for sid in ALL_SCENARIOS}
        robust = list(ALL_ROBUSTNESS_SCENARIOS)
        frozen = list(FROZEN_ROBUSTNESS)
        feat = list(FEATURE_BLOCK_STRESSES)
        sched = list(SCHEDULE_STRESSES)
        worst_rob = min(robust, key=lambda s: (scen_deltas[s], s))
        worst_frozen = min(frozen, key=lambda s: (scen_deltas[s], s))
        worst_feat = min(feat, key=lambda s: (scen_deltas[s], s))
        worst_sched = min(sched, key=lambda s: (scen_deltas[s], s))
        base[cid] = {
            "candidate_id": cid,
            "role": "reference" if cid == REFERENCE_ID else ("matched_methodological_control" if cid in (CTRL_COX_STD, CTRL_COX_GAUSS, CTRL_RANK_STD, CTRL_RANK_GAUSS) else "candidate"),
            "matched_control": MATCHED_CONTROL.get(cid),
            "clean_primary_c_index": float(clean_primary),
            "clean_repeat_means": {str(k): v for k, v in sorted(repeat_means.items())},
            "clean_fold_c_index": clean_folds,
            "clean_fold_delta_vs_k03": clean_deltas,
            "delta_vs_k03_clean": float(clean_primary - reference["clean_primary_c_index"]),
            "nonnegative_fold_count_vs_k03": int(sum(1 for v in clean_deltas.values() if v >= -1e-12)),
            "scenario_primaries": scen_prim,
            "scenario_fold_scores": scen_fold,
            "scenario_deltas_vs_k03": scen_deltas,
            "worst_robustness_scenario": worst_rob,
            "worst_robustness_delta_vs_k03": float(scen_deltas[worst_rob]),
            "mean_robustness_delta_vs_k03": float(np.mean([scen_deltas[s] for s in robust])),
            "worst_frozen_scenario": worst_frozen,
            "worst_frozen_delta_vs_k03": float(scen_deltas[worst_frozen]),
            "mean_frozen_delta_vs_k03": float(np.mean([scen_deltas[s] for s in frozen])),
            "worst_feature_block_dropout_scenario": worst_feat,
            "worst_feature_block_dropout_delta_vs_k03": float(scen_deltas[worst_feat]),
            "mean_feature_block_dropout_delta_vs_k03": float(np.mean([scen_deltas[s] for s in feat])),
            "worst_schedule_scenario": worst_sched,
            "worst_schedule_delta_vs_k03": float(scen_deltas[worst_sched]),
            "mean_schedule_delta_vs_k03": float(np.mean([scen_deltas[s] for s in sched])),
            "reference_clean_primary_c_index": float(reference["clean_primary_c_index"]),
            "reference_scenario_primaries": {sid: float(v) for sid, v in ref_scen_primary.items()},
        }
    # Matched-control diagnostic deltas.
    for cid, rec in base.items():
        mc = rec.get("matched_control")
        if not mc or mc not in base:
            continue
        mrec = base[mc]
        fold_delta = {k: float(rec["clean_fold_c_index"][k] - mrec["clean_fold_c_index"][k]) for k in rec["clean_fold_c_index"]}
        scen_delta = {sid: float(rec["scenario_primaries"][sid] - mrec["scenario_primaries"][sid]) for sid in ALL_SCENARIOS}
        robust = list(ALL_ROBUSTNESS_SCENARIOS); frozen = list(FROZEN_ROBUSTNESS); sched = list(SCHEDULE_STRESSES)
        worst_rob = min(robust, key=lambda s: (scen_delta[s], s))
        worst_frozen = min(frozen, key=lambda s: (scen_delta[s], s))
        worst_sched = min(sched, key=lambda s: (scen_delta[s], s))
        rec.update({
            "delta_vs_matched_control_clean": float(rec["clean_primary_c_index"] - mrec["clean_primary_c_index"]),
            "clean_fold_delta_vs_matched_control": fold_delta,
            "nonnegative_fold_count_vs_matched_control": int(sum(1 for v in fold_delta.values() if v >= -1e-12)),
            "scenario_deltas_vs_matched_control": scen_delta,
            "worst_robustness_scenario_vs_matched_control": worst_rob,
            "worst_robustness_delta_vs_matched_control": float(scen_delta[worst_rob]),
            "mean_robustness_delta_vs_matched_control": float(np.mean([scen_delta[s] for s in robust])),
            "worst_frozen_scenario_vs_matched_control": worst_frozen,
            "worst_frozen_delta_vs_matched_control": float(scen_delta[worst_frozen]),
            "mean_frozen_delta_vs_matched_control": float(np.mean([scen_delta[s] for s in frozen])),
            "worst_schedule_scenario_vs_matched_control": worst_sched,
            "worst_schedule_delta_vs_matched_control": float(scen_delta[worst_sched]),
            "mean_schedule_delta_vs_matched_control": float(np.mean([scen_delta[s] for s in sched])),
        })
    return {"reference": reference, "aggregates": base}


def _check(name: str, value: float, comparator: str, threshold: float, passed: bool) -> dict[str, Any]:
    return {"check": name, "value": float(value), "comparator": comparator, "threshold": float(threshold), "passed": bool(passed)}


def assess_stage_c1_routes(config: Mapping[str, Any], agg: Mapping[str, Any], panel_ids: Sequence[str]) -> dict[str, Any]:
    rules = config["evaluation"]["stage_c1_rules"]
    cr = rules["clean_route"]
    rb = rules["robustness_route"]
    out: dict[str, Any] = {}
    eligible_ids = [cid for cid in PROMOTION_CANDIDATE_IDS if cid in agg["aggregates"]]
    for cid in eligible_ids:
        a = agg["aggregates"][cid]
        clean_checks = [
            _check("clean_delta_vs_k03", a["delta_vs_k03_clean"], ">=", cr["clean_delta_vs_k03_min"], a["delta_vs_k03_clean"] >= cr["clean_delta_vs_k03_min"]),
            _check("minimum_nonnegative_folds_vs_k03", a["nonnegative_fold_count_vs_k03"], ">=", cr["minimum_nonnegative_folds_vs_k03"], a["nonnegative_fold_count_vs_k03"] >= cr["minimum_nonnegative_folds_vs_k03"]),
            _check("worst_robustness_delta_vs_k03", a["worst_robustness_delta_vs_k03"], ">=", cr["worst_robustness_delta_vs_k03_min"], a["worst_robustness_delta_vs_k03"] >= cr["worst_robustness_delta_vs_k03_min"]),
            _check("mean_robustness_delta_vs_k03", a["mean_robustness_delta_vs_k03"], ">=", cr["mean_robustness_delta_vs_k03_min"], a["mean_robustness_delta_vs_k03"] >= cr["mean_robustness_delta_vs_k03_min"]),
            _check("worst_schedule_delta_vs_k03", a["worst_schedule_delta_vs_k03"], ">=", cr["worst_schedule_delta_vs_k03_min"], a["worst_schedule_delta_vs_k03"] >= cr["worst_schedule_delta_vs_k03_min"]),
            _check("mean_schedule_delta_vs_k03", a["mean_schedule_delta_vs_k03"], ">=", cr["mean_schedule_delta_vs_k03_min"], a["mean_schedule_delta_vs_k03"] >= cr["mean_schedule_delta_vs_k03_min"]),
        ]
        robust_checks = [
            _check("worst_frozen_robustness_delta_vs_k03", a["worst_frozen_delta_vs_k03"], ">=", rb["worst_frozen_robustness_delta_vs_k03_min"], a["worst_frozen_delta_vs_k03"] >= rb["worst_frozen_robustness_delta_vs_k03_min"]),
            _check("clean_delta_vs_k03", a["delta_vs_k03_clean"], ">=", rb["clean_delta_vs_k03_min"], a["delta_vs_k03_clean"] >= rb["clean_delta_vs_k03_min"]),
            _check("worst_schedule_delta_vs_k03", a["worst_schedule_delta_vs_k03"], ">=", rb["worst_schedule_delta_vs_k03_min"], a["worst_schedule_delta_vs_k03"] >= rb["worst_schedule_delta_vs_k03_min"]),
            _check("mean_schedule_delta_vs_k03", a["mean_schedule_delta_vs_k03"], ">=", rb["mean_schedule_delta_vs_k03_min"], a["mean_schedule_delta_vs_k03"] >= rb["mean_schedule_delta_vs_k03_min"]),
        ]
        cp = all(c["passed"] for c in clean_checks)
        rp = all(c["passed"] for c in robust_checks)
        out[cid] = {
            "candidate_id": cid,
            "matched_control": MATCHED_CONTROL.get(cid),
            "clean_route": {"checks": clean_checks, "passed": bool(cp)},
            "robustness_route": {"checks": robust_checks, "passed": bool(rp)},
            "passed_any_route": bool(cp or rp),
        }
    out["eligible_promotion_candidates"] = eligible_ids
    out["qualified_candidates"] = [cid for cid in eligible_ids if out[cid]["passed_any_route"]]
    out["any_candidate_passed"] = len(out["qualified_candidates"]) > 0
    return out


def assess_stage_c2_routes(config: Mapping[str, Any], agg: Mapping[str, Any], eligible_ids: Sequence[str]) -> dict[str, Any]:
    rules = config["evaluation"]["stage_c2_rules"]
    ra = rules["route_a"]
    rb = rules["route_b"]
    out: dict[str, Any] = {}
    for cid in eligible_ids:
        if cid not in agg["aggregates"]:
            raise M16_2ExperimentError(f"Stage C2 qualified candidate missing from aggregate: {cid}")
        a = agg["aggregates"][cid]
        a_checks = [
            _check("clean_delta_vs_k03", a["delta_vs_k03_clean"], ">=", ra["clean_delta_vs_k03_min"], a["delta_vs_k03_clean"] >= ra["clean_delta_vs_k03_min"]),
            _check("worst_robustness_delta_vs_k03", a["worst_robustness_delta_vs_k03"], ">=", ra["worst_robustness_delta_vs_k03_min"], a["worst_robustness_delta_vs_k03"] >= ra["worst_robustness_delta_vs_k03_min"]),
            _check("mean_robustness_delta_vs_k03", a["mean_robustness_delta_vs_k03"], ">=", ra["mean_robustness_delta_vs_k03_min"], a["mean_robustness_delta_vs_k03"] >= ra["mean_robustness_delta_vs_k03_min"]),
            _check("worst_schedule_delta_vs_k03", a["worst_schedule_delta_vs_k03"], ">=", ra["worst_schedule_delta_vs_k03_min"], a["worst_schedule_delta_vs_k03"] >= ra["worst_schedule_delta_vs_k03_min"]),
            _check("mean_schedule_delta_vs_k03", a["mean_schedule_delta_vs_k03"], ">=", ra["mean_schedule_delta_vs_k03_min"], a["mean_schedule_delta_vs_k03"] >= ra["mean_schedule_delta_vs_k03_min"]),
        ]
        b_checks = [
            _check("worst_frozen_robustness_delta_vs_k03", a["worst_frozen_delta_vs_k03"], ">=", rb["worst_frozen_robustness_delta_vs_k03_min"], a["worst_frozen_delta_vs_k03"] >= rb["worst_frozen_robustness_delta_vs_k03_min"]),
            _check("clean_delta_vs_k03", a["delta_vs_k03_clean"], ">=", rb["clean_delta_vs_k03_min"], a["delta_vs_k03_clean"] >= rb["clean_delta_vs_k03_min"]),
            _check("worst_schedule_delta_vs_k03", a["worst_schedule_delta_vs_k03"], ">=", rb["worst_schedule_delta_vs_k03_min"], a["worst_schedule_delta_vs_k03"] >= rb["worst_schedule_delta_vs_k03_min"]),
            _check("mean_schedule_delta_vs_k03", a["mean_schedule_delta_vs_k03"], ">=", rb["mean_schedule_delta_vs_k03_min"], a["mean_schedule_delta_vs_k03"] >= rb["mean_schedule_delta_vs_k03_min"]),
        ]
        ap = all(c["passed"] for c in a_checks)
        bp = all(c["passed"] for c in b_checks)
        out[cid] = {"candidate_id": cid, "route_a": {"checks": a_checks, "passed": bool(ap)}, "route_b": {"checks": b_checks, "passed": bool(bp)}, "passed_any_route": bool(ap or bp)}
    out["qualified_candidates"] = [cid for cid in eligible_ids if out[cid]["passed_any_route"]]
    out["any_candidate_met_research_route"] = len(out["qualified_candidates"]) > 0
    return out


def build_bootstrap_report(
    context: M16_2Context,
    keys: Sequence[tuple[int, int]],
    panel_ids: Sequence[str],
    agg: Mapping[str, Any],
    stage_label: str,
) -> dict[str, Any]:
    fold_specs = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        preds_by_model = {
            cid: _to_list(np.asarray(_load_candidate_payload(context, cid, key)["clean_predictions"], dtype=float))
            for cid in panel_ids
        }
        fold_specs.append({
            "repeat_index": int(meta["repeat_index"]), "repeat_seed": int(meta["repeat_seed"]),
            "outer_fold": int(meta["outer_fold"]), "validation_ids": val_ids,
            "event": np.asarray([context.targets_lookup[p][0] for p in val_ids], dtype=int),
            "time": np.asarray([context.targets_lookup[p][1] for p in val_ids], dtype=float),
            "predictions_by_model": preds_by_model,
        })
    observed = {cid: float(agg["aggregates"][cid]["clean_primary_c_index"]) for cid in panel_ids}
    comparison_pairs: list[tuple[str, str]] = []
    for cid in panel_ids:
        if cid in PROMOTION_CANDIDATE_IDS:
            comparison_pairs.append((cid, REFERENCE_ID))
        mc = MATCHED_CONTROL.get(cid)
        if mc and mc in panel_ids:
            comparison_pairs.append((cid, mc))
    for a, b in ((CTRL_COX_GAUSS, CTRL_COX_STD), (CTRL_RANK_GAUSS, CTRL_RANK_STD)):
        if a in panel_ids and b in panel_ids:
            comparison_pairs.append((a, b))
    # unique preserve order
    comparison_pairs = list(dict.fromkeys(comparison_pairs))
    comparisons = [{"candidate": c, "champion": p} for c, p in comparison_pairs]
    boot = paired_patient_bootstrap(
        development_ids=context.dev_ids,
        event=np.asarray([context.targets_lookup[p][0] for p in context.dev_ids], dtype=int),
        time=np.asarray([context.targets_lookup[p][1] for p in context.dev_ids], dtype=float),
        strata=[context.strata_by_id[p] for p in context.dev_ids],
        fold_specs=fold_specs, observed_primary_by_model=observed,
        comparisons=comparisons, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
    )
    return {
        "stage": stage_label,
        "bootstrap_protocol": {
            "method": boot["method"], "resampling_unit": boot["resampling_unit"],
            "stratification": boot["stratification"],
            "paired_candidate_champion_resamples": True,
            "common_weights_across_models_and_repeats": True,
            "fixed_oof_predictions_resampling_not_refitting_or_selection": True,
            "bootstrap_replicates": int(boot["bootstrap_replicates"]),
            "valid_replicates": int(boot["valid_replicates"]),
            "skipped_degenerate_replicates": int(boot["skipped_degenerate_replicates"]),
            "seed": int(boot["seed"]),
            "frequencies_not_posterior_probabilities": True,
        },
        "models": boot["models"],
        "comparisons": boot["comparisons"],
        "limitations": boot["limitations"],
    }


# ---------------------------------------------------------------------------
# Diagnostics: kernels, pair weights, multi-view
# ---------------------------------------------------------------------------

KERNEL_DIAGNOSTIC_CIDS = (CTRL_COX_STD, CTRL_COX_GAUSS, CTRL_RANK_GAUSS, KERNEL_COX, KERNEL_RANK, OPPONENT_COX)


def build_kernel_diagnostics_report(context: M16_2Context, keys: Sequence[tuple[int, int]], panel_ids: Sequence[str]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for key in keys:
        for cid in panel_ids:
            if cid not in KERNEL_DIAGNOSTIC_CIDS:
                continue
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            p = context.store.load_candidate(cid, key, split_fp)
            if p is None:
                continue
            d = p.get("diagnostics", {})
            md = d.get("model_diagnostics", {})
            entries.append({
                "fold": _fold_key_str(key),
                "candidate_id": cid,
                "model": md.get("model"),
                "kernel_type": md.get("kernel_type"),
                "polynomial_coefficient": md.get("polynomial_coefficient"),
                "n_train": md.get("n_train"),
                "encoded_feature_dimension_p": md.get("encoded_feature_dimension_p"),
                "kernel_matrix_shape": md.get("kernel_matrix_shape"),
                "kernel_matrix_bytes": md.get("kernel_matrix_bytes"),
                "spectral_rank_retained": md.get("spectral_rank_retained"),
                "full_rank": md.get("full_rank"),
                "max_eigenvalue": md.get("max_eigenvalue"),
                "min_retained_eigenvalue": md.get("min_retained_eigenvalue"),
                "eigenvalue_sum_retained": md.get("eigenvalue_sum_retained"),
                "eigenvalue_sum_before_threshold": md.get("eigenvalue_sum_before_threshold"),
                "reconstruction_max_abs_diff": md.get("reconstruction_max_abs_diff"),
                "eigenvalue_threshold": md.get("eigenvalue_threshold"),
                "l2": md.get("l2"),
                "basis_reused": md.get("basis_reused"),
                "basis_name": d.get("basis_name"),
                "basis_fit_seconds": md.get("basis_fit_seconds"),
                "basis_fit_reported_separately_seconds": d.get("basis_fit_seconds"),
                "optimization_fit_seconds": md.get("fit_seconds"),
                "inference_seconds_all_27_labels": d.get("inference_seconds_all_27_labels"),
                "n_prediction_labels": d.get("n_prediction_labels"),
                "optimizer_iterations": md.get("iterations"),
                "optimizer_function_evaluations": md.get("function_evaluations"),
                "optimizer_success": md.get("optimizer_success"),
                "objective_value": md.get("objective_value"),
                "objective_gradient_norm_inf": md.get("objective_gradient_norm_inf"),
                "n_comparable_pairs": md.get("n_comparable_pairs"),
                "n_events": md.get("n_events"),
                "event_weight_scheme": md.get("event_weight_scheme"),
                "event_weight_sum": md.get("event_weight_sum"),
                "event_weight_max": md.get("event_weight_max"),
                "pair_weighting": md.get("pair_weighting"),
            })
    by_cid: dict[str, Any] = {}
    for cid in KERNEL_DIAGNOSTIC_CIDS:
        sub = [e for e in entries if e["candidate_id"] == cid]
        if not sub:
            continue
        by_cid[cid] = {
            "evaluated_folds": len(sub),
            "kernel_type": sub[0]["kernel_type"],
            "kernel_matrix_shapes": sorted({tuple(e["kernel_matrix_shape"]) for e in sub}),
            "kernel_matrix_bytes_min": int(min(e["kernel_matrix_bytes"] for e in sub)),
            "kernel_matrix_bytes_max": int(max(e["kernel_matrix_bytes"] for e in sub)),
            "encoded_feature_dimension_p_values": sorted({int(e["encoded_feature_dimension_p"]) for e in sub}),
            "spectral_rank_mean": float(np.mean([e["spectral_rank_retained"] for e in sub])),
            "spectral_rank_min": int(min(e["spectral_rank_retained"] for e in sub)),
            "spectral_rank_max": int(max(e["spectral_rank_retained"] for e in sub)),
            "basis_fit_seconds_mean": float(np.mean([e["basis_fit_seconds"] for e in sub])),
            "optimization_fit_seconds_mean": float(np.mean([e["optimization_fit_seconds"] for e in sub])),
            "inference_seconds_all_27_labels_mean": float(np.mean([e["inference_seconds_all_27_labels"] for e in sub])),
            "optimizer_iterations_mean": float(np.mean([e["optimizer_iterations"] for e in sub])),
            "all_optimizer_success": bool(all(e["optimizer_success"] for e in sub)),
            "l2_values": sorted({float(e["l2"]) for e in sub}),
        }
    return {
        "per_fold_model_entries": entries,
        "aggregate_by_candidate": by_cid,
        "notes": [
            "Kernel matrix is the training n_train x n_train raw PSD kernel before double centering; centered eigendecomposition uses fixed eigenvalue threshold 1e-8.",
            "linear-kernel controls use identical spectral centering, L2=0.015 and L-BFGS-B maxiter=300; kernel bases are fitted once per fold/policy and reused across matching models.",
            "Breslow objective is distinct from the accepted Efron K03 solver; no kernel hyperparameter sweep was performed.",
        ],
    }


def build_pair_weight_diagnostics_report(context: M16_2Context, keys: Sequence[tuple[int, int]], agg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    entries = []
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        bal = context.store.load_candidate(BALANCED_RANK, key, split_fp)
        comp = context.store.load_component_c(key, split_fp)
        if bal is None or comp is None:
            continue
        d = bal["diagnostics"]
        pw = d["pair_weight_diagnostics"]
        md = d["model_diagnostics"]
        uniform_md = comp.get("uniform_linear_ranking_diagnostics", {})
        entries.append({
            "fold": _fold_key_str(key),
            "balanced_rank_model": {
                "n_comparable_pairs": int(pw["n_comparable_pairs"]),
                "degree_distribution": pw["degree_distribution"],
                "pair_weight_distribution": {
                    "sum": pw["pair_weight_sum"], "min": pw["pair_weight_min"], "max": pw["pair_weight_max"],
                    "mean": pw["pair_weight_mean"], "median": pw["pair_weight_median"],
                    "quantiles": pw["pair_weight_quantiles"],
                },
                "effective_sample_size": pw["effective_sample_size"],
                "uniform_pair_ess": pw["uniform_pair_effective_sample_size"],
                "ess_fraction_of_uniform_pairs": pw["ess_fraction_of_uniform_pairs"],
                "patient_influence_concentration": pw["patient_influence_concentration"],
                "pair_type_contributions": pw["pair_type_contributions"],
                "convergence_diagnostics": {
                    "optimizer_success": md.get("optimizer_success"),
                    "iterations": md.get("iterations"),
                    "function_evaluations": md.get("function_evaluations"),
                    "objective_value": md.get("objective_value"),
                    "objective_gradient_norm_inf": md.get("objective_gradient_norm_inf"),
                    "l2": md.get("l2"),
                    "fit_seconds": d.get("fit_seconds"),
                    "inference_seconds_all_27_labels": d.get("inference_seconds_all_27_labels"),
                },
            },
            "uniform_linear_ranking_control": {
                "pair_weighting": "uniform 1/n_comparable_pairs",
                "n_comparable_pairs": int(pw["n_comparable_pairs"]),
                "effective_sample_size": float(pw["uniform_pair_effective_sample_size"]),
                "weight_per_pair": float(1.0 / pw["n_comparable_pairs"]),
                "convergence_diagnostics": uniform_md,
            },
        })
    summary: dict[str, Any] = {}
    if entries:
        ess = [e["balanced_rank_model"]["effective_sample_size"] for e in entries]
        frac = [e["balanced_rank_model"]["ess_fraction_of_uniform_pairs"] for e in entries]
        summary = {
            "evaluated_folds": len(entries),
            "mean_effective_sample_size": float(np.mean(ess)),
            "min_effective_sample_size": float(np.min(ess)),
            "max_effective_sample_size": float(np.max(ess)),
            "mean_ess_fraction_of_uniform_pairs": float(np.mean(frac)),
            "min_ess_fraction_of_uniform_pairs": float(np.min(frac)),
            "mean_top1_patient_weight_share": float(np.mean([e["balanced_rank_model"]["patient_influence_concentration"]["patient_weight_share_top1"] for e in entries])),
            "mean_top5_patient_weight_share": float(np.mean([e["balanced_rank_model"]["patient_influence_concentration"]["patient_weight_share_top5"] for e in entries])),
            "mean_patient_weight_gini_nonzero": float(np.mean([e["balanced_rank_model"]["patient_influence_concentration"]["patient_weight_gini_nonzero"] for e in entries])),
            "mean_event_event_weight_fraction": float(np.mean([e["balanced_rank_model"]["pair_type_contributions"]["event_event_weight_fraction"] for e in entries])),
            "mean_event_censor_weight_fraction": float(np.mean([e["balanced_rank_model"]["pair_type_contributions"]["event_censor_weight_fraction"] for e in entries])),
            "all_balanced_rank_converged": bool(all(e["balanced_rank_model"]["convergence_diagnostics"]["optimizer_success"] for e in entries)),
        }
    out = {
        "schema_version": "m16-2-pair-weight-diagnostics-v1",
        "pair_weight_formula": "weight_ij = 1/sqrt(degree_i*degree_j), normalized to sum one; no additional exponents or scheme search",
        "degree_definition": "number of official comparable training pairs involving patient i as earlier event or later survivor",
        "per_fold_diagnostics": entries,
        "summary": summary,
        "aggregate_only_no_patient_identifiers": True,
    }
    if agg is not None and BALANCED_RANK in agg.get("aggregates", {}) and CTRL_RANK_STD in agg.get("aggregates", {}):
        out["balanced_vs_uniform_control_performance"] = {
            "balanced_clean_primary_c_index": agg["aggregates"][BALANCED_RANK]["clean_primary_c_index"],
            "uniform_control_clean_primary_c_index": agg["aggregates"][CTRL_RANK_STD]["clean_primary_c_index"],
            "delta_balanced_minus_uniform_control_clean": agg["aggregates"][BALANCED_RANK]["delta_vs_matched_control_clean"],
            "balanced_delta_vs_k03_clean": agg["aggregates"][BALANCED_RANK]["delta_vs_k03_clean"],
            "uniform_control_delta_vs_k03_clean": agg["aggregates"][CTRL_RANK_STD]["delta_vs_k03_clean"],
        }
    return out


def build_multiview_diagnostics_report(context: M16_2Context, keys: Sequence[tuple[int, int]]) -> dict[str, Any]:
    view_ids = [str(v["view_id"]) for v in MULTIVIEW_VIEWS]
    weights = {str(v["view_id"]): float(v["weight"]) for v in MULTIVIEW_VIEWS}
    fold_view_scores: list[dict[str, Any]] = []
    invariance_entries = []
    fingerprint_entries = []
    shift_values: dict[str, list[dict[str, float | None]]] = {vid: [] for vid in view_ids if vid != "clean"}
    pairwise_metrics: dict[str, list[dict[str, Any]]] = {}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        p = context.store.load_candidate(MULTIVIEW_K03, key, split_fp)
        ref = context.store.load_candidate(REFERENCE_ID, key, split_fp)
        if p is None or ref is None:
            continue
        d = p["diagnostics"]
        md = d["multiview_diagnostics"]
        views = {vid: np.asarray(d["view_clean_predictions"][vid], dtype=float) for vid in view_ids}
        mv_clean = np.asarray(p["clean_predictions"], dtype=float)
        ref_clean = np.asarray(ref["clean_predictions"], dtype=float)
        view_scores = {}
        for vid in view_ids:
            view_scores[vid] = float(score_fold_preds(context, key, views[vid], f"MV:{vid}")["c_index"])
        view_scores["multiview"] = float(score_fold_preds(context, key, mv_clean, "MV:multiview")["c_index"])
        view_scores["reference_k03_clean"] = float(score_fold_preds(context, key, ref_clean, "MV:ref")["c_index"])
        fold_view_scores.append({
            "fold": _fold_key_str(key), "view_clean_primary_c_index": view_scores,
        })
        for vid in view_ids:
            if vid == "clean":
                continue
            diff = views[vid] - views["clean"]
            shift_values[vid].append({
                "mean_abs_diff": float(np.mean(np.abs(diff))),
                "max_abs_diff": float(np.max(np.abs(diff))),
                "mean_signed_diff": float(np.mean(diff)),
                "pearson_corr_vs_clean_view": float(np.corrcoef(views[vid], views["clean"])[0, 1]) if np.std(views[vid]) > 0 and np.std(views["clean"]) > 0 else None,
                "spearman_corr_vs_clean_view": float(spearmanr(views[vid], views["clean"]).statistic) if np.std(views[vid]) > 0 and np.std(views["clean"]) > 0 else None,
            })
        val_ids = list(context.fold_index[key]["val_ids"])
        event = np.asarray([context.targets_lookup[pid][0] for pid in val_ids], dtype=int)
        time_arr = np.asarray([context.targets_lookup[pid][1] for pid in val_ids], dtype=float)
        for i, a in enumerate(view_ids):
            for b in view_ids[i + 1:]:
                pm = pair_complementarity_metrics(candidate=views[a], reference=views[b], event=event, time=time_arr)
                pairwise_metrics.setdefault(f"{a}__vs__{b}", []).append(pm)
        inv = md.get("unused_modality_invariance_checks", {})
        max_inv = 0.0
        count_inv = 0
        for label, mapping in inv.items():
            for vid, rec in mapping.items():
                count_inv += 1
                max_inv = max(max_inv, float(rec["max_abs_diff_vs_no_omission_view"]))
                invariance_entries.append({"fold": _fold_key_str(key), "label": label, "view": vid, "exact_equal": bool(rec["exact_equal"]), "max_abs_diff": float(rec["max_abs_diff_vs_no_omission_view"])})
        fingerprint_entries.append({
            "fold": _fold_key_str(key),
            "before": md["model_fingerprint_before"],
            "after": md["model_fingerprint_after"],
            "identical": bool(md["model_fingerprint_unchanged"]),
            "retraining_during_views": bool(md.get("retraining_during_views", False)),
            "component_fit_seconds": md.get("component_fit_seconds"),
            "multiview_inference_seconds": md.get("multiview_inference_seconds"),
            "built_new_transfer_frames_count": md.get("built_new_transfer_frames_count"),
            "already_empty_view_uses_base_frame_count": md.get("already_empty_view_uses_base_frame_count"),
        })
    agg_view_scores = {}
    for k in ["reference_k03_clean", "multiview"] + view_ids:
        vals = [f["view_clean_primary_c_index"][k] for f in fold_view_scores if k in f["view_clean_primary_c_index"]]
        if vals:
            agg_view_scores[k] = {
                "mean_c_index": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(np.min(vals)), "max": float(np.max(vals)), "n_folds": len(vals),
            }
    if "multiview" in agg_view_scores and "reference_k03_clean" in agg_view_scores:
        agg_view_scores["multiview"]["delta_vs_reference_k03_clean"] = float(agg_view_scores["multiview"]["mean_c_index"] - agg_view_scores["reference_k03_clean"]["mean_c_index"])
    shifts_summary = {}
    for vid, recs in shift_values.items():
        if not recs:
            continue
        shifts_summary[vid] = {
            "mean_abs_diff_mean": float(np.mean([r["mean_abs_diff"] for r in recs])),
            "mean_abs_diff_max": float(np.max([r["mean_abs_diff"] for r in recs])),
            "max_abs_diff_max": float(np.max([r["max_abs_diff"] for r in recs])),
            "mean_signed_diff_mean": float(np.mean([r["mean_signed_diff"] for r in recs])),
            "pearson_corr_vs_clean_view_mean": float(np.mean([r["pearson_corr_vs_clean_view"] for r in recs if r["pearson_corr_vs_clean_view"] is not None])) if any(r["pearson_corr_vs_clean_view"] is not None for r in recs) else None,
            "spearman_corr_vs_clean_view_mean": float(np.mean([r["spearman_corr_vs_clean_view"] for r in recs if r["spearman_corr_vs_clean_view"] is not None])) if any(r["spearman_corr_vs_clean_view"] is not None for r in recs) else None,
        }
    pairwise_summary = {}
    for pair, recs in pairwise_metrics.items():
        pairwise_summary[pair] = {
            "mean_candidate_concordance_on_disagreement_pairs": float(np.mean([r["candidate_concordance_on_ranking_disagreement_pairs"] for r in recs if r["candidate_concordance_on_ranking_disagreement_pairs"] is not None])) if any(r["candidate_concordance_on_ranking_disagreement_pairs"] is not None for r in recs) else None,
            "mean_reference_concordance_on_disagreement_pairs": float(np.mean([r["reference_concordance_on_ranking_disagreement_pairs"] for r in recs if r["reference_concordance_on_ranking_disagreement_pairs"] is not None])) if any(r["reference_concordance_on_ranking_disagreement_pairs"] is not None for r in recs) else None,
            "mean_net_concordance_change_equivalent_pairs": float(np.mean([r["net_concordance_change_equivalent_pairs"] for r in recs])),
            "mean_disagreement_fraction": float(np.mean([r["pair_ranking_disagreement_fraction"] for r in recs])),
        }
    return {
        "schema_version": "m16-2-multiview-diagnostics-v1",
        "view_definitions": [dict(v) for v in MULTIVIEW_VIEWS],
        "fixed_view_weights": weights,
        "fixed_weight_sum": float(sum(weights.values())),
        "primary_clean_performance_by_view": agg_view_scores,
        "per_fold_view_c_index": fold_view_scores,
        "prediction_shift_vs_clean_view": shifts_summary,
        "pairwise_view_complementarity": pairwise_summary,
        "unused_modality_invariance": {
            "checks": invariance_entries,
            "n_checks": len(invariance_entries),
            "all_exact_equal": bool(all(e["exact_equal"] for e in invariance_entries)) if invariance_entries else True,
            "max_abs_diff": float(max([e["max_abs_diff"] for e in invariance_entries], default=0.0)),
        },
        "model_fingerprint_checks": {
            "per_fold": fingerprint_entries,
            "all_identical_before_after": bool(all(e["identical"] for e in fingerprint_entries)) if fingerprint_entries else True,
            "retraining_occurred": bool(any(e["retraining_during_views"] for e in fingerprint_entries)),
        },
        "aggregate_only_no_patient_identifiers": True,
    }


# ---------------------------------------------------------------------------
# Complementarity, pseudo-domain diagnostics, robustness
# ---------------------------------------------------------------------------

def _empty_pair_aggregate() -> dict[str, Any]:
    return {
        "total_comparable_pairs": 0,
        "recovered_equivalent_pairs_sum": 0.0,
        "lost_equivalent_pairs_sum": 0.0,
        "net_concordance_change_equivalent_pairs": 0.0,
        "pair_ranking_disagreement_count": 0,
        "pair_ranking_disagreement_fraction": 0.0,
        "candidate_concordance_on_disagreement_pairs": None,
        "reference_concordance_on_disagreement_pairs": None,
        "spearman_corr_mean": None,
        "kendall_tau_b_mean": None,
        "n_folds": 0,
    }


def _aggregate_pair_records(recs: Sequence[dict[str, Any]], rank_recs: Sequence[tuple[float | None, float | None]]) -> dict[str, Any]:
    total_pairs = sum(int(r["total_comparable_pairs"]) for r in recs)
    recovered = sum(float(r["concordant_pairs_recovered_equivalent"]) for r in recs)
    lost = sum(float(r["concordant_pairs_lost_equivalent"]) for r in recs)
    disagree = sum(int(r["pair_ranking_disagreement_count"]) for r in recs)
    cw = 0.0
    rw = 0.0
    for r in recs:
        dc = int(r["pair_ranking_disagreement_count"])
        if dc > 0 and r["candidate_concordance_on_ranking_disagreement_pairs"] is not None:
            cw += float(r["candidate_concordance_on_ranking_disagreement_pairs"]) * dc
            rw += float(r["reference_concordance_on_ranking_disagreement_pairs"]) * dc
    sp = [x[0] for x in rank_recs if x[0] is not None]
    kt = [x[1] for x in rank_recs if x[1] is not None]
    return {
        "total_comparable_pairs": int(total_pairs),
        "recovered_equivalent_pairs_sum": float(recovered),
        "lost_equivalent_pairs_sum": float(lost),
        "net_concordance_change_equivalent_pairs": float(recovered - lost),
        "pair_ranking_disagreement_count": int(disagree),
        "pair_ranking_disagreement_fraction": float(disagree / total_pairs) if total_pairs else None,
        "candidate_concordance_on_disagreement_pairs": float(cw / disagree) if disagree else None,
        "reference_concordance_on_disagreement_pairs": float(rw / disagree) if disagree else None,
        "spearman_corr_mean": float(np.mean(sp)) if sp else None,
        "kendall_tau_b_mean": float(np.mean(kt)) if kt else None,
        "n_folds": len(recs),
    }


def build_complementarity_report(context: M16_2Context, keys: Sequence[tuple[int, int]], panel_ids: Sequence[str], stage_label: str) -> dict[str, Any]:
    panel_ids = [str(c) for c in panel_ids]
    per_pair_recs: dict[str, list[dict[str, Any]]] = {}
    rank_recs: dict[str, list[tuple[float | None, float | None]]] = {}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        payloads = {cid: context.store.load_candidate(cid, key, split_fp) for cid in panel_ids}
        if any(v is None for v in payloads.values()):
            raise M16_2CheckpointError(f"Missing candidate for complementarity: {key}")
        preds = {cid: np.asarray(payloads[cid]["clean_predictions"], dtype=float) for cid in panel_ids}
        ref = preds[REFERENCE_ID]
        val_ids = list(context.fold_index[key]["val_ids"])
        event = np.asarray([context.targets_lookup[p][0] for p in val_ids], dtype=int)
        time_arr = np.asarray([context.targets_lookup[p][1] for p in val_ids], dtype=float)
        for cid in panel_ids:
            if cid == REFERENCE_ID:
                continue
            pm = pair_complementarity_metrics(candidate=preds[cid], reference=ref, event=event, time=time_arr)
            per_pair_recs.setdefault(cid, []).append(pm)
            sp = float(spearmanr(preds[cid], ref).statistic) if np.std(preds[cid]) > 0 and np.std(ref) > 0 else None
            kt = float(kendalltau(preds[cid], ref, variant="b").statistic) if np.std(preds[cid]) > 0 and np.std(ref) > 0 else None
            rank_recs.setdefault(cid, []).append((sp, kt))
    vs_ref = {}
    for cid in panel_ids:
        if cid == REFERENCE_ID:
            continue
        vs_ref[cid] = _aggregate_pair_records(per_pair_recs[cid], rank_recs[cid])
    # Pairwise rank correlations among panel rows (mean over folds).
    corr_matrix: dict[str, Any] = {}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        preds = {cid: np.asarray(context.store.load_candidate(cid, key, split_fp)["clean_predictions"], dtype=float) for cid in panel_ids}
        for i, a in enumerate(panel_ids):
            for b in panel_ids[i + 1:]:
                sp = float(spearmanr(preds[a], preds[b]).statistic) if np.std(preds[a]) > 0 and np.std(preds[b]) > 0 else None
                kt = float(kendalltau(preds[a], preds[b], variant="b").statistic) if np.std(preds[a]) > 0 and np.std(preds[b]) > 0 else None
                corr_matrix.setdefault(f"{a}__vs__{b}", {"spearman": [], "kendall_tau_b": []})
                if sp is not None:
                    corr_matrix[f"{a}__vs__{b}"]["spearman"].append(sp)
                if kt is not None:
                    corr_matrix[f"{a}__vs__{b}"]["kendall_tau_b"].append(kt)
    corr_summary = {
        pair: {
            "mean_spearman": float(np.mean(v["spearman"])) if v["spearman"] else None,
            "mean_kendall_tau_b": float(np.mean(v["kendall_tau_b"])) if v["kendall_tau_b"] else None,
            "n_folds": len(v["spearman"]),
        }
        for pair, v in corr_matrix.items()
    }
    return {
        "stage": stage_label,
        "status": "COMPLETE",
        "vs_reference_k03": vs_ref,
        "pairwise_rank_correlations": corr_summary,
        "aggregate_only_no_patient_identifiers": True,
    }


def build_pseudo_domain_diagnostics(
    context: M16_2Context,
    keys: Sequence[tuple[int, int]],
    panel_ids: Sequence[str],
) -> dict[str, Any]:
    root = context.repo_root
    cfg_path = root / "configs/m8c_clinical_domain_generalization.json"
    m8c_cfg = load_json(cfg_path)
    if sha256_file(cfg_path) != context.config["integrity_requirements"]["m8c_config_sha256"]:
        raise M16_2IntegrityError("M8C pseudo-domain config hash mismatch")
    if context.pseudo_records is None or context.pseudo_masks is None:
        records, masks, missing = build_clinical_pseudo_domains(
            dev_sources=context.dev_sources, config=m8c_cfg
        )
        context.pseudo_records = records
        context.pseudo_masks = masks
        context.pseudo_missing = missing
    records = context.pseudo_records
    masks = context.pseudo_masks
    dev_ids = context.dev_ids
    id_index = {pid: i for i, pid in enumerate(dev_ids)}
    repeats = sorted({int(k[0]) for k in keys})
    per_candidate: dict[str, Any] = {}
    domain_meta = [
        {
            "domain": r["domain"], "axis": r["axis"], "axis_id": r.get("axis_id"),
            "adequacy_status": r["adequacy_status"], "n_patients": int(r["n_patients"]),
            "events": int(r["events"]), "censored": int(r["censored"]),
            "comparable_pairs": int(r["comparable_pairs"]), "rule": r["rule"],
        }
        for r in records
    ]
    eligible = [r["domain"] for r in records if r["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic"]
    inadequate = [r["domain"] for r in records if r["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"]
    event_all = np.asarray([context.targets_lookup[p][0] for p in dev_ids], dtype=int)
    time_all = np.asarray([context.targets_lookup[p][1] for p in dev_ids], dtype=float)
    # Assemble per-repeat OOF prediction vectors per candidate.
    repeat_preds: dict[int, dict[str, np.ndarray]] = {}
    for seed in repeats:
        seed_keys = [k for k in keys if k[0] == seed]
        if not seed_keys:
            continue
        pred_map: dict[str, np.ndarray] = {}
        for cid in panel_ids:
            arr = np.full(len(dev_ids), np.nan, dtype=float)
            for key in seed_keys:
                payload = _load_candidate_payload(context, cid, key)
                val_ids = list(context.fold_index[key]["val_ids"])
                preds = np.asarray(payload["clean_predictions"], dtype=float)
                for pid, val in zip(val_ids, preds):
                    arr[id_index[pid]] = float(val)
            if bool(np.isnan(arr).any()):
                raise M16_2IntegrityError(f"Pseudo-domain OOF vector incomplete: {cid}:{seed}")
            pred_map[cid] = arr
        repeat_preds[seed] = pred_map
    for cid in panel_ids:
        domain_cindex: dict[str, dict[str, Any]] = {}
        deltas_by_domain: dict[str, list[float]] = {d: [] for d in eligible}
        for dom in eligible:
            mask = np.asarray(masks[dom], dtype=bool)
            ev_d = event_all[mask]; tm_d = time_all[mask]
            k03_c = []
            cand_c = []
            for seed in sorted(repeat_preds):
                ref_vec = repeat_preds[seed][REFERENCE_ID][mask]
                cand_vec = repeat_preds[seed][cid][mask]
                try:
                    ref_score = within_study_concordance(tm_d, ref_vec, ev_d, minimum_event_time=99.0)
                    cand_score = within_study_concordance(tm_d, cand_vec, ev_d, minimum_event_time=99.0)
                except Exception:
                    continue
                k03_c.append(float(ref_score.c_index))
                cand_c.append(float(cand_score.c_index))
                deltas_by_domain[dom].append(float(cand_score.c_index - ref_score.c_index))
            if k03_c and cand_c:
                domain_cindex[dom] = {
                    "reference_k03_c_index_mean": float(np.mean(k03_c)),
                    "candidate_c_index_mean": float(np.mean(cand_c)),
                    "delta_vs_k03_mean": float(np.mean([c - k for c, k in zip(cand_c, k03_c)])),
                }
        all_deltas = [x for vals in deltas_by_domain.values() for x in vals]
        per_candidate[cid] = {
            "eligible_domain_c_index": domain_cindex,
            "mean_delta_vs_k03_across_eligible_domains_and_repeats": float(np.mean(all_deltas)) if all_deltas else None,
            "n_domain_repeat_evaluations": len(all_deltas),
            "domains_improved_count": int(sum(1 for d in eligible if domain_cindex.get(d, {}).get("delta_vs_k03_mean", 0.0) > 0.0)),
            "domains_evaluated": len(domain_cindex),
        }
    return {
        "schema_version": "m16-2-pseudo-domain-diagnostics-v1",
        "source": "accepted M8C predeclared outcome-independent clinical pseudo-domain definitions/masks on frozen 974 development partition",
        "adequacy_rule": m8c_cfg["clinical_pseudo_domains"]["adequacy_rule"],
        "domains": domain_meta,
        "eligible_domains": eligible,
        "inadequate_domains_descriptive_only": inadequate,
        "repeats_evaluated": sorted(repeat_preds),
        "candidates": per_candidate,
        "limitations": [
            "Clinical pseudo-domains are descriptive registry proxies and may not represent hidden clinical trial populations.",
            "Adequacy uses registry development outcomes only for support counting; inadequate domains are reported explicitly and not quantitatively interpreted.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }


def build_robustness_report(
    context: M16_2Context,
    keys: Sequence[tuple[int, int]],
    agg: Mapping[str, Any],
    panel_ids: Sequence[str],
    stage_label: str,
) -> dict[str, Any]:
    panel_ids = [str(c) for c in panel_ids]
    ref = agg["reference"]
    return {
        "stage": stage_label,
        "status": "COMPLETE",
        "n_folds": len(keys),
        "scenario_contract": {
            "frozen_robustness_scenarios": list(FROZEN_ROBUSTNESS),
            "feature_block_dropout_scenarios": list(FEATURE_BLOCK_STRESSES),
            "schedule_scenarios": list(SCHEDULE_STRESSES),
            "all_robustness_scenarios": list(ALL_ROBUSTNESS_SCENARIOS),
            "all_scenarios": list(ALL_SCENARIOS),
            "outcomes_unchanged": True,
            "clean_fitted_states_reused_for_validation_stress": True,
            "no_retraining_during_validation_stress_evaluation": True,
            "no_fabricated_observations": True,
        },
        "reference_k03_clean_primary": ref["clean_primary_c_index"],
        "reference_k03_scenario_primaries": ref["scenario_primaries"],
        "candidate_results": {
            cid: {
                "candidate_id": cid,
                "role": agg["aggregates"][cid].get("role"),
                "matched_control": agg["aggregates"][cid].get("matched_control"),
                "clean_primary_c_index": agg["aggregates"][cid]["clean_primary_c_index"],
                "delta_vs_k03_clean": agg["aggregates"][cid]["delta_vs_k03_clean"],
                "scenario_primaries": agg["aggregates"][cid]["scenario_primaries"],
                "scenario_deltas_vs_k03": agg["aggregates"][cid]["scenario_deltas_vs_k03"],
                "scenario_deltas_vs_matched_control": agg["aggregates"][cid].get("scenario_deltas_vs_matched_control"),
                "worst_robustness_scenario": agg["aggregates"][cid]["worst_robustness_scenario"],
                "worst_robustness_delta_vs_k03": agg["aggregates"][cid]["worst_robustness_delta_vs_k03"],
                "mean_robustness_delta_vs_k03": agg["aggregates"][cid]["mean_robustness_delta_vs_k03"],
                "worst_frozen_scenario": agg["aggregates"][cid]["worst_frozen_scenario"],
                "worst_frozen_delta_vs_k03": agg["aggregates"][cid]["worst_frozen_delta_vs_k03"],
                "mean_frozen_delta_vs_k03": agg["aggregates"][cid]["mean_frozen_delta_vs_k03"],
                "worst_feature_block_dropout_scenario": agg["aggregates"][cid]["worst_feature_block_dropout_scenario"],
                "worst_feature_block_dropout_delta_vs_k03": agg["aggregates"][cid]["worst_feature_block_dropout_delta_vs_k03"],
                "mean_feature_block_dropout_delta_vs_k03": agg["aggregates"][cid]["mean_feature_block_dropout_delta_vs_k03"],
                "worst_schedule_scenario": agg["aggregates"][cid]["worst_schedule_scenario"],
                "worst_schedule_delta_vs_k03": agg["aggregates"][cid]["worst_schedule_delta_vs_k03"],
                "mean_schedule_delta_vs_k03": agg["aggregates"][cid]["mean_schedule_delta_vs_k03"],
                "matched_control_deltas": {
                    k: v for k, v in agg["aggregates"][cid].items() if "matched_control" in k and isinstance(v, (int, float, str))
                },
            }
            for cid in panel_ids if cid != REFERENCE_ID and cid in agg["aggregates"]
        },
        "aggregate_only_no_patient_identifiers": True,
    }


# ---------------------------------------------------------------------------
# Stage A methodology audit and report builders
# ---------------------------------------------------------------------------

def build_public_notebook_methodology_audit(context: M16_2Context) -> dict[str, Any]:
    config = context.config
    return {
        "schema_version": "m16-2-public-notebook-methodology-audit-v1",
        "milestone": M16_2_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M16_2_STARTING_CHECKPOINT,
        "public_notebook_provenance": {
            "filename": PUBLIC_NOTEBOOK_FILENAME,
            "reported_sha256": PUBLIC_NOTEBOOK_SHA256,
            "available_locally_for_execution_or_audit": False,
            "execution_status": "NOT_EXECUTED",
            "source_method_specifications": "Self-contained method specifications in the Owner/Architect M16.2 prompt were used; third-party notebook code was not executed or copied.",
            "reported_public_leaderboard_score": "contextual_only_not_used_for_candidate_selection_tuning_weights_or_claims",
            "leaderboard_score_never_drives_candidate_selection_or_weights": True,
        },
        "relevance_and_novelty_audit": [
            {
                "hypothesis": "Nonlinear kernel Cox and pairwise survival ranking",
                "source_technique": "Positive-semidefinite polynomial kernel L(x,z)+0.3*L(x,z)^2 on standardized feature vectors with spectral RKHS representation and regularized survival objectives.",
                "previously_tested_methods_and_evidence": [
                    "M6/M7/K03 used regularized linear Cox/pairwise ranking and tree-based AFT/Cox on tabular features; no PSD kernel spectral survival model with training-only kernel centering was tested.",
                    "M13 tested nonlinear multi-horizon IPCW/PWE XGBoost and pseudo-RMST XGBoost; M8A/M9/M14B/M16.1 tested foundation/auxiliary/empirical Bayes/transfer-linear branches; no polynomial-kernel spectral Cox or pairwise ranking was tested.",
                ],
                "genuine_differences": [
                    "Explicit PSD kernel feature space with training-only double centering, deterministic eigendecomposition/eigenvalue threshold and RKHS-consistent L2 penalty.",
                    "Matched linear-kernel controls with identical centering, preprocessing, loss normalization, L2=0.015 and L-BFGS-B budget isolate nonlinearity from rank-Gaussian preprocessing.",
                    "Breslow partial likelihood objective is explicitly documented and kept distinct from accepted Efron K03 solver; no Breslow/Efron conflation.",
                ],
                "implemented_candidates": [KERNEL_COX, KERNEL_RANK, CTRL_COX_STD, CTRL_COX_GAUSS, CTRL_RANK_GAUSS],
                "rejected_mechanisms": ["No RBF/additive kernel sweep; no kernel/gamma/degree hyperparameter search; no alternate feature-space search."],
            },
            {
                "hypothesis": "Training-only rank-Gaussian feature transformation",
                "source_technique": "Empirical midrank/inverse standard-normal transform on supported continuous encoded features with training-only references and subsequent training-only scaling.",
                "previously_tested_methods_and_evidence": [
                    "Accepted M5/M6/M7/M15/M16.1 stage used fold-local clinical_value_focused imputation/encoding/scaling but never rank-Gaussianized continuous encoded features.",
                    "M12B investigated augmentation/synthetic distributions and masked representation, not deterministic rank-Gaussian preprocessing with matched linear controls.",
                ],
                "genuine_differences": [
                    "Only accepted encoded features whose kind is numeric and have >10 distinct values in the current outer-training partition are transformed; binary/ordinal/categorical semantics are preserved unchanged.",
                    "Distribution references are sorted training-reference values only; no validation-cohort ranks; probabilities are bounded at 1e-6 and 1-1e-6; unseen values use deterministic searchsorted midrank clipping; subsequent scaling uses training-only mean/std.",
                    "Matched standard-preprocessed linear and Gaussian-preprocessed linear controls separate preprocessing benefit from nonlinear kernel effects.",
                ],
                "implemented_candidates": [CTRL_COX_STD, CTRL_COX_GAUSS, CTRL_RANK_STD, CTRL_RANK_GAUSS, KERNEL_COX, KERNEL_RANK],
                "rejected_mechanisms": ["No validation/test rank reference; no rank transform of binary/ordinal/categorical columns; no adaptive quantile search."],
            },
            {
                "hypothesis": "Comparable-pair degree balancing and opponent-weighted Cox",
                "source_technique": "Pair weights 1/sqrt(degree_i*degree_j) normalized sum one for pairwise ranking; event weights proportional to number of comparable later-surviving opponents applied only to Breslow event contributions.",
                "previously_tested_methods_and_evidence": [
                    "Accepted K03/M15/M16.1 pairwise ranking used uniform official comparable pairs; M13 timing-weight study perturbed patient-keyed times and M8C3 weighted pairs by horizon gap, not comparable-pair degree balancing.",
                    "Prior Cox models used uniform event contributions; no opponent-degree event weighting was tested.",
                ],
                "genuine_differences": [
                    "Balanced rank extends accepted K03 linear transfer-ranking component while preserving feature space, standard preprocessing, loss, L2=1.0 and optimizer; no weighting exponent search.",
                    "Opponent-weighted Cox uses Breslow event weight normalization sum one to preserve uniform objective parity under constant weights; applies weights to event contributions, not risk-set membership; matched to standard-preprocessed linear Cox control.",
                ],
                "implemented_candidates": [BALANCED_RANK, OPPONENT_COX],
                "rejected_mechanisms": ["No additional weighting exponents or balancing schemes; no event-weight-derived clinical claim; no early-event overemphasis interpretation beyond statistical objective."],
            },
            {
                "hypothesis": "Multi-view deterministic modality omission inference",
                "source_technique": "Five deterministic inference views of clean-fitted K03 models with fixed weights: clean 0.50, omit VS 0.20, omit ECG 0.10, omit QS1 0.10, omit QS2 0.10.",
                "previously_tested_methods_and_evidence": [
                    "M7/M9 stresses omitted modalities as robustness perturbations but did not aggregate fixed five-view predictions from unchanged fitted K03 states.",
                    "M8C4 schedule stresses and M12B augmentation required rebuilding/perturbing features; M16.2 multiview is an inference-time hypothesis, not training augmentation.",
                ],
                "genuine_differences": [
                    "Same clean-fitted K03 component models, preprocessors, training-reference ECDF distributions and equal one-third aggregation reused across all views; no refit or validation renormalization.",
                    "View features are rebuilt from authoritative M5 factory after deterministic table emptying only; ECOG omission excluded from primary panel; stress transformation applied before five views; coincident views reused.",
                    "Unused-modality identity, state-fingerprint invariance, prediction shifts and view complementarity are explicitly audited.",
                ],
                "implemented_candidates": [MULTIVIEW_K03],
                "rejected_mechanisms": ["No ECOG omission view; no learned view weights; no validation-cohort rerank/renormalization; no modality imputation or record movement; no retraining during view inference."],
            },
            {
                "hypothesis": "Nelson-Aalen martingale-residual regression",
                "source_technique": "Training-only marginal Nelson-Aalen cumulative hazard H(t) summed over event times u<=t of d(u)/Y(u); target_i=event_i-H(time_i) on elapsed Day-99-landmark time; regularized XGBoost squared-error regression on compact clinical/ECOG features.",
                "previously_tested_methods_and_evidence": [
                    "M13 used jackknife KM pseudo-RMST730 XGBoost regression; M6/M7/K02/K03 used AFT/Cox tree objectives; no Nelson-Aalen martingale residual target regression was tested.",
                    "M16/M16.1 tested empirical Bayes longitudinal inversion; independent/joint branches closed after negative survival screening.",
                ],
                "genuine_differences": [
                    "Martingale residual target uses event indicator minus training-only marginal cumulative hazard at individual landmark-relative time; no validation residual targets computed; fixed strongly regularized shallow XGBoost budget and seed locked before evaluation.",
                    "Explicitly documented as an experimental prognostic surrogate, not a calibrated survival probability.",
                ],
                "implemented_candidates": [MARTINGALE_XGB],
                "rejected_mechanisms": ["No validation residual fitting/calibration/selection; no early stopping; no target/hyperparameter/seed sweep; no calibrated-probability claim."],
            },
        ],
        "rejected_leaderboard_or_unsafe_mechanisms": {
            "public_leaderboard_score_or_rank_used_as_label_or_oracle": False,
            "public_leaderboard_probing": False,
            "leaderboard_derived_weight_or_threshold_optimization": False,
            "test_or_hidden_pseudo_labeling": False,
            "validation_or_test_inference_time_fitting": False,
            "confirmation_partition_access_or_rescoring": False,
            "masked_code_identity_inference_or_unsupported_clinical_interpretation": False,
            "notebook_execution_or_copying": False,
        },
        "temporal_and_validation_corrections_required": [
            "All survival landmarks use PROGRESSDAY >99 and elapsed time from Day-99 landmark = PROGRESSDAY - 99; no feature is retimed, moved or fabricated.",
            "All preprocessing (support filtering, imputation, categorical encoding, scaling, rank-Gaussian references) is fitted only on current outer-training rows; validation/stress features use clean-fitted state.",
            "All model normalization ECDF references are fitted only on real outer-training predictions; no validation rank/ECDF normalization.",
            "Validation-stress inference reuses clean-fitted model/preprocessing states; no retraining; S03 input ablation applied to clean encoded validation matrix.",
            "Matched methodological controls and matched-control comparisons are diagnostic only and never independent promotion candidates; stage routes compare promotion candidates to K03 only.",
            "Paired patient-level stratified bootstrap B=2000 seed=3201 fixed OOF common weights; accumulated development selection uncertainty disclosed; results exploratory only.",
        ],
        "masked_competition_variable_policy": {
            "unsupported_masked_code_interpretation_rejected": True,
            "no_mapping_of_masked_METALOC_RECSTATUS_PriorMED_MedDRA_ATC_codes": True,
            "no_clinical_or_causal_claims_from_masked_codes": True,
        },
        "reference_reconstruction": dict(context.reference_metrics),
        "locked_panel": [
            {
                "candidate_id": row["candidate_id"], "role": row["role"],
                "matched_control": row.get("matched_control"), "family": row.get("family"),
            }
            for row in config["candidate_panel"]
        ],
        "status": "COMPLETE_LOCKED_BEFORE_SURVIVAL_EVALUATION",
        "aggregate_only_no_patient_identifiers": True,
    }



def build_markdown_report(
    *,
    context: M16_2Context,
    methodology: Mapping[str, Any],
    verification: Mapping[str, Any],
    diagnostics_kernel: Mapping[str, Any],
    diagnostics_pair: Mapping[str, Any],
    diagnostics_mv: Mapping[str, Any],
    screening: Mapping[str, Any],
    cv_results: Mapping[str, Any],
    paired: Mapping[str, Any],
    robustness: Mapping[str, Any],
    complementarity: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# M16.2 — Nonlinear Kernel Survival Learning and Multi-View Inference")
    lines.append("")
    lines.append("## Status")
    lines.append("")
    lines.append(f"**{runtime['status']}**")
    lines.append("")
    lines.append(f"- Stop condition: `{runtime['stop_condition']}`")
    lines.append("- Starting checkpoint: `a1af8ebd5e17903ec195cf71aa3292eaba823b9d`")
    lines.append(f"- Config: `configs/m16_2_kernel_multiview_survival.json` SHA-256 `{context.config_sha}`")
    lines.append("- Scope: CPU-only, frozen 974-patient development partition only; no confirmation/hidden-test access, external acquisition, GPU, new dependencies, notebook generation/execution, submission, full-data refit, parameter/weight/kernel/feature search, panel expansion or automatic promotion.")
    lines.append("- M16.1 negative survival screening accepted; joint and independent empirical Bayes branches remain closed; M17A external asset qualification deferred; K03/K04.1a remain immutable reference deployment solutions.")
    lines.append("- Public notebook methodology was reviewed from the superseded prompt's method specifications; the third-party notebook was unavailable locally and was never executed. Its reported leaderboard score was contextual only and never drove selection or weights.")
    lines.append("")
    lines.append("## Stage A — Novelty, provenance and reference reconstruction")
    lines.append("")
    lines.append(f"- Public notebook: `{methodology['public_notebook_provenance']['filename']}` reported SHA-256 `{methodology['public_notebook_provenance']['reported_sha256']}`; not executed.")
    lines.append("- Five genuinely distinct hypotheses evaluated: nonlinear polynomial kernel Cox/ranking, training-only rank-Gaussian preprocessing, degree-balanced pairwise ranking and opponent-weighted Cox, deterministic five-view K03 inference, and Nelson-Aalen martingale-residual XGBoost.")
    lines.append("- Rejected leaderboard-dependent and unsafe mechanisms explicitly recorded: no public leaderboard probing/oracle/weight optimization, no pseudo-labeling, no test fitting, no masked-code identity inference.")
    lines.append("- Accepted K03 reference reconstructed exactly from 45 checksum-verified M7 component checkpoints and 15 accepted schedule caches:")
    rm = context.reference_metrics
    lines.append(f"  - full 15-fold clean `{rm['reconstructed_clean_primary']:.12f}` (expected 0.649927529242), repeat-2027 `{rm['reconstructed_repeat_means']['2027']:.12f}` (expected 0.656512461210), worst frozen `{rm['reconstructed_worst_frozen_scenario']}` `{rm['reconstructed_worst_frozen_primary']:.12f}`, mean frozen `{rm['reconstructed_mean_frozen_primary']:.12f}`, worst schedule `{rm['reconstructed_worst_schedule_scenario']}` `{rm['reconstructed_worst_schedule_primary']:.12f}`, mean schedule `{rm['reconstructed_mean_schedule_primary']:.12f}`.")
    lines.append("")
    lines.append("## Mandatory numerical, gradient, isolation and multi-view verification")
    lines.append("")
    lines.append(f"- All checks passed: **{verification['all_checks_passed']}** (synthetic only, runtime {verification['verification_runtime_seconds']:.3f} s).")
    for k, v in verification["checks"].items():
        lines.append(f"  - `{k}`: **{v['passed']}**")
    lines.append("")
    lines.append("## Stage C1 — Exploratory screening (repeat-2027, five frozen folds)")
    lines.append("")
    lines.append("Locked 16-row panel and exact accepted Stage C1 progression rules were copied/verified before survival evaluation: clean route Δ_K03 ≥ +0.001 with ≥4/5 nonnegative folds and robustness/schedule guardrails; robustness route worst-frozen Δ_K03 ≥ +0.005 with clean/schedule guardrails.")
    lines.append("")
    lines.append("| Candidate | Role | Clean C-index | Δ vs K03 | Nonneg folds | Δ vs matched control | Worst robust Δ | Worst frozen Δ | Worst schedule Δ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for cid in PANEL_ORDER:
        a = screening["aggregates"][cid]
        role = a["role"]
        def fmt(v):
            return "N/A" if v is None else f"{v:+.6f}"
        lines.append(
            f"| `{cid}` | {role} | {a['clean_primary_c_index']:.6f} | {a['delta_vs_k03_clean']:+.6f} | "
            f"{a['nonnegative_fold_count_vs_k03']}/5 | {fmt(a.get('delta_vs_matched_control_clean'))} | "
            f"{a['worst_robustness_delta_vs_k03']:+.6f} ({a['worst_robustness_scenario']}) | "
            f"{a['worst_frozen_delta_vs_k03']:+.6f} ({a['worst_frozen_scenario']}) | "
            f"{a['worst_schedule_delta_vs_k03']:+.6f} ({a['worst_schedule_scenario']}) |"
        )
    lines.append("")
    lines.append(f"- Reference K03 repeat-2027 clean primary: `{screening['reference']['clean_primary_c_index']:.12f}` (exact accepted reference).")
    q = screening["routes"]
    lines.append(f"- Qualified promotion candidates passing either Stage C1 route: `{q['qualified_candidates']}`; Stage C2 activated: **{screening['stage_c2_activated']}**.")
    lines.append("")
    lines.append("## Stage C2 — Conditional repeated validation (15 frozen folds)")
    lines.append("")
    if not screening["stage_c2_activated"]:
        lines.append("- **NOT ACTIVATED**: no promotion candidate passed either Stage C1 route; no 15-fold validation was launched. Matched-control and ensemble rows remain diagnostic/auxiliary only.")
    elif cv_results.get("stage_c2", {}).get("status") == "COMPLETE":
        c2 = cv_results["stage_c2"]
        lines.append("Evaluated rows: " + ", ".join(f"`{x}`" for x in c2["evaluated_rows"]) + ".")
        lines.append("")
        lines.append("| Candidate | Full 15-fold clean | Δ vs K03 | Worst robust Δ | Worst frozen Δ | Worst schedule Δ |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for cid in c2["evaluated_rows"]:
            a = c2["aggregates"][cid]
            lines.append(
                f"| `{cid}` | {a['clean_primary_c_index']:.6f} | {a['delta_vs_k03_clean']:+.6f} | "
                f"{a['worst_robustness_delta_vs_k03']:+.6f} | {a['worst_frozen_delta_vs_k03']:+.6f} | {a['worst_schedule_delta_vs_k03']:+.6f} |"
            )
        lines.append("")
        lines.append(f"- Stage C2 final route qualified candidates: `{c2['routes']['qualified_candidates']}`; no automatic promotion.")
    lines.append("")
    lines.append("## Diagnostics, robustness, complementarity and uncertainty")
    lines.append("")
    lines.append("- Kernel diagnostics report actual training kernel sizes, spectral rank, eigenvalue summaries, basis/optimization/inference timing and convergence for linear/polynomial Cox/ranking models in `reports/m16_2_kernel_diagnostics.json`.")
    lines.append("- Pair-weight diagnostics report degree distribution, pair-weight distribution, effective sample size, patient influence concentration, event/event vs event/censor contributions and convergence in `reports/m16_2_pair_weight_diagnostics.json`.")
    lines.append("- Multi-view diagnostics report individual view and multi-view clean C-index, prediction shifts, pairwise complementarity, unused-modality invariance and identical model fingerprints before/after inference in `reports/m16_2_multiview_diagnostics.json`.")
    lines.append("- All 13 frozen M3 robustness, six M12C feature-block and seven schedule stresses were evaluated validation-only with clean-fitted states; all regenerated stress features use no fabricated/re-timed observations. Stage C2 stress results are either reported when activated or explicitly `NOT_ACTIVATED`.")
    lines.append("- Pairwise complementarity vs K03 (recovered/lost equivalent pairs, disagreement-pair concordance, rank correlations) and eligible predeclared M8C clinical pseudo-domain diagnostics are in `reports/m16_2_complementarity.json`; pseudo-domains are descriptive registry proxies only.")
    lines.append("- Paired patient-level stratified bootstrap B=2000 seed=3201 fixed-OOF common weights is in `reports/m16_2_paired_comparisons.json`; frequencies are not posterior probabilities.")
    lines.append("")
    lines.append("## Resources and limitations")
    lines.append("")
    lines.append(f"- CPU-only; peak RSS {runtime['peak_rss_kib']:.0f} KiB ({runtime['peak_rss_gib']:.3f} GiB; target <2 GiB, hard ceiling 10 GiB); campaign wall {runtime['timings_seconds']['total_campaign_wall_seconds']:.2f} s (budget 3600 s); first complete outer-fold runtime {runtime['first_complete_outer_fold_runtime_seconds']:.2f} s.")
    lines.append(f"- Runtime: Python {runtime['library_versions']['python']}, numpy {runtime['library_versions']['numpy']}, pandas {runtime['library_versions']['pandas']}, scipy {runtime['library_versions']['scipy']}, xgboost {runtime['library_versions'].get('xgboost') or runtime['library_versions'].get('xgboost-cpu')}; no new dependencies; Kaggle Install dependencies empty.")
    lines.append("- Results are exploratory registry development evidence only, not independent confirmation, clinical effectiveness, trial performance or official combined-score estimates. Accumulated development-set selection uncertainty is disclosed. Repeated folds overlap; bootstrap does not include refitting/selection uncertainty.")
    lines.append("- Martingale residual is an experimental prognostic surrogate, not a calibrated survival probability. Kernel Cox uses Breslow objective distinct from accepted Efron K03 solver. Multi-view fixed weights are predeclared and not tuned.")
    lines.append("- Committed reports are aggregate-only without patient identifiers; patient-level predictions/checkpoints remain only in ignored `artifacts/m16_2/`.")
    lines.append("")
    lines.append("## Recommended next action")
    lines.append("")
    lines.append(f"Stop at `{runtime['stop_condition']}` and await Architect review and Owner authorization. Do not automatically promote a candidate, expand the panel, start M17A, generate a notebook, refit on all 1,146 patients or submit to Kaggle.")
    lines.append("")
    return "\n".join(lines)


def write_candidate_comparison_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = [
        "stage", "candidate_id", "role", "matched_control", "clean_primary_c_index",
        "delta_vs_k03_clean", "nonnegative_fold_count_vs_k03",
        "delta_vs_matched_control_clean", "worst_robustness_scenario",
        "worst_robustness_delta_vs_k03", "mean_robustness_delta_vs_k03",
        "worst_frozen_scenario", "worst_frozen_delta_vs_k03", "mean_frozen_delta_vs_k03",
        "worst_feature_block_dropout_scenario", "worst_feature_block_dropout_delta_vs_k03",
        "worst_schedule_scenario", "worst_schedule_delta_vs_k03", "mean_schedule_delta_vs_k03",
        "clean_route_pass", "robustness_route_pass", "passed_any_route",
        "bootstrap_ci95_low_vs_k03", "bootstrap_ci95_high_vs_k03",
        "bootstrap_valid_replicates", "bootstrap_replicates",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k) for k in fieldnames})
    atomic_write_text(path, buf.getvalue())


# ---------------------------------------------------------------------------
# Campaign orchestration
# ---------------------------------------------------------------------------

def _comparison_rows_for_stage(
    stage: str,
    agg: Mapping[str, Any],
    routes: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    panel_ids: Sequence[str],
) -> list[dict[str, Any]]:
    ci_map = {}
    for c in bootstrap.get("comparisons", []):
        if c.get("champion") == REFERENCE_ID:
            ci_map[c.get("candidate")] = (c.get("bootstrap_delta_ci_95_low"), c.get("bootstrap_delta_ci_95_high"))
    reps = int(bootstrap["bootstrap_protocol"]["bootstrap_replicates"])
    valid = int(bootstrap["bootstrap_protocol"]["valid_replicates"])
    rows = []
    for cid in panel_ids:
        a = agg["aggregates"][cid]
        route = routes.get(cid) if isinstance(routes, Mapping) and cid in routes and isinstance(routes.get(cid), Mapping) else None
        clean_pass = route["clean_route"]["passed"] if route and "clean_route" in route else (route["route_a"]["passed"] if route and "route_a" in route else None)
        robust_pass = route["robustness_route"]["passed"] if route and "robustness_route" in route else (route["route_b"]["passed"] if route and "route_b" in route else None)
        passed_any = route.get("passed_any_route") if route else None
        ci = ci_map.get(cid, (None, None))
        rows.append({
            "stage": stage, "candidate_id": cid, "role": a.get("role"),
            "matched_control": a.get("matched_control"),
            "clean_primary_c_index": a["clean_primary_c_index"],
            "delta_vs_k03_clean": a["delta_vs_k03_clean"],
            "nonnegative_fold_count_vs_k03": a["nonnegative_fold_count_vs_k03"],
            "delta_vs_matched_control_clean": a.get("delta_vs_matched_control_clean"),
            "worst_robustness_scenario": a["worst_robustness_scenario"],
            "worst_robustness_delta_vs_k03": a["worst_robustness_delta_vs_k03"],
            "mean_robustness_delta_vs_k03": a["mean_robustness_delta_vs_k03"],
            "worst_frozen_scenario": a["worst_frozen_scenario"],
            "worst_frozen_delta_vs_k03": a["worst_frozen_delta_vs_k03"],
            "mean_frozen_delta_vs_k03": a["mean_frozen_delta_vs_k03"],
            "worst_feature_block_dropout_scenario": a["worst_feature_block_dropout_scenario"],
            "worst_feature_block_dropout_delta_vs_k03": a["worst_feature_block_dropout_delta_vs_k03"],
            "worst_schedule_scenario": a["worst_schedule_scenario"],
            "worst_schedule_delta_vs_k03": a["worst_schedule_delta_vs_k03"],
            "mean_schedule_delta_vs_k03": a["mean_schedule_delta_vs_k03"],
            "clean_route_pass": clean_pass, "robustness_route_pass": robust_pass, "passed_any_route": passed_any,
            "bootstrap_ci95_low_vs_k03": ci[0], "bootstrap_ci95_high_vs_k03": ci[1],
            "bootstrap_valid_replicates": valid, "bootstrap_replicates": reps,
        })
    return rows


def _locked_thresholds_verification(config: Mapping[str, Any]) -> dict[str, bool]:
    c1 = config["evaluation"]["stage_c1_rules"]
    c2 = config["evaluation"]["stage_c2_rules"]
    return {
        "stage_c1_clean_delta_ge_0.001": c1["clean_route"]["clean_delta_vs_k03_min"] == 0.001,
        "stage_c1_nonnegative_folds_ge_4": c1["clean_route"]["minimum_nonnegative_folds_vs_k03"] == 4,
        "stage_c1_worst_robustness_ge_-0.003": c1["clean_route"]["worst_robustness_delta_vs_k03_min"] == -0.003,
        "stage_c1_mean_robustness_ge_-0.001": c1["clean_route"]["mean_robustness_delta_vs_k03_min"] == -0.001,
        "stage_c1_worst_schedule_ge_-0.004": c1["clean_route"]["worst_schedule_delta_vs_k03_min"] == -0.004,
        "stage_c1_mean_schedule_ge_-0.001": c1["clean_route"]["mean_schedule_delta_vs_k03_min"] == -0.001,
        "stage_c1_robustness_worst_frozen_ge_0.005": c1["robustness_route"]["worst_frozen_robustness_delta_vs_k03_min"] == 0.005,
        "stage_c1_robustness_clean_ge_-0.002": c1["robustness_route"]["clean_delta_vs_k03_min"] == -0.002,
        "stage_c2_route_a_clean_ge_0.003": c2["route_a"]["clean_delta_vs_k03_min"] == 0.003,
        "stage_c2_route_a_worst_robustness_ge_-0.003": c2["route_a"]["worst_robustness_delta_vs_k03_min"] == -0.003,
        "stage_c2_route_a_mean_robustness_ge_-0.001": c2["route_a"]["mean_robustness_delta_vs_k03_min"] == -0.001,
        "stage_c2_route_a_worst_schedule_ge_-0.004": c2["route_a"]["worst_schedule_delta_vs_k03_min"] == -0.004,
        "stage_c2_route_a_mean_schedule_ge_-0.001": c2["route_a"]["mean_schedule_delta_vs_k03_min"] == -0.001,
        "stage_c2_route_b_worst_frozen_ge_0.005": c2["route_b"]["worst_frozen_robustness_delta_vs_k03_min"] == 0.005,
        "stage_c2_route_b_clean_ge_-0.002": c2["route_b"]["clean_delta_vs_k03_min"] == -0.002,
        "stage_c2_route_b_worst_schedule_ge_-0.004": c2["route_b"]["worst_schedule_delta_vs_k03_min"] == -0.004,
        "stage_c2_route_b_mean_schedule_ge_-0.001": c2["route_b"]["mean_schedule_delta_vs_k03_min"] == -0.001,
    }


def run_m16_2_campaign(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m16_2_kernel_multiview_survival.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m16_2",
    budget_seconds: float = 3600.0,
) -> dict[str, Any]:
    t_campaign = _time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m16_2_config(cfg_path)
    verify_protected_evidence(root, config)
    threshold_checks = _locked_thresholds_verification(config)
    if not all(threshold_checks.values()):
        raise M16_2IntegrityError("Locked M16.2 Stage C1/C2 thresholds verification failed")
    # Stage A: methodology audit and exact K03 reference reconstruction.
    t_prep = _time.perf_counter()
    context = prepare_context(repo_root=root, config_path=cfg_path, data_root=data_root, artifacts_root=artifacts_root)
    prepare_time = float(_time.perf_counter() - t_prep)
    t_meth = _time.perf_counter()
    methodology = build_public_notebook_methodology_audit(context)
    methodology = _jsonable(methodology)
    atomic_write_json(root / "reports/m16_2_public_notebook_methodology_audit.json", methodology)
    methodology_time = float(_time.perf_counter() - t_meth)
    # Mandatory numerical/isolation verification before survival campaign.
    t_ver = _time.perf_counter()
    verification_raw = run_m16_2_verification()
    verification_payload = _jsonable({
        **verification_raw,
        "schema_version": "m16-2-objective-verification-v1",
        "milestone": M16_2_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": config_sha,
        "starting_checkpoint": M16_2_STARTING_CHECKPOINT,
        "locked_threshold_verification": threshold_checks,
    })
    atomic_write_json(root / "reports/m16_2_objective_verification.json", verification_payload)
    verification_time = float(_time.perf_counter() - t_ver)
    if not bool(verification_payload["all_checks_passed"]):
        stop_condition = "M16_2_BLOCKED_NUMERICAL_OR_INTEGRITY_FAILURE"
        runtime = _jsonable({
            **_base_report(context), "schema_version": "m16-2-runtime-resources-v1",
            "status": "BLOCKED_NUMERICAL_OR_INTEGRITY_FAILURE", "stop_condition": stop_condition,
            "cpu_only": True, "gpu_or_cuda_used": False,
            "timings_seconds": {"prepare_and_reference": prepare_time, "methodology_audit": methodology_time, "numerical_verification": verification_time, "total_campaign_wall_seconds": float(_time.perf_counter() - t_campaign)},
            "peak_rss_kib": float(_peak_rss_kib()),
        })
        atomic_write_json(root / "reports/m16_2_runtime_resources.json", runtime)
        return {"status": "BLOCKED_NUMERICAL_OR_INTEGRITY_FAILURE", "stop_condition": stop_condition}

    def _check_budget(label: str) -> None:
        if _time.perf_counter() - t_campaign > float(budget_seconds):
            raise M16_2BudgetStop(f"M16.2 wall budget exceeded before {label}")

    def _compute_keys(keys: Sequence[tuple[int, int]], panel_ids: Sequence[str], stage_name: str) -> tuple[list[dict[str, Any]], list[tuple[int, int]], float | None]:
        fold_timings = []
        fresh_keys = []
        first_runtime: float | None = None
        for key in keys:
            _check_budget(f"{stage_name} fold {key}")
            t_fold = _time.perf_counter()
            miss_before = len(context.cache_misses)
            compute_fold_candidates(context, key, panel_ids)
            dt = float(_time.perf_counter() - t_fold)
            is_fresh = len(context.cache_misses) > miss_before
            if is_fresh:
                fresh_keys.append(key)
                if first_runtime is None:
                    first_runtime = dt
            fold_timings.append({
                "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
                "runtime_seconds": dt, "fresh": bool(is_fresh),
            })
        return fold_timings, fresh_keys, first_runtime

    # Stage C1 screening.
    t_stage_c1 = _time.perf_counter()
    keys_c1 = [(2027, i) for i in range(5)]
    fold_timings_c1, fresh_keys_c1, first_fold_c1_runtime = _compute_keys(keys_c1, PANEL_ORDER, "Stage C1")
    agg_c1 = aggregate_panel(context, keys_c1, PANEL_ORDER)
    if abs(agg_c1["reference"]["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
        raise M16_2IntegrityError("REF_K03 repeat-2027 primary mismatch in Stage C1")
    routes_c1 = assess_stage_c1_routes(config, agg_c1, PANEL_ORDER)
    bootstrap_c1 = build_bootstrap_report(context, keys_c1, PANEL_ORDER, agg_c1, "stage_c1")
    robustness_c1 = build_robustness_report(context, keys_c1, agg_c1, PANEL_ORDER, "stage_c1")
    complementarity_c1 = build_complementarity_report(context, keys_c1, PANEL_ORDER, "stage_c1")
    complementarity_c1["pseudo_domain_diagnostics"] = build_pseudo_domain_diagnostics(context, keys_c1, PANEL_ORDER)
    stage_c1_time = float(_time.perf_counter() - t_stage_c1)
    stage_c2_activated = bool(routes_c1["any_candidate_passed"])
    screening_report = _jsonable({
        **_base_report(context),
        "schema_version": "m16-2-stage-c1-screening-v1",
        "stage": "Stage C1 exploratory screening (repeat-2027 five outer folds)",
        "status": "COMPLETE",
        "locked_thresholds_verified_before_execution": threshold_checks,
        "reference": agg_c1["reference"],
        "aggregates": agg_c1["aggregates"],
        "routes": routes_c1,
        "stage_c2_activated": stage_c2_activated,
        "fold_keys": [_fold_key_str(k) for k in keys_c1],
        "fold_timings": fold_timings_c1,
        "first_complete_outer_fold_runtime_seconds": float(first_fold_c1_runtime if first_fold_c1_runtime is not None else 0.0),
        "fresh_physical_folds": len(fresh_keys_c1),
        "stage_c1_runtime_seconds": stage_c1_time,
        "reference_metrics": context.reference_metrics,
        "aggregate_only_no_patient_identifiers": True,
    })
    atomic_write_json(root / "reports/m16_2_stage_c1_screening.json", screening_report)

    # Conditional Stage C2.
    stage_c2_activated_final = stage_c2_activated
    fresh_keys_c2: list[tuple[int, int]] = []
    fold_timings_c2: list[dict[str, Any]] = []
    first_fold_c2_runtime: float | None = None
    stage_c2_time = 0.0
    if stage_c2_activated:
        t_stage_c2 = _time.perf_counter()
        eligible_c1 = list(routes_c1["qualified_candidates"])
        c2_rows_set = set(eligible_c1) | {REFERENCE_ID}
        for cid in eligible_c1:
            mc = MATCHED_CONTROL.get(cid)
            if mc:
                c2_rows_set.add(mc)
        c2_rows = [cid for cid in PANEL_ORDER if cid in c2_rows_set]
        keys_all = sorted(context.fold_index)
        fold_timings_c2, fresh_keys_c2, first_fold_c2_runtime = _compute_keys(keys_all, c2_rows, "Stage C2")
        agg_c2 = aggregate_panel(context, keys_all, c2_rows)
        exp = EXPECTED_K03_REFERENCE
        ref_checks = {
            "clean_primary": abs(agg_c2["reference"]["clean_primary_c_index"] - exp["clean_primary"]) <= 1e-9,
            "worst_frozen_primary": abs(agg_c2["reference"]["scenario_primaries"][exp["worst_frozen_scenario"]] - exp["worst_frozen_primary"]) <= 1e-9,
            "mean_frozen_primary": abs(float(np.mean([agg_c2["reference"]["scenario_primaries"][s] for s in FROZEN_ROBUSTNESS])) - exp["mean_frozen_primary"]) <= 1e-9,
            "worst_schedule_primary": abs(agg_c2["reference"]["scenario_primaries"][exp["worst_schedule_scenario"]] - exp["worst_schedule_primary"]) <= 1e-8,
            "mean_schedule_primary": abs(float(np.mean([agg_c2["reference"]["scenario_primaries"][s] for s in SCHEDULE_STRESSES])) - exp["mean_schedule_primary"]) <= 1e-8,
        }
        if not all(ref_checks.values()):
            raise M16_2IntegrityError(f"REF_K03 15-fold reference check failed in Stage C2: {ref_checks}")
        routes_c2 = assess_stage_c2_routes(config, agg_c2, eligible_c1)
        bootstrap_c2 = build_bootstrap_report(context, keys_all, c2_rows, agg_c2, "stage_c2")
        robustness_c2 = build_robustness_report(context, keys_all, agg_c2, c2_rows, "stage_c2")
        complementarity_c2 = build_complementarity_report(context, keys_all, c2_rows, "stage_c2")
        complementarity_c2["pseudo_domain_diagnostics"] = build_pseudo_domain_diagnostics(context, keys_all, c2_rows)
        stage_c2_time = float(_time.perf_counter() - t_stage_c2)
        if routes_c2["any_candidate_met_research_route"]:
            stop_condition = "M16_2_RESEARCH_CANDIDATE_QUALIFIED_PENDING_ARCHITECT_REVIEW"
            final_status = "RESEARCH_CANDIDATE_QUALIFIED_PENDING_ARCHITECT_REVIEW"
        else:
            stop_condition = "M16_2_NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
            final_status = "NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
        stage_c2_payload = {
            "status": "COMPLETE", "activated": True,
            "evaluated_rows": c2_rows, "stage_c1_qualified_candidates": eligible_c1,
            "fold_keys": [_fold_key_str(k) for k in keys_all],
            "reference": agg_c2["reference"], "aggregates": agg_c2["aggregates"],
            "routes": routes_c2, "fold_timings": fold_timings_c2,
            "fresh_physical_folds": len(fresh_keys_c2),
            "first_fresh_fold_runtime_seconds": float(first_fold_c2_runtime if first_fold_c2_runtime is not None else 0.0),
            "stage_c2_runtime_seconds": stage_c2_time,
            "reference_checks": ref_checks,
        }
        paired_c2 = bootstrap_c2
        robustness_c2_section = robustness_c2
        complementarity_c2_section = complementarity_c2
    else:
        stop_condition = "M16_2_NEGATIVE_SCREENING_RESULT"
        final_status = "NEGATIVE_SCREENING_RESULT"
        stage_c2_payload = {
            "status": "NOT_ACTIVATED", "activated": False,
            "reason": "No promotion candidate passed either Stage C1 route; Stage C2 closed per predeclared rule",
            "evaluated_rows": [], "aggregates": {}, "routes": {}, "fold_timings": [],
        }
        paired_c2 = {"status": "NOT_ACTIVATED", "activated": False, "reason": "Stage C2 not activated", "comparisons": [], "models": {}}
        robustness_c2_section = {"status": "NOT_ACTIVATED", "activated": False, "reason": "Stage C2 not activated"}
        complementarity_c2_section = {"status": "NOT_ACTIVATED", "activated": False, "reason": "Stage C2 not activated"}

    # Diagnostics reports (Stage C1 full panel; optional Stage C2 measured rows).
    kernel_diag_c1 = build_kernel_diagnostics_report(context, keys_c1, PANEL_ORDER)
    pair_diag_c1 = build_pair_weight_diagnostics_report(context, keys_c1, agg_c1)
    mv_diag_c1 = build_multiview_diagnostics_report(context, keys_c1)
    kernel_report = _jsonable({
        **_base_report(context), "schema_version": "m16-2-kernel-diagnostics-v1",
        "status": "COMPLETE", "stage_c1": kernel_diag_c1,
        "stage_c2": (build_kernel_diagnostics_report(context, sorted(context.fold_index), c2_rows) if stage_c2_activated else {"status": "NOT_ACTIVATED"}),
    })
    pair_report = _jsonable({
        **_base_report(context), "schema_version": "m16-2-pair-weight-diagnostics-v1",
        "status": "COMPLETE", "stage_c1": pair_diag_c1,
        "stage_c2": (build_pair_weight_diagnostics_report(context, sorted(context.fold_index), agg_c2) if stage_c2_activated else {"status": "NOT_ACTIVATED"}),
    })
    mv_report = _jsonable({
        **_base_report(context), "schema_version": "m16-2-multiview-diagnostics-v1",
        "status": "COMPLETE", "stage_c1": mv_diag_c1,
        "stage_c2": (build_multiview_diagnostics_report(context, sorted(context.fold_index)) if stage_c2_activated and MULTIVIEW_K03 in c2_rows else {"status": ("NOT_IN_STAGE_C2_PANEL" if stage_c2_activated else "NOT_ACTIVATED")}),
    })
    atomic_write_json(root / "reports/m16_2_kernel_diagnostics.json", kernel_report)
    atomic_write_json(root / "reports/m16_2_pair_weight_diagnostics.json", pair_report)
    atomic_write_json(root / "reports/m16_2_multiview_diagnostics.json", mv_report)

    # CV results, paired comparisons, robustness, complementarity deliverables.
    cv_results = _jsonable({
        **_base_report(context), "schema_version": "m16-2-cv-results-v1",
        "status": "COMPLETE", "stage": "Stage C1 screening and conditional Stage C2 repeated validation",
        "final_stop_condition": stop_condition,
        "stage_c1": {
            "status": "COMPLETE", "repeat_seed": 2027, "outer_folds": 5,
            "fold_keys": [_fold_key_str(k) for k in keys_c1],
            "reference": agg_c1["reference"], "aggregates": agg_c1["aggregates"],
            "routes": routes_c1, "stage_c2_activated": stage_c2_activated,
        },
        "stage_c2": stage_c2_payload,
        "aggregate_only_no_patient_identifiers": True,
    })
    paired_report = _jsonable({
        **_base_report(context), "schema_version": "m16-2-paired-comparisons-v1",
        "status": "COMPLETE", "stage_c1": bootstrap_c1, "stage_c2": paired_c2,
        "disclose_accumulated_development_selection_uncertainty": True,
        "repeated_development_cv_is_exploratory_not_independent_confirmation": True,
        "aggregate_only_no_patient_identifiers": True,
    })
    robustness_report = _jsonable({
        **_base_report(context), "schema_version": "m16-2-robustness-results-v1",
        "status": "COMPLETE", "stage_c1": robustness_c1, "stage_c2": robustness_c2_section,
        "aggregate_only_no_patient_identifiers": True,
    })
    complementarity_report = _jsonable({
        **_base_report(context), "schema_version": "m16-2-complementarity-v1",
        "status": "COMPLETE", "stage_c1": complementarity_c1, "stage_c2": complementarity_c2_section,
        "aggregate_only_no_patient_identifiers": True,
    })
    atomic_write_json(root / "reports/m16_2_cv_results.json", cv_results)
    atomic_write_json(root / "reports/m16_2_paired_comparisons.json", paired_report)
    atomic_write_json(root / "reports/m16_2_robustness_results.json", robustness_report)
    atomic_write_json(root / "reports/m16_2_complementarity.json", complementarity_report)

    # Candidate comparison CSV including complete numerical panel and conditional C2 rows.
    csv_rows = _comparison_rows_for_stage("stage_c1", agg_c1, routes_c1, bootstrap_c1, PANEL_ORDER)
    if stage_c2_activated:
        csv_rows.extend(_comparison_rows_for_stage("stage_c2", agg_c2, routes_c2, bootstrap_c2, c2_rows))
    write_candidate_comparison_csv(root / "reports/m16_2_candidate_comparison.csv", csv_rows)

    # Runtime resources report.
    total_wall = float(_time.perf_counter() - t_campaign)
    peak_kib = _peak_rss_kib()
    cache_hit_counts = {
        "component_c_hits": len([x for x in context.cache_hits if x.startswith("component_c:")]),
        "candidate_hits": len([x for x in context.cache_hits if x.startswith("candidate:")]),
        "component_c_misses": len([x for x in context.cache_misses if x.startswith("component_c:")]),
        "candidate_misses": len([x for x in context.cache_misses if x.startswith("candidate:")]),
    }
    max_kernel_bytes = 0
    max_spectral_rank = 0
    for e in kernel_diag_c1["per_fold_model_entries"]:
        max_kernel_bytes = max(max_kernel_bytes, int(e["kernel_matrix_bytes"]))
        max_spectral_rank = max(max_spectral_rank, int(e["spectral_rank_retained"]))
    runtime_report = _jsonable({
        **_base_report(context), "schema_version": "m16-2-runtime-resources-v1",
        "status": final_status, "stop_condition": stop_condition,
        "cpu_only": True, "gpu_or_cuda_used": False, "platform": platform.platform(),
        "library_versions": _library_versions(),
        "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "resource_policy_limits": config["resource_policy"],
        "timings_seconds": {
            "prepare_context_and_reference": prepare_time,
            "methodology_audit": methodology_time,
            "numerical_verification": verification_time,
            "stage_c1": stage_c1_time,
            "stage_c2": stage_c2_time,
            "total_campaign_wall_seconds": total_wall,
        },
        "first_complete_outer_fold_runtime_seconds": float(first_fold_c1_runtime if first_fold_c1_runtime is not None else 0.0),
        "first_complete_outer_fold_runtime_measured_fresh": bool(first_fold_c1_runtime is not None),
        "fresh_physical_folds_stage_c1": len(fresh_keys_c1),
        "fold_timings_stage_c1": fold_timings_c1,
        "stage_c2_activated": bool(stage_c2_activated),
        "fresh_physical_folds_stage_c2": len(fresh_keys_c2),
        "first_fresh_fold_runtime_stage_c2_seconds": float(first_fold_c2_runtime if first_fold_c2_runtime is not None else 0.0),
        "fold_timings_stage_c2": fold_timings_c2,
        "peak_rss_kib": float(peak_kib),
        "peak_rss_gib": float(peak_kib / (1024.0 * 1024.0)),
        "memory_targets_satisfied": bool(peak_kib / (1024.0 * 1024.0) < 2.0),
        "hard_memory_ceiling_satisfied": bool(peak_kib / (1024.0 * 1024.0) < 10.0),
        "wall_budget_seconds": float(budget_seconds),
        "wall_budget_satisfied": bool(total_wall <= float(budget_seconds)),
        "cache_resume_summary": cache_hit_counts,
        "kernel_resource_summary": {
            "max_kernel_matrix_bytes": int(max_kernel_bytes),
            "max_spectral_rank_retained": int(max_spectral_rank),
            "stage_c1_models_measured": len(kernel_diag_c1["per_fold_model_entries"]),
            "stage_c2_models_measured": len(kernel_report["stage_c2"].get("per_fold_model_entries", [])) if isinstance(kernel_report["stage_c2"], Mapping) and stage_c2_activated else 0,
        },
        "protected_evidence": verify_protected_evidence(root, config),
        "m16_1_negative_screening_preserved": True,
        "joint_and_independent_eb_branches_closed": True,
        "m17a_deferred": True,
        "deliverables_written": list(EXPECTED_DELIVERABLES),
        "aggregate_only_no_patient_identifiers": True,
    })
    runtime_path = root / "reports/m16_2_runtime_resources.json"
    atomic_write_json(runtime_path, runtime_report)

    markdown = build_markdown_report(
        context=context, methodology=methodology, verification=verification_payload,
        diagnostics_kernel=kernel_report, diagnostics_pair=pair_report, diagnostics_mv=mv_report,
        screening=screening_report, cv_results=cv_results, paired=paired_report,
        robustness=robustness_report, complementarity=complementarity_report, runtime=runtime_report,
    )
    atomic_write_text(root / "reports/M16_2_kernel_multiview_survival.md", markdown)
    return {
        "status": final_status,
        "stop_condition": stop_condition,
        "stage_c2_activated": bool(stage_c2_activated),
        "total_campaign_wall_seconds": total_wall,
        "peak_rss_kib": float(peak_kib),
        "first_complete_outer_fold_runtime_seconds": runtime_report["first_complete_outer_fold_runtime_seconds"],
        "deliverables": list(EXPECTED_DELIVERABLES),
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Run M16.2 kernel/multiview survival research campaign")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config", default="configs/m16_2_kernel_multiview_survival.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m16_2")
    parser.add_argument("--budget-seconds", type=float, default=3600.0)
    args = parser.parse_args(argv)
    result = run_m16_2_campaign(
        repo_root=args.repo_root, config_path=args.config, data_root=args.data_root,
        artifacts_root=args.artifacts_root, budget_seconds=args.budget_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0

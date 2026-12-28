"""M14B CPU-only external supervised survival transfer learning campaign runner.

Implements Stage A mandatory M14A.1 corrections and shared-representation audit,
Stage B external E_COX/E_XGB source validation on E10 and frozen final external
prognostic scores, and Stage C locked 13-row registry transfer panel on the frozen
974-patient M3 development partition (Stage C1 repeat-2027 five folds; Stage C2
all 15 folds only for Stage C1-qualified transfer candidates, their matched
controls and K03).

All expensive fits are checkpointed under ignored artifacts/m14b/. Committed
reports are aggregate-only and contain no patient identifiers or external raw
records. No confirmation partition, hidden test data, full-data refit, notebook,
submission or automatic promotion occurs.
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
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    load_migration_registry,
)

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import K03_COMPONENT_M7_IDS, load_k03_config
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
)
from novartis_pfs.features.m8c4_schedule import schedule_stress_catalog
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.m14b.common import (
    CommonFeaturePreprocessor,
    build_common_support_diagnostics,
    build_e10_common_raw,
    build_registry_common_raw,
)
from novartis_pfs.m14b.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    BMI_CLIP_BOUNDS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    COMMON_FEATURES,
    CONTROL_OR_REFERENCE,
    E_COX_PENALIZER,
    EXPECTED_DELIVERABLES,
    EXPECTED_K03_REFERENCE,
    FEATURE_BLOCK_DROPOUT_STRESSES,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M14B_CONFIG_SCHEMA,
    M14B_IMPLEMENTATION_VERSION,
    M14B_MILESTONE,
    M14B_REPORT_SCHEMA,
    M14B_STARTING_CHECKPOINT,
    M14BConfigError,
    PANEL_ORDER,
    PRIOR_CENTER_FACTOR,
    TRANSFER_CANDIDATES,
    TRANSFER_DIAGNOSTIC_SCENARIOS,
    TRANSFER_TO_CONTROL,
    XGBOOST_COX_PARAMS,
    canonical_json,
    compact_canonical_json,
    load_m14b_config,
    sha256_bytes,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m14b.external import (
    ExternalTransferModels,
    ExternalTransferError,
    build_e10_dataset,
    build_e10_endpoint_summary,
    e10_landmark_baseline_frame,
    fit_external_transfer_models,
    load_e10_tables,
    load_external_models,
    run_external_source_validation,
    save_external_models,
    verify_e10_assets,
)
from novartis_pfs.m14b.k03 import (
    K03AuxError,
    build_clean_preprocessor,
    fit_component_a,
    fit_component_b,
    fit_component_c_linear,
    fit_k03_auxiliary_components,
    load_k03_schedule_cache,
    load_m7_checkpoint,
    prediction_list,
    prediction_map,
    slice_by_ids,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.cox_prior_numpy import fit_clinically_regularized_cox_numpy
from novartis_pfs.modeling.m4_runner import _build_scenario_specs
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.m9.support import pair_complementarity_metrics, within_fold_spearman
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

REPORT_DATE = "2026-12-26"
PACKAGE_VERSION = "m14b-runner-v1"


class M14BExperimentError(RuntimeError):
    """Invalid M14B execution, validation, integrity or contract failure."""


class M14BCheckpointError(M14BExperimentError):
    """Corrupt or mismatched M14B checkpoint."""


class M14BBudgetStop(M14BExperimentError):
    """Wall budget exceeded; completed checkpoints remain resumable."""


@dataclass
class M14BContext:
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
    dev_sources: M5FeatureSources
    raw_main_clean: pd.DataFrame
    dev_target_lookup: dict[str, tuple[int, float]]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    scenario_specs: dict[str, Any]
    schedule_defs: dict[str, dict[str, Any]]
    stress_sources: dict[str, M5FeatureSources]
    compact_raw_frames: dict[str, pd.DataFrame]
    transfer_raw_frames: dict[str, pd.DataFrame]
    common_raw_frames: dict[str, pd.DataFrame]
    common_diag_frame: pd.DataFrame
    compact_manifest_blocks: dict[str, str]
    transfer_manifest_blocks: dict[str, str]
    reference_folds: dict[tuple[int, int], dict[str, Any]]
    reference_metrics: dict[str, Any]
    external_models: ExternalTransferModels
    external_models_meta: dict[str, Any]
    external_validation: dict[str, Any]
    endpoint_summary: dict[str, Any]
    support_diagnostics: dict[str, Any]
    strata_by_id: dict[str, str]
    store: "M14BFoldStore | None" = None
    external_models_alt: ExternalTransferModels | None = None
    reference_component_c_ready: set[tuple[int, int]] = field(default_factory=set)
    fold_common_preproc: dict[tuple[int, int], CommonFeaturePreprocessor] = field(default_factory=dict)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(canonical_json(payload), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _library_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "xgboost-cpu", "lifelines"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    versions["m14b_implementation_version"] = M14B_IMPLEMENTATION_VERSION
    return versions


def _base_report(context: M14BContext) -> dict[str, Any]:
    return {
        "schema_version": M14B_REPORT_SCHEMA,
        "milestone": M14B_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M14B_STARTING_CHECKPOINT,
    }


def verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    integ = config["integrity_requirements"]
    mismatches: list[str] = []
    preserved = integ["preserved_tracked_files_sha256"]
    try:
        migration_entries = {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        migration_entries = {}
    for rel, expected in preserved.items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            mismatches.append(rel)
    raw = integ["raw_csv_files_sha256"]
    for rel, expected in raw.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for rel, expected in integ.get("m14a_reports_sha256", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for rel, expected in integ.get("private_reference_artifacts_sha256", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    if mismatches:
        raise M14BExperimentError(
            f"Protected evidence integrity failure ({len(mismatches)} files), first: {mismatches[:5]}"
        )
    if (root / "submission.csv").exists():
        raise M14BExperimentError("Repository-root submission.csv must be absent")
    return {
        "protected_files_verified": len(preserved),
        "raw_csvs_verified": len(raw),
        "m14a_reports_verified": len(integ.get("m14a_reports_sha256", {})),
        "private_reference_artifacts_verified": len(integ.get("private_reference_artifacts_sha256", {})),
    }


# ---------------------------------------------------------------------------
# Checksum-verified resumable private checkpoint store
# ---------------------------------------------------------------------------


class M14BFoldStore:
    def __init__(self, root: Path, fingerprint: str, config_sha: str) -> None:
        self.root = Path(root) / f"m14b-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m14b-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
            "starting_checkpoint": M14B_STARTING_CHECKPOINT,
        }
        if self.manifest_path.is_file():
            if _load_json(self.manifest_path) != expected:
                raise M14BCheckpointError("Existing M14B experiment manifest mismatch")
        else:
            _atomic_write_json(self.manifest_path, expected)

    def _save(self, path: Path, base: dict[str, Any]) -> dict[str, Any]:
        checksum = _sha256_text(canonical_json(base))
        full = {**base, "checkpoint_sha256": checksum}
        _atomic_write_json(path, full)
        return full

    def _load(self, path: Path, expected: dict[str, Any]) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        data = _load_json(path)
        if "checkpoint_sha256" not in data:
            raise M14BCheckpointError(f"Checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if _sha256_text(canonical_json(base)) != data["checkpoint_sha256"]:
            raise M14BCheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        for k, v in expected.items():
            if data.get(k) != v:
                raise M14BCheckpointError(f"Checkpoint identity mismatch {k}: {path.name}")
        return data

    def candidate_path(self, cid: str, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{cid}_{key[0]}_{key[1]}.json"

    def load_candidate(self, cid: str, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self.candidate_path(cid, key),
            {
                "schema_version": "m14b-fold-checkpoint-v1",
                "experiment_fingerprint": self.fingerprint,
                "candidate_id": cid,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_candidate(
        self, cid: str, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        base = {
            "schema_version": "m14b-fold-checkpoint-v1",
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": cid,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self.candidate_path(cid, key), base)

    def comp_c_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"component_c_{key[0]}_{key[1]}.json"

    def load_component_c(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self.comp_c_path(key),
            {
                "schema_version": "m14b-component-c-scenarios-v1",
                "experiment_fingerprint": self.fingerprint,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_component_c(
        self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        base = {
            "schema_version": "m14b-component-c-scenarios-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self.comp_c_path(key), base)

    @property
    def external_root(self) -> Path:
        return self.root / "external_models"


# ---------------------------------------------------------------------------
# Reference K03 reconstruction from accepted M7 checkpoints + schedule cache
# ---------------------------------------------------------------------------


def _prediction_map(payload: Any) -> dict[str, float]:
    return prediction_map(payload)


def _slice_by_ids(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    return slice_by_ids(frame, ids, all_ids)


def _score_fold_preds(context: M14BContext, key: tuple[int, int], preds: np.ndarray, label: str) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    expected = meta["expected"]
    pred = np.asarray(preds, dtype=float).reshape(-1)
    if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
        raise M14BExperimentError(f"{label}: non-finite/length-mismatched predictions at {key}")
    score = fold_registry_concordance(
        np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float),
        pred,
        np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
    )
    for field_name in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field_name == "n_patients" else field_name)
        if int(actual) != int(expected[field_name]):
            raise M14BExperimentError(f"{label}: fold count mismatch {field_name} at {key}")
    return {
        "c_index": float(score.c_index),
        "n_patients": int(score.n),
        "events": int(score.events),
        "censored": int(score.censored),
        "comparable_pairs": int(score.comparable_pairs),
    }


def _primary_from_rows(rows: Sequence[tuple[tuple[int, int], float]]) -> tuple[float, dict[int, float]]:
    by_rep: dict[int, list[float]] = {}
    for (seed, _fold), value in rows:
        by_rep.setdefault(int(seed), []).append(float(value))
    rep_means = {seed: float(np.mean(vals)) for seed, vals in by_rep.items()}
    return float(np.mean(list(rep_means.values()))), rep_means


def _load_reference_folds(context: M14BContext, store: M14BFoldStore) -> None:
    ref = context.config["reference_k03"]
    comp_order = list(ref["component_order"])
    comp_map = {str(k): str(v) for k, v in ref["component_m7_candidate_ids"].items()}
    tol = 1e-9
    checkpoint_count = 0
    schedule_count = 0
    folds: dict[tuple[int, int], dict[str, Any]] = {}
    clean_entries: list[tuple[tuple[int, int], float]] = []
    scen_entries: dict[str, list[tuple[tuple[int, int], float]]] = {
        sid: [] for sid in ALL_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS
    }
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        split_fp = str(meta["expected"]["fingerprint"])
        comp_norm_clean: dict[str, np.ndarray] = {}
        comp_train_ref: dict[str, np.ndarray] = {}
        comp_raw_clean: dict[str, np.ndarray] = {}
        comp_frozen_norm: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in FROZEN_ROBUSTNESS_SCENARIOS}
        comp_frozen_raw_c: dict[str, np.ndarray] = {}
        comp_train_ref_c: np.ndarray | None = None
        comp_raw_clean_c: np.ndarray | None = None
        normalizers: dict[str, TrainingReferenceECDF] = {}
        for comp in comp_order:
            cid = comp_map[comp]
            raw = load_m7_checkpoint(context.repo_root, ref, cid, key, split_fp)
            checkpoint_count += 1
            cmap = _prediction_map(raw["clean_predictions"])
            if sorted(cmap) != val_ids:
                raise M14BExperimentError(f"M7 clean prediction IDs mismatch: {cid}:{key}")
            raw_clean = np.asarray([cmap[p] for p in val_ids], dtype=float)
            train_ref = np.asarray(raw["training_reference_scores"], dtype=float)
            if len(train_ref) != len(meta["train_ids"]) or not bool(np.isfinite(train_ref).all()):
                raise M14BExperimentError(f"M7 training reference invalid: {cid}:{key}")
            nz = TrainingReferenceECDF.fit(train_ref)
            comp_raw_clean[comp] = raw_clean
            comp_train_ref[comp] = train_ref
            comp_norm_clean[comp] = np.asarray(nz.transform(raw_clean), dtype=float)
            normalizers[comp] = nz
            if set(raw["scenario_predictions"]) != set(FROZEN_ROBUSTNESS_SCENARIOS):
                raise M14BExperimentError(f"M7 frozen scenario keys mismatch: {cid}:{key}")
            for sid in FROZEN_ROBUSTNESS_SCENARIOS:
                smap = _prediction_map(raw["scenario_predictions"][sid])
                if sorted(smap) != val_ids:
                    raise M14BExperimentError(f"M7 scenario IDs mismatch: {cid}:{key}:{sid}")
                raw_arr = np.asarray([smap[p] for p in val_ids], dtype=float)
                comp_frozen_norm[sid][comp] = np.asarray(nz.transform(raw_arr), dtype=float)
                if comp == "component_c_rank_transfer":
                    comp_frozen_raw_c[sid] = raw_arr
            if comp == "component_c_rank_transfer":
                comp_train_ref_c = train_ref
                comp_raw_clean_c = raw_clean
        clean_ens = np.mean(np.vstack([comp_norm_clean[c] for c in comp_order]), axis=0)
        clean_score = _score_fold_preds(context, key, clean_ens, f"REF_K03:clean:{key}")
        clean_entries.append((key, clean_score["c_index"]))
        scenario_predictions: dict[str, list[float] | None] = {}
        for sid in FROZEN_ROBUSTNESS_SCENARIOS:
            ens = np.mean(np.vstack([comp_frozen_norm[sid][c] for c in comp_order]), axis=0)
            scenario_predictions[sid] = ens.astype(float).tolist()
            scen_entries[sid].append((key, _score_fold_preds(context, key, ens, f"REF_K03:{sid}:{key}")["c_index"]))
        sched_root = context.repo_root / str(ref["k03_schedule_cache_root"])
        npz_path = sched_root / f"fold_{key[0]}_{key[1]}.npz"
        meta_path = sched_root / f"fold_{key[0]}_{key[1]}.json"
        if not npz_path.is_file() or not meta_path.is_file():
            raise M14BExperimentError(f"K03 schedule cache missing: {key}")
        smeta = _load_json(meta_path)
        if (
            smeta.get("schema_version") != ref["k03_schedule_schema"]
            or smeta.get("m9_config_sha256") != ref["m9_reference_config_sha256"]
            or smeta.get("k03_config_sha256") != ref["config_sha256"]
            or int(smeta.get("repeat_seed", -1)) != key[0]
            or int(smeta.get("outer_fold", -1)) != key[1]
            or smeta.get("split_fingerprint") != split_fp
            or smeta.get("npz_sha256") != sha256_file(npz_path)
        ):
            raise M14BExperimentError(f"K03 schedule cache verification failed: {key}")
        with np.load(npz_path, allow_pickle=False) as z:
            sched_arrays = {str(k): np.asarray(z[k], dtype=float) for k in z.files}
        if set(sched_arrays) != {"clean"} | {f"scenario_{s}" for s in FROZEN_SCHEDULE_SCENARIOS}:
            raise M14BExperimentError(f"K03 schedule cache keys mismatch: {key}")
        if float(np.max(np.abs(sched_arrays["clean"] - clean_ens))) > tol:
            raise M14BExperimentError(f"K03 schedule cache clean mismatch: {key}")
        schedule_count += 1
        for sid in FROZEN_SCHEDULE_SCENARIOS:
            arr = sched_arrays[f"scenario_{sid}"]
            scenario_predictions[sid] = arr.astype(float).tolist()
            scen_entries[sid].append((key, _score_fold_preds(context, key, arr, f"REF_K03:{sid}:{key}")["c_index"]))
        for sid in FEATURE_BLOCK_DROPOUT_STRESSES:
            if sid in ("M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE"):
                scenario_predictions[sid] = None
            else:
                scenario_predictions[sid] = clean_ens.astype(float).tolist()
                scen_entries[sid].append(
                    (key, _score_fold_preds(context, key, clean_ens, f"REF_K03:{sid}:{key}")["c_index"])
                )
        folds[key] = {
            "clean": clean_ens,
            "clean_score": clean_score,
            "scenario_predictions": scenario_predictions,
            "val_ids": val_ids,
            "component_norm_clean": comp_norm_clean,
            "component_raw_clean": comp_raw_clean,
            "component_train_ref": comp_train_ref,
            "component_frozen_norm": comp_frozen_norm,
            "component_normalizers": normalizers,
            "component_c_raw_train_ref": comp_train_ref_c,
            "component_c_raw_clean": comp_raw_clean_c,
            "component_c_raw_frozen": comp_frozen_raw_c,
        }
    if checkpoint_count != int(ref["expected_component_checkpoints"]):
        raise M14BExperimentError("Expected 45 M7 component checkpoints verified")
    if schedule_count != int(ref["expected_schedule_caches"]):
        raise M14BExperimentError("Expected 15 K03 schedule caches verified")

    def _primary(rows: Sequence[tuple[tuple[int, int], float]]) -> tuple[float, dict[int, float]]:
        return _primary_from_rows(rows)

    clean_primary, rep_means = _primary(clean_entries)
    frozen_primary = {
        sid: _primary(scen_entries[sid])[0] for sid in FROZEN_ROBUSTNESS_SCENARIOS
    }
    schedule_primary = {
        sid: _primary(scen_entries[sid])[0] for sid in FROZEN_SCHEDULE_SCENARIOS
    }
    worst_frozen = min(frozen_primary, key=lambda s: (frozen_primary[s], s))
    worst_schedule = min(schedule_primary, key=lambda s: (schedule_primary[s], s))
    mean_frozen = float(np.mean(list(frozen_primary.values())))
    mean_schedule = float(np.mean(list(schedule_primary.values())))
    expected = context.config["expected_k03_reference"]
    checks = {
        "clean_primary": abs(clean_primary - expected["clean_primary"]) <= tol,
        "repeat_2027_primary": abs(rep_means[2027] - expected["repeat_2027_primary"]) <= tol,
        "worst_frozen_scenario": worst_frozen == expected["worst_frozen_scenario"],
        "worst_frozen_primary": abs(frozen_primary[worst_frozen] - expected["worst_frozen_primary"]) <= tol,
        "mean_frozen_primary": abs(mean_frozen - expected["mean_frozen_primary"]) <= tol,
        "worst_schedule_scenario": worst_schedule == expected["worst_schedule_scenario"],
        "worst_schedule_primary": abs(schedule_primary[worst_schedule] - expected["worst_schedule_primary"]) <= 1e-8,
        "mean_schedule_primary": abs(mean_schedule - expected["mean_schedule_primary"]) <= 1e-8,
    }
    if not all(checks.values()):
        raise M14BExperimentError(f"K03 reference reconstruction failed: {checks}")
    context.reference_folds = folds
    context.reference_metrics = {
        "status": "PASS",
        "all_reference_checks_passed": True,
        "checks": checks,
        "numerical_parity_tolerance": tol,
        "m7_component_checkpoints_verified": checkpoint_count,
        "k03_schedule_caches_verified": schedule_count,
        "reconstructed_clean_primary": clean_primary,
        "reconstructed_repeat_means": {str(k): v for k, v in sorted(rep_means.items())},
        "reconstructed_worst_frozen_scenario": worst_frozen,
        "reconstructed_worst_frozen_primary": frozen_primary[worst_frozen],
        "reconstructed_mean_frozen_primary": mean_frozen,
        "reconstructed_worst_schedule_scenario": worst_schedule,
        "reconstructed_worst_schedule_primary": schedule_primary[worst_schedule],
        "reconstructed_mean_schedule_primary": mean_schedule,
        "frozen_scenario_primaries": frozen_primary,
        "schedule_scenario_primaries": schedule_primary,
    }


# ---------------------------------------------------------------------------
# Component C stress scenario reconstruction (for prior stress + K03 aux)
# ---------------------------------------------------------------------------


def _component_c_scenarios(context: M14BContext, store: M14BFoldStore, key: tuple[int, int]) -> dict[str, list[float]]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_component_c(key, split_fp)
    if cached is not None:
        norms = cached.get("normalized_by_scenario")
        need = set(ALL_SCENARIOS) | set(TRANSFER_DIAGNOSTIC_SCENARIOS)
        if not isinstance(norms, dict) or not need.issubset(norms):
            raise M14BCheckpointError(f"Component C scenario cache incomplete for {key}")
        for sid in need:
            if len(norms[sid]) != len(meta["val_ids"]):
                raise M14BCheckpointError(f"Component C scenario prediction length mismatch {key}:{sid}")
        return norms
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    clean_transfer = context.transfer_raw_frames["clean"]
    cols = list(clean_transfer.columns)
    train_raw = _slice_by_ids(clean_transfer, train_ids, context.dev_ids)
    val_raw = _slice_by_ids(clean_transfer, val_ids, context.dev_ids)
    pre = build_clean_preprocessor(cols, feature_blocks=context.transfer_manifest_blocks, extra_aux_feature=False)
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m14b_comp_c:{key}")
    guard.assert_fit_ids(train_ids)
    pre.fit(train_raw)
    X_train = pre.transform(train_raw)
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    model = fit_component_c_linear(X_train, targets_train, prefix="M14B_K03_COMPONENT_C")
    raw_train_ref = np.asarray(model.predict(X_train), dtype=float)
    accepted_train_ref = np.asarray(context.reference_folds[key]["component_c_raw_train_ref"], dtype=float)
    diff_train = float(np.max(np.abs(raw_train_ref - accepted_train_ref)))
    norm_c = TrainingReferenceECDF.fit(raw_train_ref)
    X_val = pre.transform(val_raw)
    clean_val_raw = np.asarray(model.predict(X_val), dtype=float)
    accepted_clean_raw = np.asarray(context.reference_folds[key]["component_c_raw_clean"], dtype=float)
    diff_clean = float(np.max(np.abs(clean_val_raw - accepted_clean_raw)))
    clean_norm = np.asarray(norm_c.transform(clean_val_raw), dtype=float)
    accepted_clean_norm = np.asarray(
        context.reference_folds[key]["component_norm_clean"]["component_c_rank_transfer"], dtype=float
    )
    diff_clean_norm = float(np.max(np.abs(clean_norm - accepted_clean_norm)))
    parity = {
        "training_reference_max_abs_diff_vs_accepted": diff_train,
        "clean_raw_prediction_max_abs_diff_vs_accepted": diff_clean,
        "clean_normalized_prediction_max_abs_diff_vs_accepted": diff_clean_norm,
        "frozen_scenario_max_abs_raw_prediction_diff_vs_accepted": 0.0,
        "S03_input_ablation_uses_accepted_checkpoint_encoded_ablation_semantics": True,
    }
    if max(diff_train, diff_clean, diff_clean_norm) > 1e-9:
        raise M14BExperimentError(f"K03 component C clean parity failed for {key}: {parity}")
    normalized: dict[str, list[float]] = {}
    # Accepted clean/frozen predictions preserve reference semantics.
    normalized["clean"] = accepted_clean_norm.astype(float).tolist()
    for sid in FROZEN_ROBUSTNESS_SCENARIOS:
        accepted_norm = np.asarray(
            context.reference_folds[key]["component_frozen_norm"][sid]["component_c_rank_transfer"], dtype=float
        )
        if sid == "S03_input_ablation":
            # S03 input ablation is applied at the fitted encoded-matrix stage
            # (zeroing acquisition/categorical-missing-level encoded columns in M7);
            # accepted checkpoint predictions preserve that exact semantics.
            normalized[sid] = accepted_norm.astype(float).tolist()
            continue
        accepted_raw = np.asarray(context.reference_folds[key]["component_c_raw_frozen"][sid], dtype=float)
        val_raw_s = _slice_by_ids(context.transfer_raw_frames[sid], val_ids, context.dev_ids)
        raw_s = np.asarray(model.predict(pre.transform(val_raw_s)), dtype=float)
        d = float(np.max(np.abs(raw_s - accepted_raw)))
        parity["frozen_scenario_max_abs_raw_prediction_diff_vs_accepted"] = max(
            parity["frozen_scenario_max_abs_raw_prediction_diff_vs_accepted"], d
        )
        if d > 1e-9:
            raise M14BExperimentError(f"K03 component C frozen parity failed {key}:{sid}: diff={d}")
        normalized[sid] = accepted_norm.astype(float).tolist()
    # Schedule and prior-feature-block stresses: clean-fitted component C scored on stressed validation transfer features.
    stress_sids = list(FROZEN_SCHEDULE_SCENARIOS) + list(FEATURE_BLOCK_DROPOUT_STRESSES)
    for sid in stress_sids:
        if sid in ("M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT"):
            normalized[sid] = accepted_clean_norm.astype(float).tolist()
            continue
        val_raw_s = _slice_by_ids(context.transfer_raw_frames[sid], val_ids, context.dev_ids)
        raw_s = np.asarray(model.predict(pre.transform(val_raw_s)), dtype=float)
        norm_s = np.asarray(norm_c.transform(raw_s), dtype=float)
        if not bool(np.isfinite(norm_s).all()):
            raise M14BExperimentError(f"Non-finite K03 component C stress prediction {key}:{sid}")
        normalized[sid] = norm_s.astype(float).tolist()
    for sid in TRANSFER_DIAGNOSTIC_SCENARIOS:
        normalized[sid] = accepted_clean_norm.astype(float).tolist()
    store.save_component_c(key, split_fp, {
        "component_c_parity": parity,
        "normalized_by_scenario": normalized,
        "reference_formula": "accepted K03 component C clean/frozen normalized predictions; schedule/prior stresses from deterministic clean-fitted component C refit verified against accepted checkpoints",
    })
    return normalized


def _ensure_reference_prior_stresses(context: M14BContext, store: M14BFoldStore, key: tuple[int, int]) -> None:
    if key in context.reference_component_c_ready:
        return
    rf = context.reference_folds[key]
    norms_c = _component_c_scenarios(context, store, key)
    val_ids = list(rf["val_ids"])
    comp_a = np.asarray(rf["component_norm_clean"]["component_a_aft_ecog"], dtype=float)
    comp_b = np.asarray(rf["component_norm_clean"]["component_b_xgbcox_ecog"], dtype=float)
    for sid in ("M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE"):
        c = np.asarray(norms_c[sid], dtype=float)
        ens = (comp_a + comp_b + c) / 3.0
        if not bool(np.isfinite(ens).all()):
            raise M14BExperimentError(f"Non-finite reference prior-stress prediction {key}:{sid}")
        rf["scenario_predictions"][sid] = ens.astype(float).tolist()
    context.reference_component_c_ready.add(key)


# ---------------------------------------------------------------------------
# Feature frame construction and context preparation
# ---------------------------------------------------------------------------


def _build_rep_raw_frames(
    context: "M14BContext",
    *,
    space: str,
    blocks: Sequence[str] | None,
    frame_space: str | None,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    ds = build_m5_feature_dataset(
        context.dev_sources,
        feature_space=frame_space,
        blocks=list(blocks) if blocks is not None else None,
        acquisition_restricted=True,
    )
    if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(context.dev_ids):
        raise M14BExperimentError(f"{space} clean feature alignment mismatch")
    blocks_map = {str(k): str(v) for k, v in ds.manifest["feature_blocks"].items()}
    frames: dict[str, pd.DataFrame] = {"clean": ds.X.reset_index(drop=True)}
    for sid in ALL_SCENARIOS:
        ds_s = build_m5_feature_dataset(
            context.stress_sources[sid],
            feature_space=frame_space,
            blocks=list(blocks) if blocks is not None else None,
            acquisition_restricted=True,
        )
        if tuple(str(v) for v in ds_s.alignment.patient_ids) != tuple(context.dev_ids):
            raise M14BExperimentError(f"{space} stress feature alignment mismatch: {sid}")
        frames[sid] = ds_s.X.reset_index(drop=True)
    return frames, blocks_map


def prepare_context(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m14b_external_survival_transfer.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m14b",
) -> M14BContext:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m14b_config(cfg_path)
    verify_protected_evidence(root, config)
    fingerprint = hashlib.sha256(
        (config_sha + "|" + M14B_STARTING_CHECKPOINT).encode("utf-8")
    ).hexdigest()
    store = M14BFoldStore(
        Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root,
        fingerprint,
        config_sha,
    )
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    contract, bundle = verify_frozen_m3_framework(
        data,
        root / config["validation"]["m3_config_path"],
        root / config["validation"]["m3_fold_manifest_path"],
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M14BExperimentError("Frozen development/confirmation partition mismatch")
    if sha256_file(root / config["validation"]["m3_config_path"]) != config["validation"]["m3_config_sha256"]:
        raise M14BExperimentError("M3 config hash mismatch")
    if sha256_file(root / config["validation"]["m3_fold_manifest_path"]) != config["validation"]["m3_fold_manifest_sha256"]:
        raise M14BExperimentError("M3 manifest hash mismatch")
    k03_config, k03_sha = load_k03_config(root / config["reference_k03"]["config_path"])
    if k03_sha != config["reference_k03"]["config_sha256"]:
        raise M14BExperimentError("K03 config hash mismatch")
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M14BExperimentError("Development source alignment mismatch")
    raw_main = pd.read_csv(data / "train.csv", dtype=str)
    raw_main["USUBJID"] = raw_main["USUBJID"].astype(str)
    raw_map = {str(r["USUBJID"]): r for r in raw_main.to_dict("records")}
    raw_main_clean = pd.DataFrame([raw_map[p] for p in dev_ids], columns=list(raw_main.columns))
    dev_target_lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids, dev_sources.targets.event, dev_sources.targets.time
        )
    }
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(bundle.repeats, key=lambda x: int(x.repeat_index)):
        for fold in sorted(repeat.folds, key=lambda x: int(x.outer_fold)):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            inner_folds = []
            for inner in sorted(fold.inner_folds, key=lambda x: int(x.inner_fold)):
                inner_folds.append(
                    {
                        "inner_fold": int(inner.inner_fold),
                        "train_ids": sorted(str(v) for v in inner.training_ids),
                        "val_ids": sorted(str(v) for v in inner.validation_ids),
                        "split_fingerprint": str(getattr(inner, "fingerprint", "")),
                    }
                )
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "train_ids": sorted(str(v) for v in fold.training_ids),
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "inner_folds": inner_folds,
                "expected": contract.expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M14BExperimentError("Frozen fold count mismatch")
    protocol = _load_json(root / config["validation"]["m3_robustness_protocol_path"])
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(FROZEN_ROBUSTNESS_SCENARIOS) != set(scenario_specs):
        raise M14BExperimentError("Frozen robustness scenario set mismatch")
    schedule_defs = schedule_stress_catalog()
    if tuple(schedule_defs.keys()) != tuple(FROZEN_SCHEDULE_SCENARIOS):
        raise M14BExperimentError("Frozen schedule scenario set mismatch")
    stress_sources: dict[str, M5FeatureSources] = {"clean": dev_sources}
    for sid in ALL_SCENARIOS:
        stressed_sources, _raw, _meta = apply_m12c_stress(
            dev_sources=dev_sources,
            raw_main_clean=raw_main_clean,
            scenario_id=sid,
            scenario_specs=scenario_specs,
            schedule_defs=schedule_defs,
        )
        stress_sources[sid] = stressed_sources
    # Construct compact/transfer raw frames. The accepted compact raw blocks are
    # clinical_baseline + ecog; the transfer raw space is F_SHARED_TRANSFER_V2.
    probe_compact = build_m5_feature_dataset(
        dev_sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
    )
    compact_cols = list(probe_compact.X.columns)
    compact_blocks = {str(k): str(v) for k, v in probe_compact.manifest["feature_blocks"].items()}
    compact_frames: dict[str, pd.DataFrame] = {"clean": probe_compact.X.reset_index(drop=True)}
    for sid in ALL_SCENARIOS:
        ds_s = build_m5_feature_dataset(
            stress_sources[sid], blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
        )
        if tuple(str(v) for v in ds_s.alignment.patient_ids) != tuple(dev_ids):
            raise M14BExperimentError(f"COMPACT stress feature alignment mismatch: {sid}")
        compact_frames[sid] = ds_s.X.reset_index(drop=True)
    probe_transfer = build_m5_feature_dataset(
        dev_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
    )
    transfer_cols = list(probe_transfer.X.columns)
    transfer_blocks = {str(k): str(v) for k, v in probe_transfer.manifest["feature_blocks"].items()}
    transfer_frames: dict[str, pd.DataFrame] = {"clean": probe_transfer.X.reset_index(drop=True)}
    for sid in ALL_SCENARIOS:
        ds_s = build_m5_feature_dataset(
            stress_sources[sid], feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
        )
        if tuple(str(v) for v in ds_s.alignment.patient_ids) != tuple(dev_ids):
            raise M14BExperimentError(f"TRANSFER stress feature alignment mismatch: {sid}")
        transfer_frames[sid] = ds_s.X.reset_index(drop=True)

    def _common_from_transfer(frame: pd.DataFrame) -> pd.DataFrame:
        needed = [
            "age_group",
            "ecog_baseline",
            "histologic_grade_ordinal",
            "histologic_grade_unknown",
            "vs_bmi_baseline",
        ]
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            raise M14BExperimentError(f"Transfer raw frame missing common source columns: {missing}")
        return build_registry_common_raw(frame.loc[:, needed])

    common_raw_frames: dict[str, pd.DataFrame] = {}
    for sid in ["clean"] + list(ALL_SCENARIOS):
        frame = transfer_frames[sid]
        common_raw_frames[sid] = _common_from_transfer(frame)
    common_diag_frame = build_registry_common_raw(
        transfer_frames["clean"][
            [
                "age_group", "ecog_baseline", "histologic_grade_ordinal",
                "histologic_grade_unknown", "vs_bmi_baseline",
            ]
        ],
        unsupported_as_missing_diagnostic=True,
    )

    # Stage A / Stage B external qualification (private data remain in memory only).
    asset_summary = verify_e10_assets(root, config)
    tables = load_e10_tables(root, config)
    endpoint_summary = build_e10_endpoint_summary(tables)
    endpoint_summary["asset_verification"] = asset_summary
    dataset_primary = build_e10_dataset(tables, cutoff="20250530", endpoint="documented_progression")
    dataset_sensitivity = build_e10_dataset(tables, cutoff="20240330", endpoint="documented_progression")
    dataset_last_assess = build_e10_dataset(tables, cutoff="20250530", endpoint="last_assessment_censor")
    endpoint_summary["last_assessment_sensitivity_landmark_n_built"] = int(len(dataset_last_assess))
    endpoint_summary["last_assessment_sensitivity_events_built"] = int(dataset_last_assess["event"].sum())

    ext_root = store.external_root
    meta_path = ext_root / "external_models_meta.json"
    if meta_path.is_file():
        external_models = load_external_models(ext_root)
    else:
        external_models = fit_external_transfer_models(dataset_primary, source_label="E10_primary_20250530")
        save_external_models(external_models, ext_root)
    ext_meta = _load_json(ext_root / "external_models_meta.json")
    external_validation = run_external_source_validation(
        dataset_primary, dataset_sensitivity=dataset_sensitivity
    )
    external_validation["final_frozen_external_models"] = {
        "model_fingerprint": external_models.model_fingerprint,
        "training_summary": external_models.training_summary,
        "checkpoint_payload_sha256": ext_meta.get("payload_sha256"),
        "fitted_on": "all eligible E10 Day-99 landmark documented-progression patients (primary 20250530 cutoff)",
        "source_validation_outcomes_used_for_registry_transfer_tuning": False,
    }
    common_support = build_common_support_diagnostics(
        registry_raw_m5_frame=transfer_frames["clean"][
            [
                "age_group", "ecog_baseline", "histologic_grade_ordinal",
                "histologic_grade_unknown", "vs_bmi_baseline",
            ]
        ],
        e10_landmark_adsl=e10_landmark_baseline_frame(tables, cutoff="20250530"),
    )
    common_support["registry_development_patients"] = int(len(dev_ids))
    common_support["e10_landmark_patients"] = int(len(dataset_primary))
    context = M14BContext(
        repo_root=root,
        data_root=data,
        artifacts_root=Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root,
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        k03_config=k03_config,
        k03_config_sha=k03_sha,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        dev_sources=dev_sources,
        raw_main_clean=raw_main_clean,
        dev_target_lookup=dev_target_lookup,
        fold_index=fold_index,
        scenario_specs=scenario_specs,
        schedule_defs=schedule_defs,
        stress_sources=stress_sources,
        compact_raw_frames=compact_frames,
        transfer_raw_frames=transfer_frames,
        common_raw_frames=common_raw_frames,
        common_diag_frame=common_diag_frame,
        compact_manifest_blocks=compact_blocks,
        transfer_manifest_blocks=transfer_blocks,
        reference_folds={},
        reference_metrics={},
        external_models=external_models,
        external_models_meta=ext_meta,
        external_validation=external_validation,
        endpoint_summary=endpoint_summary,
        support_diagnostics=common_support,
        strata_by_id={str(row["USUBJID"]): str(row["cell"]) for _, row in bundle.labeled.iterrows()},
        store=store,
    )
    _load_reference_folds(context, store)
    return context


# ---------------------------------------------------------------------------
# Registry reduced controls, prior transfer, inner-fold OOF auxiliary score
# ---------------------------------------------------------------------------


def _fit_reduced_cox(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    prior_center: Mapping[str, float],
    model_id: str,
) -> Any:
    model = fit_clinically_regularized_cox_numpy(
        X_train,
        targets,
        model_id=model_id,
        config_id=f"{model_id}_fixed",
        penalizer=E_COX_PENALIZER,
        l1_ratio=0.0,
        prior_center={c: float(prior_center[c]) for c in COMMON_FEATURES},
    )
    if model.diagnostics.get("convergence_status") != "converged":
        raise M14BExperimentError(f"Reduced Cox model did not converge: {model_id}")
    return model


def _fit_reduced_xgb(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
) -> Any:
    return fit_xgboost_cox_model(
        X_train,
        targets,
        model_id=model_id,
        config_id=f"{model_id}_fixed",
        params=dict(XGBOOST_COX_PARAMS),
    )


def _predict_ecdf_normalized(
    model: Any,
    X_train: pd.DataFrame,
    X_validation_by_scenario: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    raw_train = np.asarray(model.predict(X_train), dtype=float).reshape(-1)
    if not bool(np.isfinite(raw_train).all()):
        raise M14BExperimentError("Non-finite reduced model training prediction")
    ref = TrainingReferenceECDF.fit(raw_train)
    out: dict[str, np.ndarray] = {}
    for sid, frame in X_validation_by_scenario.items():
        raw = np.asarray(model.predict(frame), dtype=float).reshape(-1)
        if not bool(np.isfinite(raw).all()):
            raise M14BExperimentError(f"Non-finite reduced model validation prediction: {sid}")
        norm = np.asarray(ref.transform(raw), dtype=float)
        if norm.min() < -1e-12 or norm.max() > 1.0 + 1e-12:
            raise M14BExperimentError(f"Reduced model normalized prediction outside [0,1]: {sid}")
        out[sid] = norm
    return out, raw_train


def _prior_center_transfer(
    X_train_preprocessed: pd.DataFrame,
    external_model: ExternalTransferModels,
) -> tuple[dict[str, float], dict[str, Any]]:
    cox = external_model.e_cox
    if tuple(cox.feature_columns) != tuple(COMMON_FEATURES):
        raise M14BExperimentError("External E_COX feature coding differs from strict common representation")
    beta_raw_ext = np.asarray(cox.beta_raw, dtype=float).reshape(-1)
    sd_reg = np.asarray(X_train_preprocessed.to_numpy(dtype=float).std(axis=0, ddof=1), dtype=float)
    if not bool(np.isfinite(sd_reg).all()) or bool((sd_reg <= 0).any()):
        raise M14BExperimentError("Registry training common feature has zero variance")
    prior_vec = float(PRIOR_CENTER_FACTOR) * beta_raw_ext * sd_reg
    prior_center = {c: float(prior_vec[i]) for i, c in enumerate(COMMON_FEATURES)}
    implied_raw_slopes = prior_vec / sd_reg
    max_equiv_diff = float(np.max(np.abs(implied_raw_slopes - 0.5 * beta_raw_ext)))
    if max_equiv_diff > 1e-12:
        raise M14BExperimentError("Prior coefficient unit equivalence verification failed")
    meta = {
        "external_cox_beta_standardized": [float(v) for v in cox.beta_std],
        "external_cox_feature_std": [float(v) for v in cox.feature_std],
        "external_cox_beta_raw_scale": [float(v) for v in beta_raw_ext],
        "registry_training_feature_std": [float(v) for v in sd_reg],
        "prior_factor": float(PRIOR_CENTER_FACTOR),
        "prior_center_registry_standardized_space": [float(v) for v in prior_vec],
        "implied_raw_scale_prior_slopes": [float(v) for v in implied_raw_slopes],
        "expected_half_external_raw_slopes": [float(v) for v in 0.5 * beta_raw_ext],
        "max_abs_unit_equivalence_difference": max_equiv_diff,
        "feature_coding_units_verified_identical": True,
        "unit_conversion_formula": "mu_reg_std_j = 0.5 * beta_raw_ext_j * sd_reg_j where beta_raw_ext = beta_std_ext / sd_ext; implies raw slope = 0.5*beta_raw_ext_j",
    }
    return prior_center, meta


def _inner_oof_registry_auxiliary_score(
    context: M14BContext,
    key: tuple[int, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strictly inner-fold OOF registry reduced prognostic score for outer-training rows."""

    meta = context.fold_index[key]
    outer_train_ids = list(meta["train_ids"])
    clean_raw = context.common_raw_frames["clean"]
    scores_by_id: dict[str, float] = {}
    fold_meta = []
    for inner in meta["inner_folds"]:
        inner_train_ids = list(inner["train_ids"])
        inner_val_ids = list(inner["val_ids"])
        if set(inner_train_ids) & set(inner_val_ids):
            raise M14BExperimentError("Inner fold train/validation overlap")
        if not set(inner_train_ids).issubset(set(outer_train_ids)) or not set(inner_val_ids).issubset(set(outer_train_ids)):
            raise M14BExperimentError("Inner fold IDs leak outside outer-training partition")
        tr_raw = _slice_by_ids(clean_raw, inner_train_ids, context.dev_ids)
        va_raw = _slice_by_ids(clean_raw, inner_val_ids, context.dev_ids)
        pre = CommonFeaturePreprocessor().fit(tr_raw)
        X_tr = pre.transform(tr_raw)
        X_va = pre.transform(va_raw)
        targets = SurvivalTargets(
            event=np.asarray([context.dev_target_lookup[p][0] for p in inner_train_ids], dtype=int),
            time=np.asarray([context.dev_target_lookup[p][1] for p in inner_train_ids], dtype=float),
        )
        cox = _fit_reduced_cox(
            X_tr, targets, prior_center={c: 0.0 for c in COMMON_FEATURES}, model_id="M14B_INNER_R_CTRL_COX"
        )
        cox_tr_raw = np.asarray(cox.predict(X_tr), dtype=float)
        cox_ref = TrainingReferenceECDF.fit(cox_tr_raw)
        cox_va_norm = np.asarray(cox_ref.transform(cox.predict(X_va)), dtype=float)
        xgb = _fit_reduced_xgb(X_tr, targets, model_id="M14B_INNER_R_CTRL_XGB")
        xgb_tr_raw = np.asarray(xgb.predict(X_tr), dtype=float)
        xgb_ref = TrainingReferenceECDF.fit(xgb_tr_raw)
        xgb_va_norm = np.asarray(xgb_ref.transform(xgb.predict(X_va)), dtype=float)
        combined = 0.5 * cox_va_norm + 0.5 * xgb_va_norm
        for pid, value in zip(inner_val_ids, combined.tolist()):
            if pid in scores_by_id:
                raise M14BExperimentError("Duplicate inner OOF score assignment")
            scores_by_id[pid] = float(value)
        fold_meta.append(
            {
                "inner_fold": int(inner["inner_fold"]),
                "inner_train_n": int(len(inner_train_ids)),
                "inner_val_n": int(len(inner_val_ids)),
                "cox_validation_min": float(cox_va_norm.min()),
                "cox_validation_max": float(cox_va_norm.max()),
                "xgb_validation_min": float(xgb_va_norm.min()),
                "xgb_validation_max": float(xgb_va_norm.max()),
            }
        )
    if set(scores_by_id) != set(outer_train_ids) or len(scores_by_id) != len(outer_train_ids):
        raise M14BExperimentError("Inner OOF auxiliary score does not cover every outer-training patient exactly once")
    arr = np.asarray([scores_by_id[p] for p in outer_train_ids], dtype=float)
    if not bool(np.isfinite(arr).all()) or arr.min() < -1e-12 or arr.max() > 1.0 + 1e-12:
        raise M14BExperimentError("Invalid inner OOF registry auxiliary scores")
    diag = {
        "definition": "0.5*inner_oof_R_CTRL_COX_normalized + 0.5*inner_oof_R_CTRL_XGB_normalized; strictly inner-fold OOF within outer-training rows; each inner fold refits preprocessing and normalization reference on inner-training only",
        "n_outer_training_rows": int(len(outer_train_ids)),
        "inner_folds": fold_meta,
        "self_target_exposure_prohibited": True,
        "validation_or_confirmation_outcomes_used": False,
    }
    return arr, diag


# ---------------------------------------------------------------------------
# Per-fold locked panel candidate computation (with resumable checkpoints)
# ---------------------------------------------------------------------------


def _validate_payload_arrays(
    payload: Mapping[str, Any],
    *,
    expected_n: int,
    candidate_id: str,
) -> None:
    clean = np.asarray(payload.get("clean_predictions", []), dtype=float)
    if len(clean) != expected_n or not bool(np.isfinite(clean).all()):
        raise M14BCheckpointError(f"Candidate clean prediction invalid/length mismatch: {candidate_id}")
    if clean.min() < -1e-12 or clean.max() > 1.0 + 1e-12:
        raise M14BCheckpointError(f"Candidate clean prediction outside [0,1]: {candidate_id}")
    scen = payload.get("scenario_predictions", {})
    if set(scen) != set(ALL_SCENARIOS):
        raise M14BCheckpointError(f"Candidate scenario keys mismatch: {candidate_id}")
    for sid in ALL_SCENARIOS:
        arr = np.asarray(scen[sid], dtype=float)
        if len(arr) != expected_n or not bool(np.isfinite(arr).all()):
            raise M14BCheckpointError(f"Candidate scenario invalid/length mismatch: {candidate_id}:{sid}")
        if arr.min() < -1e-12 or arr.max() > 1.0 + 1e-12:
            raise M14BCheckpointError(f"Candidate scenario outside [0,1]: {candidate_id}:{sid}")
    diag = payload.get("transfer_diagnostic_predictions", {})
    if set(diag) != set(TRANSFER_DIAGNOSTIC_SCENARIOS):
        raise M14BCheckpointError(f"Candidate transfer diagnostic keys mismatch: {candidate_id}")
    for sid in TRANSFER_DIAGNOSTIC_SCENARIOS:
        arr = np.asarray(diag[sid], dtype=float)
        if len(arr) != expected_n or not bool(np.isfinite(arr).all()):
            raise M14BCheckpointError(f"Candidate transfer diagnostic invalid: {candidate_id}:{sid}")
        if arr.min() < -1e-12 or arr.max() > 1.0 + 1e-12:
            raise M14BCheckpointError(f"Candidate transfer diagnostic outside [0,1]: {candidate_id}:{sid}")


def _to_float_list(arr: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(arr, dtype=float).reshape(-1)]


def compute_fold_candidates(
    context: M14BContext,
    store: M14BFoldStore,
    key: tuple[int, int],
    candidate_ids: Sequence[str],
    *,
    external_models_override: ExternalTransferModels | None = None,
    save_checkpoints: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compute clean+scenario+transfer-diagnostic predictions for requested panel rows."""

    meta = context.fold_index[key]
    expected_n = len(meta["val_ids"])
    split_fp = str(meta["expected"]["fingerprint"])
    requested = list(dict.fromkeys(str(c) for c in candidate_ids))
    for cid in requested:
        if cid not in PANEL_ORDER:
            raise M14BExperimentError(f"Unknown M14B panel candidate: {cid}")
    payloads: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    use_cache = save_checkpoints and external_models_override is None
    for cid in requested:
        cached = store.load_candidate(cid, key, split_fp) if use_cache else None
        if cached is not None:
            _validate_payload_arrays(cached, expected_n=expected_n, candidate_id=cid)
            payloads[cid] = cached
        else:
            missing.append(cid)
    if not missing:
        return payloads

    # Component C stress scenarios and reference prior-stress completion are needed
    # for all panel rows (reference and K03-based candidates).
    comp_c_norm = _component_c_scenarios(context, store, key)
    _ensure_reference_prior_stresses(context, store, key)
    rf = context.reference_folds[key]
    ref_clean = np.asarray(rf["clean"], dtype=float)
    ref_scenarios = {sid: np.asarray(rf["scenario_predictions"][sid], dtype=float) for sid in ALL_SCENARIOS}
    ref_diag = {sid: ref_clean.copy() for sid in TRANSFER_DIAGNOSTIC_SCENARIOS}
    ref_payload = {
        "schema_version": "m14b-fold-checkpoint-v1",
        "experiment_fingerprint": context.fingerprint,
        "candidate_id": "REF_K03",
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "split_fingerprint": split_fp,
        "clean_predictions": _to_float_list(ref_clean),
        "scenario_predictions": {sid: _to_float_list(ref_scenarios[sid]) for sid in ALL_SCENARIOS},
        "transfer_diagnostic_predictions": {sid: _to_float_list(ref_diag[sid]) for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
        "reference_note": "accepted K03 reconstructed from verified M7 checkpoints and schedule caches; transfer diagnostic not applicable/unaffected because K03 does not ingest the external common representation",
    }
    if "REF_K03" in missing:
        _validate_payload_arrays(ref_payload, expected_n=expected_n, candidate_id="REF_K03")
        if save_checkpoints:
            saved_ref = store.save_candidate("REF_K03", key, split_fp, {
                "clean_predictions": ref_payload["clean_predictions"],
                "scenario_predictions": ref_payload["scenario_predictions"],
                "transfer_diagnostic_predictions": ref_payload["transfer_diagnostic_predictions"],
                "reference_note": ref_payload["reference_note"],
            })
            payloads["REF_K03"] = saved_ref
        else:
            payloads["REF_K03"] = ref_payload
        missing = [c for c in missing if c != "REF_K03"]
    if not missing:
        return payloads

    ext_models = external_models_override if external_models_override is not None else context.external_models
    diag_key = TRANSFER_DIAGNOSTIC_SCENARIOS[0]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    clean_common = context.common_raw_frames["clean"]
    train_common_raw = _slice_by_ids(clean_common, train_ids, context.dev_ids)
    pre_common = CommonFeaturePreprocessor().fit(train_common_raw)
    if external_models_override is None:
        context.fold_common_preproc[key] = pre_common
    X_train_common = pre_common.transform(train_common_raw)
    # Validation common features transformed with clean outer-training preprocessor.
    X_val_common: dict[str, pd.DataFrame] = {}
    for sid in ["clean"] + list(ALL_SCENARIOS):
        raw = _slice_by_ids(context.common_raw_frames[sid], val_ids, context.dev_ids)
        X_val_common[sid] = pre_common.transform(raw)
    diag_common_raw = _slice_by_ids(context.common_diag_frame, val_ids, context.dev_ids)
    X_val_common[diag_key] = pre_common.transform(diag_common_raw)

    targets_train_registry = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    needs_reduced = bool(
        set(missing)
        & {
            "R_CTRL_COX", "R_CTRL_XGB", "R_PRIOR_COX",
            "ENS_R_CTRL_COX20", "ENS_R_CTRL_XGB20", "ENS_R_PRIOR_COX20",
            "E_COX_ONLY", "E_XGB_ONLY", "ENS_E_COX20", "ENS_E_XGB20",
            "K03_AUX_REGISTRY",
        }
    )
    reduced_components: dict[str, dict[str, np.ndarray]] = {}
    reduced_norm_clean: dict[str, np.ndarray] = {}
    reduced_raw_clean_predictions: dict[str, np.ndarray] = {}
    prior_meta: dict[str, Any] = {}
    reduced_meta: dict[str, Any] = {}
    if needs_reduced:
        model_r_cox = _fit_reduced_cox(
            X_train_common,
            targets_train_registry,
            prior_center={c: 0.0 for c in COMMON_FEATURES},
            model_id="M14B_R_CTRL_COX",
        )
        cox_arrays, cox_train_raw = _predict_ecdf_normalized(
            model_r_cox, X_train_common, X_val_common
        )
        reduced_components["R_CTRL_COX"] = cox_arrays
        reduced_norm_clean["R_CTRL_COX"] = cox_arrays["clean"]
        model_r_xgb = _fit_reduced_xgb(X_train_common, targets_train_registry, model_id="M14B_R_CTRL_XGB")
        xgb_arrays, xgb_train_raw = _predict_ecdf_normalized(
            model_r_xgb, X_train_common, X_val_common
        )
        reduced_components["R_CTRL_XGB"] = xgb_arrays
        reduced_norm_clean["R_CTRL_XGB"] = xgb_arrays["clean"]
        prior_center, prior_meta = _prior_center_transfer(X_train_common, ext_models)
        model_r_prior = _fit_reduced_cox(
            X_train_common,
            targets_train_registry,
            prior_center=prior_center,
            model_id="M14B_R_PRIOR_COX",
        )
        prior_arrays, prior_train_raw = _predict_ecdf_normalized(
            model_r_prior, X_train_common, X_val_common
        )
        reduced_components["R_PRIOR_COX"] = prior_arrays
        reduced_norm_clean["R_PRIOR_COX"] = prior_arrays["clean"]
        reduced_meta = {
            "preprocessing": pre_common.describe(),
            "prior_center_transfer": prior_meta,
            "r_ctrl_cox": {
                "model_id": "M14B_R_CTRL_COX",
                "penalizer": E_COX_PENALIZER,
                "prior_center": {c: 0.0 for c in COMMON_FEATURES},
                "diagnostics": dict(model_r_cox.diagnostics),
            },
            "r_ctrl_xgb": {
                "model_id": "M14B_R_CTRL_XGB",
                "model_params": dict(XGBOOST_COX_PARAMS),
                "diagnostics": dict(model_r_xgb.diagnostics),
            },
            "r_prior_cox": {
                "model_id": "M14B_R_PRIOR_COX",
                "penalizer": E_COX_PENALIZER,
                "prior_center_standardized": {c: float(v) for c, v in prior_center.items()},
                "diagnostics": dict(model_r_prior.diagnostics),
            },
        }

    if set(missing) & {"E_COX_ONLY", "E_XGB_ONLY", "ENS_E_COX20", "ENS_E_XGB20"} or "K03_AUX_E10" in missing:
        ext_comp_by_sid: dict[str, dict[str, np.ndarray]] = {}
        for sid in ["clean"] + list(ALL_SCENARIOS) + [diag_key]:
            ext_comp_by_sid[sid] = ext_models.predict_components(X_val_common[sid])
        ext_train_comp = ext_models.predict_components(X_train_common)
    else:
        ext_comp_by_sid = {}
        ext_train_comp = {}

    # Construct each requested candidate payload.
    for cid in missing:
        if cid in ("R_CTRL_COX", "R_CTRL_XGB", "R_PRIOR_COX"):
            arrays = reduced_components[cid]
            payload = {
                "clean_predictions": _to_float_list(arrays["clean"]),
                "scenario_predictions": {sid: _to_float_list(arrays[sid]) for sid in ALL_SCENARIOS},
                "transfer_diagnostic_predictions": {sid: _to_float_list(arrays[sid]) for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
                "family": f"registry_reduced_{cid}",
                "representation": "M14B_STRICT_COMMON_V1",
                "diagnostics": {
                    "preprocessing": pre_common.describe(),
                    **({"prior_center_transfer": prior_meta} if cid == "R_PRIOR_COX" else {}),
                },
            }
        elif cid in ("E_COX_ONLY", "E_XGB_ONLY"):
            key_name = "e_cox_norm" if cid == "E_COX_ONLY" else "e_xgb_norm"
            payload = {
                "clean_predictions": _to_float_list(ext_comp_by_sid["clean"][key_name]),
                "scenario_predictions": {sid: _to_float_list(ext_comp_by_sid[sid][key_name]) for sid in ALL_SCENARIOS},
                "transfer_diagnostic_predictions": {sid: _to_float_list(ext_comp_by_sid[sid][key_name]) for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
                "family": f"external_frozen_{cid}",
                "representation": "M14B_STRICT_COMMON_V1",
                "diagnostics": {
                    "external_model_fingerprint": ext_models.model_fingerprint,
                    "frozen_external_parameters_not_refit_on_registry": True,
                    "external_training_reference_normalization": True,
                    "fold_local_registry_input_preprocessing_only": True,
                    "preprocessing": pre_common.describe(),
                },
            }
        elif cid in ("ENS_R_CTRL_COX20", "ENS_R_CTRL_XGB20", "ENS_R_PRIOR_COX20", "ENS_E_COX20", "ENS_E_XGB20"):
            if cid == "ENS_R_CTRL_COX20":
                comp_arrays = reduced_components["R_CTRL_COX"]
                comp_label = "R_CTRL_COX"
            elif cid == "ENS_R_CTRL_XGB20":
                comp_arrays = reduced_components["R_CTRL_XGB"]
                comp_label = "R_CTRL_XGB"
            elif cid == "ENS_R_PRIOR_COX20":
                comp_arrays = reduced_components["R_PRIOR_COX"]
                comp_label = "R_PRIOR_COX"
            elif cid == "ENS_E_COX20":
                comp_arrays = {sid: ext_comp_by_sid[sid]["e_cox_norm"] for sid in ext_comp_by_sid}
                comp_label = "E_COX_ONLY"
            else:
                comp_arrays = {sid: ext_comp_by_sid[sid]["e_xgb_norm"] for sid in ext_comp_by_sid}
                comp_label = "E_XGB_ONLY"
            scen = {
                sid: 0.8 * ref_scenarios[sid] + 0.2 * np.asarray(comp_arrays[sid], dtype=float)
                for sid in ALL_SCENARIOS
            }
            clean_ens = 0.8 * ref_clean + 0.2 * np.asarray(comp_arrays["clean"], dtype=float)
            diag = {
                sid: 0.8 * ref_diag[sid] + 0.2 * np.asarray(comp_arrays[sid], dtype=float)
                for sid in TRANSFER_DIAGNOSTIC_SCENARIOS
            }
            payload = {
                "clean_predictions": _to_float_list(clean_ens),
                "scenario_predictions": {sid: _to_float_list(scen[sid]) for sid in ALL_SCENARIOS},
                "transfer_diagnostic_predictions": {sid: _to_float_list(diag[sid]) for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
                "family": "fixed_80_20_k03_plus_reduced_or_external_component",
                "representation": "accepted K03 + M14B_STRICT_COMMON_V1 component",
                "component_candidate": comp_label,
                "ensemble_weights": {"k03_reference": 0.8, "component": 0.2},
                "diagnostics": {
                    "normalization": "K03 reference already training-reference ECDF normalized; reduced component normalized by outer-training reference ECDF, external component by fixed external training-reference ECDF; no validation-rank normalization and no second normalization",
                },
            }
        elif cid == "K03_AUX_E10":
            val_compact = {
                sid: _slice_by_ids(context.compact_raw_frames[sid], val_ids, context.dev_ids)
                for sid in ["clean"] + list(ALL_SCENARIOS)
            }
            val_compact[diag_key] = _slice_by_ids(context.compact_raw_frames["clean"], val_ids, context.dev_ids)
            aux_val = {sid: ext_comp_by_sid[sid]["e10_primary_score"] for sid in ["clean"] + list(ALL_SCENARIOS) + [diag_key]}
            aux_train = ext_train_comp["e10_primary_score"]
            comp_c_for_aux = {sid: np.asarray(comp_c_norm[sid], dtype=float) for sid in ["clean"] + list(ALL_SCENARIOS)}
            comp_c_for_aux[diag_key] = np.asarray(comp_c_norm["clean"], dtype=float)
            fit = fit_k03_auxiliary_components(
                train_compact_raw=_slice_by_ids(context.compact_raw_frames["clean"], train_ids, context.dev_ids),
                train_compact_manifest_blocks=context.compact_manifest_blocks,
                val_compact_raw_by_scenario=val_compact,
                aux_train=aux_train,
                aux_val_by_scenario=aux_val,
                targets_train=targets_train_registry,
                component_c_norm_by_scenario=comp_c_for_aux,
                scenario_ids=["clean"] + list(ALL_SCENARIOS) + [diag_key],
            )
            ens = fit["ensemble"]
            payload = {
                "clean_predictions": _to_float_list(ens["clean"]),
                "scenario_predictions": {sid: _to_float_list(ens[sid]) for sid in ALL_SCENARIOS},
                "transfer_diagnostic_predictions": {sid: _to_float_list(ens[sid]) for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
                "family": "k03_augmented_component_a_b_external_prognostic_score",
                "representation": "accepted K03 compact features + one frozen E10 prognostic score",
                "auxiliary_score": "frozen E10 external primary score 0.5*E_COX_training_ref_ECDF_norm + 0.5*E_XGB_arm_training_ref_ECDF_equal_arm_average",
                "diagnostics": {
                    **fit["diagnostics"],
                    "external_score_model_fingerprint": ext_models.model_fingerprint,
                    "fold_local_registry_preprocessing_for_auxiliary_score": pre_common.describe(),
                    "auxiliary_score_frozen_external_parameters": True,
                    "component_c_unchanged": True,
                },
            }
        elif cid == "K03_AUX_REGISTRY":
            aux_train, inner_meta = _inner_oof_registry_auxiliary_score(context, key)
            # Outer-validation auxiliary scores from complete outer-training fitted reduced models.
            aux_val = {
                sid: 0.5 * reduced_components["R_CTRL_COX"][sid] + 0.5 * reduced_components["R_CTRL_XGB"][sid]
                for sid in ["clean"] + list(ALL_SCENARIOS) + [diag_key]
            }
            val_compact = {
                sid: _slice_by_ids(context.compact_raw_frames[sid], val_ids, context.dev_ids)
                for sid in ["clean"] + list(ALL_SCENARIOS)
            }
            val_compact[diag_key] = _slice_by_ids(context.compact_raw_frames["clean"], val_ids, context.dev_ids)
            comp_c_for_aux = {sid: np.asarray(comp_c_norm[sid], dtype=float) for sid in ["clean"] + list(ALL_SCENARIOS)}
            comp_c_for_aux[diag_key] = np.asarray(comp_c_norm["clean"], dtype=float)
            fit = fit_k03_auxiliary_components(
                train_compact_raw=_slice_by_ids(context.compact_raw_frames["clean"], train_ids, context.dev_ids),
                train_compact_manifest_blocks=context.compact_manifest_blocks,
                val_compact_raw_by_scenario=val_compact,
                aux_train=aux_train,
                aux_val_by_scenario=aux_val,
                targets_train=targets_train_registry,
                component_c_norm_by_scenario=comp_c_for_aux,
                scenario_ids=["clean"] + list(ALL_SCENARIOS) + [diag_key],
            )
            ens = fit["ensemble"]
            payload = {
                "clean_predictions": _to_float_list(ens["clean"]),
                "scenario_predictions": {sid: _to_float_list(ens[sid]) for sid in ALL_SCENARIOS},
                "transfer_diagnostic_predictions": {sid: _to_float_list(ens[sid]) for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
                "family": "k03_augmented_component_a_b_inner_oof_registry_prognostic_score",
                "representation": "accepted K03 compact features + one registry-derived reduced prognostic score",
                "auxiliary_score": "0.5*inner_oof_R_CTRL_COX_normalized + 0.5*inner_oof_R_CTRL_XGB_normalized for outer-training rows; complete outer-training fitted models for outer-validation rows",
                "diagnostics": {
                    **fit["diagnostics"],
                    "inner_oof_auxiliary_score": inner_meta,
                    "outer_training_reference_normalization_only": True,
                    "self_target_exposure_prohibited": True,
                    "component_c_unchanged": True,
                },
            }
        else:
            raise M14BExperimentError(f"Unsupported candidate computation: {cid}")

        _validate_payload_arrays(payload, expected_n=expected_n, candidate_id=cid)
        if save_checkpoints:
            saved = store.save_candidate(
                cid,
                key,
                split_fp,
                {
                    "clean_predictions": payload["clean_predictions"],
                    "scenario_predictions": payload["scenario_predictions"],
                    "transfer_diagnostic_predictions": payload["transfer_diagnostic_predictions"],
                    "family": payload.get("family"),
                    "representation": payload.get("representation"),
                    "diagnostics": payload.get("diagnostics", {}),
                },
            )
            payloads[cid] = saved
        else:
            payloads[cid] = payload
    return payloads


# ---------------------------------------------------------------------------
# Locked panel aggregation, route assessment, bootstrap and diagnostics
# ---------------------------------------------------------------------------


def _fold_key_str(key: tuple[int, int]) -> str:
    return f"{int(key[0])}:{int(key[1])}"


def load_panel_predictions(
    context: M14BContext,
    store: M14BFoldStore,
    keys: Sequence[tuple[int, int]],
    candidate_ids: Sequence[str],
) -> dict[str, dict[tuple[int, int], dict[str, Any]]]:
    panel: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in candidate_ids}
    for key in keys:
        meta = context.fold_index[key]
        split_fp = str(meta["expected"]["fingerprint"])
        expected_n = len(meta["val_ids"])
        for cid in candidate_ids:
            cached = store.load_candidate(cid, key, split_fp)
            if cached is None:
                raise M14BCheckpointError(f"Missing candidate checkpoint {cid}:{key}")
            _validate_payload_arrays(cached, expected_n=expected_n, candidate_id=cid)
            panel[cid][key] = {
                "clean": np.asarray(cached["clean_predictions"], dtype=float),
                "scenarios": {
                    sid: np.asarray(cached["scenario_predictions"][sid], dtype=float)
                    for sid in ALL_SCENARIOS
                },
                "diagnostics": {
                    sid: np.asarray(cached["transfer_diagnostic_predictions"][sid], dtype=float)
                    for sid in TRANSFER_DIAGNOSTIC_SCENARIOS
                },
            }
    return panel


def aggregate_panel(
    context: M14BContext,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    panel_rows: Sequence[str],
) -> dict[str, Any]:
    keys = list(keys)
    ref_id = "REF_K03"
    ref_clean_rows = []
    ref_scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
    ref_diag_rows: list[tuple[tuple[int, int], float]] = []
    for key in keys:
        ref = panel_predictions[ref_id][key]
        sc = _score_fold_preds(context, key, ref["clean"], f"{ref_id}:clean")
        ref_clean_rows.append((key, sc["c_index"]))
        for sid in ALL_SCENARIOS:
            ss = _score_fold_preds(context, key, ref["scenarios"][sid], f"{ref_id}:{sid}")
            ref_scen_rows[sid].append((key, ss["c_index"]))
        for sid in TRANSFER_DIAGNOSTIC_SCENARIOS:
            ds = _score_fold_preds(context, key, ref["diagnostics"][sid], f"{ref_id}:{sid}")
            ref_diag_rows.append((key, ds["c_index"]))
    ref_clean_primary, ref_repeat_means = _primary_from_rows(ref_clean_rows)
    ref_scen_primary = {sid: _primary_from_rows(rows)[0] for sid, rows in ref_scen_rows.items()}
    ref_diag_primary = _primary_from_rows(ref_diag_rows)[0]
    reference = {
        "clean_primary_c_index": ref_clean_primary,
        "clean_repeat_means": {str(k): v for k, v in sorted(ref_repeat_means.items())},
        "clean_fold_scores": {_fold_key_str(k): float(v) for k, v in ref_clean_rows},
        "scenario_primaries": ref_scen_primary,
        "scenario_fold_scores": {
            sid: {_fold_key_str(k): float(v) for k, v in rows} for sid, rows in ref_scen_rows.items()
        },
        "transfer_diagnostic_primaries": {sid: ref_diag_primary for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
    }
    aggregates: dict[str, Any] = {}
    for cid in panel_rows:
        if cid not in panel_predictions:
            continue
        clean_rows = []
        scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
        diag_rows: dict[str, list[tuple[tuple[int, int], float]]] = {
            sid: [] for sid in TRANSFER_DIAGNOSTIC_SCENARIOS
        }
        for key in keys:
            preds = panel_predictions[cid][key]
            sc = _score_fold_preds(context, key, preds["clean"], f"{cid}:clean")
            clean_rows.append((key, sc["c_index"]))
            for sid in ALL_SCENARIOS:
                ss = _score_fold_preds(context, key, preds["scenarios"][sid], f"{cid}:{sid}")
                scen_rows[sid].append((key, ss["c_index"]))
            for sid in TRANSFER_DIAGNOSTIC_SCENARIOS:
                ds = _score_fold_preds(context, key, preds["diagnostics"][sid], f"{cid}:{sid}")
                diag_rows[sid].append((key, ds["c_index"]))
        clean_primary, repeat_means = _primary_from_rows(clean_rows)
        clean_folds = {_fold_key_str(k): float(v) for k, v in clean_rows}
        clean_deltas_vs_k03 = {
            k: float(v - reference["clean_fold_scores"][k]) for k, v in clean_folds.items()
        }
        scen_primary = {sid: _primary_from_rows(rows)[0] for sid, rows in scen_rows.items()}
        scen_folds = {
            sid: {_fold_key_str(k): float(v) for k, v in rows} for sid, rows in scen_rows.items()
        }
        scen_deltas_vs_k03 = {sid: float(scen_primary[sid] - ref_scen_primary[sid]) for sid in ALL_SCENARIOS}
        diag_primary = {sid: _primary_from_rows(diag_rows[sid])[0] for sid in TRANSFER_DIAGNOSTIC_SCENARIOS}
        diag_folds = {
            sid: {_fold_key_str(k): float(v) for k, v in rows}
            for sid, rows in diag_rows.items()
        }
        diag_delta_vs_clean = {
            sid: float(diag_primary[sid] - clean_primary) for sid in TRANSFER_DIAGNOSTIC_SCENARIOS
        }
        diag_delta_vs_k03 = {
            sid: float(diag_primary[sid] - ref_diag_primary) for sid in TRANSFER_DIAGNOSTIC_SCENARIOS
        }
        robust = list(ALL_ROBUSTNESS_SCENARIOS)
        frozen = list(FROZEN_ROBUSTNESS_SCENARIOS)
        feat = list(FEATURE_BLOCK_DROPOUT_STRESSES)
        sched = list(FROZEN_SCHEDULE_SCENARIOS)
        worst_rob = min(robust, key=lambda s: (scen_deltas_vs_k03[s], s))
        worst_frozen = min(frozen, key=lambda s: (scen_deltas_vs_k03[s], s))
        worst_feat = min(feat, key=lambda s: (scen_deltas_vs_k03[s], s))
        worst_sched = min(sched, key=lambda s: (scen_deltas_vs_k03[s], s))
        aggregates[cid] = {
            "candidate_id": cid,
            "clean_primary_c_index": float(clean_primary),
            "clean_repeat_means": {str(k): v for k, v in sorted(repeat_means.items())},
            "clean_fold_c_index": clean_folds,
            "clean_fold_delta_vs_k03": clean_deltas_vs_k03,
            "delta_vs_k03_clean": float(clean_primary - reference["clean_primary_c_index"]),
            "nonnegative_fold_count_vs_k03": int(sum(1 for v in clean_deltas_vs_k03.values() if v >= -1e-12)),
            "scenario_primaries": scen_primary,
            "scenario_fold_scores": scen_folds,
            "scenario_deltas_vs_k03": scen_deltas_vs_k03,
            "worst_robustness_scenario": worst_rob,
            "worst_robustness_delta_vs_k03": float(scen_deltas_vs_k03[worst_rob]),
            "mean_robustness_delta_vs_k03": float(np.mean([scen_deltas_vs_k03[s] for s in robust])),
            "worst_frozen_scenario": worst_frozen,
            "worst_frozen_delta_vs_k03": float(scen_deltas_vs_k03[worst_frozen]),
            "mean_frozen_delta_vs_k03": float(np.mean([scen_deltas_vs_k03[s] for s in frozen])),
            "worst_feature_block_dropout_scenario": worst_feat,
            "worst_feature_block_dropout_delta_vs_k03": float(scen_deltas_vs_k03[worst_feat]),
            "mean_feature_block_dropout_delta_vs_k03": float(np.mean([scen_deltas_vs_k03[s] for s in feat])),
            "worst_schedule_scenario": worst_sched,
            "worst_schedule_delta_vs_k03": float(scen_deltas_vs_k03[worst_sched]),
            "mean_schedule_delta_vs_k03": float(np.mean([scen_deltas_vs_k03[s] for s in sched])),
            "transfer_diagnostic_primaries": diag_primary,
            "transfer_diagnostic_fold_scores": diag_folds,
            "transfer_diagnostic_delta_vs_clean": diag_delta_vs_clean,
            "transfer_diagnostic_delta_vs_k03": diag_delta_vs_k03,
        }
    # Matched-control and K03 paired deltas for every candidate where comparators are in panel.
    for cid in aggregates:
        agg = aggregates[cid]
        # Deltas vs matched control for transfer candidates.
        if cid in TRANSFER_TO_CONTROL and TRANSFER_TO_CONTROL[cid] in aggregates:
            ctrl_id = TRANSFER_TO_CONTROL[cid]
            ctrl = aggregates[ctrl_id]
            agg["matched_control_id"] = ctrl_id
            agg["delta_vs_matched_control_clean"] = float(
                agg["clean_primary_c_index"] - ctrl["clean_primary_c_index"]
            )
            fold_deltas_ctrl = {
                k: float(v - ctrl["clean_fold_c_index"][k])
                for k, v in agg["clean_fold_c_index"].items()
            }
            agg["clean_fold_delta_vs_matched_control"] = fold_deltas_ctrl
            agg["nonnegative_fold_count_vs_matched_control"] = int(
                sum(1 for v in fold_deltas_ctrl.values() if v >= -1e-12)
            )
            scen_deltas_ctrl = {
                sid: float(agg["scenario_primaries"][sid] - ctrl["scenario_primaries"][sid])
                for sid in ALL_SCENARIOS
            }
            agg["scenario_deltas_vs_matched_control"] = scen_deltas_ctrl
            robust = list(ALL_ROBUSTNESS_SCENARIOS)
            frozen = list(FROZEN_ROBUSTNESS_SCENARIOS)
            sched = list(FROZEN_SCHEDULE_SCENARIOS)
            worst_rob_c = min(robust, key=lambda s: (scen_deltas_ctrl[s], s))
            worst_frozen_c = min(frozen, key=lambda s: (scen_deltas_ctrl[s], s))
            worst_sched_c = min(sched, key=lambda s: (scen_deltas_ctrl[s], s))
            agg["worst_robustness_scenario_vs_matched_control"] = worst_rob_c
            agg["worst_robustness_delta_vs_matched_control"] = float(scen_deltas_ctrl[worst_rob_c])
            agg["mean_robustness_delta_vs_matched_control"] = float(
                np.mean([scen_deltas_ctrl[s] for s in robust])
            )
            agg["worst_frozen_scenario_vs_matched_control"] = worst_frozen_c
            agg["worst_frozen_delta_vs_matched_control"] = float(scen_deltas_ctrl[worst_frozen_c])
            agg["mean_frozen_delta_vs_matched_control"] = float(
                np.mean([scen_deltas_ctrl[s] for s in frozen])
            )
            agg["worst_schedule_scenario_vs_matched_control"] = worst_sched_c
            agg["worst_schedule_delta_vs_matched_control"] = float(scen_deltas_ctrl[worst_sched_c])
            agg["mean_schedule_delta_vs_matched_control"] = float(
                np.mean([scen_deltas_ctrl[s] for s in sched])
            )
        # Reference baseline scenario values for reporting.
        agg["reference_clean_primary_c_index"] = float(reference["clean_primary_c_index"])
        agg["reference_scenario_primaries"] = dict(ref_scen_primary)
    return {"reference": reference, "aggregates": aggregates}


def assess_stage_c1_routes(config: Mapping[str, Any], agg: Mapping[str, Any]) -> dict[str, Any]:
    c1 = config["evaluation"]["stage_c1_rules"]
    cr = c1["clean_route"]
    rr = c1["robustness_route"]
    clean_reasons: list[str] = []
    clean_pass = True
    checks = [
        (
            "clean_delta_vs_k03",
            agg["delta_vs_k03_clean"] >= float(cr["clean_delta_vs_k03_min"]),
            f">= {cr['clean_delta_vs_k03_min']}",
            agg["delta_vs_k03_clean"],
        ),
        (
            "clean_delta_vs_matched_control",
            agg["delta_vs_matched_control_clean"] >= float(cr["clean_delta_vs_matched_control_min"]),
            f">= {cr['clean_delta_vs_matched_control_min']}",
            agg["delta_vs_matched_control_clean"],
        ),
        (
            "nonnegative_folds_vs_k03",
            agg["nonnegative_fold_count_vs_k03"] >= int(cr["minimum_nonnegative_folds_vs_each_comparator"]),
            f">= {cr['minimum_nonnegative_folds_vs_each_comparator']}",
            agg["nonnegative_fold_count_vs_k03"],
        ),
        (
            "nonnegative_folds_vs_matched_control",
            agg["nonnegative_fold_count_vs_matched_control"] >= int(cr["minimum_nonnegative_folds_vs_each_comparator"]),
            f">= {cr['minimum_nonnegative_folds_vs_each_comparator']}",
            agg["nonnegative_fold_count_vs_matched_control"],
        ),
        (
            "worst_robustness_delta_vs_k03",
            agg["worst_robustness_delta_vs_k03"] >= float(cr["worst_robustness_delta_vs_k03_min"]),
            f">= {cr['worst_robustness_delta_vs_k03_min']}",
            agg["worst_robustness_delta_vs_k03"],
        ),
        (
            "mean_robustness_delta_vs_k03",
            agg["mean_robustness_delta_vs_k03"] >= float(cr["mean_robustness_delta_vs_k03_min"]),
            f">= {cr['mean_robustness_delta_vs_k03_min']}",
            agg["mean_robustness_delta_vs_k03"],
        ),
        (
            "worst_schedule_delta_vs_k03",
            agg["worst_schedule_delta_vs_k03"] >= float(cr["worst_schedule_delta_vs_k03_min"]),
            f">= {cr['worst_schedule_delta_vs_k03_min']}",
            agg["worst_schedule_delta_vs_k03"],
        ),
        (
            "mean_schedule_delta_vs_k03",
            agg["mean_schedule_delta_vs_k03"] >= float(cr["mean_schedule_delta_vs_k03_min"]),
            f">= {cr['mean_schedule_delta_vs_k03_min']}",
            agg["mean_schedule_delta_vs_k03"],
        ),
    ]
    clean_checks = []
    for name, ok, requirement, observed in checks:
        clean_checks.append({"criterion": name, "requirement": requirement, "observed": float(observed), "passed": bool(ok)})
        if not ok:
            clean_pass = False
            clean_reasons.append(f"{name}_failed")

    robust_checks_data = [
        (
            "worst_robustness_delta_vs_k03",
            agg["worst_robustness_delta_vs_k03"] >= float(rr["worst_robustness_delta_vs_k03_min"]),
            f">= {rr['worst_robustness_delta_vs_k03_min']}",
            agg["worst_robustness_delta_vs_k03"],
        ),
        (
            "worst_robustness_delta_vs_matched_control",
            agg["worst_robustness_delta_vs_matched_control"] > float(rr["worst_robustness_delta_vs_matched_control_min_exclusive"]),
            f"> {rr['worst_robustness_delta_vs_matched_control_min_exclusive']}",
            agg["worst_robustness_delta_vs_matched_control"],
        ),
        (
            "clean_delta_vs_k03",
            agg["delta_vs_k03_clean"] >= float(rr["clean_delta_vs_k03_min"]),
            f">= {rr['clean_delta_vs_k03_min']}",
            agg["delta_vs_k03_clean"],
        ),
        (
            "clean_delta_vs_matched_control",
            agg["delta_vs_matched_control_clean"] >= float(rr["clean_delta_vs_matched_control_min"]),
            f">= {rr['clean_delta_vs_matched_control_min']}",
            agg["delta_vs_matched_control_clean"],
        ),
        (
            "worst_schedule_delta_vs_k03",
            agg["worst_schedule_delta_vs_k03"] >= float(rr["worst_schedule_delta_vs_k03_min"]),
            f">= {rr['worst_schedule_delta_vs_k03_min']}",
            agg["worst_schedule_delta_vs_k03"],
        ),
        (
            "mean_schedule_delta_vs_k03",
            agg["mean_schedule_delta_vs_k03"] >= float(rr["mean_schedule_delta_vs_k03_min"]),
            f">= {rr['mean_schedule_delta_vs_k03_min']}",
            agg["mean_schedule_delta_vs_k03"],
        ),
    ]
    robust_checks = []
    robust_pass = True
    robust_reasons: list[str] = []
    for name, ok, requirement, observed in robust_checks_data:
        robust_checks.append({"criterion": name, "requirement": requirement, "observed": float(observed), "passed": bool(ok)})
        if not ok:
            robust_pass = False
            robust_reasons.append(f"{name}_failed")
    return {
        "clean_route_pass": bool(clean_pass),
        "clean_route_reasons": clean_reasons,
        "clean_route_checks": clean_checks,
        "robustness_route_pass": bool(robust_pass),
        "robustness_route_reasons": robust_reasons,
        "robustness_route_checks": robust_checks,
        "meets_either_route": bool(clean_pass or robust_pass),
    }


def assess_stage_c2_routes(config: Mapping[str, Any], agg: Mapping[str, Any]) -> dict[str, Any]:
    c2 = config["evaluation"]["stage_c2_rules"]
    ra = c2["route_a"]
    rb = c2["route_b"]

    def _check(spec: Sequence[tuple[str, bool, str, float]]) -> tuple[bool, list[dict[str, Any]], list[str]]:
        ok_all = True
        details = []
        reasons = []
        for name, ok, requirement, observed in spec:
            details.append({"criterion": name, "requirement": requirement, "observed": float(observed), "passed": bool(ok)})
            if not ok:
                ok_all = False
                reasons.append(f"{name}_failed")
        return ok_all, details, reasons

    a_ok, a_details, a_reasons = _check(
        [
            ("clean_delta_vs_k03", agg["delta_vs_k03_clean"] >= float(ra["clean_delta_vs_k03_min"]), f">= {ra['clean_delta_vs_k03_min']}", agg["delta_vs_k03_clean"]),
            ("clean_delta_vs_matched_control", agg["delta_vs_matched_control_clean"] >= float(ra["clean_delta_vs_matched_control_min"]), f">= {ra['clean_delta_vs_matched_control_min']}", agg["delta_vs_matched_control_clean"]),
            ("worst_robustness_delta_vs_k03", agg["worst_robustness_delta_vs_k03"] >= float(ra["worst_robustness_delta_vs_k03_min"]), f">= {ra['worst_robustness_delta_vs_k03_min']}", agg["worst_robustness_delta_vs_k03"]),
            ("mean_robustness_delta_vs_k03", agg["mean_robustness_delta_vs_k03"] >= float(ra["mean_robustness_delta_vs_k03_min"]), f">= {ra['mean_robustness_delta_vs_k03_min']}", agg["mean_robustness_delta_vs_k03"]),
            ("worst_schedule_delta_vs_k03", agg["worst_schedule_delta_vs_k03"] >= float(ra["worst_schedule_delta_vs_k03_min"]), f">= {ra['worst_schedule_delta_vs_k03_min']}", agg["worst_schedule_delta_vs_k03"]),
            ("mean_schedule_delta_vs_k03", agg["mean_schedule_delta_vs_k03"] >= float(ra["mean_schedule_delta_vs_k03_min"]), f">= {ra['mean_schedule_delta_vs_k03_min']}", agg["mean_schedule_delta_vs_k03"]),
        ]
    )
    b_ok, b_details, b_reasons = _check(
        [
            ("worst_frozen_robustness_delta_vs_k03", agg["worst_frozen_delta_vs_k03"] >= float(rb["worst_frozen_robustness_delta_vs_k03_min"]), f">= {rb['worst_frozen_robustness_delta_vs_k03_min']}", agg["worst_frozen_delta_vs_k03"]),
            ("worst_frozen_robustness_delta_vs_matched_control", agg["worst_frozen_delta_vs_matched_control"] >= float(rb["worst_frozen_robustness_delta_vs_matched_control_min"]), f">= {rb['worst_frozen_robustness_delta_vs_matched_control_min']}", agg["worst_frozen_delta_vs_matched_control"]),
            ("clean_delta_vs_k03", agg["delta_vs_k03_clean"] >= float(rb["clean_delta_vs_k03_min"]), f">= {rb['clean_delta_vs_k03_min']}", agg["delta_vs_k03_clean"]),
            ("clean_delta_vs_matched_control", agg["delta_vs_matched_control_clean"] >= float(rb["clean_delta_vs_matched_control_min"]), f">= {rb['clean_delta_vs_matched_control_min']}", agg["delta_vs_matched_control_clean"]),
            ("worst_schedule_delta_vs_k03", agg["worst_schedule_delta_vs_k03"] >= float(rb["worst_schedule_delta_vs_k03_min"]), f">= {rb['worst_schedule_delta_vs_k03_min']}", agg["worst_schedule_delta_vs_k03"]),
            ("mean_schedule_delta_vs_k03", agg["mean_schedule_delta_vs_k03"] >= float(rb["mean_schedule_delta_vs_k03_min"]), f">= {rb['mean_schedule_delta_vs_k03_min']}", agg["mean_schedule_delta_vs_k03"]),
        ]
    )
    return {
        "route_a_pass": bool(a_ok),
        "route_a_checks": a_details,
        "route_a_reasons": a_reasons,
        "route_b_pass": bool(b_ok),
        "route_b_checks": b_details,
        "route_b_reasons": b_reasons,
        "meets_either_route": bool(a_ok or b_ok),
    }


def paired_bootstrap_panel(
    context: M14BContext,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    model_ids: Sequence[str],
    observed_primary: Mapping[str, float],
    comparison_pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    fold_specs = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        preds_by_model = {}
        for cid in model_ids:
            arr = np.asarray(panel_predictions[cid][key]["clean"], dtype=float)
            if len(arr) != len(val_ids):
                raise M14BExperimentError(f"Bootstrap prediction length mismatch {cid}:{key}")
            preds_by_model[cid] = [float(v) for v in arr]
        fold_specs.append(
            {
                "repeat_index": int(meta["repeat_index"]),
                "repeat_seed": int(meta["repeat_seed"]),
                "outer_fold": int(meta["outer_fold"]),
                "validation_ids": val_ids,
                "event": np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
                "time": np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float),
                "predictions_by_model": preds_by_model,
            }
        )
    comparisons = [{"candidate": c, "champion": p} for c, p in comparison_pairs]
    boot = paired_patient_bootstrap(
        development_ids=context.dev_ids,
        event=np.asarray([context.dev_target_lookup[p][0] for p in context.dev_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in context.dev_ids], dtype=float),
        strata=[context.strata_by_id[p] for p in context.dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=dict(observed_primary),
        comparisons=comparisons,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "schema_version": "m14b-paired-bootstrap-v1",
        "date": REPORT_DATE,
        "bootstrap_protocol": {
            "method": boot.get("method"),
            "resampling_unit": boot.get("resampling_unit"),
            "stratification": boot.get("stratification"),
            "paired_candidate_champion_resamples": True,
            "common_weights_across_models_and_repeats": True,
            "fixed_oof_resampling_not_refitting_or_selection": True,
            "bootstrap_replicates": int(boot.get("bootstrap_replicates", 0)),
            "valid_replicates": int(boot.get("valid_replicates", 0)),
            "skipped_degenerate_replicates": int(boot.get("skipped_degenerate_replicates", 0)),
            "seed": int(boot.get("seed", BOOTSTRAP_SEED)),
            "frequencies_not_posterior_probabilities": True,
        },
        "models": boot.get("models", {}),
        "comparisons": boot.get("comparisons", []),
        "limitations": boot.get("limitations", []),
    }


def complementarity_vs_k03(
    context: M14BContext,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    candidate_ids: Sequence[str],
    reference_prediction_source: str,
) -> dict[str, Any]:
    """Per-fold complementarity of each candidate vs K03 on fixed OOF predictions."""

    out: dict[str, Any] = {}
    for cid in candidate_ids:
        if cid not in panel_predictions or cid == "REF_K03":
            continue
        fold_metrics = []
        total_pairs = 0
        total_recovered = 0.0
        total_lost = 0.0
        total_disagree = 0
        spearmans = []
        for key in keys:
            meta = context.fold_index[key]
            val_ids = list(meta["val_ids"])
            event = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            time = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            cand = np.asarray(panel_predictions[cid][key]["clean"], dtype=float)
            ref = np.asarray(panel_predictions["REF_K03"][key]["clean"], dtype=float)
            m = pair_complementarity_metrics(candidate=cand, reference=ref, event=event, time=time)
            sp = within_fold_spearman(cand, ref)
            if sp is not None:
                spearmans.append(float(sp))
            total_pairs += int(m["total_comparable_pairs"])
            total_recovered += float(m["concordant_pairs_recovered_equivalent"])
            total_lost += float(m["concordant_pairs_lost_equivalent"])
            total_disagree += int(m["pair_ranking_disagreement_count"])
            fold_metrics.append({"repeat_seed": int(key[0]), "outer_fold": int(key[1]), **m})
        out[cid] = {
            "candidate_id": cid,
            "reference": "REF_K03",
            "prediction_source": reference_prediction_source,
            "folds_evaluated": len(keys),
            "total_comparable_pairs": int(total_pairs),
            "total_concordant_pairs_recovered_equivalent": float(total_recovered),
            "total_concordant_pairs_lost_equivalent": float(total_lost),
            "total_net_concordance_change_equivalent_pairs": float(total_recovered - total_lost),
            "pooled_pair_ranking_disagreement_fraction": float(total_disagree / total_pairs) if total_pairs else None,
            "mean_within_fold_spearman": float(np.mean(spearmans)) if spearmans else None,
            "min_within_fold_spearman": float(min(spearmans)) if spearmans else None,
            "max_within_fold_spearman": float(max(spearmans)) if spearmans else None,
            "per_fold": fold_metrics,
        }
    return out


# ---------------------------------------------------------------------------
# Stage A/B report payload builders
# ---------------------------------------------------------------------------


def build_shared_feature_manifest(context: M14BContext) -> dict[str, Any]:
    support = context.support_diagnostics["support_by_feature"]
    return {
        **_base_report(context),
        "stage": "M14A.1 mandatory semantic/temporal corrections and strict shared feature manifest",
        "corrected_m14a_proposed_mapping_assessment": [
            {
                "concept": "age_group",
                "proposed_m14a_mapping": "AGE -> AGEGROUP bins <50/50-<60/60-<70/70-<80/>=80",
                "classification": "verified",
                "decision": "Admitted as age_group_common using documented boundaries; E10 observed ages 20-75 (groups 1-4 only); registry AGEGROUP 5 (>=80) deterministically collapsed to 4 to avoid extrapolation beyond external support.",
                "correction_required": False,
            },
            {
                "concept": "ecog_baseline",
                "proposed_m14a_mapping": "BLECOG ordinal 0-4 -> ecog_baseline",
                "classification": "conditional",
                "decision": "Admitted only as predeclared common-support binary ecog_impaired_common (0 vs >=1); E10 observes only 0/1; registry grades 2-4 collapse to impaired=1; target missing imputed fold-local training median.",
                "correction_required": True,
            },
            {
                "concept": "histologic_grade_ordinal",
                "proposed_m14a_mapping": "MHTOPGR I/II/III -> 1/2/3; unknown missing",
                "classification": "verified",
                "decision": "Admitted as grade_ordinal_common with documented unknown/unavailable flag grade_unknown_common; registry grade 4 (4/974 development patients) deterministically collapsed to 3 because external support is 1-3.",
                "correction_required": True,
            },
            {
                "concept": "histologic_grade_unknown",
                "proposed_m14a_mapping": "MHTOPGR unknown flag",
                "classification": "verified",
                "decision": "Admitted as explicit grade_unknown_common=1 when grade is documented unknown or unavailable/blank; never treated as ordinal grade.",
                "correction_required": False,
            },
            {
                "concept": "bmi_baseline",
                "proposed_m14a_mapping": "BLBMI kg/m^2 -> vs_bmi_baseline",
                "classification": "verified",
                "decision": "Admitted as bmi_common in kg/m^2; E10 label verified and strongly consistent with weight/height^2 (median abs diff 0.0027 kg/m^2; rare rounding discrepancies retained); clipped to fixed E10 landmark observed bounds [15.06, 43.26] before fold-local median imputation.",
                "correction_required": True,
            },
            {
                "concept": "vs_weight_baseline / vs_height_baseline",
                "proposed_m14a_mapping": "BLWTKG kg / BLHTM m*100 cm",
                "classification": "verified",
                "decision": "Semantically exact but excluded from the primary strict four-concept common representation to keep one minimal predeclared representation; conditional reserve only, not used in any M14B model.",
                "correction_required": False,
            },
            {
                "concept": "therapy_class_chemotherapy (THERAPY4)",
                "proposed_m14a_mapping": "E10 prior adjuvant/neoadjuvant chemotherapy category -> registry THERAPY4 prior chemotherapy class",
                "classification": "rejected",
                "decision": "REJECTED: E10 THERAPY4 represents baseline combination chemotherapy, not previous adjuvant/neoadjuvant chemotherapy. Equivalence must not be used.",
                "correction_required": True,
            },
            {
                "concept": "prior_treatment_free_interval / prior recency (TFIM)",
                "proposed_m14a_mapping": "TFIM months -> prior-medication treatment-free interval/recency",
                "classification": "rejected",
                "decision": "REJECTED: TFIM/prior-adjuvant-to-recurrence timing lacks identical temporal semantics to accepted PriorMED interval/recency features; no mapping admitted.",
                "correction_required": True,
            },
            {
                "concept": "metastatic_indicator / recurrent equals metastatic",
                "proposed_m14a_mapping": "E10 recurrent-or-metastatic trial eligibility -> registry metastatic_indicator",
                "classification": "rejected",
                "decision": "REJECTED: recurrent disease must not be equated with confirmed distant metastatic disease; the source trial eligibility indicator is constant and not admitted.",
                "correction_required": True,
            },
            {
                "concept": "stage_baseline / stage_initial",
                "proposed_m14a_mapping": "AJCCDX/IDAJCCDX IV-binary or coarsened stage -> stage_baseline/stage_initial",
                "classification": "rejected",
                "decision": "REJECTED: baseline-stage timing relative to Day-0/treatment start is undocumented (no independent staging date); stage harmonization not permitted and extended representation not admitted.",
                "correction_required": True,
            },
            {
                "concept": "metastatic_site_count",
                "proposed_m14a_mapping": "VISMN count 0-8 -> sum of six masked METALOC slots",
                "classification": "rejected",
                "decision": "REJECTED: anatomical site coverage/taxonomy differs (VISMN 0-8 named sites vs six masked registry METALOC slots); counts are not interchangeable and no site identity mapping is inferred.",
                "correction_required": True,
            },
        ],
        "strict_common_representation": {
            "name": "M14B_STRICT_COMMON_V1",
            "feature_order": list(COMMON_FEATURES),
            "features": [
                {
                    "name": "age_group_common",
                    "concept": "age group",
                    "classification": "verified",
                    "registry_source": "train.csv AGEGROUP ordinal 1-5 (M5 raw feature age_group)",
                    "e10_source": "adsl20240330.sas7bdat AGE coarsened with documented boundaries",
                    "mapping": "registry 1-4 preserved; registry 5 (>=80) collapsed to 4; E10 AGE <50/50-<60/60-<70/70-<80 -> 1/2/3/4 (no >=80 observed)",
                    "units_semantics": "ordinal age band 1-4 common support",
                    "temporal_scope": "baseline / Day-0",
                    "missing_handling": "fold-local training median if missing",
                    "unsupported_handling": "deterministic collapse to highest common-support band; no extrapolation",
                    "pre_landmark_available": True,
                    "evidence": support["age_group_common"],
                },
                {
                    "name": "ecog_impaired_common",
                    "concept": "baseline ECOG performance status",
                    "classification": "conditional",
                    "registry_source": "train/ECOG.csv baseline ECOG trajectory (M5 raw feature ecog_baseline)",
                    "e10_source": "BLECOG baseline ECOG",
                    "mapping": "binary: 0 -> 0; >=1 -> 1; registry grades 2-4 collapsed to 1; missing -> fold-local training median",
                    "units_semantics": "binary impaired (ECOG >=1) vs fully active (0)",
                    "temporal_scope": "baseline <= Day 0",
                    "missing_handling": "fold-local training median imputation only (no missingness indicator predictor)",
                    "unsupported_handling": "unsupported higher grades collapsed to impaired binary per predeclared common-support representation",
                    "pre_landmark_available": True,
                    "evidence": support["ecog_impaired_common"],
                },
                {
                    "name": "grade_ordinal_common",
                    "concept": "histological grade ordinal common support",
                    "classification": "verified",
                    "registry_source": "train.csv HISTGRAD (M5 raw feature histologic_grade_ordinal)",
                    "e10_source": "MHTOPGR I/II/III",
                    "mapping": "E10 I/II/III -> 1/2/3; registry 1-3 preserved; registry grade 4 collapsed to 3; unknown/blank -> missing then fold-local median imputation",
                    "units_semantics": "ordinal grade 1-3, internal grade 4 collapsed to 3",
                    "temporal_scope": "baseline",
                    "missing_handling": "ordinal missing imputed fold-local training median; documented unknown/unavailable flag retained separately",
                    "unsupported_handling": "grade 4 outside external support collapsed to 3; no extrapolation",
                    "pre_landmark_available": True,
                    "evidence": support["grade_ordinal_common"],
                },
                {
                    "name": "grade_unknown_common",
                    "concept": "documented unknown/unavailable histological grade",
                    "classification": "verified",
                    "registry_source": "train.csv HISTGRAD 99/blank (M5 histologic_grade_unknown / ordinal missing)",
                    "e10_source": "MHTOPGR unknown ('不详')/missing",
                    "mapping": "1 if grade unavailable/unknown; 0 if documented grade 1-3 (registry grade 4 counted as documented known)",
                    "units_semantics": "binary explicit unknown/unavailable indicator",
                    "temporal_scope": "baseline",
                    "missing_handling": "constructed complete 0/1; not an acquisition/missingness proxy",
                    "unsupported_handling": "never equated with ordinal grade",
                    "pre_landmark_available": True,
                    "evidence": support["grade_unknown_common"],
                },
                {
                    "name": "bmi_common",
                    "concept": "baseline body mass index",
                    "classification": "verified",
                    "registry_source": "train/VS.csv baseline paired weight/height derivation (M5 raw feature vs_bmi_baseline)",
                    "e10_source": "BLBMI labelled kg/m^2",
                    "mapping": "identical kg/m^2 units; fixed predeclared clipping to E10 landmark observed bounds [15.06, 43.26]; target values outside bounds clipped; missing imputed fold-local training median",
                    "units_semantics": "kg/m^2",
                    "temporal_scope": "baseline <= Day 0",
                    "missing_handling": "fold-local training median imputation after fixed clipping (no missingness indicator predictor)",
                    "unsupported_handling": "clip to fixed external support bounds; no unbounded extrapolation",
                    "pre_landmark_available": True,
                    "evidence": support["bmi_common"],
                },
            ],
            "preprocessing": {
                "fit_partition": "fold-local outer-training only (external source CV inner/outer training only; final E10 models fit on eligible E10 training cohort)",
                "imputation": "fold-local training median for missing numeric values",
                "bmi_clipping": "fixed predeclared external landmark bounds [15.06, 43.26] applied before imputation fit",
                "scaling": "none at shared-preprocessor level; accepted Cox solvers standardize internally on training folds; XGBoost invariant to monotone per-feature scaling",
                "missingness_indicator_predictors": False,
                "acquisition_proxy_predictors": False,
                "treatment_specific_predictors": False,
                "validation_or_confirmation_used_for_preprocessing": False,
                "self_target_exposure_prohibited": True,
            },
            "extended_representation": {
                "admitted": False,
                "reason": "No predeclared stage or metastatic-burden feature established semantic and temporal compatibility before model evaluation; therefore no extended sensitivity representation was fitted.",
                "stage_timing_evidence": "AJCCDX/IDAJCCDX baseline staging dates are not recorded; timing relative to Day-0/treatment start cannot be verified.",
                "metastatic_site_count_evidence": "VISMN uses named sites and range 0-8; registry METALOC slots are six masked categories; anatomical coverage differs.",
            },
        },
        "masked_code_policy": "No named external site/receptor/medication/MedDRA/ATC identity is mapped to masked competition METALOC/RECSTATUS/PriorMED/toxicity slots; no identity inference is performed.",
        "accepted_source_manifests": {
            "m5_feature_space_manifest": {"path": "reports/m5_feature_space_manifest.json", "sha256": "92d585ede0f44e662472a0f166cabaa1e673a9b208958940698a2a9c63740fb4"},
            "m12c_feature_manifest": {"path": "reports/m12c_feature_manifest.json", "sha256": "6aed214528c5f3deaa5a0d51d37bc07049fe455e96be4d91fde7d604c2c5a9a7"},
        },
        "aggregate_only_no_patient_identifiers": True,
    }


def build_common_support_report(context: M14BContext) -> dict[str, Any]:
    report = dict(context.support_diagnostics)
    report.update(_base_report(context))
    raw_clean = context.transfer_raw_frames["clean"][
        [
            "age_group", "ecog_baseline", "histologic_grade_ordinal",
            "histologic_grade_unknown", "vs_bmi_baseline",
        ]
    ]
    age = pd.to_numeric(raw_clean["age_group"], errors="coerce").astype(float)
    ecog = pd.to_numeric(raw_clean["ecog_baseline"], errors="coerce").astype(float)
    grade = pd.to_numeric(raw_clean["histologic_grade_ordinal"], errors="coerce").astype(float)
    bmi = pd.to_numeric(raw_clean["vs_bmi_baseline"], errors="coerce").astype(float)
    lo, hi = BMI_CLIP_BOUNDS
    any_unsupported = (
        (age == 5.0)
        | (ecog >= 2.0)
        | (grade == 4.0)
        | (bmi < lo)
        | (bmi > hi)
    )
    any_missing = age.isna() | ecog.isna() | bmi.isna() | grade.isna()
    report["combined_registry_development_support_summary"] = {
        "n_patients": int(len(raw_clean)),
        "patients_with_any_unsupported_or_extrapolated_category": int(any_unsupported.sum()),
        "patients_with_any_common_feature_missing_value": int(any_missing.sum()),
        "patients_with_any_unsupported_or_missing": int((any_unsupported | any_missing).sum()),
        "fully_supported_complete_common_representation": int((~any_unsupported & ~any_missing).sum()),
        "flags": {
            "age_group_5_unsupported": int((age == 5.0).sum()),
            "ecog_grade_2_3_4_unsupported": int((ecog >= 2.0).sum()),
            "grade_4_unsupported": int((grade == 4.0).sum()),
            "bmi_below_external_lower_bound": int((bmi < lo).sum()),
            "bmi_above_external_upper_bound": int((bmi > hi).sum()),
            "age_missing": int(age.isna().sum()),
            "ecog_missing": int(ecog.isna().sum()),
            "grade_missing_or_unknown": int(grade.isna().sum()),
            "bmi_missing": int(bmi.isna().sum()),
        },
        "note": "Counts are aggregate feasibility diagnostics on the frozen 974-patient development partition; no patient identifiers or external raw records are emitted.",
    }
    context.support_diagnostics["combined_registry_development_support_summary"] = report["combined_registry_development_support_summary"]
    report["deterministic_handling_predeclared_before_fitting"] = True
    report["limitations"] = [
        "Support differences are descriptive; registry patients with unsupported categories remain in analysis under predeclared deterministic collapse/clip handling.",
        "No external target performance or trial transportability is claimed from feature support overlap alone.",
        "Rare recorded-vs-derived BMI rounding discrepancies in E10 are retained as recorded BMI.",
    ]
    return report


def build_external_endpoint_report(context: M14BContext) -> dict[str, Any]:
    report = dict(context.endpoint_summary)
    report.update(_base_report(context))
    report["primary_endpoint_definition"] = {
        "population": "randomized E10 subjects (FASFL=Y) with treatment-start Day-99 landmark T0 = ADT - TRTSDT > 99",
        "primary_event": "CNSR=0 and EVNTDESC='疾病进展(PD)' (investigator-assessed documented progression)",
        "death_without_progression": "CNSR=0 and EVNTDESC='无疾病进展的死亡'; never recoded as progression; right-censored at death date ADT for primary endpoint",
        "other_censoring": "CNSR=1 retained at original censoring date ADT",
        "residual_time": "T0 - 99 days (always positive in landmark); external models satisfy SurvivalTargets interface using absolute T0 > 99 (constant shift invariant for Cox ranking objectives)",
        "cutoffs": {"primary": "20250530", "sensitivity_same_population": "20240330"},
    }
    report["aggregate_only_no_patient_identifiers"] = True
    return report


def build_external_validation_report(context: M14BContext) -> dict[str, Any]:
    report = dict(context.external_validation)
    report.update(_base_report(context))
    report["asset_verification"] = context.endpoint_summary.get("asset_verification", {})
    report["feature_representation"] = {
        "name": "M14B_STRICT_COMMON_V1",
        "feature_order": list(COMMON_FEATURES),
        "no_registry_outcomes_used_for_external_fitting_or_selection": True,
    }
    report["aggregate_only_no_patient_identifiers"] = True
    return report


def build_stage_c1_report(
    context: M14BContext,
    keys: Sequence[tuple[int, int]],
    aggregate: Mapping[str, Any],
    route_by_candidate: Mapping[str, Mapping[str, Any]],
    bootstrap_c1: Mapping[str, Any],
    passed_transfer_candidates: Sequence[str],
) -> dict[str, Any]:
    ref = aggregate["reference"]
    if abs(ref["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
        raise M14BExperimentError(
            f"Stage C1 K03 reference mismatch: {ref['clean_primary_c_index']}"
        )
    boot_lookup = {(c["candidate"], c["champion"]): c for c in bootstrap_c1.get("comparisons", [])}
    candidates_payload: dict[str, Any] = {}
    for cid in PANEL_ORDER:
        if cid not in aggregate["aggregates"]:
            continue
        agg = dict(aggregate["aggregates"][cid])
        panel_meta = next(p for p in context.config["candidate_panel"] if p["candidate_id"] == cid)
        if cid in TRANSFER_CANDIDATES:
            routes = dict(route_by_candidate[cid])
            passed = bool(routes["meets_either_route"])
            agg["eligible_transfer_candidate"] = True
            agg["clean_route_pass"] = bool(routes["clean_route_pass"])
            agg["clean_route_reasons"] = list(routes["clean_route_reasons"])
            agg["clean_route_checks"] = list(routes["clean_route_checks"])
            agg["robustness_route_pass"] = bool(routes["robustness_route_pass"])
            agg["robustness_route_reasons"] = list(routes["robustness_route_reasons"])
            agg["robustness_route_checks"] = list(routes["robustness_route_checks"])
            agg["passed_stage_c1"] = passed
            ctrl = TRANSFER_TO_CONTROL[cid]
            agg["bootstrap_comparison_vs_k03"] = boot_lookup.get((cid, "REF_K03"))
            agg["bootstrap_comparison_vs_matched_control"] = boot_lookup.get((cid, ctrl))
        else:
            agg["eligible_transfer_candidate"] = False
            agg["clean_route_pass"] = False
            agg["clean_route_reasons"] = ["not_a_transfer_candidate"]
            agg["robustness_route_pass"] = False
            agg["robustness_route_reasons"] = ["not_a_transfer_candidate"]
            agg["passed_stage_c1"] = False
            agg["bootstrap_comparison_vs_k03"] = boot_lookup.get((cid, "REF_K03"))
            agg["bootstrap_comparison_vs_matched_control"] = None
        agg["role"] = panel_meta.get("role")
        agg["family"] = panel_meta.get("family")
        agg["representation"] = panel_meta.get("representation")
        agg["definition"] = panel_meta.get("definition")
        candidates_payload[cid] = agg
    return {
        **_base_report(context),
        "stage": "Stage C1 exploratory screening on five frozen repeat-2027 outer folds",
        "folds": [
            {
                "repeat_seed": int(k[0]),
                "outer_fold": int(k[1]),
                "split_fingerprint": context.fold_index[k]["expected"]["fingerprint"],
            }
            for k in keys
        ],
        "reference_k03_same_folds_primary_c_index": ref["clean_primary_c_index"],
        "reference_k03_expected_same_fold_primary": EXPECTED_K03_REFERENCE["repeat_2027_primary"],
        "reference_k03_repeat_means": ref["clean_repeat_means"],
        "candidates": candidates_payload,
        "paired_bootstrap": bootstrap_c1,
        "passed_transfer_candidates": list(passed_transfer_candidates),
        "stage_c2_activated": bool(passed_transfer_candidates),
        "stage_c2_activation_rule": "Stage C2 activates iff at least one locked transfer candidate passes Stage C1 clean or robustness screening route with all locked guardrails; qualified transfer candidates and their matched registry-only controls plus REF_K03 are evaluated across all 15 frozen outer folds.",
        "conclusion": (
            "Stage C1 qualified transfer candidate(s): " + ", ".join(passed_transfer_candidates)
            if passed_transfer_candidates
            else "No locked transfer candidate passed either predeclared Stage C1 clean or robustness route; campaign closed after Stage C1, Stage C2 explicitly not activated, negative screening result."
        ),
        "limitations": [
            "Stage C1 uses five dependent repeat-2027 development folds; not independent confirmation.",
            "All results are exploratory registry development evidence; no clinical-trial or official combined score is available or claimed.",
            "Bootstrap frequencies are uncertainty summaries of fixed OOF predictions, not posterior probabilities.",
        ],
    }


# ---------------------------------------------------------------------------
# Stage C report payload builders
# ---------------------------------------------------------------------------


def _panel_meta(context: M14BContext, cid: str) -> dict[str, Any]:
    row = next(p for p in context.config["candidate_panel"] if p["candidate_id"] == cid)
    return {
        "role": row.get("role"),
        "family": row.get("family"),
        "representation": row.get("representation"),
        "definition": row.get("definition"),
        "matched_control": row.get("matched_control"),
    }


def build_cv_results_report(
    context: M14BContext,
    keys_c1: Sequence[tuple[int, int]],
    aggregate_c1: Mapping[str, Any],
    route_c1: Mapping[str, Mapping[str, Any]],
    aggregate_c2: Mapping[str, Any] | None,
    route_c2: Mapping[str, Mapping[str, Any]] | None,
    stage_c2_activated: bool,
) -> dict[str, Any]:
    def _clean_section(
        keys: Sequence[tuple[int, int]],
        agg_result: Mapping[str, Any],
        routes: Mapping[str, Mapping[str, Any]] | None,
        eligible_ids: Sequence[str],
    ) -> dict[str, Any]:
        ref = agg_result["reference"]
        out_candidates = {}
        for cid in eligible_ids:
            if cid not in agg_result["aggregates"]:
                continue
            agg = agg_result["aggregates"][cid]
            meta = _panel_meta(context, cid)
            entry = {
                **meta,
                "clean_primary_c_index": float(agg["clean_primary_c_index"]),
                "clean_repeat_means": dict(agg["clean_repeat_means"]),
                "clean_fold_c_index": dict(agg["clean_fold_c_index"]),
                "clean_fold_delta_vs_k03": dict(agg["clean_fold_delta_vs_k03"]),
                "delta_vs_k03_clean": float(agg["delta_vs_k03_clean"]),
                "nonnegative_fold_count_vs_k03": int(agg["nonnegative_fold_count_vs_k03"]),
                "delta_vs_matched_control_clean": agg.get("delta_vs_matched_control_clean"),
                "nonnegative_fold_count_vs_matched_control": agg.get(
                    "nonnegative_fold_count_vs_matched_control"
                ),
                "clean_fold_delta_vs_matched_control": agg.get(
                    "clean_fold_delta_vs_matched_control"
                ),
            }
            if routes is not None and cid in routes:
                entry["route_assessment"] = dict(routes[cid])
            out_candidates[cid] = entry
        return {
            "folds": [
                {
                    "repeat_seed": int(k[0]),
                    "outer_fold": int(k[1]),
                    "split_fingerprint": context.fold_index[k]["expected"]["fingerprint"],
                }
                for k in keys
            ],
            "reference_k03": {
                "clean_primary_c_index": float(ref["clean_primary_c_index"]),
                "clean_repeat_means": dict(ref["clean_repeat_means"]),
                "clean_fold_scores": dict(ref["clean_fold_scores"]),
            },
            "candidates": out_candidates,
        }

    c1 = _clean_section(keys_c1, aggregate_c1, route_c1, PANEL_ORDER)
    if abs(c1["reference_k03"]["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
        raise M14BExperimentError("Stage C1 reference clean primary mismatch in CV report")
    report: dict[str, Any] = {
        **_base_report(context),
        "stage": "Registry development cross-validation results (Stage C1; Stage C2 if activated)",
        "primary_metric": context.config["validation"]["primary_metric"],
        "stage_c1": c1,
        "stage_c2_activated": bool(stage_c2_activated),
        "reference_k03_full_15_fold": {
            "clean_primary_c_index": float(context.reference_metrics["reconstructed_clean_primary"]),
            "clean_repeat_means": dict(context.reference_metrics["reconstructed_repeat_means"]),
            "worst_frozen_scenario": context.reference_metrics["reconstructed_worst_frozen_scenario"],
            "worst_frozen_primary": float(context.reference_metrics["reconstructed_worst_frozen_primary"]),
            "mean_frozen_primary": float(context.reference_metrics["reconstructed_mean_frozen_primary"]),
            "worst_schedule_scenario": context.reference_metrics["reconstructed_worst_schedule_scenario"],
            "worst_schedule_primary": float(context.reference_metrics["reconstructed_worst_schedule_primary"]),
            "mean_schedule_primary": float(context.reference_metrics["reconstructed_mean_schedule_primary"]),
        },
        "limitations": [
            "Repeated registry development folds are dependent; repeated CV is exploratory evidence, not independent confirmation.",
            "No test outcomes, trial outcomes, or official combined score are available locally; registry C-index is not a trial-performance estimate.",
            "Confirmation partition is consumed and not accessed again.",
        ],
    }
    if stage_c2_activated and aggregate_c2 is not None and route_c2 is not None:
        eval_ids = [
            cid for cid in PANEL_ORDER if cid in aggregate_c2["aggregates"]
        ]
        c2 = _clean_section(
            sorted(context.fold_index.keys()), aggregate_c2, route_c2, eval_ids
        )
        if abs(c2["reference_k03"]["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["clean_primary"]) > 1e-9:
            raise M14BExperimentError("Stage C2 reference clean primary mismatch in CV report")
        if c2["reference_k03"]["clean_repeat_means"].get("2027") is None or abs(
            c2["reference_k03"]["clean_repeat_means"]["2027"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]
        ) > 1e-9:
            raise M14BExperimentError("Stage C2 reference repeat-2027 mismatch in CV report")
        report["stage_c2"] = c2
    else:
        report["stage_c2"] = {
            "status": "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_TRANSFER_CANDIDATE",
            "note": "No non-reference transfer candidate passed Stage C1 clean or robustness screening; Stage C2 was explicitly not activated.",
        }
    return report


def build_paired_comparisons_report(
    context: M14BContext,
    bootstrap_c1: Mapping[str, Any],
    bootstrap_c2: Mapping[str, Any] | None,
    stage_c2_activated: bool,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        **_base_report(context),
        "bootstrap_protocol": {
            "method": "paired patient-level stratified bootstrap on fixed OOF predictions",
            "n_resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "fixed_oof_predictions": True,
            "common_patient_resampling_weights_across_candidates_and_comparators": True,
            "comparators": ["REF_K03", "matched_registry_only_control"],
            "confidence_interval": "95% percentile interval of paired candidate-minus-comparator primary delta",
            "interpretation": "Bootstrap frequencies summarize sampling uncertainty on fixed OOF predictions and are NOT posterior probabilities; intervals exclude model-refitting/selection/trial-transport uncertainty.",
        },
        "stage_c1": bootstrap_c1,
        "stage_c2_activated": bool(stage_c2_activated),
    }
    if stage_c2_activated and bootstrap_c2 is not None:
        report["stage_c2"] = bootstrap_c2
    else:
        report["stage_c2"] = {
            "status": "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_TRANSFER_CANDIDATE"
        }
    report["all_comparisons"] = []
    for stage_name, boot in (("stage_c1", bootstrap_c1), ("stage_c2", bootstrap_c2)):
        if not boot:
            continue
        models = boot.get("models", {})
        for comp in boot.get("comparisons", []):
            cand = comp["candidate"]
            champion = comp["champion"]
            report["all_comparisons"].append(
                {
                    "stage": stage_name,
                    "candidate": cand,
                    "comparator": champion,
                    "comparator_role": "K03_reference" if champion == "REF_K03" else "matched_registry_only_control",
                    "observed_primary_delta": float(comp["observed_primary_delta"]),
                    "bootstrap_delta_mean": float(comp["bootstrap_delta_mean"]),
                    "bootstrap_delta_sd": float(comp["bootstrap_delta_sd"]),
                    "bootstrap_delta_ci_95_low": float(comp["bootstrap_delta_ci_95_low"]),
                    "bootstrap_delta_ci_95_high": float(comp["bootstrap_delta_ci_95_high"]),
                    "bootstrap_probability_delta_gt_zero": float(comp["bootstrap_probability_delta_gt_zero"]),
                    "bootstrap_probability_note": "frequency on fixed OOF resamples; not a posterior probability",
                    "candidate_bootstrap_ci_95": [
                        float(models[cand]["bootstrap_primary_ci_95_low"]),
                        float(models[cand]["bootstrap_primary_ci_95_high"]),
                    ] if cand in models else None,
                    "comparator_bootstrap_ci_95": [
                        float(models[champion]["bootstrap_primary_ci_95_low"]),
                        float(models[champion]["bootstrap_primary_ci_95_high"]),
                    ] if champion in models else None,
                }
            )
    report["repeated_fold_consistency_note"] = "Repeat-level means and per-fold win/loss/tie counts are reported alongside bootstrap intervals; repeated-fold observations are dependent."
    return report


def _robustness_candidate_entry(
    context: M14BContext,
    cid: str,
    agg: Mapping[str, Any],
) -> dict[str, Any]:
    meta = _panel_meta(context, cid)
    robust = list(ALL_ROBUSTNESS_SCENARIOS)
    frozen = list(FROZEN_ROBUSTNESS_SCENARIOS)
    feat = list(FEATURE_BLOCK_DROPOUT_STRESSES)
    sched = list(FROZEN_SCHEDULE_SCENARIOS)
    scenarios_payload = {}
    for sid in ALL_SCENARIOS:
        entry = {
            "candidate_primary_c_index": float(agg["scenario_primaries"][sid]),
            "delta_vs_k03": float(agg["scenario_deltas_vs_k03"][sid]),
            "k03_primary_c_index": float(agg["reference_scenario_primaries"][sid]),
        }
        if "scenario_deltas_vs_matched_control" in agg:
            entry["delta_vs_matched_control"] = float(agg["scenario_deltas_vs_matched_control"][sid])
        scenarios_payload[sid] = entry
    out = {
        **meta,
        "candidate_id": cid,
        "clean_primary_c_index": float(agg["clean_primary_c_index"]),
        "delta_vs_k03_clean": float(agg["delta_vs_k03_clean"]),
        "scenarios": scenarios_payload,
        "worst_robustness_scenario": agg["worst_robustness_scenario"],
        "worst_robustness_delta_vs_k03": float(agg["worst_robustness_delta_vs_k03"]),
        "mean_robustness_delta_vs_k03": float(agg["mean_robustness_delta_vs_k03"]),
        "worst_frozen_scenario": agg["worst_frozen_scenario"],
        "worst_frozen_delta_vs_k03": float(agg["worst_frozen_delta_vs_k03"]),
        "mean_frozen_delta_vs_k03": float(agg["mean_frozen_delta_vs_k03"]),
        "worst_feature_block_dropout_scenario": agg["worst_feature_block_dropout_scenario"],
        "worst_feature_block_dropout_delta_vs_k03": float(agg["worst_feature_block_dropout_delta_vs_k03"]),
        "mean_feature_block_dropout_delta_vs_k03": float(agg["mean_feature_block_dropout_delta_vs_k03"]),
        "worst_schedule_scenario": agg["worst_schedule_scenario"],
        "worst_schedule_delta_vs_k03": float(agg["worst_schedule_delta_vs_k03"]),
        "mean_schedule_delta_vs_k03": float(agg["mean_schedule_delta_vs_k03"]),
        "scenario_group_means": {
            "robustness_19": float(agg["mean_robustness_delta_vs_k03"]),
            "frozen_13": float(agg["mean_frozen_delta_vs_k03"]),
            "feature_block_6": float(agg["mean_feature_block_dropout_delta_vs_k03"]),
            "schedule_7": float(agg["mean_schedule_delta_vs_k03"]),
        },
        "transfer_diagnostic_scenarios": {
            sid: {
                "candidate_primary_c_index": float(agg["transfer_diagnostic_primaries"][sid]),
                "delta_vs_candidate_clean": float(agg["transfer_diagnostic_delta_vs_clean"][sid]),
                "delta_vs_k03_transfer_diagnostic": float(agg["transfer_diagnostic_delta_vs_k03"][sid]),
            }
            for sid in TRANSFER_DIAGNOSTIC_SCENARIOS
        },
    }
    if "scenario_deltas_vs_matched_control" in agg:
        out.update(
            {
                "matched_control_id": agg["matched_control_id"],
                "worst_robustness_scenario_vs_matched_control": agg["worst_robustness_scenario_vs_matched_control"],
                "worst_robustness_delta_vs_matched_control": float(agg["worst_robustness_delta_vs_matched_control"]),
                "mean_robustness_delta_vs_matched_control": float(agg["mean_robustness_delta_vs_matched_control"]),
                "worst_frozen_scenario_vs_matched_control": agg["worst_frozen_scenario_vs_matched_control"],
                "worst_frozen_delta_vs_matched_control": float(agg["worst_frozen_delta_vs_matched_control"]),
                "mean_frozen_delta_vs_matched_control": float(agg["mean_frozen_delta_vs_matched_control"]),
                "worst_schedule_scenario_vs_matched_control": agg["worst_schedule_scenario_vs_matched_control"],
                "worst_schedule_delta_vs_matched_control": float(agg["worst_schedule_delta_vs_matched_control"]),
                "mean_schedule_delta_vs_matched_control": float(agg["mean_schedule_delta_vs_matched_control"]),
            }
        )
    return out


def build_robustness_report(
    context: M14BContext,
    keys_c1: Sequence[tuple[int, int]],
    aggregate_c1: Mapping[str, Any],
    route_c1: Mapping[str, Mapping[str, Any]],
    aggregate_c2: Mapping[str, Any] | None,
    route_c2: Mapping[str, Mapping[str, Any]] | None,
    stage_c2_activated: bool,
    earlier_cutoff_sensitivity: Mapping[str, Any],
) -> dict[str, Any]:
    ref_c1 = aggregate_c1["reference"]
    reference_c1_summary = {
        "clean_primary_c_index": float(ref_c1["clean_primary_c_index"]),
        "scenario_primaries": {sid: float(ref_c1["scenario_primaries"][sid]) for sid in ALL_SCENARIOS},
        "worst_robustness_scenario": min(
            ALL_ROBUSTNESS_SCENARIOS,
            key=lambda s: (float(ref_c1["scenario_primaries"][s]), s),
        ),
        "worst_frozen_scenario": min(
            FROZEN_ROBUSTNESS_SCENARIOS,
            key=lambda s: (float(ref_c1["scenario_primaries"][s]), s),
        ),
        "mean_frozen_primary": float(
            np.mean([ref_c1["scenario_primaries"][s] for s in FROZEN_ROBUSTNESS_SCENARIOS])
        ),
        "worst_schedule_scenario": min(
            FROZEN_SCHEDULE_SCENARIOS,
            key=lambda s: (float(ref_c1["scenario_primaries"][s]), s),
        ),
        "mean_schedule_primary": float(
            np.mean([ref_c1["scenario_primaries"][s] for s in FROZEN_SCHEDULE_SCENARIOS])
        ),
    }
    report: dict[str, Any] = {
        **_base_report(context),
        "stage": "Robustness, schedule, transfer-diagnostic and source-transfer sensitivity results",
        "scenario_definitions": {
            "frozen_robustness_13": list(FROZEN_ROBUSTNESS_SCENARIOS),
            "feature_block_dropout_6": list(FEATURE_BLOCK_DROPOUT_STRESSES),
            "robustness_guardrail_pool_19": list(ALL_ROBUSTNESS_SCENARIOS),
            "schedule_7": list(FROZEN_SCHEDULE_SCENARIOS),
            "transfer_diagnostic_scenarios": list(TRANSFER_DIAGNOSTIC_SCENARIOS),
            "all_evaluation_scenarios": list(ALL_SCENARIOS),
        },
        "stress_evaluation_rules": {
            "outcomes_unchanged": True,
            "clean_fitted_state_reused_for_stress": True,
            "validation_only_stress_evaluation": True,
            "no_validation_preprocessing_or_model_refit": True,
            "no_fabricated_observations_or_outcome_driven_selection": True,
            "feature_block_noop_scope": "M12C toxicity/medical-history/concomitant stresses are no-ops for K03 compact/transfer and strict-common representations; prior stresses change K03 component C and K03-based candidates; reported explicitly for every scenario.",
        },
        "stage_c1": {
            "keys": [_fold_key_str(k) for k in keys_c1],
            "reference_k03": reference_c1_summary,
            "candidates": {
                cid: _robustness_candidate_entry(context, cid, aggregate_c1["aggregates"][cid])
                for cid in PANEL_ORDER
                if cid in aggregate_c1["aggregates"]
            },
        },
        "source_transfer_diagnostics": {
            "common_support_summary": context.support_diagnostics.get(
                "combined_registry_development_support_summary",
                {},
            ),
            "common_support_handling_rules": context.support_diagnostics["deterministic_unsupported_handling_predeclared"],
            "unsupported_category_behavior_definition": "Validation-only predeclared diagnostic scenario TRANSFER_DIAG_UNSUPPORTED_AS_MISSING sets registry age_group_5, ECOG grades >=2, grade_4, and BMI outside external bounds to missing (instead of deterministic collapse/clip) before clean-fold training-median imputation; only common-support-derived components/auxiliary scores change while base accepted K03 compact/transfer features are unchanged. Descriptive only, not used for selection.",
            "stage_c1_transfer_diagnostic_scenarios": {
                cid: {
                    sid: {
                        "candidate_primary_c_index": float(aggregate_c1["aggregates"][cid]["transfer_diagnostic_primaries"][sid]),
                        "delta_vs_candidate_clean": float(aggregate_c1["aggregates"][cid]["transfer_diagnostic_delta_vs_clean"][sid]),
                        "delta_vs_k03_transfer_diagnostic": float(aggregate_c1["aggregates"][cid]["transfer_diagnostic_delta_vs_k03"][sid]),
                    }
                    for sid in TRANSFER_DIAGNOSTIC_SCENARIOS
                }
                for cid in PANEL_ORDER
                if cid in aggregate_c1["aggregates"]
            },
            "earlier_cutoff_sensitivity": dict(earlier_cutoff_sensitivity),
            "treatment_arm_prognostic_consistency": {
                "source": "reports/m14b_external_model_validation.json",
                "patient_level_cv_mean_by_arm": context.external_validation["patient_level_stratified_cv"]["mean_over_folds"],
                "site_grouped_holdout_by_arm": context.external_validation["site_grouped_holdout"].get("arms", {}),
                "earlier_cutoff_source_cv": context.external_validation.get("earlier_cutoff_source_cv") or context.external_validation.get("earlier_cutoff_sensitivity_source_cv"),
                "interpretation": "External arm-stratified/shared-coefficient and arm-specific equal-weight prognostic construction, evaluated within randomized arms; prognostic consistency only, not causal treatment effect and not competition trial performance.",
            },
            "diagnostics_do_not_trigger_additional_model_weight_seed_or_feature_search": True,
        },
        "limitations": [
            "All robustness/schedule scenarios are registry proxy stresses with unchanged outcomes and clean-fitted validation-time scoring; they do not reproduce hidden trial assessment schedules or treatment effects.",
            "Transfer diagnostic scenarios and earlier cutoff sensitivity are descriptive only and are excluded from route pass/fail criteria.",
            "Source transfer diagnostics cannot compensate for absence of trial-domain outcome validation.",
        ],
    }
    if stage_c2_activated and aggregate_c2 is not None:
        ref_c2 = aggregate_c2["reference"]
        ref_c2_summary = {
            "clean_primary_c_index": float(ref_c2["clean_primary_c_index"]),
            "scenario_primaries": {sid: float(ref_c2["scenario_primaries"][sid]) for sid in ALL_SCENARIOS},
            "worst_robustness_scenario": min(
                ALL_ROBUSTNESS_SCENARIOS,
                key=lambda s: (float(ref_c2["scenario_primaries"][s]), s),
            ),
            "worst_frozen_scenario": min(
                FROZEN_ROBUSTNESS_SCENARIOS,
                key=lambda s: (float(ref_c2["scenario_primaries"][s]), s),
            ),
            "mean_frozen_primary": float(
                np.mean([ref_c2["scenario_primaries"][s] for s in FROZEN_ROBUSTNESS_SCENARIOS])
            ),
            "worst_schedule_scenario": min(
                FROZEN_SCHEDULE_SCENARIOS,
                key=lambda s: (float(ref_c2["scenario_primaries"][s]), s),
            ),
            "mean_schedule_primary": float(
                np.mean([ref_c2["scenario_primaries"][s] for s in FROZEN_SCHEDULE_SCENARIOS])
            ),
        }
        report["stage_c2"] = {
            "keys": sorted(_fold_key_str(k) for k in context.fold_index),
            "reference_k03": ref_c2_summary,
            "candidates": {
                cid: _robustness_candidate_entry(context, cid, aggregate_c2["aggregates"][cid])
                for cid in PANEL_ORDER
                if cid in aggregate_c2["aggregates"]
            },
            "stage_c2_transfer_diagnostic_scenarios": {
                cid: {
                    sid: {
                        "candidate_primary_c_index": float(aggregate_c2["aggregates"][cid]["transfer_diagnostic_primaries"][sid]),
                        "delta_vs_candidate_clean": float(aggregate_c2["aggregates"][cid]["transfer_diagnostic_delta_vs_clean"][sid]),
                        "delta_vs_k03_transfer_diagnostic": float(aggregate_c2["aggregates"][cid]["transfer_diagnostic_delta_vs_k03"][sid]),
                    }
                    for sid in TRANSFER_DIAGNOSTIC_SCENARIOS
                }
                for cid in aggregate_c2["aggregates"]
                if cid != "REF_K03"
            },
        }
    else:
        report["stage_c2"] = {
            "status": "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_TRANSFER_CANDIDATE"
        }
    return report


def build_complementarity_report(
    context: M14BContext,
    keys_c1: Sequence[tuple[int, int]],
    panel_preds_c1: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    keys_c2: Sequence[tuple[int, int]] | None,
    panel_preds_c2: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]] | None,
    stage_c2_activated: bool,
) -> dict[str, Any]:
    comp_c1 = complementarity_vs_k03(
        context,
        keys_c1,
        panel_preds_c1,
        [c for c in PANEL_ORDER if c != "REF_K03"],
        "Stage C1 fixed OOF clean predictions on five repeat-2027 folds",
    )
    report: dict[str, Any] = {
        **_base_report(context),
        "stage": "Complementarity of locked panel candidates relative to accepted K03",
        "reference_id": "REF_K03",
        "definitions": {
            "pair_score": "1 concordant, 0.5 tied, 0 discordant on exact comparable pairs",
            "recovered_lost_equivalent_pairs": "max(score_candidate - score_reference, 0) / reverse summed over comparable pairs",
            "net_concordance_change": "recovered minus lost equivalent pairs equals candidate minus reference concordant equivalent pairs",
            "spearman": "within-fold Spearman correlation of clean OOF risk predictions",
        },
        "stage_c1": comp_c1,
        "stage_c2_activated": bool(stage_c2_activated),
    }
    if stage_c2_activated and keys_c2 is not None and panel_preds_c2 is not None:
        report["stage_c2"] = complementarity_vs_k03(
            context,
            keys_c2,
            panel_preds_c2,
            [c for c in panel_preds_c2 if c != "REF_K03"],
            "Stage C2 fixed OOF clean predictions on all 15 frozen folds",
        )
    else:
        report["stage_c2"] = {"status": "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_TRANSFER_CANDIDATE"}
    return report


def compute_earlier_cutoff_sensitivity(
    context: M14BContext,
    store: M14BFoldStore,
    keys: Sequence[tuple[int, int]],
    stage_c2_passers: Sequence[str],
    aggregate_c2: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not stage_c2_passers or aggregate_c2 is None:
        return {
            "status": "NOT_APPLICABLE_NO_STAGE_C2_SURVIVOR",
            "source_cutoff": str(context.config["e10_source"]["sensitivity_cutoff"]),
            "note": "Registry-level earlier-cutoff sensitivity is reported only for Stage C1-qualified transfer candidates evaluated at Stage C2; source-level earlier-cutoff CV sensitivity is reported in m14b_external_model_validation.json.",
            "candidates": {},
        }
    tables = load_e10_tables(context.repo_root, context.config)
    ds_alt = build_e10_dataset(
        tables,
        cutoff=str(context.config["e10_source"]["sensitivity_cutoff"]),
        endpoint="documented_progression",
    )
    alt = fit_external_transfer_models(ds_alt, source_label="E10_sensitivity_20240330")
    ref_primary = float(aggregate_c2["reference"]["clean_primary_c_index"])
    ref_fold_scores = {
        k: float(v) for k, v in aggregate_c2["reference"]["clean_fold_scores"].items()
    }
    external_dependent = {
        "E_COX_ONLY", "E_XGB_ONLY", "ENS_E_COX20", "ENS_E_XGB20",
        "R_PRIOR_COX", "ENS_R_PRIOR_COX20", "K03_AUX_E10",
    }
    results: dict[str, Any] = {}
    for cid in stage_c2_passers:
        if cid not in external_dependent:
            results[cid] = {
                "applicable": False,
                "reason": "candidate does not ingest external E10 prognostic scores or external Cox coefficients",
            }
            continue
        fold_scores: dict[str, float] = {}
        rows: list[tuple[tuple[int, int], float]] = []
        for key in keys:
            payload = compute_fold_candidates(
                context,
                store,
                key,
                [cid],
                external_models_override=alt,
                save_checkpoints=False,
            )[cid]
            sc = _score_fold_preds(context, key, np.asarray(payload["clean_predictions"], dtype=float), f"earlier_cutoff:{cid}:{key}")
            fold_scores[_fold_key_str(key)] = float(sc["c_index"])
            rows.append((key, float(sc["c_index"])))
        primary, repeat_means = _primary_from_rows(rows)
        fold_delta = {k: float(v - ref_fold_scores[k]) for k, v in fold_scores.items()}
        results[cid] = {
            "applicable": True,
            "clean_primary_c_index": float(primary),
            "delta_vs_k03_clean": float(primary - ref_primary),
            "clean_repeat_means": {str(k): v for k, v in sorted(repeat_means.items())},
            "clean_fold_scores": fold_scores,
            "clean_fold_delta_vs_k03": fold_delta,
            "nonnegative_fold_count_vs_k03": int(sum(1 for v in fold_delta.values() if v >= -1e-12)),
            "alternative_model_fingerprint": alt.model_fingerprint,
            "note": "same locked candidate recipe with external E10 frozen models refitted on earlier 20240330 cutoff documented-progression endpoint (same 531-patient population); descriptive source-cutoff sensitivity only, not route criterion and not independent validation",
        }
    return {
        "status": "COMPUTED_FOR_STAGE_C2_EVALUATED_TRANSFER_CANDIDATES",
        "source_cutoff": str(context.config["e10_source"]["sensitivity_cutoff"]),
        "source_landmark_n": int(len(ds_alt)),
        "source_documented_progression_events": int(ds_alt["event"].sum()),
        "alternative_model_fingerprint": alt.model_fingerprint,
        "candidates": results,
        "interpretation": "Sensitivity of surviving candidates to earlier E10 database cutoff; same-population sensitivity, not independent validation, not used for route pass/fail.",
    }


def _format_float(value: Any, *, signed: bool = False) -> str:
    if value is None:
        return ""
    v = float(value)
    if not math.isfinite(v):
        return ""
    return f"{v:+.12f}" if signed else f"{v:.12f}"


def write_candidate_comparison_csv(
    context: M14BContext,
    path: Path,
    aggregate_c1: Mapping[str, Any],
    route_c1: Mapping[str, Mapping[str, Any]],
    aggregate_c2: Mapping[str, Any] | None,
    route_c2: Mapping[str, Mapping[str, Any]] | None,
    stage_c2_activated: bool,
) -> None:
    columns = [
        "candidate_id", "role", "matched_control", "family", "representation",
        "stage_c1_clean_primary", "stage_c1_delta_vs_k03",
        "stage_c1_delta_vs_matched_control", "stage_c1_nonnegative_folds_vs_k03",
        "stage_c1_nonnegative_folds_vs_matched_control",
        "stage_c1_worst_robustness_delta_vs_k03",
        "stage_c1_worst_robustness_delta_vs_matched_control",
        "stage_c1_mean_robustness_delta_vs_k03", "stage_c1_worst_frozen_delta_vs_k03",
        "stage_c1_worst_schedule_delta_vs_k03", "stage_c1_mean_schedule_delta_vs_k03",
        "stage_c1_clean_route_pass", "stage_c1_robustness_route_pass", "stage_c1_passed",
        "stage_c2_activated", "stage_c2_clean_primary", "stage_c2_delta_vs_k03",
        "stage_c2_delta_vs_matched_control", "stage_c2_worst_robustness_delta_vs_k03",
        "stage_c2_worst_robustness_delta_vs_matched_control",
        "stage_c2_mean_robustness_delta_vs_k03", "stage_c2_worst_frozen_delta_vs_k03",
        "stage_c2_worst_frozen_delta_vs_matched_control",
        "stage_c2_worst_schedule_delta_vs_k03", "stage_c2_mean_schedule_delta_vs_k03",
        "stage_c2_route_a_pass", "stage_c2_route_b_pass", "stage_c2_meets_route",
    ]
    rows = []
    for cid in PANEL_ORDER:
        meta = _panel_meta(context, cid)
        a1 = aggregate_c1["aggregates"][cid]
        is_transfer = cid in TRANSFER_CANDIDATES
        r1 = route_c1.get(cid)
        row = {
            "candidate_id": cid,
            "role": meta["role"],
            "matched_control": meta["matched_control"] or "",
            "family": meta["family"] or "",
            "representation": meta["representation"] or "",
            "stage_c1_clean_primary": _format_float(a1["clean_primary_c_index"]),
            "stage_c1_delta_vs_k03": _format_float(a1["delta_vs_k03_clean"], signed=True),
            "stage_c1_delta_vs_matched_control": _format_float(a1.get("delta_vs_matched_control_clean"), signed=True),
            "stage_c1_nonnegative_folds_vs_k03": str(int(a1["nonnegative_fold_count_vs_k03"])),
            "stage_c1_nonnegative_folds_vs_matched_control": (
                str(int(a1["nonnegative_fold_count_vs_matched_control"]))
                if "nonnegative_fold_count_vs_matched_control" in a1 else ""
            ),
            "stage_c1_worst_robustness_delta_vs_k03": _format_float(a1["worst_robustness_delta_vs_k03"], signed=True),
            "stage_c1_worst_robustness_delta_vs_matched_control": _format_float(a1.get("worst_robustness_delta_vs_matched_control"), signed=True),
            "stage_c1_mean_robustness_delta_vs_k03": _format_float(a1["mean_robustness_delta_vs_k03"], signed=True),
            "stage_c1_worst_frozen_delta_vs_k03": _format_float(a1["worst_frozen_delta_vs_k03"], signed=True),
            "stage_c1_worst_schedule_delta_vs_k03": _format_float(a1["worst_schedule_delta_vs_k03"], signed=True),
            "stage_c1_mean_schedule_delta_vs_k03": _format_float(a1["mean_schedule_delta_vs_k03"], signed=True),
            "stage_c1_clean_route_pass": str(bool(r1["clean_route_pass"])) if is_transfer and r1 else "False",
            "stage_c1_robustness_route_pass": str(bool(r1["robustness_route_pass"])) if is_transfer and r1 else "False",
            "stage_c1_passed": str(bool(is_transfer and r1 and r1["meets_either_route"])),
            "stage_c2_activated": str(bool(stage_c2_activated and aggregate_c2 is not None and cid in aggregate_c2["aggregates"])),
            "stage_c2_clean_primary": "",
            "stage_c2_delta_vs_k03": "",
            "stage_c2_delta_vs_matched_control": "",
            "stage_c2_worst_robustness_delta_vs_k03": "",
            "stage_c2_worst_robustness_delta_vs_matched_control": "",
            "stage_c2_mean_robustness_delta_vs_k03": "",
            "stage_c2_worst_frozen_delta_vs_k03": "",
            "stage_c2_worst_frozen_delta_vs_matched_control": "",
            "stage_c2_worst_schedule_delta_vs_k03": "",
            "stage_c2_mean_schedule_delta_vs_k03": "",
            "stage_c2_route_a_pass": "",
            "stage_c2_route_b_pass": "",
            "stage_c2_meets_route": "",
        }
        if stage_c2_activated and aggregate_c2 is not None and cid in aggregate_c2["aggregates"]:
            a2 = aggregate_c2["aggregates"][cid]
            r2 = route_c2.get(cid) if route_c2 else None
            row.update(
                {
                    "stage_c2_clean_primary": _format_float(a2["clean_primary_c_index"]),
                    "stage_c2_delta_vs_k03": _format_float(a2["delta_vs_k03_clean"], signed=True),
                    "stage_c2_delta_vs_matched_control": _format_float(a2.get("delta_vs_matched_control_clean"), signed=True),
                    "stage_c2_worst_robustness_delta_vs_k03": _format_float(a2["worst_robustness_delta_vs_k03"], signed=True),
                    "stage_c2_worst_robustness_delta_vs_matched_control": _format_float(a2.get("worst_robustness_delta_vs_matched_control"), signed=True),
                    "stage_c2_mean_robustness_delta_vs_k03": _format_float(a2["mean_robustness_delta_vs_k03"], signed=True),
                    "stage_c2_worst_frozen_delta_vs_k03": _format_float(a2["worst_frozen_delta_vs_k03"], signed=True),
                    "stage_c2_worst_frozen_delta_vs_matched_control": _format_float(a2.get("worst_frozen_delta_vs_matched_control"), signed=True),
                    "stage_c2_worst_schedule_delta_vs_k03": _format_float(a2["worst_schedule_delta_vs_k03"], signed=True),
                    "stage_c2_mean_schedule_delta_vs_k03": _format_float(a2["mean_schedule_delta_vs_k03"], signed=True),
                    "stage_c2_route_a_pass": str(bool(r2["route_a_pass"])) if r2 else "False",
                    "stage_c2_route_b_pass": str(bool(r2["route_b_pass"])) if r2 else "False",
                    "stage_c2_meets_route": str(bool(r2 and r2["meets_either_route"])),
                }
            )
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def protected_evidence_counts_from_runtime(runtime: Mapping[str, Any]) -> dict[str, int]:
    """Read authoritative protected-evidence counts from the nested runtime report.

    M14B historical Markdown rendered zeros because it looked for top-level keys
    while the runtime JSON stores counts under ``protected_evidence_integrity``.
    This corrected accessor preserves backwards compatibility with top-level
    keys if present and is the single source used by the Markdown builder.
    """
    nested = runtime.get("protected_evidence_integrity", {})
    if not isinstance(nested, Mapping):
        nested = {}
    keys = (
        "protected_files_verified",
        "raw_csvs_verified",
        "m14a_reports_verified",
        "private_reference_artifacts_verified",
    )
    out: dict[str, int] = {}
    for key in keys:
        value = nested.get(key, runtime.get(key, 0))
        try:
            out[key] = int(value)
        except Exception:
            out[key] = 0
    return out


def build_markdown_report(
    *,
    context: M14BContext,
    stop_condition: str,
    stage_c2_activated: bool,
    passed_transfer_candidates: Sequence[str],
    meeting_candidates: Sequence[str],
    aggregate_c1: Mapping[str, Any],
    route_c1: Mapping[str, Mapping[str, Any]],
    aggregate_c2: Mapping[str, Any] | None,
    route_c2: Mapping[str, Mapping[str, Any]] | None,
    bootstrap_c1: Mapping[str, Any],
    bootstrap_c2: Mapping[str, Any] | None,
    earlier_cutoff_sensitivity: Mapping[str, Any],
    runtime: Mapping[str, Any],
    report_hashes: Mapping[str, str],
) -> str:
    lines: list[str] = []
    lines.append("# M14B — External Supervised Survival Transfer Learning (E10 PHILA)")
    lines.append("")
    lines.append(f"Date: {REPORT_DATE} | Milestone: M14B | Starting checkpoint: `{M14B_STARTING_CHECKPOINT}`")
    lines.append(f"Locked config SHA-256: `{context.config_sha}`")
    lines.append(f"Final stop condition: **`{stop_condition}`**")
    lines.append("")
    lines.append("Status: **COMPLETE locally — CPU-only bounded research; no Kaggle notebook, no submission, no confirmation access, no full-data refit, no automatic promotion.**")
    lines.append("")
    lines.append("## 1. Objective, scope and compliance")
    lines.append("")
    lines.append("Evaluated whether the independently qualified external E10 (PHILA) cohort provides genuine transferable prognostic information that improves the accepted K03 three-family survival ensemble on the frozen 974-patient M3 development partition. Only E10 was used; E11/E12 were deferred. K03 and K04.1a remain immutable. All external raw records, patient-level predictions, fitted artifacts and checkpoints remain in ignored private directories. Committed reports are aggregate-only without patient identifiers.")
    lines.append("")
    lines.append("- CPU-only, no GPU/CUDA, no new dependencies; Kaggle Install dependencies remain empty; both accepted native CPU runtime profiles preserved.")
    lines.append("- Primary metric: official registry Harrell C-index on frozen M3 development folds; no trial outcomes or official combined score exist locally; registry repeated CV is exploratory, not independent confirmation.")
    lines.append("- Confirmation partition (172 patients) was consumed previously and was not accessed again (only frozen development membership used).")
    lines.append("- No weight, horizon, seed, feature-subset or hyperparameter search beyond the locked 13-row panel was performed.")
    lines.append("")
    lines.append("## 2. Stage A — Mandatory M14A.1 semantic and temporal corrections")
    lines.append("")
    ov = context.endpoint_summary["origin_verification"]
    lines.append(f"- **Treatment-start origin:** `AVAL*30.4375 = ADT - RANDDT + 1` verified to max abs {ov['AVAL_vs_randomization_origin_max_abs_days']:.3g} days (randomization origin), while treatment-start origin `T0 = ADT - TRTSDT` differs by {ov['treatment_start_minus_randomization_origin_shift_days_range'][0]:.1f} to {ov['treatment_start_minus_randomization_origin_shift_days_range'][1]:.1f} days. T0 range {ov['T0_summary_days']['min']:.1f} to {ov['T0_summary_days']['max']:.1f}, median {ov['T0_summary_days']['median']:.1f}; {ov['T0_le_0_count']} randomized subjects had nonpositive treatment-start times and were excluded before the landmark. Landmark `T0>99` yields **{context.endpoint_summary['primary_documented_progression_20250530']['landmark_n']} patients**; membership is identical to randomization-origin landmark (symmetric difference 0); residual `T0-99` min {ov['landmark_residual_T0_minus_99_summary_days']['min']:.1f}, median {ov['landmark_residual_T0_minus_99_summary_days']['median']:.1f}, max {ov['landmark_residual_T0_minus_99_summary_days']['max']:.1f} days. Primary cutoff 20250530 retained; 20240330 is a same-population sensitivity cutoff, not independent validation.")
    pp = context.endpoint_summary["primary_documented_progression_20250530"]
    ps = context.endpoint_summary["sensitivity_documented_progression_20240330"]
    la = context.endpoint_summary["last_documented_progression_free_assessment_sensitivity"]
    lines.append(f"- **Endpoint harmonization:** documented progression only is the positive event. Primary 20250530: {pp['documented_progression_events']} documented progression events, {pp['death_without_progression']} deaths without progression censored at death date and never recoded as progression, {pp['other_censored']} other censored. Sensitivity 20240330: {ps['documented_progression_events']} documented progression events, {ps['death_without_progression']} deaths without progression, {ps['other_censored']} other censored. Composite PFS and OS retained separately and never mixed into the primary target.")
    lines.append(f"- **Last documented progression-free assessment sensitivity:** {la['retained_n']} of {la['landmark_primary_n']} primary-landmark patients retained ({la['documented_progression_events']} events, {la['censored']} censored; {la['excluded_non_progression_due_to_missing_or_pre_day99_assessment']} non-progression patients had no valid assessment after Day 99); ADSLRS provides first-response/limited assessment dates rather than a full longitudinal schedule, so assessment-based censoring is a documented sensitivity only.")
    lines.append("- **Shared-feature corrections (full corrected manifest in `reports/m14b_shared_feature_manifest.json`):**")
    lines.append("  - THERAPY4 equivalence **rejected** (E10 THERAPY4 is baseline combination chemotherapy, not prior adjuvant/neoadjuvant chemotherapy).")
    lines.append("  - TFIM / prior-treatment recency equivalence **rejected** (temporal semantics not identical).")
    lines.append("  - Recurrent disease equated to confirmed distant metastasis **rejected**.")
    lines.append("  - Baseline stage harmonization **rejected** (no independent staging date to verify baseline timing).")
    lines.append("  - Metastatic site count mapping **rejected** (different anatomical taxonomy/range; no masked code identity inference).")
    lines.append("- **Strict primary common representation (`M14B_STRICT_COMMON_V1`, 5 numeric features):** `age_group_common`, `ecog_impaired_common`, `grade_ordinal_common`, `grade_unknown_common`, `bmi_common`; fold-local training-only median imputation, fixed predeclared BMI clipping bounds [15.06, 43.26], no missingness-indicator predictors, no acquisition proxies, no treatment-specific variables. No extended stage/burden representation was admitted because semantic/temporal compatibility was not established before model evaluation.")
    sup = context.support_diagnostics["combined_registry_development_support_summary"]
    lines.append(f"- **Source vs target support:** on the 974 development patients, {sup['patients_with_any_unsupported_or_extrapolated_category']} have at least one unsupported/capped/clipped category and {sup['patients_with_any_common_feature_missing_value']} have at least one common-feature missing value; {sup['fully_supported_complete_common_representation']} are fully supported and complete. External E10: 531 landmark patients, age 20-75 (groups 1-4), ECOG only 0/1, grade I/II/III plus 230 unknown, BMI 15.06-43.26. Unsupported categories were handled deterministically (age 5→4, ECOG ≥2→impaired binary, grade 4→3, BMI clip; registry counts reported).")
    lines.append("")
    lines.append("## 3. Stage B — External prognostic models and source validation")
    lines.append("")
    ev = context.external_validation
    cv = ev["patient_level_stratified_cv"]["mean_over_folds"]
    site = ev["site_grouped_holdout"]
    fs = ev["final_frozen_external_models"]["training_summary"]
    lines.append("- **E_COX:** regularized Efron Cox (shared coefficients across two randomized treatment-arm-stratified risk sets; penalizer 0.1; pure NumPy/SciPy). Final frozen raw-scale coefficients on strict common features: " + ", ".join(f"`{c}`={v:+.4f}" for c, v in zip(COMMON_FEATURES, context.external_models.e_cox.beta_raw)) + ".")
    lines.append("- **E_XGB:** separate fixed accepted XGBoost `survival:cox` model per randomized arm (`max_depth=2`, `eta=0.05`, 100 fixed rounds, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=10`, seed 0); each arm normalized by its own external training-reference ECDF and combined with equal 0.5/0.5 weights. Prognostic score only, not a causal treatment-effect estimator.")
    lines.append("- **Final frozen external models** fitted once on all 531 eligible primary E10 landmark patients and frozen for registry transfer; no registry outcomes influenced external fitting or specification.")
    def _mean_metric_text(metric: str) -> str:
        m = cv[metric]
        if "overall" in m:
            return f"{m['overall']['mean_fold_c_index']:.6f}"
        return f"{m['mean_fold_c_index']:.6f}"
    lines.append(f"- **Source patient-level stratified 5-fold CV (seed 4201, 531 patients / 399 documented progression events):** mean fold overall C-index E_COX {_mean_metric_text('E_COX')}, E_XGB {_mean_metric_text('E_XGB')}, combined E10 score {_mean_metric_text('E10_PRIMARY_SCORE')}. These near-0.5 external-source results indicate little within-arm prognostic signal from the four strict clinical concepts in PHILA; this is NOT competition trial performance.")
    lines.append(f"- **Site-grouped 20% holdout:** {site['split_metadata']['heldout_site_count']} held-out sites, {site['split_metadata']['heldout_patient_count']} patients, {site['split_metadata']['heldout_events']} events; overall C-index E_COX {site['E_COX']['c_index']:.6f}, E_XGB {site['E_XGB']['c_index']:.6f}, combined {site['E10_PRIMARY_SCORE']['c_index']:.6f}. Site identifiers were never used as predictors.")
    lines.append("- **Within-arm consistency:** see `reports/m14b_external_model_validation.json` for per-arm CV/holdout C-indices, censoring counts and score diagnostics; treatment arms differ markedly in outcome rates and are never pooled into a causal treatment estimate.")
    lines.append("- **Earlier cutoff source CV sensitivity (20240330, same 531 patients / 375 events):** " + json.dumps(ev.get("earlier_cutoff_sensitivity_source_cv", {}).get("mean_fold_c_index", {}), sort_keys=True) + ".")
    lines.append("")
    lines.append("## 4. Stage C — Locked 13-row transfer panel")
    lines.append("")
    lines.append("Panel: `REF_K03`, `R_CTRL_COX`, `R_CTRL_XGB`, `E_COX_ONLY`, `E_XGB_ONLY`, `R_PRIOR_COX`, `ENS_R_CTRL_COX20`, `ENS_R_CTRL_XGB20`, `ENS_E_COX20`, `ENS_E_XGB20`, `ENS_R_PRIOR_COX20`, `K03_AUX_REGISTRY`, `K03_AUX_E10`. Transfer candidates: `E_COX_ONLY`, `E_XGB_ONLY`, `ENS_E_COX20`, `ENS_E_XGB20`, `R_PRIOR_COX`, `ENS_R_PRIOR_COX20`, `K03_AUX_E10`; matched controls: `R_CTRL_COX`, `R_CTRL_XGB`, `ENS_R_CTRL_COX20`, `ENS_R_CTRL_XGB20`, `K03_AUX_REGISTRY`.")
    lines.append("")
    lines.append("### Stage C1 — Exploratory screening on five repeat-2027 frozen folds")
    lines.append("")
    ref1 = aggregate_c1["reference"]
    lines.append(f"K03 same-fold reference reconstructed exactly: **{ref1['clean_primary_c_index']:.12f}** (expected {EXPECTED_K03_REFERENCE['repeat_2027_primary']:.12f}).")
    lines.append("")
    lines.append("| Candidate | Role | Clean C-index | Δ vs K03 | Δ vs matched control | Nonneg folds vs K03/control | Worst robustness Δ vs K03/control | Worst schedule Δ vs K03 | Stage C1 clean/robust pass |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---|")
    for cid in PANEL_ORDER:
        a = aggregate_c1["aggregates"][cid]
        meta = _panel_meta(context, cid)
        r = route_c1.get(cid)
        if cid in TRANSFER_CANDIDATES:
            nonneg = f"{a['nonnegative_fold_count_vs_k03']}/{a['nonnegative_fold_count_vs_matched_control']}"
            worst_r = f"{a['worst_robustness_delta_vs_k03']:+.6f}/{a['worst_robustness_delta_vs_matched_control']:+.6f}"
            passes = f"{r['clean_route_pass']}/{r['robustness_route_pass']}"
            delta_ctrl = f"{a['delta_vs_matched_control_clean']:+.6f}"
        else:
            nonneg = f"{a['nonnegative_fold_count_vs_k03']}/N/A"
            worst_r = f"{a['worst_robustness_delta_vs_k03']:+.6f}/N/A"
            passes = "N/A (not transfer)"
            delta_ctrl = "N/A"
        lines.append(
            f"| `{cid}` | {meta['role']} | {a['clean_primary_c_index']:.6f} | {a['delta_vs_k03_clean']:+.6f} | {delta_ctrl} | {nonneg} | {worst_r} | {a['worst_schedule_delta_vs_k03']:+.6f} | {passes} |"
        )
    lines.append("")
    lines.append(f"Stage C1 passed transfer candidates: **{', '.join(passed_transfer_candidates) if passed_transfer_candidates else 'NONE'}**; Stage C2 activated: **{stage_c2_activated}**.")
    if not stage_c2_activated:
        lines.append("")
        lines.append("No locked transfer candidate met either predeclared Stage C1 clean route (clean Δ vs K03 ≥ +0.001, clean Δ vs matched control ≥ +0.001, ≥4/5 nonnegative fold deltas vs each comparator, robustness/schedule guardrails) or robustness route (worst robustness Δ vs K03 ≥ +0.005, positive worst robustness Δ vs matched control, clean deltas vs both ≥ -0.002, schedule guardrails). Stage C2 was therefore explicitly not activated.")
    else:
        lines.append("")
        lines.append("### Stage C2 — Full 15-fold repeated validation (qualified transfer candidates, matched controls and K03)")
        assert aggregate_c2 is not None and route_c2 is not None
        ref2 = aggregate_c2["reference"]
        lines.append(f"K03 15-fold reference reconstructed exactly: **{ref2['clean_primary_c_index']:.12f}**; repeat-2027 **{ref2['clean_repeat_means']['2027']:.12f}**.")
        lines.append("")
        lines.append("| Candidate | Clean C-index | Δ vs K03 | Δ vs matched control | Worst robust Δ vs K03/control | Worst frozen Δ vs K03/control | Worst schedule Δ vs K03 | Route A/B |")
        lines.append("|---|---:|---:|---:|---|---|---:|---|")
        for cid, a in aggregate_c2["aggregates"].items():
            r = route_c2.get(cid)
            meta = _panel_meta(context, cid)
            if cid in TRANSFER_CANDIDATES:
                lines.append(
                    f"| `{cid}` | {a['clean_primary_c_index']:.6f} | {a['delta_vs_k03_clean']:+.6f} | {a['delta_vs_matched_control_clean']:+.6f} | {a['worst_robustness_delta_vs_k03']:+.6f}/{a['worst_robustness_delta_vs_matched_control']:+.6f} | {a['worst_frozen_delta_vs_k03']:+.6f}/{a['worst_frozen_delta_vs_matched_control']:+.6f} | {a['worst_schedule_delta_vs_k03']:+.6f} | {r['route_a_pass'] if r else 'N/A'}/{r['route_b_pass'] if r else 'N/A'} |"
                )
            else:
                lines.append(
                    f"| `{cid}` | {a['clean_primary_c_index']:.6f} | {a['delta_vs_k03_clean']:+.6f} | N/A | {a['worst_robustness_delta_vs_k03']:+.6f}/N/A | {a['worst_frozen_delta_vs_k03']:+.6f}/N/A | {a['worst_schedule_delta_vs_k03']:+.6f} | control |"
                )
        lines.append("")
        lines.append(f"Stage C2 Route A/B met by: **{', '.join(meeting_candidates) if meeting_candidates else 'NONE'}**.")
    lines.append("")
    lines.append("### Paired patient-level bootstrap (B=2000, seed=3201, fixed OOF, common patient weights)")
    lines.append("")
    lines.append("Confidence intervals against K03 and each candidate's matched control are reported in `reports/m14b_paired_comparisons.json` (bootstrap frequencies are not posterior probabilities; fixed-OOF resampling excludes refitting/selection uncertainty). Stage C1 coverage: all seven transfer candidates × both comparators; Stage C2 coverage when activated: qualified transfer candidates × both comparators on all 15 folds. Bootstrap replicates valid: " + str(bootstrap_c1["bootstrap_protocol"]["valid_replicates"]) + "/" + str(bootstrap_c1["bootstrap_protocol"]["bootstrap_replicates"]) + " (Stage C1).")
    lines.append("")
    lines.append("### Robustness, schedule and source-transfer diagnostics")
    lines.append("")
    lines.append("- Evaluated all 13 accepted frozen robustness scenarios, 7 accepted schedule stresses, 6 applicable M12C feature-block scenarios (19 robustness guardrail pool) and the validation-only transfer diagnostic scenario, using clean-fitted states and unchanged outcomes on identical folds.")
    lines.append("- Source-transfer diagnostics (descriptive only, excluded from routes): common-support counts and unsupported-category handling sensitivity scenario, earlier E10 cutoff sensitivity for Stage C2-evaluated transfer candidates, and treatment-arm prognostic consistency from external source validation. No additional model, weight, horizon, seed or feature search was triggered.")
    lines.append("- Earlier-cutoff sensitivity status: `" + str(earlier_cutoff_sensitivity.get("status")) + "`.")
    if earlier_cutoff_sensitivity.get("candidates"):
        for cid, rec in earlier_cutoff_sensitivity["candidates"].items():
            if rec.get("applicable"):
                lines.append(f"  - `{cid}` with 20240330 external E10 models: clean primary {rec['clean_primary_c_index']:.12f}, Δ vs K03 {rec['delta_vs_k03_clean']:+.12f} (descriptive).")
            else:
                lines.append(f"  - `{cid}`: not applicable ({rec.get('reason')}).")
    lines.append("")
    lines.append("### Complementarity vs K03")
    lines.append("")
    lines.append("Full pair-level complementarity (within-fold Spearman, pair disagreement, recovered/lost/net equivalent pairs, disagreement-pair concordance) is reported in `reports/m14b_complementarity.json` for Stage C1 (all candidates) and Stage C2 when activated.")
    lines.append("")
    lines.append("## 5. Interpretation: genuine external transfer benefit vs alternatives")
    lines.append("")
    lines.append("The locked findings must be read by comparing each transfer candidate against both K03 and its matched registry-only reduced control, while keeping the auxiliary-feature controls (`K03_AUX_REGISTRY`) and ordinary ensemble complementarity separate:")
    lines.append("- `E_COX_ONLY`/`E_XGB_ONLY` vs `R_CTRL_COX`/`R_CTRL_XGB` isolate frozen external prognostic information against the same reduced shared representation estimated on registry data.")
    lines.append("- `ENS_E_*20` vs `ENS_R_CTRL_*20` isolate adding an external component against adding a registry-only reduced component at the same fixed 20% weight.")
    lines.append("- `R_PRIOR_COX` and `ENS_R_PRIOR_COX20` test whether source-estimated coefficients as a weak prior center help beyond the identically regularized zero-centered registry control.")
    lines.append("- `K03_AUX_E10` vs `K03_AUX_REGISTRY` isolates appending one frozen external prognostic score to K03 components A/B against appending a registry-derived, strictly inner-fold OOF reduced prognostic score with unchanged component C and equal 1/3 weights.")
    lines.append("- Any gain of an ENS_* row over K03 alone cannot be attributed to external data unless it also beats its matched registry-only control; any gain of K03_AUX_E10 over K03 cannot be attributed to external data unless it also beats K03_AUX_REGISTRY.")
    if stop_condition == "M14B_NEGATIVE_SCREENING_RESULT":
        lines.append("**Conclusion:** no transfer candidate passed Stage C1 screening against both comparators; therefore no evidence supports external E10 transfer benefit or reduced-feature improvement under the predeclared routes. Negative result recorded; no promotion.")
    elif stop_condition == "M14B_NO_CANDIDATE_MEETS_RESEARCH_ROUTE":
        lines.append("**Conclusion:** Stage C2 was evaluated for Stage C1-qualified transfer candidate(s), but none met predeclared Route A or Route B against both K03 and matched controls. Negative/no-route result recorded; no promotion.")
    elif stop_condition == "M14B_TRANSFER_CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW":
        lines.append("**Conclusion:** at least one transfer candidate met a predeclared Stage C2 research route against both K03 and its matched control. This is exploratory registry development evidence pending Architect review and separate Owner authorization; no automatic promotion, deployment, notebook or submission is performed.")
    else:
        lines.append(f"**Conclusion:** stop condition `{stop_condition}` recorded; no automatic promotion.")
    lines.append("")
    lines.append("## 6. Runtime, resources, integrity and limitations")
    lines.append("")
    lines.append(f"- Runtime: total program wall {runtime.get('total_program_wall_seconds', 0.0):.2f} s; first complete outer-fold probe {runtime.get('first_fold_probe', {}).get('wall_seconds_complete_fold', 0.0):.2f} s; peak process RSS {runtime.get('peak_rss_kib', 0)} KiB (~{runtime.get('peak_rss_kib', 0)/1048576:.2f} GiB), below 2 GiB target / 10 GiB hard ceiling; CPU-only, max 4 compute threads policy (XGBoost fixed nthread=2, BLAS/OpenMP capped to 1).")
    lines.append(f"- Resumability: checksum-verified per-fold candidate checkpoints, component-C scenario cache and saved external models under ignored `artifacts/m14b/`; checkpoint files created/loaded recorded in `reports/m14b_runtime_resources.json`.")
    prot_counts = protected_evidence_counts_from_runtime(runtime)
    lines.append(f"- Protected evidence integrity PASS: {prot_counts['protected_files_verified']} tracked files, {prot_counts['raw_csvs_verified']} raw CSVs, {prot_counts['m14a_reports_verified']} M14A reports and {prot_counts['private_reference_artifacts_verified']} private reference artifacts verified unchanged; no repository-root `submission.csv`.")
    lines.append("- Limitations: external E10 cohort is a different population/disease setting (HER2-positive Chinese trial on pyrotinib/placebo plus trastuzumab/docetaxel) with different endpoint censoring rules, sparse longitudinal release and only four defensible common clinical concepts; external source validation shows near-chance discrimination within arms; repeated registry CV is exploratory and dependent; no trial outcomes, test outcomes or combined score are available locally; bootstrap intervals are fixed-OOF summaries, not posterior probabilities; no clinical or causal claim is made.")
    lines.append("")
    lines.append("## 7. Deliverables and evidence paths")
    lines.append("")
    for rel in EXPECTED_DELIVERABLES:
        lines.append(f"- `{rel}`" + (f" — SHA-256 `{report_hashes[rel]}`" if rel in report_hashes else ""))
    lines.append("")
    lines.append(f"Stop and await Architect review and Owner authorization. Final stop condition: **`{stop_condition}`**.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# M14A.1 erratum markdown
# ---------------------------------------------------------------------------


def build_m14a_1_erratum_markdown(context: M14BContext) -> str:
    ov = context.endpoint_summary["origin_verification"]
    pp = context.endpoint_summary["primary_documented_progression_20250530"]
    ps = context.endpoint_summary["sensitivity_documented_progression_20240330"]
    la = context.endpoint_summary["last_documented_progression_free_assessment_sensitivity"]
    aux = context.endpoint_summary["separate_auxiliary_endpoints_not_used_as_primary_target"]
    sup = context.support_diagnostics["combined_registry_development_support_summary"]
    fb = context.support_diagnostics["support_by_feature"]
    lines: list[str] = []
    lines.append("# M14A.1 — Mandatory Semantic and Temporal Erratum for External E10 Transfer")
    lines.append("")
    lines.append(f"Date: {REPORT_DATE} | Version: `m14b-m14a1-erratum-v1` | Milestone: M14B Stage A")
    lines.append("")
    lines.append("This versioned correction report supersedes the relevant M14A proposed mappings and temporal conventions without modifying any historical M14A artifact, config, report or hash. M14A remains archived exactly as committed; all corrections below are applied only in M14B.")
    lines.append("")
    lines.append("## A1. Treatment-start origin reconciliation and landmark recomputation")
    lines.append("")
    lines.append(f"- E10 ADTTE investigator PFS `AVAL` is recorded in months on the randomization origin: `AVAL*30.4375 = ADT - RANDDT + 1` days to max abs difference **{ov['AVAL_vs_randomization_origin_max_abs_days']:.3g} days** across {ov['ADTTE_PFS_rows_primary']} randomized PFS records. It does NOT equal treatment-start-based duration (max abs difference {ov['AVAL_vs_treatment_start_origin_max_abs_days']:.3g} days because treatment start follows randomization by 0-6 days).")
    lines.append(f"- M14B uses treatment-start origin `T0 = ADT - TRTSDT` (days) and landmark eligibility `T0 > 99`, with residual survival time `T0 - 99`. `T0` range {ov['T0_summary_days']['min']:.1f} to {ov['T0_summary_days']['max']:.1f} days, median {ov['T0_summary_days']['median']:.1f}.")
    lines.append(f"- Nonpositive treatment-start times: **{ov['T0_le_0_count']} randomized subjects** (`T0` values {ov['T0_le_0_values']}); all were censored before/at first dose and are excluded before the Day-99 landmark. `T0 <= 99` total {ov['T0_le_99_count']}; eligible landmark `T0 > 99` = **{pp['landmark_n']}** subjects; residual `T0-99` min {ov['landmark_residual_T0_minus_99_summary_days']['min']:.1f}, median {ov['landmark_residual_T0_minus_99_summary_days']['median']:.1f}, max {ov['landmark_residual_T0_minus_99_summary_days']['max']:.1f} days.")
    lines.append(f"- Membership verified rather than assumed: the treatment-start-origin and randomization-origin (`ADT - RANDDT + 1 > 99`) landmark sets are identical (symmetric difference 0) and contain {pp['landmark_n']} subjects. Residual times shift by {ov['treatment_start_minus_randomization_origin_shift_days_range'][0]:.1f}-{ov['treatment_start_minus_randomization_origin_shift_days_range'][1]:.1f} days relative to randomization origin; Cox/ranking models depend only on ordering/ties, but Day-99 landmark eligibility must use the treatment-start origin convention.")
    lines.append("- Primary cutoff `20250530` and earlier cutoff `20240330` retained; the earlier cutoff is a same-population sensitivity analysis and NOT an independent external validation cohort.")
    lines.append("")
    lines.append("## A2. Endpoint harmonization and censoring conventions")
    lines.append("")
    lines.append("- **Primary endpoint:** documented investigator-assessed progression (`PARAMCD='PFS'`, `RSEVAL='INVESTIGATOR'`, `CNSR=0`, `EVNTDESC='疾病进展(PD)'`) after Day-99 treatment-start landmark. Death without documented progression is NEVER converted into a progression event.")
    lines.append(f"- **Primary 20250530 counts:** landmark n={pp['landmark_n']}; documented progression events {pp['documented_progression_events']}; death without progression {pp['death_without_progression']} (right-censored at death date `ADT` for the primary documented-progression endpoint); other censored {pp['other_censored']}. By arm: " + "; ".join(f"{arm}: n={rec['n']}, events={rec['documented_progression_events']}, death-censored={rec['death_without_progression_censored_for_primary']}, other-censored={rec['other_censored']}" for arm, rec in pp["by_arm"].items()) + ".")
    lines.append(f"- **Sensitivity cutoff 20240330:** landmark n={ps['landmark_n']}; documented progression events {ps['documented_progression_events']}; death without progression {ps['death_without_progression']}; other censored {ps['other_censored']}. By arm: " + "; ".join(f"{arm}: n={rec['n']}, events={rec['documented_progression_events']}, death-censored={rec['death_without_progression_censored_for_primary']}, other-censored={rec['other_censored']}" for arm, rec in ps["by_arm"].items()) + ".")
    lines.append(f"- **Last documented progression-free assessment sensitivity (primary cutoff):** censoring non-progression patients at the latest independently recorded progression-free assessment date on or before ADT (`ADSLRS` investigator F_CRDT/F_PRDT/F_SDDT/F_CRPRDT/L_PDELDT) retains {la['retained_n']}/{la['landmark_primary_n']} patients with {la['documented_progression_events']} documented progression events and {la['censored']} censored; {la['excluded_non_progression_due_to_missing_or_pre_day99_assessment']} non-progression patients lacked a valid assessment after Day 99. Because ADSLRS provides first-response dates and a pre-gap assessment date rather than a complete longitudinal assessment schedule, this sensitivity is exploratory and not the primary endpoint.")
    lines.append(f"- **Separate auxiliary endpoints preserved (never mixed into primary):** composite PFS including death 20250530 events/censored = {aux['composite_PFS_including_death_20250530']['composite_pfs_events_including_death']}/{aux['composite_PFS_including_death_20250530']['composite_pfs_censored']} and 20240330 = {aux['composite_PFS_including_death_20240330']['composite_pfs_events_including_death']}/{aux['composite_PFS_including_death_20240330']['composite_pfs_censored']}; OS landmark 20250530 n={aux['overall_survival_20250530']['landmark_n']} deaths {aux['overall_survival_20250530']['death_events']}, 20240330 deaths {aux['overall_survival_20240330']['death_events']}.")
    lines.append("")
    lines.append("## A3. Shared-feature mapping corrections")
    lines.append("")
    lines.append("Classifications use `verified`, `conditional` or `rejected`; full machine-readable manifest and classifications are in `reports/m14b_shared_feature_manifest.json`.")
    lines.append("")
    lines.append("| Mapping / concept | Classification | Correction decision |")
    lines.append("|---|---|---|")
    lines.append("| Age group (`AGE` -> documented bins) | verified | Admitted as `age_group_common`; registry group 5 (>=80) collapsed to 4; no extrapolation |")
    lines.append("| Baseline ECOG (`BLECOG` vs `ecog_baseline`) | conditional | Admitted only as common-support binary `ecog_impaired_common` (0 vs >=1); grades 2-4 collapse to 1; target missing fold-local median |")
    lines.append("| Histological grade (`MHTOPGR I/II/III`, unknown) | verified | Admitted as `grade_ordinal_common` (1-3; registry grade 4->3) plus explicit `grade_unknown_common` |")
    lines.append("| Baseline BMI (`BLBMI` vs `vs_bmi_baseline`) | verified | Admitted as `bmi_common` kg/m^2; clipped to fixed E10 landmark bounds [15.06, 43.26]; missing fold-local median |")
    lines.append("| Weight / height | verified but excluded | Exact units verified; excluded from primary strict four-concept representation (reserve only, not used) |")
    lines.append("| THERAPY4 = prior adjuvant/neoadjuvant chemotherapy | **rejected** | E10 THERAPY4 is baseline combination chemotherapy; proposed equivalence rejected |")
    lines.append("| TFIM / prior-treatment recency | **rejected** | Temporal semantics not identical to accepted prior-medication interval/recency; rejected |")
    lines.append("| Recurrent disease = confirmed distant metastasis | **rejected** | Recurrent-or-metastatic trial eligibility is not confirmed distant metastatic disease |")
    lines.append("| Baseline/initial stage harmonization | **rejected** | No independent staging date; baseline timing relative to Day-0/treatment start unverified |")
    lines.append("| Metastatic site count (`VISMN` vs METALOC sum) | **rejected** | Different anatomical site coverage/taxonomy and range; not interchangeable; no masked code identity inference |")
    lines.append("| Named site/receptor/medication/MedDRA/ATC identities to masked competition slots | **rejected** | No masked code identity inference or mapping; strict masked-code policy preserved |")
    lines.append("")
    lines.append("## A4. Strict common representation and deterministic unsupported handling")
    lines.append("")
    lines.append("`M14B_STRICT_COMMON_V1` uses exactly five numeric features in locked order: `age_group_common`, `ecog_impaired_common`, `grade_ordinal_common`, `grade_unknown_common`, `bmi_common`. No treatment-specific toxicity, current-treatment aliases, source-specific clinical variables or acquisition proxies are included. No missingness indicator is used as a predictor. All preprocessing is fitted on the current training partition only (fold-local outer-training for registry; training subset for external CV; final E10 training cohort for frozen external models).")
    lines.append("")
    lines.append("Deterministic handling predeclared before fitting:")
    lines.append("- age group 5 (>=80) -> collapse to 4; ECOG grades 2-4 -> impaired binary 1; grade 4 -> 3; BMI outside [15.06, 43.26] -> clip to bounds; missing numeric -> fold-local training median only.")
    lines.append("- Documented unknown/unavailable grade -> `grade_unknown_common=1` with ordinal missing (imputed fold-local median), never treated as an ordinal grade.")
    lines.append("- Extended stage/metastatic-burden representation: **not admitted** because semantic/temporal compatibility was not established before model evaluation.")
    lines.append("")
    lines.append("Source versus target support quantification:")
    lines.append(f"- Registry 974 development patients: age group 5 = {sup['flags']['age_group_5_unsupported']}; ECOG grades 2-4 = {sup['flags']['ecog_grade_2_3_4_unsupported']} (+ {sup['flags']['ecog_missing']} missing); grade 4 = {sup['flags']['grade_4_unsupported']} (+ {sup['flags']['grade_missing_or_unknown']} missing/unknown); BMI below/above external bounds = {sup['flags']['bmi_below_external_lower_bound']}/{sup['flags']['bmi_above_external_upper_bound']} (+ {sup['flags']['bmi_missing']} missing); patients with any unsupported/clipped category = {sup['patients_with_any_unsupported_or_extrapolated_category']}; fully supported complete representation = {sup['fully_supported_complete_common_representation']}/{sup['n_patients']}.")
    lines.append(f"- E10 531 landmark patients: age groups {fb['age_group_common']['e10_age_group_counts']}, ages min/max {fb['age_group_common']['e10_age_summary']['min']:.1f}/{fb['age_group_common']['e10_age_summary']['max']:.1f}; ECOG counts {fb['ecog_impaired_common']['e10_raw_ecog_counts']}; grade counts {fb['grade_ordinal_common']['e10_raw_grade_counts']}; BMI summary {fb['bmi_common']['e10_summary']}.")
    lines.append("")
    lines.append("Limitations: E10 is a different population (HER2-positive Chinese trial receiving pyrotinib/placebo plus trastuzumab/docetaxel) with a different endpoint censoring process; support overlap does not establish transportability or clinical utility. Aggregate-only; no patient identifiers.")
    lines.append("")
    return "\n".join(lines)


def _write_json_report(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_json(path, payload)


# ---------------------------------------------------------------------------
# Campaign orchestration
# ---------------------------------------------------------------------------


def run_m14b_campaign(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m14b_external_survival_transfer.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m14b",
    reports_dir: Path | str | None = None,
    budget_seconds: float | None = None,
) -> dict[str, Any]:
    t_program = time.perf_counter()
    root = Path(repo_root).resolve()
    rep_root = Path(reports_dir) if reports_dir is not None else root / "reports"
    if not rep_root.is_absolute():
        rep_root = root / rep_root
    rep_root.mkdir(parents=True, exist_ok=True)

    context = prepare_context(
        repo_root=root,
        config_path=config_path,
        data_root=data_root,
        artifacts_root=artifacts_root,
    )
    t_prep = time.perf_counter() - t_program
    store = context.store
    assert store is not None
    budget = float(
        budget_seconds
        if budget_seconds is not None
        else context.config["resource_policy"]["initial_campaign_wall_budget_seconds"]
    )
    runtime_info: dict[str, Any] = {
        "preparation_seconds": float(t_prep),
        "stage_c1_fold_runtimes_seconds": {},
        "stage_c2_fold_runtimes_seconds": {},
    }

    # Stage C1: first complete fold probed before scaling across remaining folds.
    keys_c1 = [(2027, i) for i in range(5)]
    for idx, key in enumerate(keys_c1):
        if time.perf_counter() - t_program > budget:
            raise M14BBudgetStop(
                f"M14B wall budget {budget:.0f}s exceeded before stage C1 fold {key}; checkpoints under artifacts/m14b are resumable"
            )
        t_f = time.perf_counter()
        compute_fold_candidates(context, store, key, list(PANEL_ORDER))
        elapsed_f = float(time.perf_counter() - t_f)
        runtime_info["stage_c1_fold_runtimes_seconds"][_fold_key_str(key)] = elapsed_f
        if idx == 0:
            runtime_info["first_fold_probe"] = {
                "fold_key": [int(key[0]), int(key[1])],
                "wall_seconds_complete_fold": elapsed_f,
                "peak_rss_kib_after_fold": int(_peak_rss_kib()),
                "candidates_computed": len(PANEL_ORDER),
                "scenarios_per_candidate": len(ALL_SCENARIOS) + len(TRANSFER_DIAGNOSTIC_SCENARIOS),
            }
    panel_preds_c1 = load_panel_predictions(context, store, keys_c1, list(PANEL_ORDER))
    aggregate_c1 = aggregate_panel(context, keys_c1, panel_preds_c1, list(PANEL_ORDER))
    if abs(
        aggregate_c1["reference"]["clean_primary_c_index"]
        - EXPECTED_K03_REFERENCE["repeat_2027_primary"]
    ) > 1e-9:
        raise M14BExperimentError("Stage C1 K03 reference reconstruction mismatch")
    route_c1 = {
        cid: assess_stage_c1_routes(context.config, aggregate_c1["aggregates"][cid])
        for cid in TRANSFER_CANDIDATES
    }
    passed_c1 = [
        cid for cid in TRANSFER_CANDIDATES if route_c1[cid]["meets_either_route"]
    ]
    t_boot = time.perf_counter()
    comparison_pairs_c1: list[tuple[str, str]] = []
    for cid in TRANSFER_CANDIDATES:
        comparison_pairs_c1.append((cid, "REF_K03"))
        comparison_pairs_c1.append((cid, TRANSFER_TO_CONTROL[cid]))
    bootstrap_c1 = paired_bootstrap_panel(
        context,
        keys_c1,
        panel_preds_c1,
        list(PANEL_ORDER),
        observed_primary={
            cid: float(aggregate_c1["aggregates"][cid]["clean_primary_c_index"])
            for cid in PANEL_ORDER
        },
        comparison_pairs=comparison_pairs_c1,
    )
    runtime_info["stage_c1_bootstrap_seconds"] = float(time.perf_counter() - t_boot)
    stage_c1_report = build_stage_c1_report(
        context, keys_c1, aggregate_c1, route_c1, bootstrap_c1, passed_c1
    )

    stage_c2_activated = bool(passed_c1)
    aggregate_c2: dict[str, Any] | None = None
    route_c2: dict[str, dict[str, Any]] | None = None
    bootstrap_c2: dict[str, Any] | None = None
    panel_preds_c2: dict[str, dict[tuple[int, int], dict[str, Any]]] | None = None
    keys_c2: list[tuple[int, int]] = sorted(context.fold_index.keys())
    eval_rows: list[str] = []
    meeting_candidates: list[str] = []
    if stage_c2_activated:
        needed = set(passed_c1) | {"REF_K03"} | {TRANSFER_TO_CONTROL[c] for c in passed_c1}
        eval_rows = [cid for cid in PANEL_ORDER if cid in needed]
        for key in keys_c2:
            if time.perf_counter() - t_program > budget:
                raise M14BBudgetStop(
                    f"M14B wall budget {budget:.0f}s exceeded before stage C2 fold {key}; checkpoints under artifacts/m14b are resumable"
                )
            t_f = time.perf_counter()
            compute_fold_candidates(context, store, key, eval_rows)
            runtime_info["stage_c2_fold_runtimes_seconds"][_fold_key_str(key)] = float(
                time.perf_counter() - t_f
            )
        panel_preds_c2 = load_panel_predictions(context, store, keys_c2, eval_rows)
        aggregate_c2 = aggregate_panel(context, keys_c2, panel_preds_c2, eval_rows)
        ref2 = aggregate_c2["reference"]
        if abs(ref2["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["clean_primary"]) > 1e-9:
            raise M14BExperimentError("Stage C2 K03 full 15-fold reference mismatch")
        if abs(ref2["clean_repeat_means"]["2027"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
            raise M14BExperimentError("Stage C2 K03 repeat-2027 reference mismatch")
        worst_frozen_ref = min(
            FROZEN_ROBUSTNESS_SCENARIOS,
            key=lambda s: (ref2["scenario_primaries"][s], s),
        )
        worst_schedule_ref = min(
            FROZEN_SCHEDULE_SCENARIOS,
            key=lambda s: (ref2["scenario_primaries"][s], s),
        )
        if worst_frozen_ref != EXPECTED_K03_REFERENCE["worst_frozen_scenario"]:
            raise M14BExperimentError("Stage C2 reference worst frozen scenario mismatch")
        if abs(
            ref2["scenario_primaries"][worst_frozen_ref]
            - EXPECTED_K03_REFERENCE["worst_frozen_primary"]
        ) > 1e-9:
            raise M14BExperimentError("Stage C2 reference worst frozen primary mismatch")
        if abs(
            float(np.mean([ref2["scenario_primaries"][s] for s in FROZEN_ROBUSTNESS_SCENARIOS]))
            - EXPECTED_K03_REFERENCE["mean_frozen_primary"]
        ) > 1e-9:
            raise M14BExperimentError("Stage C2 reference mean frozen primary mismatch")
        if abs(
            ref2["scenario_primaries"][worst_schedule_ref]
            - EXPECTED_K03_REFERENCE["worst_schedule_primary"]
        ) > 1e-8:
            raise M14BExperimentError("Stage C2 reference worst schedule primary mismatch")
        if abs(
            float(np.mean([ref2["scenario_primaries"][s] for s in FROZEN_SCHEDULE_SCENARIOS]))
            - EXPECTED_K03_REFERENCE["mean_schedule_primary"]
        ) > 1e-8:
            raise M14BExperimentError("Stage C2 reference mean schedule primary mismatch")
        route_c2 = {
            cid: assess_stage_c2_routes(context.config, aggregate_c2["aggregates"][cid])
            for cid in passed_c1
        }
        t_boot2 = time.perf_counter()
        comparison_pairs_c2: list[tuple[str, str]] = []
        for cid in passed_c1:
            comparison_pairs_c2.append((cid, "REF_K03"))
            comparison_pairs_c2.append((cid, TRANSFER_TO_CONTROL[cid]))
        bootstrap_c2 = paired_bootstrap_panel(
            context,
            keys_c2,
            panel_preds_c2,
            eval_rows,
            observed_primary={
                cid: float(aggregate_c2["aggregates"][cid]["clean_primary_c_index"])
                for cid in eval_rows
            },
            comparison_pairs=comparison_pairs_c2,
        )
        runtime_info["stage_c2_bootstrap_seconds"] = float(time.perf_counter() - t_boot2)
        meeting_candidates = [
            cid for cid in passed_c1 if route_c2[cid]["meets_either_route"]
        ]
        if meeting_candidates:
            stop_condition = "M14B_TRANSFER_CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW"
        else:
            stop_condition = "M14B_NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
    else:
        stop_condition = "M14B_NEGATIVE_SCREENING_RESULT"

    t_earlier = time.perf_counter()
    earlier_cutoff = compute_earlier_cutoff_sensitivity(
        context,
        store,
        keys_c2,
        passed_c1,
        aggregate_c2,
    )
    runtime_info["earlier_cutoff_sensitivity_seconds"] = (
        float(time.perf_counter() - t_earlier) if stage_c2_activated else 0.0
    )

    # Build all report payloads (aggregate-only canonical JSON / CSV / Markdown).
    shared_manifest = build_shared_feature_manifest(context)
    endpoint_report = build_external_endpoint_report(context)
    external_validation_report = build_external_validation_report(context)
    support_report = build_common_support_report(context)
    cv_results_report = build_cv_results_report(
        context, keys_c1, aggregate_c1, route_c1, aggregate_c2, route_c2, stage_c2_activated
    )
    cv_results_report["final_stop_condition"] = stop_condition
    paired_report = build_paired_comparisons_report(
        context, bootstrap_c1, bootstrap_c2, stage_c2_activated
    )
    robustness_report = build_robustness_report(
        context,
        keys_c1,
        aggregate_c1,
        route_c1,
        aggregate_c2,
        route_c2,
        stage_c2_activated,
        earlier_cutoff,
    )
    complementarity_report = build_complementarity_report(
        context,
        keys_c1,
        panel_preds_c1,
        keys_c2 if stage_c2_activated else None,
        panel_preds_c2 if stage_c2_activated else None,
        stage_c2_activated,
    )
    erratum_markdown = build_m14a_1_erratum_markdown(context)

    report_paths = {
        "M14A_1_semantic_temporal_erratum": rep_root / "M14A_1_semantic_temporal_erratum.md",
        "m14b_shared_feature_manifest": rep_root / "m14b_shared_feature_manifest.json",
        "m14b_external_endpoint_verification": rep_root / "m14b_external_endpoint_verification.json",
        "m14b_external_model_validation": rep_root / "m14b_external_model_validation.json",
        "m14b_common_support_diagnostics": rep_root / "m14b_common_support_diagnostics.json",
        "m14b_stage_c1_screening": rep_root / "m14b_stage_c1_screening.json",
        "m14b_cv_results": rep_root / "m14b_cv_results.json",
        "m14b_paired_comparisons": rep_root / "m14b_paired_comparisons.json",
        "m14b_robustness_results": rep_root / "m14b_robustness_results.json",
        "m14b_complementarity": rep_root / "m14b_complementarity.json",
        "m14b_candidate_comparison": rep_root / "m14b_candidate_comparison.csv",
        "m14b_runtime_resources": rep_root / "m14b_runtime_resources.json",
        "M14B_external_supervised_survival_transfer": rep_root / "M14B_external_supervised_survival_transfer.md",
    }
    _atomic_write_text(report_paths["M14A_1_semantic_temporal_erratum"], erratum_markdown)
    _write_json_report(report_paths["m14b_shared_feature_manifest"], shared_manifest)
    _write_json_report(report_paths["m14b_external_endpoint_verification"], endpoint_report)
    _write_json_report(report_paths["m14b_external_model_validation"], external_validation_report)
    _write_json_report(report_paths["m14b_common_support_diagnostics"], support_report)
    _write_json_report(report_paths["m14b_stage_c1_screening"], stage_c1_report)
    _write_json_report(report_paths["m14b_cv_results"], cv_results_report)
    _write_json_report(report_paths["m14b_paired_comparisons"], paired_report)
    _write_json_report(report_paths["m14b_robustness_results"], robustness_report)
    _write_json_report(report_paths["m14b_complementarity"], complementarity_report)
    write_candidate_comparison_csv(
        context,
        report_paths["m14b_candidate_comparison"],
        aggregate_c1,
        route_c1,
        aggregate_c2,
        route_c2,
        stage_c2_activated,
    )

    # Runtime/resource report.
    usage_self = resource.getrusage(resource.RUSAGE_SELF)
    usage_children = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_rss_kib = int(_peak_rss_kib())
    total_program_seconds = float(time.perf_counter() - t_program)
    checkpoint_files = sorted(store.root.glob("*.json"))
    runtime = {
        "schema_version": "m14b-runtime-resources-v1",
        "milestone": M14B_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "implementation_version": M14B_IMPLEMENTATION_VERSION,
        "final_stop_condition": stop_condition,
        "stage_c2_activated": stage_c2_activated,
        "passed_stage_c1_transfer_candidates": list(passed_c1),
        "stage_c2_candidates_meeting_route": list(meeting_candidates),
        "cpu_only": True,
        "gpu_used": False,
        "thread_environment": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "max_total_compute_threads_policy": 4,
            "xgboost_nthread_fixed": int(XGBOOST_COX_PARAMS["nthread"]),
            "max_workers": 1,
        },
        "library_versions": _library_versions(),
        "resource_policy": dict(context.config["resource_policy"]),
        "budget_seconds": float(budget),
        "total_program_wall_seconds": total_program_seconds,
        "budget_remaining_seconds": float(budget - total_program_seconds),
        "peak_rss_kib": peak_rss_kib,
        "peak_rss_gib": float(peak_rss_kib / 1048576.0),
        "peak_rss_below_target_2gib": bool(peak_rss_kib <= 2 * 1024 * 1024),
        "peak_rss_below_hard_ceiling_10gib": bool(peak_rss_kib <= 10 * 1024 * 1024),
        "process_cpu_user_seconds_self": float(usage_self.ru_utime),
        "process_cpu_system_seconds_self": float(usage_self.ru_stime),
        "process_cpu_user_seconds_children": float(usage_children.ru_utime),
        "process_cpu_system_seconds_children": float(usage_children.ru_stime),
        "preparation_seconds": float(t_prep),
        "first_fold_probe": runtime_info.get("first_fold_probe", {}),
        "stage_c1_fold_runtimes_seconds": runtime_info["stage_c1_fold_runtimes_seconds"],
        "stage_c2_fold_runtimes_seconds": runtime_info["stage_c2_fold_runtimes_seconds"],
        "stage_c1_bootstrap_seconds": runtime_info.get("stage_c1_bootstrap_seconds", 0.0),
        "stage_c2_bootstrap_seconds": runtime_info.get("stage_c2_bootstrap_seconds", 0.0),
        "earlier_cutoff_sensitivity_seconds": runtime_info.get("earlier_cutoff_sensitivity_seconds", 0.0),
        "checkpointing": {
            "private_root": str(store.root.relative_to(root)) if store.root.is_relative_to(root) else str(store.root),
            "experiment_fingerprint": context.fingerprint,
            "checksum_verified_checkpoint_json_files": int(len(checkpoint_files)),
            "candidate_fold_checkpoints": int(len(list(store.root.glob("fold_*.json")))),
            "component_c_scenario_checkpoints": int(len(list(store.root.glob("component_c_*.json")))),
            "external_model_checkpoint_files": int(len(list(store.external_root.glob("*")))),
            "resumable": True,
            "resumability_note": "per-fold per-candidate predictions, component-C scenario predictions and external frozen models are checksum-verified and reused on resume; completed checkpoints survive interruption",
        },
        "protected_evidence_integrity": {
            "status": "PASS",
            "protected_files_verified": int(len(context.config["integrity_requirements"]["preserved_tracked_files_sha256"])),
            "raw_csvs_verified": int(len(context.config["integrity_requirements"]["raw_csv_files_sha256"])),
            "m14a_reports_verified": int(len(context.config["integrity_requirements"].get("m14a_reports_sha256", {}))),
            "private_reference_artifacts_verified": int(len(context.config["integrity_requirements"].get("private_reference_artifacts_sha256", {}))),
        },
        "resumability_requirement": "if interrupted or wall budget exceeded, rerun scripts/run_m14b_campaign.py to reuse completed checksum-verified checkpoints under artifacts/m14b/ and resume remaining folds/candidates",
    }
    _write_json_report(report_paths["m14b_runtime_resources"], runtime)

    # Markdown report with hashes of already written reports.
    report_hashes: dict[str, str] = {}
    for rel in EXPECTED_DELIVERABLES:
        p = root / rel
        if p.is_file() and p.resolve() != report_paths["M14B_external_supervised_survival_transfer"].resolve():
            report_hashes[rel] = sha256_file(p)
    markdown = build_markdown_report(
        context=context,
        stop_condition=stop_condition,
        stage_c2_activated=stage_c2_activated,
        passed_transfer_candidates=passed_c1,
        meeting_candidates=meeting_candidates,
        aggregate_c1=aggregate_c1,
        route_c1=route_c1,
        aggregate_c2=aggregate_c2,
        route_c2=route_c2,
        bootstrap_c1=bootstrap_c1,
        bootstrap_c2=bootstrap_c2,
        earlier_cutoff_sensitivity=earlier_cutoff,
        runtime=runtime,
        report_hashes=report_hashes,
    )
    _atomic_write_text(report_paths["M14B_external_supervised_survival_transfer"], markdown)

    summary = {
        "status": "COMPLETE_LOCAL_M14B_RESEARCH",
        "stop_condition": stop_condition,
        "config_sha256": context.config_sha,
        "stage_c2_activated": stage_c2_activated,
        "passed_stage_c1_transfer_candidates": list(passed_c1),
        "stage_c2_candidates_meeting_route": list(meeting_candidates),
        "stage_c1_reference_clean_primary": float(aggregate_c1["reference"]["clean_primary_c_index"]),
        "stage_c2_reference_clean_primary": (
            float(aggregate_c2["reference"]["clean_primary_c_index"]) if aggregate_c2 is not None else None
        ),
        "total_program_wall_seconds": float(time.perf_counter() - t_program),
        "peak_rss_kib": peak_rss_kib,
        "reports_dir": str(rep_root),
    }
    return summary

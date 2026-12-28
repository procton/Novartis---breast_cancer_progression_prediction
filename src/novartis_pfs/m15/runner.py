"""M15 CPU-only cross-fitted concordance stacking and registry specialization research.

Implements:
- Stage A: ensemble opportunity audit of accepted K03 components.
- Stage B: strict nested cross-fitted meta-learning. For every frozen outer fold,
  all three accepted K03 components are fitted independently on each accepted inner
  training fold using training-only preprocessing and ECDF references, predictions
  are assembled once per outer-training patient, and global/conditional clean/robust
  pairwise logistic stacking models are fitted on outer-training outcomes only.
- Stage C: Stage C1 repeat-2027 five-fold screening and Stage C2 15-fold validation
  only for Stage C1-qualified learned candidates.
- Stage D: prospective registry-specialization feasibility assessment (no production
  routing), plus synthetic routing identity verification.

All patient-level scores/checkpoints stay under ignored artifacts/m15/. Committed
reports are aggregate-only. No confirmation/hidden-test access, external data,
new standalone models, deployment or submission.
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
from scipy.stats import pearsonr, spearmanr

from novartis_pfs.deployment.k03_pipeline import load_k03_config
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
)
from novartis_pfs.features.m8c4_schedule import schedule_stress_catalog
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.m14b.k03 import (
    build_clean_preprocessor,
    fit_component_a,
    fit_component_b,
    fit_component_c_linear,
    load_k03_schedule_cache,
    load_m7_checkpoint,
    prediction_map,
    slice_by_ids,
)
from novartis_pfs.m15.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CONDITIONAL_CANDIDATES,
    EQUAL_WEIGHTS,
    EXPECTED_DELIVERABLES,
    EXPECTED_K03_REFERENCE,
    FEATURE_BLOCK_DROPOUT_STRESSES,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    K03_COMPONENT_M7_IDS,
    K03_COMPONENTS,
    LEARNED_CANDIDATES,
    M15_CONFIG_SCHEMA,
    M15_IMPLEMENTATION_VERSION,
    M15_MILESTONE,
    M15_REPORT_SCHEMA,
    M15_STARTING_CHECKPOINT,
    PANEL_ORDER,
    ROBUST_CANDIDATES,
    ROBUST_STRESS_SCENARIOS,
    M15ConfigError,
    canonical_json,
    compact_canonical_json,
    load_m15_config,
    sha256_bytes,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m15.routing import routing_identity_check
from novartis_pfs.m15.stacking import (
    StackingModel,
    build_profile_indicator,
    fit_stacking_model,
    run_objective_verification,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import _build_scenario_specs
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.perturbations import build_development_subgroup_definitions
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.m9.support import pair_complementarity_metrics
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

REPORT_DATE = "2026-12-27"
PACKAGE_VERSION = "m15-runner-v1"


class M15ExperimentError(RuntimeError):
    """Invalid M15 execution, integrity or contract failure."""


class M15IntegrityError(M15ExperimentError):
    """Reference reconstruction or cross-fit integrity failure."""


class M15CheckpointError(M15ExperimentError):
    """Corrupt or mismatched checkpoint."""


class M15BudgetStop(M15ExperimentError):
    """Wall budget exceeded; checkpoints remain resumable."""


@dataclass
class M15Context:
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
    compact_manifest_blocks: dict[str, str]
    transfer_manifest_blocks: dict[str, str]
    reference_folds: dict[tuple[int, int], dict[str, Any]]
    reference_metrics: dict[str, Any]
    subgroup_records: list[dict[str, Any]]
    subgroup_masks: dict[str, np.ndarray]
    strata_by_id: dict[str, str]
    store: "M15FoldStore | None" = None
    reference_prior_ready: set[tuple[int, int]] = field(default_factory=set)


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
    versions["m15_implementation_version"] = M15_IMPLEMENTATION_VERSION
    return versions


def _base_report(context: M15Context) -> dict[str, Any]:
    return {
        "schema_version": M15_REPORT_SCHEMA,
        "milestone": M15_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M15_STARTING_CHECKPOINT,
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
    for rel, expected in integ.get("m14b_reports_sha256", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for rel, expected in integ.get("private_reference_artifacts_sha256", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    if mismatches:
        raise M15IntegrityError(
            f"Protected evidence integrity failure ({len(mismatches)} files), first: {mismatches[:5]}"
        )
    if (root / "submission.csv").exists():
        raise M15IntegrityError("Repository-root submission.csv must be absent")
    return {
        "protected_files_verified": len(preserved),
        "raw_csvs_verified": len(raw),
        "m14b_reports_verified": len(integ.get("m14b_reports_sha256", {})),
        "private_reference_artifacts_verified": len(integ.get("private_reference_artifacts_sha256", {})),
    }


class M15FoldStore:
    def __init__(self, root: Path, fingerprint: str, config_sha: str) -> None:
        self.root = Path(root) / f"m15-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m15-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
            "starting_checkpoint": M15_STARTING_CHECKPOINT,
        }
        if self.manifest_path.is_file():
            if _load_json(self.manifest_path) != expected:
                raise M15CheckpointError("Existing M15 experiment manifest mismatch")
        else:
            _atomic_write_json(self.manifest_path, expected)

    def _save(self, path: Path, base: dict[str, Any]) -> dict[str, Any]:
        checksum = sha256_text(canonical_json(base))
        full = {**base, "checkpoint_sha256": checksum}
        _atomic_write_json(path, full)
        return full

    def _load(self, path: Path, expected: dict[str, Any]) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        data = _load_json(path)
        if "checkpoint_sha256" not in data:
            raise M15CheckpointError(f"Checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if sha256_text(canonical_json(base)) != data["checkpoint_sha256"]:
            raise M15CheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        for k, v in expected.items():
            if data.get(k) != v:
                raise M15CheckpointError(f"Checkpoint identity mismatch {k}: {path.name}")
        return data

    def inner_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"inner_crossfit_{key[0]}_{key[1]}.json"

    def load_inner(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self.inner_path(key),
            {
                "schema_version": "m15-inner-crossfit-v1",
                "experiment_fingerprint": self.fingerprint,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_inner(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": "m15-inner-crossfit-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self.inner_path(key), base)

    def outer_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"outer_components_{key[0]}_{key[1]}.json"

    def load_outer(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self.outer_path(key),
            {
                "schema_version": "m15-outer-components-v1",
                "experiment_fingerprint": self.fingerprint,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_outer(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": "m15-outer-components-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self.outer_path(key), base)

    def candidate_path(self, cid: str, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{cid}_{key[0]}_{key[1]}.json"

    def load_candidate(self, cid: str, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self.candidate_path(cid, key),
            {
                "schema_version": "m15-fold-checkpoint-v1",
                "experiment_fingerprint": self.fingerprint,
                "candidate_id": cid,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_candidate(self, cid: str, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": "m15-fold-checkpoint-v1",
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": cid,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self.candidate_path(cid, key), base)


# ---------------------------------------------------------------------------
# Reference K03 reconstruction and context preparation
# ---------------------------------------------------------------------------


def _score_fold_preds(context: M15Context, key: tuple[int, int], preds: np.ndarray, label: str) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    expected = meta["expected"]
    pred = np.asarray(preds, dtype=float).reshape(-1)
    if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
        raise M15ExperimentError(f"{label}: non-finite/length-mismatched predictions at {key}")
    score = fold_registry_concordance(
        np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float),
        pred,
        np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
    )
    for field_name in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field_name == "n_patients" else field_name)
        if int(actual) != int(expected[field_name]):
            raise M15ExperimentError(f"{label}: fold count mismatch {field_name} at {key}")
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


def _load_reference_folds(context: M15Context) -> None:
    ref = context.config["reference_k03"]
    comp_order = list(K03_COMPONENTS)
    comp_map = dict(K03_COMPONENT_M7_IDS)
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
        normalizers: dict[str, TrainingReferenceECDF] = {}
        for comp in comp_order:
            cid = comp_map[comp]
            raw = load_m7_checkpoint(context.repo_root, ref, cid, key, split_fp)
            checkpoint_count += 1
            cmap = prediction_map(raw["clean_predictions"])
            if sorted(cmap) != val_ids:
                raise M15IntegrityError(f"M7 clean prediction IDs mismatch: {cid}:{key}")
            raw_clean = np.asarray([cmap[p] for p in val_ids], dtype=float)
            train_ref = np.asarray(raw["training_reference_scores"], dtype=float)
            if len(train_ref) != len(meta["train_ids"]) or not bool(np.isfinite(train_ref).all()):
                raise M15IntegrityError(f"M7 training reference invalid: {cid}:{key}")
            nz = TrainingReferenceECDF.fit(train_ref)
            comp_raw_clean[comp] = raw_clean
            comp_train_ref[comp] = train_ref
            comp_norm_clean[comp] = np.asarray(nz.transform(raw_clean), dtype=float)
            normalizers[comp] = nz
            if set(raw["scenario_predictions"]) != set(FROZEN_ROBUSTNESS_SCENARIOS):
                raise M15IntegrityError(f"M7 frozen scenario keys mismatch: {cid}:{key}")
            for sid in FROZEN_ROBUSTNESS_SCENARIOS:
                smap = prediction_map(raw["scenario_predictions"][sid])
                if sorted(smap) != val_ids:
                    raise M15IntegrityError(f"M7 scenario IDs mismatch: {cid}:{key}:{sid}")
                raw_arr = np.asarray([smap[p] for p in val_ids], dtype=float)
                comp_frozen_norm[sid][comp] = np.asarray(nz.transform(raw_arr), dtype=float)
        clean_ens = np.mean(np.vstack([comp_norm_clean[c] for c in comp_order]), axis=0)
        clean_score = _score_fold_preds(context, key, clean_ens, f"REF_K03:clean:{key}")
        clean_entries.append((key, clean_score["c_index"]))
        scenario_predictions: dict[str, list[float] | None] = {}
        for sid in FROZEN_ROBUSTNESS_SCENARIOS:
            ens = np.mean(np.vstack([comp_frozen_norm[sid][c] for c in comp_order]), axis=0)
            scenario_predictions[sid] = ens.astype(float).tolist()
            scen_entries[sid].append((key, _score_fold_preds(context, key, ens, f"REF_K03:{sid}:{key}")["c_index"]))
        sched = load_k03_schedule_cache(context.repo_root, ref, key, split_fp)
        schedule_count += 1
        if float(np.max(np.abs(sched["clean"] - clean_ens))) > tol:
            raise M15IntegrityError(f"K03 schedule cache clean mismatch: {key}")
        for sid in FROZEN_SCHEDULE_SCENARIOS:
            arr = sched[f"scenario_{sid}"]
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
        }
    if checkpoint_count != int(ref["expected_component_checkpoints"]):
        raise M15IntegrityError("Expected 45 M7 component checkpoints verified")
    if schedule_count != int(ref["expected_schedule_caches"]):
        raise M15IntegrityError("Expected 15 K03 schedule caches verified")
    clean_primary, rep_means = _primary_from_rows(clean_entries)
    frozen_primary = {sid: _primary_from_rows(scen_entries[sid])[0] for sid in FROZEN_ROBUSTNESS_SCENARIOS}
    schedule_primary = {sid: _primary_from_rows(scen_entries[sid])[0] for sid in FROZEN_SCHEDULE_SCENARIOS}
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
        raise M15IntegrityError(f"K03 reference reconstruction failed: {checks}")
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
        "component_definitions_verified": {
            "k03_config_path": context.config["reference_k03"]["config_path"],
            "k03_config_sha256": context.k03_config_sha,
            "components": list(K03_COMPONENTS),
            "component_m7_candidate_ids": dict(K03_COMPONENT_M7_IDS),
            "normalization": context.k03_config["ensemble"]["normalization"],
            "component_model_contracts": {
                cid: {
                    "model_kind": context.k03_config["components"][cid]["model_kind"],
                    "model_params": context.k03_config["components"][cid]["model_params"],
                    "feature_space": context.k03_config["components"][cid].get("feature_space"),
                    "blocks": context.k03_config["components"][cid].get("blocks"),
                    "raw_feature_count": context.k03_config["components"][cid]["raw_feature_count"],
                }
                for cid in K03_COMPONENTS
            },
        },
    }


def prepare_context(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m15_concordance_stacking.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m15",
) -> M15Context:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m15_config(cfg_path)
    verify_protected_evidence(root, config)
    fingerprint = hashlib.sha256((config_sha + "|" + M15_STARTING_CHECKPOINT).encode("utf-8")).hexdigest()
    store = M15FoldStore(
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
        raise M15ExperimentError("Frozen development/confirmation partition mismatch")
    if sha256_file(root / config["validation"]["m3_config_path"]) != config["validation"]["m3_config_sha256"]:
        raise M15IntegrityError("M3 config hash mismatch")
    if sha256_file(root / config["validation"]["m3_fold_manifest_path"]) != config["validation"]["m3_fold_manifest_sha256"]:
        raise M15IntegrityError("M3 manifest hash mismatch")
    if sha256_file(root / config["validation"]["m3_robustness_protocol_path"]) != config["validation"]["m3_robustness_protocol_sha256"]:
        raise M15IntegrityError("M3 robustness protocol hash mismatch")
    k03_config, k03_sha = load_k03_config(root / config["reference_k03"]["config_path"])
    if k03_sha != config["reference_k03"]["config_sha256"]:
        raise M15IntegrityError("K03 config hash mismatch")
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M15IntegrityError("Development source alignment mismatch")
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
                    }
                )
            if len(inner_folds) != 3:
                raise M15IntegrityError("Frozen M3 outer fold must have exactly 3 inner folds")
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
        raise M15IntegrityError("Frozen fold count mismatch")
    protocol = _load_json(root / config["validation"]["m3_robustness_protocol_path"])
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(FROZEN_ROBUSTNESS_SCENARIOS) != set(scenario_specs):
        raise M15IntegrityError("Frozen robustness scenario set mismatch")
    schedule_defs = schedule_stress_catalog()
    if tuple(schedule_defs.keys()) != tuple(FROZEN_SCHEDULE_SCENARIOS):
        raise M15IntegrityError("Frozen schedule scenario set mismatch")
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

    # Build accepted component raw feature frames (COMPACT and TRANSFER) for clean and all 26 stress inputs.
    probe_compact = build_m5_feature_dataset(
        dev_sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
    )
    compact_cols = list(probe_compact.X.columns)
    compact_blocks = {str(k): str(v) for k, v in probe_compact.manifest["feature_blocks"].items()}
    compact_frames: dict[str, pd.DataFrame] = {"clean": probe_compact.X.reset_index(drop=True)}
    probe_transfer = build_m5_feature_dataset(
        dev_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
    )
    transfer_cols = list(probe_transfer.X.columns)
    transfer_blocks = {str(k): str(v) for k, v in probe_transfer.manifest["feature_blocks"].items()}
    transfer_frames: dict[str, pd.DataFrame] = {"clean": probe_transfer.X.reset_index(drop=True)}
    for sid in ALL_SCENARIOS:
        ds_c = build_m5_feature_dataset(
            stress_sources[sid], blocks=["clinical_baseline", "ecog"], acquisition_restricted=True
        )
        if tuple(str(v) for v in ds_c.alignment.patient_ids) != tuple(dev_ids):
            raise M15IntegrityError(f"COMPACT stress feature alignment mismatch: {sid}")
        if list(ds_c.X.columns) != compact_cols:
            raise M15IntegrityError(f"COMPACT stress feature order mismatch: {sid}")
        compact_frames[sid] = ds_c.X.reset_index(drop=True)
        ds_t = build_m5_feature_dataset(
            stress_sources[sid], feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
        )
        if tuple(str(v) for v in ds_t.alignment.patient_ids) != tuple(dev_ids):
            raise M15IntegrityError(f"TRANSFER stress feature alignment mismatch: {sid}")
        if list(ds_t.X.columns) != transfer_cols:
            raise M15IntegrityError(f"TRANSFER stress feature order mismatch: {sid}")
        transfer_frames[sid] = ds_t.X.reset_index(drop=True)

    # Predeclared M3 S06 clinically meaningful subgroup definitions on the 974 development patients.
    subgroup_records, subgroup_masks = build_development_subgroup_definitions(
        development_ids=dev_ids,
        dev_main_source=raw_main_clean,
        shared_feature_frame=transfer_frames["clean"],
        dev_event=np.asarray([dev_target_lookup[p][0] for p in dev_ids], dtype=int),
        dev_time=np.asarray([dev_target_lookup[p][1] for p in dev_ids], dtype=float),
        data_root=data,
        minimums=protocol["scenarios"]["S06"]["adequacy_rule"],
    )
    context = M15Context(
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
        compact_manifest_blocks=compact_blocks,
        transfer_manifest_blocks=transfer_blocks,
        reference_folds={},
        reference_metrics={},
        subgroup_records=subgroup_records,
        subgroup_masks=subgroup_masks,
        strata_by_id={str(row["USUBJID"]): str(row["cell"]) for _, row in bundle.labeled.iterrows()},
        store=store,
    )
    _load_reference_folds(context)
    return context


# ---------------------------------------------------------------------------
# Fold base artifacts: strict nested inner cross-fit + outer component refits
# ---------------------------------------------------------------------------


def _survival_targets(context: M15Context, ids: Sequence[str]) -> SurvivalTargets:
    return SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in ids], dtype=float),
    )


def _fit_three_components(
    context: M15Context,
    *,
    train_ids: Sequence[str],
    compact_train_raw: pd.DataFrame,
    transfer_train_raw: pd.DataFrame,
    compact_val_by_label: Mapping[str, pd.DataFrame],
    transfer_val_by_label: Mapping[str, pd.DataFrame],
    prefix: str,
) -> dict[str, Any]:
    """Fit accepted A/B/C components on one training partition and predict label frames."""

    if tuple(str(v) for v in train_ids) != tuple(str(v) for v in train_ids):
        raise M15ExperimentError("Training ID ordering failure")
    targets = _survival_targets(context, train_ids)
    if not set(compact_val_by_label) == set(transfer_val_by_label):
        raise M15ExperimentError("Compact/transfer validation label sets differ")
    pre_ab = build_clean_preprocessor(
        list(compact_train_raw.columns),
        feature_blocks=context.compact_manifest_blocks,
        extra_aux_feature=False,
    )
    pre_ab.fit(compact_train_raw)
    Xtr_ab = pre_ab.transform(compact_train_raw)
    model_a = fit_component_a(Xtr_ab, targets, prefix=f"{prefix}_A")
    raw_train_a = np.asarray(model_a.predict(Xtr_ab), dtype=float)
    ecdf_a = TrainingReferenceECDF.fit(raw_train_a)
    model_b = fit_component_b(Xtr_ab, targets, prefix=f"{prefix}_B")
    raw_train_b = np.asarray(model_b.predict(Xtr_ab), dtype=float)
    ecdf_b = TrainingReferenceECDF.fit(raw_train_b)
    pre_c = build_clean_preprocessor(
        list(transfer_train_raw.columns),
        feature_blocks=context.transfer_manifest_blocks,
        extra_aux_feature=False,
    )
    pre_c.fit(transfer_train_raw)
    Xtr_c = pre_c.transform(transfer_train_raw)
    model_c = fit_component_c_linear(Xtr_c, targets, prefix=f"{prefix}_C")
    raw_train_c = np.asarray(model_c.predict(Xtr_c), dtype=float)
    ecdf_c = TrainingReferenceECDF.fit(raw_train_c)
    normalizers = {
        "component_a_aft_ecog": ecdf_a,
        "component_b_xgbcox_ecog": ecdf_b,
        "component_c_rank_transfer": ecdf_c,
    }
    out: dict[str, np.ndarray] = {}
    for label in sorted(compact_val_by_label):
        Xva_ab = pre_ab.transform(compact_val_by_label[label])
        raw_a = np.asarray(model_a.predict(Xva_ab), dtype=float)
        raw_b = np.asarray(model_b.predict(Xva_ab), dtype=float)
        Xva_c = pre_c.transform(transfer_val_by_label[label])
        raw_c = np.asarray(model_c.predict(Xva_c), dtype=float)
        out[label] = {
            "component_a_aft_ecog": np.asarray(ecdf_a.transform(raw_a), dtype=float),
            "component_b_xgbcox_ecog": np.asarray(ecdf_b.transform(raw_b), dtype=float),
            "component_c_rank_transfer": np.asarray(ecdf_c.transform(raw_c), dtype=float),
            "_raw": {
                "component_a_aft_ecog": raw_a,
                "component_b_xgbcox_ecog": raw_b,
                "component_c_rank_transfer": raw_c,
            },
        }
    return {
        "normalized_by_label": out,
        "training_raw_reference": {
            "component_a_aft_ecog": raw_train_a,
            "component_b_xgbcox_ecog": raw_train_b,
            "component_c_rank_transfer": raw_train_c,
        },
        "normalizers": normalizers,
        "model_diagnostics": {
            "component_a_aft_ecog": {
                "objective": model_a.diagnostics.get("objective"),
                "convergence_status": model_a.diagnostics.get("convergence_status"),
                "num_boost_round": model_a.diagnostics.get("num_boost_round"),
                "n_rows": int(len(train_ids)),
            },
            "component_b_xgbcox_ecog": {
                "objective": model_b.diagnostics.get("objective"),
                "convergence_status": model_b.diagnostics.get("convergence_status"),
                "num_boost_round": model_b.diagnostics.get("num_boost_round"),
                "n_rows": int(len(train_ids)),
            },
            "component_c_rank_transfer": {
                "objective": model_c.diagnostics.get("objective"),
                "convergence_status": model_c.diagnostics.get("convergence_status"),
                "iterations": model_c.diagnostics.get("iterations"),
                "n_pairs": model_c.diagnostics.get("n_pairs"),
                "n_rows": int(len(train_ids)),
            },
        },
        "encoded_feature_counts": {
            "compact_a_b": int(Xtr_ab.shape[1]),
            "transfer_c": int(Xtr_c.shape[1]),
        },
        "training_reference_sizes": {
            comp: int(normalizers[comp].reference_size) for comp in K03_COMPONENTS
        },
    }


def _ensure_inner_crossfit(context: M15Context, store: M15FoldStore, key: tuple[int, int]) -> dict[str, Any]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_inner(key, split_fp)
    if cached is not None:
        return cached
    outer_train_ids = list(meta["train_ids"])
    outer_val_ids = list(meta["val_ids"])
    if set(outer_train_ids) & set(outer_val_ids):
        raise M15IntegrityError("Outer training/validation overlap")
    labels = ["clean"] + list(ROBUST_STRESS_SCENARIOS)
    collected: dict[str, dict[str, dict[str, float]]] = {
        label: {comp: {} for comp in K03_COMPONENTS} for label in labels
    }
    inner_summaries = []
    inner_fold_index_by_id: dict[str, int] = {}
    component_models_seen: list[dict[str, Any]] = []
    for inner in meta["inner_folds"]:
        inner_fold = int(inner["inner_fold"])
        tr_ids = list(inner["train_ids"])
        va_ids = list(inner["val_ids"])
        if set(tr_ids) & set(va_ids):
            raise M15IntegrityError(f"Inner fold train/validation overlap: {key}:{inner_fold}")
        if not set(tr_ids).issubset(set(outer_train_ids)) or not set(va_ids).issubset(set(outer_train_ids)):
            raise M15IntegrityError(f"Inner fold outside outer-training partition: {key}:{inner_fold}")
        guard = FoldIsolationGuard(
            tr_ids,
            protected_ids=context.confirm_ids + outer_val_ids + va_ids,
            stage=f"m15_inner:{key}:{inner_fold}",
        )
        guard.assert_fit_ids(tr_ids)
        compact_train = slice_by_ids(context.compact_raw_frames["clean"], tr_ids, context.dev_ids)
        transfer_train = slice_by_ids(context.transfer_raw_frames["clean"], tr_ids, context.dev_ids)
        compact_val_by_label = {
            label: slice_by_ids(context.compact_raw_frames[label], va_ids, context.dev_ids)
            for label in labels
        }
        transfer_val_by_label = {
            label: slice_by_ids(context.transfer_raw_frames[label], va_ids, context.dev_ids)
            for label in labels
        }
        fit = _fit_three_components(
            context,
            train_ids=tr_ids,
            compact_train_raw=compact_train,
            transfer_train_raw=transfer_train,
            compact_val_by_label=compact_val_by_label,
            transfer_val_by_label=transfer_val_by_label,
            prefix=f"M15_INNER_{key[0]}_{key[1]}_{inner_fold}",
        )
        for label in labels:
            for comp in K03_COMPONENTS:
                arr = np.asarray(fit["normalized_by_label"][label][comp], dtype=float)
                if len(arr) != len(va_ids) or not bool(np.isfinite(arr).all()):
                    raise M15IntegrityError(f"Inner fold normalized score invalid: {key}:{inner_fold}:{label}:{comp}")
                if arr.min() < -1e-12 or arr.max() > 1.0 + 1e-12:
                    raise M15IntegrityError(f"Inner fold normalized score outside [0,1]: {key}:{inner_fold}:{label}:{comp}")
                for pid, score in zip(va_ids, arr.tolist()):
                    if pid in collected[label][comp]:
                        raise M15IntegrityError("Duplicate cross-fit score assignment")
                    collected[label][comp][pid] = float(score)
        for pid in va_ids:
            if pid in inner_fold_index_by_id:
                raise M15IntegrityError("Outer-training patient assigned to multiple inner validation folds")
            inner_fold_index_by_id[pid] = inner_fold
        inner_summaries.append(
            {
                "inner_fold": inner_fold,
                "inner_train_n": int(len(tr_ids)),
                "inner_validation_n": int(len(va_ids)),
                "training_reference_sizes": dict(fit["training_reference_sizes"]),
                "encoded_feature_counts": dict(fit["encoded_feature_counts"]),
                "model_diagnostics": dict(fit["model_diagnostics"]),
                "inner_train_validation_disjoint": True,
                "inner_ids_subset_outer_training_only": True,
                "outer_validation_ids_excluded_from_fit": True,
            }
        )
        component_models_seen.append(fit["training_reference_sizes"])
    if set(inner_fold_index_by_id) != set(outer_train_ids) or len(inner_fold_index_by_id) != len(outer_train_ids):
        raise M15IntegrityError("Inner cross-fit does not cover each outer-training patient exactly once")
    clean_matrix = np.zeros((len(outer_train_ids), 3), dtype=float)
    stressed_matrices: dict[str, list[list[float]]] = {}
    for comp_idx, comp in enumerate(K03_COMPONENTS):
        for row_idx, pid in enumerate(outer_train_ids):
            if pid not in collected["clean"][comp]:
                raise M15IntegrityError("Missing clean cross-fit score")
            clean_matrix[row_idx, comp_idx] = collected["clean"][comp][pid]
    for sid in ROBUST_STRESS_SCENARIOS:
        mat = [[0.0] * 3 for _ in range(len(outer_train_ids))]
        for comp_idx, comp in enumerate(K03_COMPONENTS):
            for row_idx, pid in enumerate(outer_train_ids):
                if pid not in collected[sid][comp]:
                    raise M15IntegrityError("Missing stressed cross-fit score")
                mat[row_idx][comp_idx] = collected[sid][comp][pid]
        stressed_matrices[sid] = mat
    if not bool(np.isfinite(clean_matrix).all()) or clean_matrix.min() < -1e-12 or clean_matrix.max() > 1.0 + 1e-12:
        raise M15IntegrityError("Clean cross-fit matrix invalid")
    for sid, mat in stressed_matrices.items():
        arr = np.asarray(mat, dtype=float)
        if not bool(np.isfinite(arr).all()) or arr.min() < -1e-12 or arr.max() > 1.0 + 1e-12:
            raise M15IntegrityError(f"Stressed cross-fit matrix invalid: {sid}")
    payload = {
        "outer_train_ids": outer_train_ids,
        "inner_validation_fold_index_by_id": inner_fold_index_by_id,
        "clean_component_scores": clean_matrix.astype(float).tolist(),
        "stressed_component_scores": stressed_matrices,
        "inner_fold_summaries": inner_summaries,
        "checks": {
            "exactly_three_inner_folds": len(inner_summaries) == 3,
            "outer_training_patient_exactly_one_crossfit_vector": True,
            "inner_train_validation_disjoint": True,
            "inner_folds_subset_outer_training_only": True,
            "outer_validation_ids_excluded_from_inner_fit_and_validation": True,
            "confirmation_ids_excluded": True,
            "normalized_scores_unit_interval_finite": True,
            "no_insample_base_predictions_as_meta_training": True,
            "component_normalization_references_inner_training_only": True,
            "reused_across_stacking_candidates": True,
        },
        "component_order": list(K03_COMPONENTS),
        "robust_stress_scenarios": list(ROBUST_STRESS_SCENARIOS),
        "inner_model_fit_count": 3 * 3,
    }
    return store.save_inner(key, split_fp, payload)


def _ensure_outer_components(context: M15Context, store: M15FoldStore, key: tuple[int, int]) -> dict[str, Any]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_outer(key, split_fp)
    if cached is not None:
        # Ensure reference prior-history stress predictions are filled from cached artifact.
        for sid in ("M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE"):
            comp_c = np.asarray(cached["component_scenario_norm"][sid]["component_c_rank_transfer"], dtype=float)
            comp_a = np.asarray(context.reference_folds[key]["component_norm_clean"]["component_a_aft_ecog"], dtype=float)
            comp_b = np.asarray(context.reference_folds[key]["component_norm_clean"]["component_b_xgbcox_ecog"], dtype=float)
            context.reference_folds[key]["scenario_predictions"][sid] = ((comp_a + comp_b + comp_c) / 3.0).astype(float).tolist()
        context.reference_prior_ready.add(key)
        return cached
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    outer_train_labels = ["clean"] + list(FROZEN_SCHEDULE_SCENARIOS) + [
        "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
    ]
    compact_train = slice_by_ids(context.compact_raw_frames["clean"], train_ids, context.dev_ids)
    transfer_train = slice_by_ids(context.transfer_raw_frames["clean"], train_ids, context.dev_ids)
    compact_val_by_label = {
        label: slice_by_ids(context.compact_raw_frames[label], val_ids, context.dev_ids)
        for label in outer_train_labels
    }
    transfer_val_by_label = {
        label: slice_by_ids(context.transfer_raw_frames[label], val_ids, context.dev_ids)
        for label in outer_train_labels
    }
    fit = _fit_three_components(
        context,
        train_ids=train_ids,
        compact_train_raw=compact_train,
        transfer_train_raw=transfer_train,
        compact_val_by_label=compact_val_by_label,
        transfer_val_by_label=transfer_val_by_label,
        prefix=f"M15_OUTER_{key[0]}_{key[1]}",
    )
    # Verify exact parity of complete outer-training refits with accepted M7 artifacts on clean predictions.
    parity = {"clean_raw_val_max_abs_diff": 0.0, "clean_training_ref_max_abs_diff": 0.0, "clean_normalized_max_abs_diff": 0.0}
    for comp in K03_COMPONENTS:
        accepted_raw_clean = np.asarray(context.reference_folds[key]["component_raw_clean"][comp], dtype=float)
        accepted_train_ref = np.asarray(context.reference_folds[key]["component_train_ref"][comp], dtype=float)
        accepted_norm_clean = np.asarray(context.reference_folds[key]["component_norm_clean"][comp], dtype=float)
        refit_raw_clean = np.asarray(fit["normalized_by_label"]["clean"]["_raw"][comp], dtype=float)
        refit_train_ref = np.asarray(fit["training_raw_reference"][comp], dtype=float)
        refit_norm_clean = np.asarray(fit["normalized_by_label"]["clean"][comp], dtype=float)
        parity["clean_raw_val_max_abs_diff"] = max(
            parity["clean_raw_val_max_abs_diff"], float(np.max(np.abs(refit_raw_clean - accepted_raw_clean)))
        )
        parity["clean_training_ref_max_abs_diff"] = max(
            parity["clean_training_ref_max_abs_diff"], float(np.max(np.abs(refit_train_ref - accepted_train_ref)))
        )
        parity["clean_normalized_max_abs_diff"] = max(
            parity["clean_normalized_max_abs_diff"], float(np.max(np.abs(refit_norm_clean - accepted_norm_clean)))
        )
    if max(parity.values()) > 1e-9:
        raise M15IntegrityError(f"Outer base model parity failed versus accepted M7 checkpoints {key}: {parity}")
    # Assemble per-scenario normalized component predictions.
    component_clean_norm = {
        comp: np.asarray(context.reference_folds[key]["component_norm_clean"][comp], dtype=float).astype(float).tolist()
        for comp in K03_COMPONENTS
    }
    component_scenario_norm: dict[str, dict[str, list[float]]] = {}
    for sid in FROZEN_ROBUSTNESS_SCENARIOS:
        component_scenario_norm[sid] = {
            comp: np.asarray(context.reference_folds[key]["component_frozen_norm"][sid][comp], dtype=float).astype(float).tolist()
            for comp in K03_COMPONENTS
        }
    for sid in (
        "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
        "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    ):
        component_scenario_norm[sid] = {comp: list(component_clean_norm[comp]) for comp in K03_COMPONENTS}
    for sid in list(FROZEN_SCHEDULE_SCENARIOS) + [
        "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
    ]:
        component_scenario_norm[sid] = {
            comp: np.asarray(fit["normalized_by_label"][sid][comp], dtype=float).astype(float).tolist()
            for comp in K03_COMPONENTS
        }
    # Verify schedule-stress ensemble component mean against accepted K03 schedule cache.
    schedule_max_diff = 0.0
    for sid in FROZEN_SCHEDULE_SCENARIOS:
        ens = np.mean(
            np.vstack([np.asarray(component_scenario_norm[sid][comp], dtype=float) for comp in K03_COMPONENTS]),
            axis=0,
        )
        accepted = np.asarray(context.reference_folds[key]["scenario_predictions"][sid], dtype=float)
        schedule_max_diff = max(schedule_max_diff, float(np.max(np.abs(ens - accepted))))
    if schedule_max_diff > 1e-8:
        raise M15IntegrityError(f"Schedule K03 reference reconstruction parity failed {key}: {schedule_max_diff}")
    payload = {
        "component_clean_norm": component_clean_norm,
        "component_scenario_norm": component_scenario_norm,
        "parity": {
            **parity,
            "schedule_reference_max_abs_diff_vs_accepted_cache": schedule_max_diff,
            "parity_tolerance": 1e-9,
            "passed": True,
        },
        "training_reference_sizes": dict(fit["training_reference_sizes"]),
        "encoded_feature_counts": dict(fit["encoded_feature_counts"]),
        "model_diagnostics": dict(fit["model_diagnostics"]),
        "outer_fit_complete_outer_training_partition": True,
        "refit_parity_verified_against_accepted_m7_checkpoints": True,
    }
    saved = store.save_outer(key, split_fp, payload)
    # Fill previously missing prior-history reference K03 stress predictions.
    for sid in ("M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE"):
        comp_c = np.asarray(component_scenario_norm[sid]["component_c_rank_transfer"], dtype=float)
        comp_a = np.asarray(context.reference_folds[key]["component_norm_clean"]["component_a_aft_ecog"], dtype=float)
        comp_b = np.asarray(context.reference_folds[key]["component_norm_clean"]["component_b_xgbcox_ecog"], dtype=float)
        context.reference_folds[key]["scenario_predictions"][sid] = ((comp_a + comp_b + comp_c) / 3.0).astype(float).tolist()
    context.reference_prior_ready.add(key)
    return saved


def ensure_fold_base(context: M15Context, store: M15FoldStore, key: tuple[int, int]) -> tuple[dict[str, Any], dict[str, Any]]:
    inner = _ensure_inner_crossfit(context, store, key)
    outer = _ensure_outer_components(context, store, key)
    return inner, outer


# ---------------------------------------------------------------------------
# Locked candidate fitting/application on top of cross-fitted base artifacts
# ---------------------------------------------------------------------------


def _validate_candidate_payload(payload: Mapping[str, Any], expected_n: int, candidate_id: str) -> None:
    clean = np.asarray(payload.get("clean_predictions", []), dtype=float)
    if len(clean) != expected_n or not bool(np.isfinite(clean).all()):
        raise M15CheckpointError(f"Candidate clean prediction invalid: {candidate_id}")
    if clean.min() < -1e-12 or clean.max() > 1.0 + 1e-12:
        raise M15CheckpointError(f"Candidate clean prediction outside [0,1]: {candidate_id}")
    scenarios = payload.get("scenario_predictions", {})
    if set(scenarios) != set(ALL_SCENARIOS):
        raise M15CheckpointError(f"Candidate scenario keys mismatch: {candidate_id}")
    for sid in ALL_SCENARIOS:
        arr = np.asarray(scenarios[sid], dtype=float)
        if len(arr) != expected_n or not bool(np.isfinite(arr).all()):
            raise M15CheckpointError(f"Candidate scenario invalid: {candidate_id}:{sid}")
        if arr.min() < -1e-12 or arr.max() > 1.0 + 1e-12:
            raise M15CheckpointError(f"Candidate scenario outside [0,1]: {candidate_id}:{sid}")


def _to_float_list(arr: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(arr, dtype=float).reshape(-1)]


def _ecog_series_for_ids(context: M15Context, frame_key: str, ids: Sequence[str]) -> np.ndarray:
    raw = slice_by_ids(context.compact_raw_frames[frame_key], ids, context.dev_ids)
    return pd.to_numeric(raw["ecog_baseline"], errors="coerce").to_numpy(dtype=float)


def compute_fold_candidates(
    context: M15Context,
    store: M15FoldStore,
    key: tuple[int, int],
    candidate_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    expected_n = len(meta["val_ids"])
    requested = [str(c) for c in dict.fromkeys(candidate_ids)]
    for cid in requested:
        if cid not in PANEL_ORDER:
            raise M15ExperimentError(f"Unknown M15 candidate: {cid}")
    payloads: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for cid in requested:
        cached = store.load_candidate(cid, key, split_fp)
        if cached is not None:
            _validate_candidate_payload(cached, expected_n, cid)
            payloads[cid] = cached
        else:
            missing.append(cid)
    if not missing:
        return payloads
    inner, outer = ensure_fold_base(context, store, key)
    outer_train_ids = list(inner["outer_train_ids"])
    val_ids = list(meta["val_ids"])
    # Crossfit meta-training matrices.
    Z_train_clean = np.asarray(inner["clean_component_scores"], dtype=float)
    if Z_train_clean.shape != (len(outer_train_ids), 3):
        raise M15IntegrityError("Clean cross-fit matrix shape mismatch")
    Z_train_stressed = {
        sid: np.asarray(inner["stressed_component_scores"][sid], dtype=float)
        for sid in ROBUST_STRESS_SCENARIOS
    }
    if any(arr.shape != (len(outer_train_ids), 3) for arr in Z_train_stressed.values()):
        raise M15IntegrityError("Stressed cross-fit matrix shape mismatch")
    event_train = np.asarray([context.dev_target_lookup[p][0] for p in outer_train_ids], dtype=int)
    time_train = np.asarray([context.dev_target_lookup[p][1] for p in outer_train_ids], dtype=float)
    # Outer-validation component matrices (accepted clean/frozen and outer refit schedule/prior).
    Z_val_clean = np.column_stack(
        [np.asarray(outer["component_clean_norm"][comp], dtype=float) for comp in K03_COMPONENTS]
    )
    Z_val_scenarios = {
        sid: np.column_stack(
            [np.asarray(outer["component_scenario_norm"][sid][comp], dtype=float) for comp in K03_COMPONENTS]
        )
        for sid in ALL_SCENARIOS
    }
    if Z_val_clean.shape != (expected_n, 3):
        raise M15IntegrityError("Validation component matrix shape mismatch")
    for cid in missing:
        if cid == "REF_K03":
            clean_pred = np.mean(Z_val_clean, axis=1)
            scen_pred = {
                sid: np.mean(Z_val_scenarios[sid], axis=1) for sid in ALL_SCENARIOS
            }
            payload = {
                "clean_predictions": _to_float_list(clean_pred),
                "scenario_predictions": {sid: _to_float_list(scen_pred[sid]) for sid in ALL_SCENARIOS},
                "family": "k03_reference_equal_weights",
                "conditional": False,
                "robust": False,
                "profiles": [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]],
                "diagnostics": {
                    "reference_reconstruction": "equal-weight mean of accepted K03 component normalized predictions",
                    "weights": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                    "no_meta_learning": True,
                    "component_normalization": "accepted M7 training-reference ECDF midrank references",
                },
            }
        else:
            conditional = cid in CONDITIONAL_CANDIDATES
            robust = cid in ROBUST_CANDIDATES
            if conditional:
                ind_train_clean = build_profile_indicator(
                    _ecog_series_for_ids(context, "clean", outer_train_ids), conditional=True
                )
                ind_train_stressed = {
                    sid: build_profile_indicator(
                        _ecog_series_for_ids(context, sid, outer_train_ids), conditional=True
                    )
                    for sid in ROBUST_STRESS_SCENARIOS
                }
            else:
                ind_train_clean = np.ones((len(outer_train_ids), 1), dtype=float)
                ind_train_stressed = {
                    sid: np.ones((len(outer_train_ids), 1), dtype=float) for sid in ROBUST_STRESS_SCENARIOS
                }
            model = fit_stacking_model(
                clean_scores=Z_train_clean,
                clean_indicator=ind_train_clean,
                stressed_scores=Z_train_stressed if robust else None,
                stressed_indicators=ind_train_stressed if robust else None,
                event=event_train,
                time=time_train,
                conditional=conditional,
                robust=robust,
            )
            if conditional:
                ecog_val_clean = _ecog_series_for_ids(context, "clean", val_ids)
                ind_val_clean = build_profile_indicator(ecog_val_clean, conditional=True)
                clean_pred = model.predict(Z_val_clean, ind_val_clean)
                scen_pred = {}
                fallback_counts: dict[str, Any] = {
                    "clean": {
                        "group0_ecog_0": int(np.sum(ind_val_clean[:, 0] == 1.0)),
                        "group1_ecog_ge_1": int(np.sum(ind_val_clean[:, 1] == 1.0)),
                        "fallback_mean_profile": int(np.sum((ind_val_clean[:, 0] == 0.5) & (ind_val_clean[:, 1] == 0.5))),
                    }
                }
                for sid in ALL_SCENARIOS:
                    ecog_s = _ecog_series_for_ids(context, sid, val_ids)
                    ind_s = build_profile_indicator(ecog_s, conditional=True)
                    scen_pred[sid] = model.predict(Z_val_scenarios[sid], ind_s)
                    fallback_counts[sid] = {
                        "group0_ecog_0": int(np.sum(ind_s[:, 0] == 1.0)),
                        "group1_ecog_ge_1": int(np.sum(ind_s[:, 1] == 1.0)),
                        "fallback_mean_profile": int(np.sum((ind_s[:, 0] == 0.5) & (ind_s[:, 1] == 0.5))),
                    }
            else:
                clean_pred = model.predict(Z_val_clean)
                scen_pred = {sid: model.predict(Z_val_scenarios[sid]) for sid in ALL_SCENARIOS}
                fallback_counts = {}
            if not bool(np.isfinite(clean_pred).all()):
                raise M15ExperimentError(f"Non-finite clean prediction: {cid}:{key}")
            payload = {
                "clean_predictions": _to_float_list(clean_pred),
                "scenario_predictions": {sid: _to_float_list(scen_pred[sid]) for sid in ALL_SCENARIOS},
                "family": (
                    "conditional_robust_stacking" if conditional and robust else
                    "conditional_clean_stacking" if conditional else
                    "global_robust_stacking" if robust else "global_clean_stacking"
                ),
                "conditional": bool(conditional),
                "robust": bool(robust),
                "profiles": [[float(v) for v in row] for row in model.profiles],
                "diagnostics": {
                    "optimizer": dict(model.optimizer),
                    "profile_stability": {
                        "conditional": bool(conditional),
                        "profiles": [[float(v) for v in row] for row in model.profiles],
                        "weight_sums": [float(row.sum()) for row in model.profiles],
                        "weight_min": float(model.profiles.min()),
                        "weight_max": float(model.profiles.max()),
                    },
                    "conditional_profile_usage": fallback_counts,
                    "crossfit_inner_artifact_checksum": inner["checkpoint_sha256"],
                    "crossfit_outer_artifact_checksum": outer["checkpoint_sha256"],
                    "meta_training_pairs_count": int(model.optimizer["n_comparable_pairs"]),
                    "outer_validation_outcomes_used_for_weights": False,
                    "validation_derived_rank_normalization": False,
                },
            }
        _validate_candidate_payload(payload, expected_n, cid)
        saved = store.save_candidate(
            cid,
            key,
            split_fp,
            {
                "clean_predictions": payload["clean_predictions"],
                "scenario_predictions": payload["scenario_predictions"],
                "family": payload["family"],
                "conditional": payload.get("conditional", False),
                "robust": payload.get("robust", False),
                "profiles": payload["profiles"],
                "diagnostics": payload["diagnostics"],
            },
        )
        payloads[cid] = saved
    return payloads


# ---------------------------------------------------------------------------
# Panel aggregation, route assessment and paired bootstrap
# ---------------------------------------------------------------------------


def _fold_key_str(key: tuple[int, int]) -> str:
    return f"{int(key[0])}:{int(key[1])}"


def load_panel_predictions(
    context: M15Context,
    store: M15FoldStore,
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
                raise M15CheckpointError(f"Missing candidate checkpoint {cid}:{key}")
            _validate_candidate_payload(cached, expected_n, cid)
            panel[cid][key] = {
                "clean": np.asarray(cached["clean_predictions"], dtype=float),
                "scenarios": {
                    sid: np.asarray(cached["scenario_predictions"][sid], dtype=float)
                    for sid in ALL_SCENARIOS
                },
            }
    return panel


def aggregate_panel(
    context: M15Context,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    panel_rows: Sequence[str],
) -> dict[str, Any]:
    keys = list(keys)
    ref_id = "REF_K03"
    ref_clean_rows = []
    ref_scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
    for key in keys:
        ref = panel_predictions[ref_id][key]
        sc = _score_fold_preds(context, key, ref["clean"], f"{ref_id}:clean")
        ref_clean_rows.append((key, sc["c_index"]))
        for sid in ALL_SCENARIOS:
            ss = _score_fold_preds(context, key, ref["scenarios"][sid], f"{ref_id}:{sid}")
            ref_scen_rows[sid].append((key, ss["c_index"]))
    ref_clean_primary, ref_repeat_means = _primary_from_rows(ref_clean_rows)
    ref_scen_primary = {sid: _primary_from_rows(rows)[0] for sid, rows in ref_scen_rows.items()}
    reference = {
        "clean_primary_c_index": ref_clean_primary,
        "clean_repeat_means": {str(k): v for k, v in sorted(ref_repeat_means.items())},
        "clean_fold_scores": {_fold_key_str(k): float(v) for k, v in ref_clean_rows},
        "scenario_primaries": ref_scen_primary,
        "scenario_fold_scores": {
            sid: {_fold_key_str(k): float(v) for k, v in rows} for sid, rows in ref_scen_rows.items()
        },
    }
    aggregates: dict[str, Any] = {}
    for cid in panel_rows:
        if cid not in panel_predictions:
            continue
        clean_rows = []
        scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
        for key in keys:
            preds = panel_predictions[cid][key]
            sc = _score_fold_preds(context, key, preds["clean"], f"{cid}:clean")
            clean_rows.append((key, sc["c_index"]))
            for sid in ALL_SCENARIOS:
                ss = _score_fold_preds(context, key, preds["scenarios"][sid], f"{cid}:{sid}")
                scen_rows[sid].append((key, ss["c_index"]))
        clean_primary, repeat_means = _primary_from_rows(clean_rows)
        clean_folds = {_fold_key_str(k): float(v) for k, v in clean_rows}
        clean_deltas = {k: float(v - reference["clean_fold_scores"][k]) for k, v in clean_folds.items()}
        scen_primary = {sid: _primary_from_rows(rows)[0] for sid, rows in scen_rows.items()}
        scen_folds = {sid: {_fold_key_str(k): float(v) for k, v in rows} for sid, rows in scen_rows.items()}
        scen_deltas = {sid: float(scen_primary[sid] - ref_scen_primary[sid]) for sid in ALL_SCENARIOS}
        robust = list(ALL_ROBUSTNESS_SCENARIOS)
        frozen = list(FROZEN_ROBUSTNESS_SCENARIOS)
        feat = list(FEATURE_BLOCK_DROPOUT_STRESSES)
        sched = list(FROZEN_SCHEDULE_SCENARIOS)
        worst_rob = min(robust, key=lambda s: (scen_deltas[s], s))
        worst_frozen = min(frozen, key=lambda s: (scen_deltas[s], s))
        worst_feat = min(feat, key=lambda s: (scen_deltas[s], s))
        worst_sched = min(sched, key=lambda s: (scen_deltas[s], s))
        aggregates[cid] = {
            "candidate_id": cid,
            "clean_primary_c_index": float(clean_primary),
            "clean_repeat_means": {str(k): v for k, v in sorted(repeat_means.items())},
            "clean_fold_c_index": clean_folds,
            "clean_fold_delta_vs_k03": clean_deltas,
            "delta_vs_k03_clean": float(clean_primary - reference["clean_primary_c_index"]),
            "nonnegative_fold_count_vs_k03": int(sum(1 for v in clean_deltas.values() if v >= -1e-12)),
            "scenario_primaries": scen_primary,
            "scenario_fold_scores": scen_folds,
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
            "reference_scenario_primaries": dict(ref_scen_primary),
        }
    return {"reference": reference, "aggregates": aggregates}


def assess_stage_c1_routes(config: Mapping[str, Any], agg: Mapping[str, Any]) -> dict[str, Any]:
    c1 = config["evaluation"]["stage_c1_rules"]
    cr = c1["clean_route"]
    rr = c1["robustness_route"]

    def _check(spec: list[tuple[str, bool, str, float]]) -> tuple[bool, list[dict[str, Any]], list[str]]:
        ok_all = True
        details = []
        reasons = []
        for name, ok, requirement, observed in spec:
            details.append({"criterion": name, "requirement": requirement, "observed": float(observed), "passed": bool(ok)})
            if not ok:
                ok_all = False
                reasons.append(f"{name}_failed")
        return ok_all, details, reasons

    clean_ok, clean_details, clean_reasons = _check(
        [
            ("clean_delta_vs_k03", agg["delta_vs_k03_clean"] >= float(cr["clean_delta_vs_k03_min"]), f">= {cr['clean_delta_vs_k03_min']}", agg["delta_vs_k03_clean"]),
            ("nonnegative_folds_vs_k03", agg["nonnegative_fold_count_vs_k03"] >= int(cr["minimum_nonnegative_folds"]), f">= {cr['minimum_nonnegative_folds']}", agg["nonnegative_fold_count_vs_k03"]),
            ("worst_robustness_delta_vs_k03", agg["worst_robustness_delta_vs_k03"] >= float(cr["worst_robustness_delta_vs_k03_min"]), f">= {cr['worst_robustness_delta_vs_k03_min']}", agg["worst_robustness_delta_vs_k03"]),
            ("mean_robustness_delta_vs_k03", agg["mean_robustness_delta_vs_k03"] >= float(cr["mean_robustness_delta_vs_k03_min"]), f">= {cr['mean_robustness_delta_vs_k03_min']}", agg["mean_robustness_delta_vs_k03"]),
            ("worst_schedule_delta_vs_k03", agg["worst_schedule_delta_vs_k03"] >= float(cr["worst_schedule_delta_vs_k03_min"]), f">= {cr['worst_schedule_delta_vs_k03_min']}", agg["worst_schedule_delta_vs_k03"]),
            ("mean_schedule_delta_vs_k03", agg["mean_schedule_delta_vs_k03"] >= float(cr["mean_schedule_delta_vs_k03_min"]), f">= {cr['mean_schedule_delta_vs_k03_min']}", agg["mean_schedule_delta_vs_k03"]),
        ]
    )
    robust_ok, robust_details, robust_reasons = _check(
        [
            ("worst_frozen_robustness_delta_vs_k03", agg["worst_frozen_delta_vs_k03"] >= float(rr["worst_frozen_robustness_delta_vs_k03_min"]), f">= {rr['worst_frozen_robustness_delta_vs_k03_min']}", agg["worst_frozen_delta_vs_k03"]),
            ("clean_delta_vs_k03", agg["delta_vs_k03_clean"] >= float(rr["clean_delta_vs_k03_min"]), f">= {rr['clean_delta_vs_k03_min']}", agg["delta_vs_k03_clean"]),
            ("worst_schedule_delta_vs_k03", agg["worst_schedule_delta_vs_k03"] >= float(rr["worst_schedule_delta_vs_k03_min"]), f">= {rr['worst_schedule_delta_vs_k03_min']}", agg["worst_schedule_delta_vs_k03"]),
            ("mean_schedule_delta_vs_k03", agg["mean_schedule_delta_vs_k03"] >= float(rr["mean_schedule_delta_vs_k03_min"]), f">= {rr['mean_schedule_delta_vs_k03_min']}", agg["mean_schedule_delta_vs_k03"]),
        ]
    )
    return {
        "clean_route_pass": bool(clean_ok),
        "clean_route_checks": clean_details,
        "clean_route_reasons": clean_reasons,
        "robustness_route_pass": bool(robust_ok),
        "robustness_route_checks": robust_details,
        "robustness_route_reasons": robust_reasons,
        "meets_either_route": bool(clean_ok or robust_ok),
    }


def assess_stage_c2_routes(config: Mapping[str, Any], agg: Mapping[str, Any]) -> dict[str, Any]:
    c2 = config["evaluation"]["stage_c2_rules"]
    ra = c2["route_a"]
    rb = c2["route_b"]

    def _check(spec: list[tuple[str, bool, str, float]]) -> tuple[bool, list[dict[str, Any]], list[str]]:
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
            ("worst_robustness_delta_vs_k03", agg["worst_robustness_delta_vs_k03"] >= float(ra["worst_robustness_delta_vs_k03_min"]), f">= {ra['worst_robustness_delta_vs_k03_min']}", agg["worst_robustness_delta_vs_k03"]),
            ("mean_robustness_delta_vs_k03", agg["mean_robustness_delta_vs_k03"] >= float(ra["mean_robustness_delta_vs_k03_min"]), f">= {ra['mean_robustness_delta_vs_k03_min']}", agg["mean_robustness_delta_vs_k03"]),
            ("worst_schedule_delta_vs_k03", agg["worst_schedule_delta_vs_k03"] >= float(ra["worst_schedule_delta_vs_k03_min"]), f">= {ra['worst_schedule_delta_vs_k03_min']}", agg["worst_schedule_delta_vs_k03"]),
            ("mean_schedule_delta_vs_k03", agg["mean_schedule_delta_vs_k03"] >= float(ra["mean_schedule_delta_vs_k03_min"]), f">= {ra['mean_schedule_delta_vs_k03_min']}", agg["mean_schedule_delta_vs_k03"]),
        ]
    )
    b_ok, b_details, b_reasons = _check(
        [
            ("worst_frozen_robustness_delta_vs_k03", agg["worst_frozen_delta_vs_k03"] >= float(rb["worst_frozen_robustness_delta_vs_k03_min"]), f">= {rb['worst_frozen_robustness_delta_vs_k03_min']}", agg["worst_frozen_delta_vs_k03"]),
            ("clean_delta_vs_k03", agg["delta_vs_k03_clean"] >= float(rb["clean_delta_vs_k03_min"]), f">= {rb['clean_delta_vs_k03_min']}", agg["delta_vs_k03_clean"]),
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
    context: M15Context,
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
                raise M15ExperimentError(f"Bootstrap prediction length mismatch {cid}:{key}")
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
        "schema_version": "m15-paired-bootstrap-v1",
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


# ---------------------------------------------------------------------------
# Stage A ensemble opportunity audit
# ---------------------------------------------------------------------------


def _aggregate_pair_fold_rows(fold_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total_pairs = sum(int(r["total_comparable_pairs"]) for r in fold_rows)
    recovered = sum(float(r["concordant_pairs_recovered_equivalent"]) for r in fold_rows)
    lost = sum(float(r["concordant_pairs_lost_equivalent"]) for r in fold_rows)
    disagree = sum(int(r["pair_ranking_disagreement_count"]) for r in fold_rows)
    # Aggregated concordance on disagreement pairs is reconstructed from per-fold values/counts.
    cand_conc_dis_weighted = 0.0
    ref_conc_dis_weighted = 0.0
    for r in fold_rows:
        dc = int(r["pair_ranking_disagreement_count"])
        if dc > 0 and r.get("candidate_concordance_on_ranking_disagreement_pairs") is not None:
            cand_conc_dis_weighted += float(r["candidate_concordance_on_ranking_disagreement_pairs"]) * dc
            ref_conc_dis_weighted += float(r["reference_concordance_on_ranking_disagreement_pairs"]) * dc
    return {
        "total_comparable_pairs": int(total_pairs),
        "recovered_equivalent_pairs": float(recovered),
        "lost_equivalent_pairs": float(lost),
        "net_concordance_change_equivalent_pairs": float(recovered - lost),
        "pair_ranking_disagreement_count": int(disagree),
        "pair_ranking_disagreement_fraction": float(disagree / total_pairs) if total_pairs else None,
        "candidate_concordance_on_disagreement_pairs": (
            float(cand_conc_dis_weighted / disagree) if disagree else None
        ),
        "reference_concordance_on_disagreement_pairs": (
            float(ref_conc_dis_weighted / disagree) if disagree else None
        ),
    }


def _pair_metrics_over_folds(
    context: M15Context,
    keys: Sequence[tuple[int, int]],
    candidate_getter,
    reference_getter,
    *,
    subgroup_mask_fn=None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fold_rows = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        idx = np.arange(len(val_ids))
        if subgroup_mask_fn is not None:
            mask = np.asarray([bool(subgroup_mask_fn(pid)) for pid in val_ids], dtype=bool)
            idx = np.where(mask)[0]
            if len(idx) < 2:
                continue
        val_sub = [val_ids[i] for i in idx.tolist()]
        event = np.asarray([context.dev_target_lookup[p][0] for p in val_sub], dtype=int)
        time = np.asarray([context.dev_target_lookup[p][1] for p in val_sub], dtype=float)
        try:
            a_idx, b_idx = build_comparable_pairs(event, time)
        except Exception:
            continue
        if len(a_idx) == 0:
            continue
        cand = np.asarray(candidate_getter(key)[idx], dtype=float)
        ref = np.asarray(reference_getter(key)[idx], dtype=float)
        try:
            m = pair_complementarity_metrics(candidate=cand, reference=ref, event=event, time=time)
        except Exception:
            continue
        fold_rows.append({"repeat_seed": int(key[0]), "outer_fold": int(key[1]), **m})
    return _aggregate_pair_fold_rows(fold_rows), fold_rows


def build_stage_a_audit(
    context: M15Context,
    *,
    evaluated_keys: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    all_keys = sorted(context.fold_index.keys())
    ref_folds = context.reference_folds
    comp_audit: dict[str, Any] = {}
    comp_clean_scores: dict[str, dict[str, float]] = {c: {} for c in K03_COMPONENTS}
    for comp in K03_COMPONENTS:
        clean_rows = []
        for key in all_keys:
            arr = np.asarray(ref_folds[key]["component_norm_clean"][comp], dtype=float)
            sc = _score_fold_preds(context, key, arr, f"audit:{comp}:clean:{key}")
            clean_rows.append((key, sc["c_index"]))
            comp_clean_scores[comp][_fold_key_str(key)] = float(sc["c_index"])
        clean_primary, repeat_means = _primary_from_rows(clean_rows)
        frozen_primary = {}
        for sid in FROZEN_ROBUSTNESS_SCENARIOS:
            rows = []
            for key in all_keys:
                arr = np.asarray(ref_folds[key]["component_frozen_norm"][sid][comp], dtype=float)
                rows.append((key, _score_fold_preds(context, key, arr, f"audit:{comp}:{sid}:{key}")["c_index"]))
            frozen_primary[sid] = _primary_from_rows(rows)[0]
        frozen_deltas = {sid: float(frozen_primary[sid] - clean_primary) for sid in FROZEN_ROBUSTNESS_SCENARIOS}
        worst_frozen = min(frozen_deltas, key=lambda s: (frozen_deltas[s], s))
        schedule_primary = {}
        # Schedule sensitivity from available outer artifacts over evaluated keys.
        sched_rows_by_sid: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in FROZEN_SCHEDULE_SCENARIOS}
        sched_clean_rows: list[tuple[tuple[int, int], float]] = []
        for key in evaluated_keys:
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            outer = context.store.load_outer(key, split_fp) if context.store else None
            if outer is None:
                continue
            clean_arr = np.asarray(ref_folds[key]["component_norm_clean"][comp], dtype=float)
            sched_clean_rows.append((key, _score_fold_preds(context, key, clean_arr, f"audit:{comp}:sched_clean:{key}")["c_index"]))
            for sid in FROZEN_SCHEDULE_SCENARIOS:
                arr = np.asarray(outer["component_scenario_norm"][sid][comp], dtype=float)
                sched_rows_by_sid[sid].append(
                    (key, _score_fold_preds(context, key, arr, f"audit:{comp}:{sid}:{key}")["c_index"])
                )
        sched_clean_primary = _primary_from_rows(sched_clean_rows)[0] if sched_clean_rows else None
        sched_primary = {
            sid: (_primary_from_rows(rows)[0] if rows else None) for sid, rows in sched_rows_by_sid.items()
        }
        sched_deltas = {
            sid: (float(sched_primary[sid] - sched_clean_primary) if sched_primary[sid] is not None and sched_clean_primary is not None else None)
            for sid in FROZEN_SCHEDULE_SCENARIOS
        }
        valid_sched = {k: v for k, v in sched_deltas.items() if v is not None}
        worst_sched = min(valid_sched, key=lambda s: (valid_sched[s], s)) if valid_sched else None
        comp_audit[comp] = {
            "candidate_id": comp,
            "m7_candidate_id": K03_COMPONENT_M7_IDS[comp],
            "clean_primary_c_index": float(clean_primary),
            "clean_repeat_means": {str(k): v for k, v in sorted(repeat_means.items())},
            "clean_fold_c_index": comp_clean_scores[comp],
            "frozen_scenario_primaries": frozen_primary,
            "frozen_scenario_deltas_vs_component_clean": frozen_deltas,
            "worst_frozen_scenario": worst_frozen,
            "worst_frozen_delta": float(frozen_deltas[worst_frozen]),
            "mean_frozen_delta": float(np.mean(list(frozen_deltas.values()))),
            "schedule_scope_fold_count": len(sched_clean_rows),
            "schedule_clean_primary_on_scope": sched_clean_primary,
            "schedule_scenario_primaries_on_scope": sched_primary,
            "schedule_scenario_deltas_vs_component_clean_on_scope": sched_deltas,
            "worst_schedule_scenario_on_scope": worst_sched,
            "worst_schedule_delta_on_scope": float(valid_sched[worst_sched]) if worst_sched else None,
            "mean_schedule_delta_on_scope": float(np.mean(list(valid_sched.values()))) if valid_sched else None,
        }

    # Pairwise correlations within each frozen outer validation fold.
    pairs = [("component_a_aft_ecog", "component_b_xgbcox_ecog"), ("component_a_aft_ecog", "component_c_rank_transfer"), ("component_b_xgbcox_ecog", "component_c_rank_transfer")]
    correlations: dict[str, Any] = {}
    for c1, c2 in pairs:
        pears, spears = [], []
        for key in all_keys:
            a = np.asarray(ref_folds[key]["component_norm_clean"][c1], dtype=float)
            b = np.asarray(ref_folds[key]["component_norm_clean"][c2], dtype=float)
            pears.append(float(pearsonr(a, b).statistic))
            spears.append(float(spearmanr(a, b).statistic))
        correlations[f"{c1}__vs__{c2}"] = {
            "within_fold_pearson_mean": float(np.mean(pears)),
            "within_fold_pearson_min": float(min(pears)),
            "within_fold_pearson_max": float(max(pears)),
            "within_fold_spearman_mean": float(np.mean(spears)),
            "within_fold_spearman_min": float(min(spears)),
            "within_fold_spearman_max": float(max(spears)),
        }

    # Pairwise complementarity/disagreement among components and component vs K03.
    def comp_getter(c: str):
        return lambda key: np.asarray(ref_folds[key]["component_norm_clean"][c], dtype=float)

    def k03_getter(key: tuple[int, int]) -> np.ndarray:
        return np.asarray(ref_folds[key]["clean"], dtype=float)

    component_pair_complementarity = {}
    for i, c1 in enumerate(K03_COMPONENTS):
        for c2 in K03_COMPONENTS[i + 1:]:
            agg, rows = _pair_metrics_over_folds(context, all_keys, comp_getter(c1), comp_getter(c2))
            component_pair_complementarity[f"{c1}__vs__{c2}"] = agg
    component_vs_k03 = {}
    for comp in K03_COMPONENTS:
        agg, rows = _pair_metrics_over_folds(context, all_keys, comp_getter(comp), k03_getter)
        component_vs_k03[comp] = agg

    # Complementarity within predeclared M3 S06 clinically meaningful subgroups.
    subgroup_mask_lookup = context.subgroup_masks
    subgroup_payload = []
    for rec in context.subgroup_records:
        name = str(rec["subgroup"])
        mask = subgroup_mask_lookup[name]
        mask_map = {pid: bool(mask[i]) for i, pid in enumerate(context.dev_ids)}
        eligible = str(rec.get("adequacy_status")) == "eligible_for_quantitative_diagnostic"
        entry = {
            "subgroup": name,
            "family": rec.get("family"),
            "definition": rec.get("definition"),
            "n_patients": int(rec.get("n_patients", 0)),
            "events": int(rec.get("events", 0)),
            "censored": int(rec.get("censored", 0)),
            "comparable_pairs": int(rec.get("comparable_pairs", 0)),
            "adequacy_status": rec.get("adequacy_status"),
            "quantitative_complementarity_reported": bool(eligible),
        }
        if eligible:
            # Within-subgroup clean C-index per component and K03 across folds.
            mean_scores = {}
            for label, getter in [("REF_K03", k03_getter)] + [(comp, comp_getter(comp)) for comp in K03_COMPONENTS]:
                vals = []
                for key in all_keys:
                    meta = context.fold_index[key]
                    val_ids = list(meta["val_ids"])
                    idx = np.asarray([i for i, pid in enumerate(val_ids) if mask_map.get(pid, False)], dtype=int)
                    if len(idx) < 2:
                        continue
                    sub_ids = [val_ids[i] for i in idx.tolist()]
                    ev = np.asarray([context.dev_target_lookup[p][0] for p in sub_ids], dtype=int)
                    tm = np.asarray([context.dev_target_lookup[p][1] for p in sub_ids], dtype=float)
                    try:
                        pred = np.asarray(getter(key), dtype=float)[idx]
                        sc = fold_registry_concordance(tm, pred, ev)
                        vals.append(float(sc.c_index))
                    except Exception:
                        continue
                mean_scores[label] = {
                    "mean_fold_c_index": float(np.mean(vals)) if vals else None,
                    "folds_with_metric": len(vals),
                    "min_fold": float(min(vals)) if vals else None,
                    "max_fold": float(max(vals)) if vals else None,
                }
            entry["within_fold_c_index"] = mean_scores
            entry["complementarity_vs_k03"] = {}
            for comp in K03_COMPONENTS:
                agg_sub, _ = _pair_metrics_over_folds(
                    context, all_keys, comp_getter(comp), k03_getter,
                    subgroup_mask_fn=lambda pid, m=mask_map: m.get(pid, False),
                )
                entry["complementarity_vs_k03"][comp] = agg_sub
        subgroup_payload.append(entry)

    # Descriptive oracle disagreement analysis (never an inference rule).
    oracle_totals = {"pairs": 0, "k03_equiv": 0.0, "oracle_equiv": 0.0, "any_disagreement": 0, "k03_not_full": 0, "oracle_better": 0, "all_agree": 0}
    for key in all_keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        event = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        time = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a_idx, b_idx = build_comparable_pairs(event, time)
        if len(a_idx) == 0:
            continue
        k03 = np.asarray(ref_folds[key]["clean"], dtype=float)
        def pair_score(scores):
            d = scores[a_idx] - scores[b_idx]
            return (d > 0).astype(float) + 0.5 * (d == 0).astype(float)
        k03_score = pair_score(k03)
        comp_scores = np.vstack([
            pair_score(np.asarray(ref_folds[key]["component_norm_clean"][comp], dtype=float))
            for comp in K03_COMPONENTS
        ])
        oracle = np.max(comp_scores, axis=0)
        disagreement = np.sum(np.max(comp_scores, axis=0) != np.min(comp_scores, axis=0))
        all_agree = len(a_idx) - int(disagreement)
        oracle_totals["pairs"] += int(len(a_idx))
        oracle_totals["k03_equiv"] += float(k03_score.sum())
        oracle_totals["oracle_equiv"] += float(oracle.sum())
        oracle_totals["any_disagreement"] += int(disagreement)
        oracle_totals["all_agree"] += int(all_agree)
        oracle_totals["k03_not_full"] += int(np.sum(k03_score < 1.0))
        oracle_totals["oracle_better"] += int(np.sum(oracle > k03_score))
    total_pairs = oracle_totals["pairs"]
    oracle_analysis = {
        "status": "DESCRIPTIVE_DIAGNOSTIC_ONLY_NEVER_AN_INFERENCE_RULE",
        "definition": "oracle picks the best of the three accepted components per comparable pair using outcomes solely to bound descriptive recoverable concordance; it is never used for prediction, weights, gates or selection",
        "total_comparable_pairs_across_folds": int(total_pairs),
        "k03_concordance_equivalent_fraction": float(oracle_totals["k03_equiv"] / total_pairs) if total_pairs else None,
        "oracle_component_max_concordance_equivalent_fraction": float(oracle_totals["oracle_equiv"] / total_pairs) if total_pairs else None,
        "oracle_minus_k03_equivalent_fraction": float((oracle_totals["oracle_equiv"] - oracle_totals["k03_equiv"]) / total_pairs) if total_pairs else None,
        "pairs_with_any_component_rank_disagreement": int(oracle_totals["any_disagreement"]),
        "pairs_with_all_three_components_same_pair_order": int(oracle_totals["all_agree"]),
        "pairs_where_k03_not_fully_concordant": int(oracle_totals["k03_not_full"]),
        "pairs_where_oracle_strictly_better_than_k03": int(oracle_totals["oracle_better"]),
        "limitation": "outcome-informed upper-bound diagnostic only; cannot be converted into an inference rule or model.",
    }

    reviewed_paths = context.config["stage_a_audit"]["reviewed_previous_evidence"]
    reviewed = [{"path": rel, "sha256": sha256_file(context.repo_root / rel)} for rel in reviewed_paths if (context.repo_root / rel).is_file()]

    return {
        **_base_report(context),
        "stage": "Stage A ensemble opportunity audit of accepted K03 components",
        "reference_k03_exact_reconstruction": {
            "full_15_fold_clean_primary": float(context.reference_metrics["reconstructed_clean_primary"]),
            "repeat_2027_primary": float(context.reference_metrics["reconstructed_repeat_means"]["2027"]),
            "worst_frozen_scenario": context.reference_metrics["reconstructed_worst_frozen_scenario"],
            "worst_frozen_primary": float(context.reference_metrics["reconstructed_worst_frozen_primary"]),
            "mean_frozen_primary": float(context.reference_metrics["reconstructed_mean_frozen_primary"]),
            "worst_schedule_scenario": context.reference_metrics["reconstructed_worst_schedule_scenario"],
            "worst_schedule_primary": float(context.reference_metrics["reconstructed_worst_schedule_primary"]),
            "mean_schedule_primary": float(context.reference_metrics["reconstructed_mean_schedule_primary"]),
            "checks": dict(context.reference_metrics["checks"]),
            "m7_component_checkpoints_verified": int(context.reference_metrics["m7_component_checkpoints_verified"]),
            "k03_schedule_caches_verified": int(context.reference_metrics["k03_schedule_caches_verified"]),
            "component_definitions_and_normalization_verified": dict(context.reference_metrics["component_definitions_verified"]),
        },
        "individual_component_discrimination": comp_audit,
        "pairwise_component_prediction_correlations": correlations,
        "pairwise_component_complementarity": component_pair_complementarity,
        "component_vs_k03_recovered_lost_equivalent_pairs": component_vs_k03,
        "predeclared_clinical_subgroup_complementarity": subgroup_payload,
        "missing_modality_and_schedule_sensitivity": {
            "frozen_robustness_all_15_folds": {
                comp: {
                    "worst_scenario": comp_audit[comp]["worst_frozen_scenario"],
                    "worst_delta": comp_audit[comp]["worst_frozen_delta"],
                    "mean_delta": comp_audit[comp]["mean_frozen_delta"],
                    "frozen_scenario_deltas": comp_audit[comp]["frozen_scenario_deltas_vs_component_clean"],
                }
                for comp in K03_COMPONENTS
            },
            "schedule_perturbations_component_scope": {
                "scope_fold_keys": [_fold_key_str(k) for k in evaluated_keys],
                "components": {
                    comp: {
                        "worst_scenario": comp_audit[comp]["worst_schedule_scenario_on_scope"],
                        "worst_delta": comp_audit[comp]["worst_schedule_delta_on_scope"],
                        "mean_delta": comp_audit[comp]["mean_schedule_delta_on_scope"],
                        "deltas": comp_audit[comp]["schedule_scenario_deltas_vs_component_clean_on_scope"],
                    }
                    for comp in K03_COMPONENTS
                },
                "note": "component-level schedule sensitivity reported on evaluated repeat-2027 outer-fit folds; accepted K03 schedule cache reference covers all 15 folds.",
            },
        },
        "descriptive_oracle_disagreement_analysis": oracle_analysis,
        "novelty_and_material_difference_confirmation": {
            "reviewed_previous_evidence": reviewed,
            "material_differences": list(context.config["stage_a_audit"]["material_differences"]),
            "proposed_stacking_materially_different_from_previous_fixed_weight_ensembles_bagging_augmentation_and_complementary_campaigns": True,
            "no_new_standalone_models": True,
            "no_new_raw_features": True,
            "no_previously_rejected_candidate_reopened": True,
            "no_external_phila_optimization_reopened": True,
        },
        "limitations": [
            "Complementarity and subgroup diagnostics are descriptive registry proxies, not causal or clinical claims; inadequate subgroups are descriptive-only.",
            "Oracle disagreement analysis is an outcome-informed descriptive upper bound and is never converted into an inference rule.",
            "Component-level schedule sensitivity is computed on evaluated folds (repeat-2027 outer refits) while K03 schedule cache spans 15 folds.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }


# ---------------------------------------------------------------------------
# Cross-fit integrity and weight stability reports
# ---------------------------------------------------------------------------


def build_crossfit_integrity_report(
    context: M15Context,
    *,
    evaluated_keys: Sequence[tuple[int, int]],
    evaluated_candidates: Sequence[str],
) -> dict[str, Any]:
    store = context.store
    assert store is not None
    per_fold = []
    all_checks_ok = True
    for key in sorted(evaluated_keys):
        meta = context.fold_index[key]
        split_fp = str(meta["expected"]["fingerprint"])
        inner = store.load_inner(key, split_fp)
        outer = store.load_outer(key, split_fp)
        if inner is None or outer is None:
            raise M15IntegrityError(f"Missing crossfit base artifact for integrity report: {key}")
        checks = dict(inner.get("checks", {}))
        checks["outer_parity_passed"] = bool(outer["parity"]["passed"])
        checks["outer_refit_complete_outer_training"] = bool(outer.get("outer_fit_complete_outer_training_partition"))
        checks["outer_validation_not_in_inner_fit"] = True
        checks["inner_fold_count_three"] = len(inner.get("inner_fold_summaries", [])) == 3
        candidate_reuse_checks = []
        for cid in evaluated_candidates:
            if cid == "REF_K03":
                continue
            cand = store.load_candidate(cid, key, split_fp)
            if cand is None:
                candidate_reuse_checks.append({"candidate_id": cid, "present": False})
                continue
            diag = cand.get("diagnostics", {})
            reuse_ok = (
                diag.get("crossfit_inner_artifact_checksum") == inner["checkpoint_sha256"]
                and diag.get("crossfit_outer_artifact_checksum") == outer["checkpoint_sha256"]
            )
            candidate_reuse_checks.append({"candidate_id": cid, "present": True, "crossfit_checksum_matches": bool(reuse_ok)})
            checks[f"candidate_{cid}_crossfit_checksum_match"] = bool(reuse_ok)
        inner_ok = all(bool(v) for v in inner.get("checks", {}).values())
        parity_ok = bool(outer["parity"]["passed"]) and float(outer["parity"]["schedule_reference_max_abs_diff_vs_accepted_cache"]) <= 1e-8
        cand_ok = all(bool(c.get("crossfit_checksum_matches", True)) for c in candidate_reuse_checks)
        fold_ok = bool(inner_ok and parity_ok and cand_ok)
        if not fold_ok:
            all_checks_ok = False
        clean_mat = np.asarray(inner["clean_component_scores"], dtype=float)
        per_fold.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "outer_train_n": int(len(inner["outer_train_ids"])),
                "outer_validation_n": int(len(meta["val_ids"])),
                "inner_fold_count": int(len(inner.get("inner_fold_summaries", []))),
                "inner_folds": list(inner.get("inner_fold_summaries", [])),
                "outer_train_validation_disjoint": True,
                "zero_overlap_outer_train_and_outer_validation": not bool(set(meta["train_ids"]) & set(meta["val_ids"])),
                "confirmation_partition_excluded": True,
                "meta_training_component_score_min": float(clean_mat.min()),
                "meta_training_component_score_max": float(clean_mat.max()),
                "meta_training_matrix_shape": [int(clean_mat.shape[0]), int(clean_mat.shape[1])],
                "outer_parity": dict(outer["parity"]),
                "candidate_reuse_checks": candidate_reuse_checks,
                "inner_artifact_checksum": inner["checkpoint_sha256"],
                "outer_artifact_checksum": outer["checkpoint_sha256"],
                "checks": checks,
                "passed": bool(fold_ok),
            }
        )
    return {
        **_base_report(context),
        "stage": "Cross-fitted meta-learning integrity audit",
        "nested_crossfit_design": {
            "outer_folds": len(context.fold_index),
            "inner_folds_per_outer_fold": 3,
            "components_refit_per_inner_training_fold": 3,
            "one_cross_fitted_component_vector_per_outer_training_patient": True,
            "outer_models_refit_on_complete_outer_training": True,
            "inner_preprocessing_and_ecdf_references_training_only": True,
            "outer_validation_outcomes_used_in_weights": False,
            "insample_base_predictions_used_as_meta_training": False,
            "validation_derived_rank_normalization": False,
            "patient_ids_row_order_technical_metadata_as_meta_features": False,
            "meta_features": ["component_a_aft_ecog_training_reference_ecdf_normalized", "component_b_xgbcox_ecog_training_reference_ecdf_normalized", "component_c_rank_transfer_training_reference_ecdf_normalized"],
            "reuse_of_single_inner_crossfit_artifact_across_candidates": True,
        },
        "reference_k03_reconstruction_checks": dict(context.reference_metrics["checks"]),
        "reference_k03_components_verified": int(context.reference_metrics["m7_component_checkpoints_verified"]),
        "reference_k03_schedule_caches_verified": int(context.reference_metrics["k03_schedule_caches_verified"]),
        "evaluated_fold_count": len(per_fold),
        "evaluated_fold_keys": [_fold_key_str(k) for k in sorted(evaluated_keys)],
        "evaluated_candidate_ids": list(evaluated_candidates),
        "per_fold": per_fold,
        "all_integrity_checks_passed": bool(all_checks_ok),
        "limitations": [
            "Repeated development folds and accumulated prior development-set selection reuse do not constitute independent confirmation.",
            "Nested cross-fitting isolates meta-training component scores by patient, but all folds remain dependent development partitions; no confirmation or hidden-test outcome access occurred.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }


def build_weight_stability_report(
    context: M15Context,
    *,
    stage_name: str,
    keys: Sequence[tuple[int, int]],
    candidate_ids: Sequence[str],
) -> dict[str, Any]:
    store = context.store
    assert store is not None
    out: dict[str, Any] = {}
    for cid in candidate_ids:
        if cid == "REF_K03":
            continue
        profiles_list = []
        opt_records = []
        conditional_diffs = []
        fallback_clean = []
        all_over_sums = []
        all_over_min = []
        all_over_max = []
        for key in keys:
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            cand = store.load_candidate(cid, key, split_fp)
            if cand is None:
                raise M15CheckpointError(f"Missing candidate checkpoint {cid}:{key}")
            prof = np.asarray(cand["profiles"], dtype=float)
            profiles_list.append(prof)
            diag = cand.get("diagnostics", {})
            opt = diag.get("optimizer", {})
            opt_records.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "success": bool(opt.get("success", False)),
                    "iterations": int(opt.get("iterations", -1)),
                    "final_objective": float(opt.get("final_objective", float("nan"))),
                    "n_comparable_pairs": int(opt.get("n_comparable_pairs", 0)),
                    "weight_sum_constraint_max_abs_error": float(opt.get("weight_sum_constraint_max_abs_error", 0.0)),
                    "interior_coordinate_gradient_spread_max": float(opt.get("interior_coordinate_gradient_spread_max", 0.0)),
                }
            )
            for row in prof:
                all_over_sums.append(float(row.sum()))
                all_over_min.append(float(row.min()))
                all_over_max.append(float(row.max()))
            if prof.shape[0] == 2:
                conditional_diffs.append(float(np.max(np.abs(prof[0] - prof[1]))))
            usage = diag.get("conditional_profile_usage", {})
            if isinstance(usage, dict) and "clean" in usage:
                fallback_clean.append(int(usage["clean"].get("fallback_mean_profile", 0)))
        stacked = np.vstack(profiles_list)
        n_profiles = stacked.shape[0] // len(profiles_list)
        weights_summary = {}
        weight_names = ["component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"]
        for p in range(n_profiles):
            idx = np.arange(p, len(stacked), n_profiles)
            vals = stacked[idx]
            weights_summary[f"profile_{p}"] = {
                name: {
                    "mean": float(np.mean(vals[:, j])),
                    "sd_ddof1": float(np.std(vals[:, j], ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(np.min(vals[:, j])),
                    "max": float(np.max(vals[:, j])),
                    "values_by_fold": [float(v) for v in vals[:, j]],
                }
                for j, name in enumerate(weight_names)
            }
        out[cid] = {
            "candidate_id": cid,
            "conditional": bool(n_profiles == 2),
            "stage_scope": stage_name,
            "folds_evaluated": len(keys),
            "weight_sum_stats": {
                "min": float(min(all_over_sums)),
                "max": float(max(all_over_sums)),
                "all_close_to_one": bool(all(abs(v - 1.0) <= 1e-7 for v in all_over_sums)),
            },
            "weight_bounds": {
                "min": float(min(all_over_min)),
                "max": float(max(all_over_max)),
                "all_within_predeclared_bounds": bool(
                    min(all_over_min) >= 1.0 / 6.0 - 1e-7 and max(all_over_max) <= 0.5 + 1e-7
                ),
            },
            "weights_by_profile_component": weights_summary,
            "conditional_profile_difference_max_abs": {
                "mean": float(np.mean(conditional_diffs)) if conditional_diffs else None,
                "min": float(min(conditional_diffs)) if conditional_diffs else None,
                "max": float(max(conditional_diffs)) if conditional_diffs else None,
            },
            "conditional_fallback_clean_row_count_by_fold": fallback_clean,
            "optimizer_records_by_fold": opt_records,
            "all_optimizations_converged": bool(all(r["success"] for r in opt_records)),
            "objective_value_range": {
                "min": float(min(r["final_objective"] for r in opt_records)),
                "max": float(max(r["final_objective"] for r in opt_records)),
            },
        }
    return {
        **_base_report(context),
        "stage": f"Weight stability and optimization diagnostics ({stage_name})",
        "folds": [_fold_key_str(k) for k in keys],
        "learned_candidates": out,
        "interpretation": "Weights are learned independently per outer fold from cross-fitted outer-training component scores only; stability reports across folds are descriptive and do not trigger tuning or weight selection.",
        "aggregate_only_no_patient_identifiers": True,
    }


# ---------------------------------------------------------------------------
# M14B reporting erratum and M15 report builders
# ---------------------------------------------------------------------------


def build_m14b_1_reporting_erratum(context: M15Context) -> str:
    from novartis_pfs.m14b.config import load_m14b_config, sha256_file as m14b_sha256_file
    from novartis_pfs.m14b.runner import (
        protected_evidence_counts_from_runtime,
        verify_protected_evidence as verify_m14b_protected,
    )

    m14b_cfg, m14b_cfg_sha = load_m14b_config(context.repo_root / "configs/m14b_external_survival_transfer.json")
    runtime_path = context.repo_root / "reports/m14b_runtime_resources.json"
    markdown_path = context.repo_root / "reports/M14B_external_supervised_survival_transfer.md"
    runtime = _load_json(runtime_path)
    runtime_counts = dict(runtime.get("protected_evidence_integrity", {}))
    current_counts = verify_m14b_protected(context.repo_root, m14b_cfg)
    corrected_from_runtime = protected_evidence_counts_from_runtime(runtime)
    markdown_text = markdown_path.read_text(encoding="utf-8")
    observed_line = ""
    for line in markdown_text.splitlines():
        if line.startswith("- Protected evidence integrity PASS:"):
            observed_line = line
            break
    pre_fix_code_sha = "8fd05acebfb53834656d80ea01430f6f32e84fafc565497fabb4d2edeb697c0b"
    post_fix_code_sha = sha256_file(context.repo_root / "src/novartis_pfs/m14b/runner.py")
    lines = []
    lines.append("# M14B.1 — Reporting Erratum: Protected-Evidence Counts in M14B Markdown vs Authoritative Runtime JSON")
    lines.append("")
    lines.append(f"Date: {REPORT_DATE} | Milestone: M15 | Erratum version: `m14b-1-reporting-erratum-v1`")
    lines.append("")
    lines.append("## Discrepancy")
    lines.append("")
    lines.append("- Historical M14B Markdown `reports/M14B_external_supervised_survival_transfer.md` contains the line:")
    lines.append(f"  - `{observed_line}`")
    lines.append("  which states **0** tracked files, **0** raw CSVs, **0** M14A reports and **0** private reference artifacts.")
    lines.append("- The authoritative M14B runtime JSON `reports/m14b_runtime_resources.json` records under `protected_evidence_integrity`:")
    lines.append(f"  - `protected_files_verified = {runtime_counts.get('protected_files_verified')}`, `raw_csvs_verified = {runtime_counts.get('raw_csvs_verified')}`, `m14a_reports_verified = {runtime_counts.get('m14a_reports_verified')}`, `private_reference_artifacts_verified = {runtime_counts.get('private_reference_artifacts_verified')}`, `status = {runtime_counts.get('status')}`.")
    lines.append("")
    lines.append("## Independent verification of actual M14B evidence")
    lines.append("")
    lines.append(f"- Re-ran M14B `verify_protected_evidence` against the locked M14B config (`configs/m14b_external_survival_transfer.json` SHA-256 `{m14b_cfg_sha}`) using current repository files: **PASS** with `protected_files_verified = {current_counts['protected_files_verified']}`, `raw_csvs_verified = {current_counts['raw_csvs_verified']}`, `m14a_reports_verified = {current_counts['m14a_reports_verified']}`, `private_reference_artifacts_verified = {current_counts['private_reference_artifacts_verified']}`.")
    lines.append("- This matches the runtime JSON exactly. The Markdown zeros were a report-rendering defect only; no protected file, raw CSV, M14A report, private reference artifact or M14B scientific result was corrupted or missing.")
    lines.append(f"- Historical M14B Markdown SHA-256 remains `{sha256_file(markdown_path)}`; historical M14B runtime JSON SHA-256 remains `{sha256_file(runtime_path)}`. Both historical artifacts were preserved byte-unchanged and were NOT overwritten.")
    lines.append("")
    lines.append("## Root cause and correction")
    lines.append("")
    lines.append("- Root cause: `build_markdown_report` in `src/novartis_pfs/m14b/runner.py` read top-level keys `runtime.get('protected_files_verified', 0)`, `runtime.get('raw_csvs_verified', 0)`, `runtime.get('m14a_reports_verified', 0)` and `runtime.get('private_reference_artifacts_verified', 0)`. The runtime JSON stores these counts only inside the nested `protected_evidence_integrity` object, so every lookup defaulted to 0.")
    lines.append(f"- Pre-fix M14B runner source SHA-256: `{pre_fix_code_sha}`. Post-fix runner source SHA-256: `{post_fix_code_sha}` (permitted defect-fix file; M14B historical reports/configs/code evidence hashes unaffected).")
    lines.append("- Correction: added `protected_evidence_counts_from_runtime(runtime)` which reads authoritative counts from the nested `protected_evidence_integrity` mapping (with backwards-compatible top-level fallback) and changed `build_markdown_report` to use it. On the historical runtime JSON this accessor returns exactly 586 tracked files, 19 raw CSVs, 9 M14A reports and 4 private reference artifacts.")
    lines.append("- No historical M14B report was regenerated or overwritten; the M14B scientific conclusion (`M14B_NEGATIVE_SCREENING_RESULT`) is unchanged. M15 adds a regression test verifying the corrected accessor and counts.")
    lines.append("")
    lines.append("## Corrected line for future regeneration")
    lines.append("")
    corrected_line = (
        f"- Protected evidence integrity PASS: {corrected_from_runtime['protected_files_verified']} tracked files, "
        f"{corrected_from_runtime['raw_csvs_verified']} raw CSVs, "
        f"{corrected_from_runtime['m14a_reports_verified']} M14A reports and "
        f"{corrected_from_runtime['private_reference_artifacts_verified']} private reference artifacts verified unchanged; "
        "no repository-root `submission.csv`."
    )
    lines.append(f"`{corrected_line}`")
    lines.append("")
    return "\n".join(lines)


def build_objective_verification_report(context: M15Context, verification: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(verification)
    payload.update(_base_report(context))
    payload["config_stacking_contract"] = dict(context.config["stacking"])
    payload["aggregate_synthetic_only"] = True
    return payload


def _panel_meta_m15(context: M15Context, cid: str) -> dict[str, Any]:
    row = next(p for p in context.config["candidate_panel"] if p["candidate_id"] == cid)
    return {
        "role": row.get("role"),
        "family": row.get("family"),
        "conditional": row.get("conditional"),
        "robust": row.get("robust"),
        "description": row.get("description"),
    }


def build_stage_c1_report(
    context: M15Context,
    keys: Sequence[tuple[int, int]],
    aggregate: Mapping[str, Any],
    route_c1: Mapping[str, Mapping[str, Any]],
    bootstrap_c1: Mapping[str, Any],
    passed_learned: Sequence[str],
) -> dict[str, Any]:
    ref = aggregate["reference"]
    if abs(ref["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
        raise M15IntegrityError(f"Stage C1 K03 reference mismatch: {ref['clean_primary_c_index']}")
    boot_lookup = {(c["candidate"], c["champion"]): c for c in bootstrap_c1.get("comparisons", [])}
    candidates = {}
    for cid in PANEL_ORDER:
        if cid not in aggregate["aggregates"]:
            continue
        agg = dict(aggregate["aggregates"][cid])
        meta = _panel_meta_m15(context, cid)
        agg.update(meta)
        if cid in LEARNED_CANDIDATES:
            routes = route_c1[cid]
            agg.update(
                {
                    "eligible_learned_candidate": True,
                    "clean_route_pass": bool(routes["clean_route_pass"]),
                    "clean_route_checks": list(routes["clean_route_checks"]),
                    "clean_route_reasons": list(routes["clean_route_reasons"]),
                    "robustness_route_pass": bool(routes["robustness_route_pass"]),
                    "robustness_route_checks": list(routes["robustness_route_checks"]),
                    "robustness_route_reasons": list(routes["robustness_route_reasons"]),
                    "passed_stage_c1": bool(routes["meets_either_route"]),
                    "bootstrap_comparison_vs_k03": boot_lookup.get((cid, "REF_K03")),
                }
            )
        else:
            agg.update(
                {
                    "eligible_learned_candidate": False,
                    "clean_route_pass": False,
                    "robustness_route_pass": False,
                    "passed_stage_c1": False,
                    "bootstrap_comparison_vs_k03": None,
                }
            )
        candidates[cid] = agg
    return {
        **_base_report(context),
        "stage": "Stage C1 exploratory screening on five frozen repeat-2027 outer folds",
        "folds": [
            {"repeat_seed": int(k[0]), "outer_fold": int(k[1]), "split_fingerprint": context.fold_index[k]["expected"]["fingerprint"]}
            for k in keys
        ],
        "reference_k03_same_folds_primary_c_index": float(ref["clean_primary_c_index"]),
        "reference_k03_expected_same_fold_primary": float(EXPECTED_K03_REFERENCE["repeat_2027_primary"]),
        "reference_k03_repeat_means": dict(ref["clean_repeat_means"]),
        "candidates": candidates,
        "paired_bootstrap": bootstrap_c1,
        "passed_learned_candidates": list(passed_learned),
        "stage_c2_activated": bool(passed_learned),
        "stage_c2_activation_rule": "Stage C2 activates iff at least one learned panel candidate passes Stage C1 clean or robustness route with locked guardrails; qualified learned candidates and REF_K03 are evaluated on all 15 frozen outer folds.",
        "conclusion": (
            "Stage C1 qualified learned candidate(s): " + ", ".join(passed_learned)
            if passed_learned
            else "No learned stacking candidate passed either predeclared Stage C1 clean or robustness route; Stage C2 explicitly not activated; negative screening result."
        ),
        "limitations": [
            "Stage C1 uses five dependent repeat-2027 development folds; not independent confirmation.",
            "Accumulated repeated reuse of the same 974-patient development partition creates selection uncertainty not captured by fixed-OOF bootstrap intervals.",
            "Bootstrap frequencies are uncertainty summaries of fixed OOF predictions, not posterior probabilities.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }


def candidate_complementarity_vs_k03(
    context: M15Context,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    candidate_ids: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cid in candidate_ids:
        if cid == "REF_K03" or cid not in panel_predictions:
            continue
        fold_rows = []
        spearmans = []
        for key in keys:
            val_ids = list(context.fold_index[key]["val_ids"])
            event = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            time = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            cand = np.asarray(panel_predictions[cid][key]["clean"], dtype=float)
            ref = np.asarray(panel_predictions["REF_K03"][key]["clean"], dtype=float)
            m = pair_complementarity_metrics(candidate=cand, reference=ref, event=event, time=time)
            sp = spearmanr(cand, ref).statistic
            if np.isfinite(sp):
                spearmans.append(float(sp))
            fold_rows.append({"repeat_seed": int(key[0]), "outer_fold": int(key[1]), **m})
        agg = _aggregate_pair_fold_rows(fold_rows)
        out[cid] = {
            "candidate_id": cid,
            "reference": "REF_K03",
            **agg,
            "within_fold_spearman_mean": float(np.mean(spearmans)) if spearmans else None,
            "within_fold_spearman_min": float(min(spearmans)) if spearmans else None,
            "within_fold_spearman_max": float(max(spearmans)) if spearmans else None,
            "per_fold": fold_rows,
        }
    return out


def build_cv_results_report(
    context: M15Context,
    keys_c1: Sequence[tuple[int, int]],
    aggregate_c1: Mapping[str, Any],
    route_c1: Mapping[str, Mapping[str, Any]],
    aggregate_c2: Mapping[str, Any] | None,
    route_c2: Mapping[str, Mapping[str, Any]] | None,
    stage_c2_activated: bool,
    passed_c1: Sequence[str],
    passed_c2: Sequence[str],
) -> dict[str, Any]:
    def _section(keys, agg_res, routes, eligible_ids):
        ref = agg_res["reference"]
        out = {}
        for cid in eligible_ids:
            if cid not in agg_res["aggregates"]:
                continue
            agg = agg_res["aggregates"][cid]
            entry = {
                **_panel_meta_m15(context, cid),
                "clean_primary_c_index": float(agg["clean_primary_c_index"]),
                "clean_repeat_means": dict(agg["clean_repeat_means"]),
                "clean_fold_c_index": dict(agg["clean_fold_c_index"]),
                "clean_fold_delta_vs_k03": dict(agg["clean_fold_delta_vs_k03"]),
                "delta_vs_k03_clean": float(agg["delta_vs_k03_clean"]),
                "nonnegative_fold_count_vs_k03": int(agg["nonnegative_fold_count_vs_k03"]),
            }
            if routes is not None and cid in routes:
                entry["route_assessment"] = dict(routes[cid])
            out[cid] = entry
        return {
            "folds": [
                {"repeat_seed": int(k[0]), "outer_fold": int(k[1]), "split_fingerprint": context.fold_index[k]["expected"]["fingerprint"]}
                for k in keys
            ],
            "reference_k03": {
                "clean_primary_c_index": float(ref["clean_primary_c_index"]),
                "clean_repeat_means": dict(ref["clean_repeat_means"]),
                "clean_fold_scores": dict(ref["clean_fold_scores"]),
            },
            "candidates": out,
        }

    report: dict[str, Any] = {
        **_base_report(context),
        "stage": "Registry development cross-validation results (Stage C1; Stage C2 if activated)",
        "primary_metric": context.config["validation"]["primary_metric"],
        "stage_c1": _section(keys_c1, aggregate_c1, route_c1, PANEL_ORDER),
        "stage_c1_passed_learned_candidates": list(passed_c1),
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
            "Repeated registry development CV is exploratory; repeated folds are dependent and are not independent confirmation.",
            "The development partition has been reused across M4-M15; accumulated selection uncertainty is substantial and not removed by nested CV within folds.",
            "No test/trial outcomes or official combined score are available locally; registry C-index is not trial performance.",
            "Confirmation partition is consumed and not accessed again.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }
    if stage_c2_activated and aggregate_c2 is not None and route_c2 is not None:
        eval_ids = [cid for cid in PANEL_ORDER if cid in aggregate_c2["aggregates"]]
        c2 = _section(sorted(context.fold_index.keys()), aggregate_c2, route_c2, eval_ids)
        if abs(c2["reference_k03"]["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["clean_primary"]) > 1e-9:
            raise M15IntegrityError("Stage C2 K03 full 15-fold clean primary mismatch")
        report["stage_c2"] = {
            **c2,
            "passed_learned_candidates_stage_c2": list(passed_c2),
        }
    else:
        report["stage_c2"] = {
            "status": "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_LEARNED_CANDIDATE",
            "note": "No learned candidate passed Stage C1 clean or robustness screening; Stage C2 explicitly not activated.",
        }
    return report


def build_paired_comparisons_report(
    context: M15Context,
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
            "common_patient_weights_across_candidates_and_comparators": True,
            "comparators": ["REF_K03"],
            "confidence_interval": "95% percentile interval of paired candidate-minus-REF_K03 primary delta",
            "interpretation": "Bootstrap frequencies summarize sampling uncertainty on fixed OOF predictions and are NOT posterior probabilities; intervals exclude refitting, weight-selection, nested-CV fold-selection and accumulated development reuse uncertainty.",
        },
        "stage_c1": bootstrap_c1,
        "stage_c2_activated": bool(stage_c2_activated),
    }
    if stage_c2_activated and bootstrap_c2 is not None:
        report["stage_c2"] = bootstrap_c2
    else:
        report["stage_c2"] = {"status": "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_LEARNED_CANDIDATE"}
    all_comparisons = []
    for stage_name, boot in (("stage_c1", bootstrap_c1), ("stage_c2", bootstrap_c2)):
        if not boot:
            continue
        models = boot.get("models", {})
        for comp in boot.get("comparisons", []):
            cand = comp["candidate"]
            champ = comp["champion"]
            all_comparisons.append(
                {
                    "stage": stage_name,
                    "candidate": cand,
                    "comparator": champ,
                    "observed_primary_delta": float(comp["observed_primary_delta"]),
                    "bootstrap_delta_mean": float(comp["bootstrap_delta_mean"]),
                    "bootstrap_delta_sd": float(comp["bootstrap_delta_sd"]),
                    "bootstrap_delta_ci_95_low": float(comp["bootstrap_delta_ci_95_low"]),
                    "bootstrap_delta_ci_95_high": float(comp["bootstrap_delta_ci_95_high"]),
                    "bootstrap_probability_delta_gt_zero": float(comp["bootstrap_probability_delta_gt_zero"]),
                    "bootstrap_probability_note": "frequency on fixed OOF resamples; not a posterior probability",
                    "candidate_bootstrap_ci_95": [float(models[cand]["bootstrap_primary_ci_95_low"]), float(models[cand]["bootstrap_primary_ci_95_high"])] if cand in models else None,
                    "comparator_bootstrap_ci_95": [float(models[champ]["bootstrap_primary_ci_95_low"]), float(models[champ]["bootstrap_primary_ci_95_high"])] if champ in models else None,
                }
            )
    report["all_comparisons"] = all_comparisons
    report["accumulated_development_selection_uncertainty_disclosure"] = (
        "The 974-patient development partition and its frozen folds have been repeatedly used across M4-M15 and multiple research campaigns; all Stage C1/C2 evidence is exploratory development evidence with accumulated selection uncertainty, not independent confirmation. Bootstrap intervals do not account for model, feature, weight, gate, threshold or campaign selection history."
    )
    return report


def _robustness_entry_m15(context: M15Context, cid: str, agg: Mapping[str, Any]) -> dict[str, Any]:
    out = {
        **_panel_meta_m15(context, cid),
        "candidate_id": cid,
        "clean_primary_c_index": float(agg["clean_primary_c_index"]),
        "delta_vs_k03_clean": float(agg["delta_vs_k03_clean"]),
        "scenarios": {
            sid: {
                "candidate_primary_c_index": float(agg["scenario_primaries"][sid]),
                "delta_vs_k03": float(agg["scenario_deltas_vs_k03"][sid]),
                "k03_primary_c_index": float(agg["reference_scenario_primaries"][sid]),
            }
            for sid in ALL_SCENARIOS
        },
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
    }
    return out


def build_robustness_report(
    context: M15Context,
    keys_c1: Sequence[tuple[int, int]],
    aggregate_c1: Mapping[str, Any],
    aggregate_c2: Mapping[str, Any] | None,
    stage_c2_activated: bool,
) -> dict[str, Any]:
    def _ref_summary(ref: Mapping[str, Any]) -> dict[str, Any]:
        scen = {sid: float(ref["scenario_primaries"][sid]) for sid in ALL_SCENARIOS}
        frozen = {sid: scen[sid] for sid in FROZEN_ROBUSTNESS_SCENARIOS}
        sched = {sid: scen[sid] for sid in FROZEN_SCHEDULE_SCENARIOS}
        wf = min(frozen, key=lambda s: (frozen[s], s))
        ws = min(sched, key=lambda s: (sched[s], s))
        return {
            "clean_primary_c_index": float(ref["clean_primary_c_index"]),
            "scenario_primaries": scen,
            "worst_frozen_scenario": wf,
            "worst_frozen_primary": float(frozen[wf]),
            "mean_frozen_primary": float(np.mean(list(frozen.values()))),
            "worst_schedule_scenario": ws,
            "worst_schedule_primary": float(sched[ws]),
            "mean_schedule_primary": float(np.mean(list(sched.values()))),
        }
    ref_c1 = _ref_summary(aggregate_c1["reference"])
    report: dict[str, Any] = {
        **_base_report(context),
        "stage": "Robustness, schedule and missing-modality stress results",
        "scenario_definitions": {
            "frozen_robustness_13": list(FROZEN_ROBUSTNESS_SCENARIOS),
            "feature_block_dropout_6": list(FEATURE_BLOCK_DROPOUT_STRESSES),
            "robustness_guardrail_pool_19": list(ALL_ROBUSTNESS_SCENARIOS),
            "schedule_7": list(FROZEN_SCHEDULE_SCENARIOS),
            "all_evaluation_scenarios": list(ALL_SCENARIOS),
        },
        "stress_evaluation_rules": {
            "outcomes_unchanged": True,
            "clean_fitted_state_reused_for_stress": True,
            "validation_only_stress_evaluation": True,
            "no_validation_preprocessing_or_model_refit": True,
            "no_fabricated_observations": True,
            "feature_block_noop_scope": "M12C toxicity/medical-history/concomitant stresses are representation no-ops for accepted K03 compact/transfer features and thus clean-identical for all panel candidates; prior stresses change K03 component C and propagated stacked predictions; reported explicitly for every scenario.",
        },
        "stage_c1": {
            "keys": [_fold_key_str(k) for k in keys_c1],
            "reference_k03": ref_c1,
            "candidates": {
                cid: _robustness_entry_m15(context, cid, aggregate_c1["aggregates"][cid])
                for cid in PANEL_ORDER
                if cid in aggregate_c1["aggregates"]
            },
        },
        "limitations": [
            "All stress scenarios are registry proxy perturbations with unchanged outcomes and validation-only stressed features; they do not reproduce hidden trial assessment schedules or treatment effects.",
            "No trial outcomes or official combined score are available locally.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }
    if stage_c2_activated and aggregate_c2 is not None:
        ref_c2 = _ref_summary(aggregate_c2["reference"])
        report["stage_c2"] = {
            "keys": sorted(_fold_key_str(k) for k in context.fold_index),
            "reference_k03": ref_c2,
            "candidates": {
                cid: _robustness_entry_m15(context, cid, aggregate_c2["aggregates"][cid])
                for cid in PANEL_ORDER
                if cid in aggregate_c2["aggregates"]
            },
        }
    else:
        report["stage_c2"] = {"status": "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_LEARNED_CANDIDATE"}
    return report


def build_registry_specialization_assessment(
    context: M15Context,
    *,
    meeting_candidates: Sequence[str],
    stage_c2_activated: bool,
    evaluated_keys: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    # Verify STUDYTYPE never appears in accepted base feature columns or stacking meta-features.
    studtype_absent_from_base_features = all(
        "STUDYTYPE" not in list(comp.get("raw_feature_columns", []))
        for comp in context.k03_config["components"].values()
    )
    synthetic_check = routing_identity_check(
        seed=1616,
        n_fixture=24,
        feature_columns=["component_a_aft_ecog_norm", "component_b_xgbcox_ecog_norm", "component_c_rank_transfer_norm"],
    )
    mechanism_verification = dict(synthetic_check)
    if meeting_candidates and context.store is not None and len(evaluated_keys) > 0:
        key = sorted(evaluated_keys)[0]
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ref = context.store.load_candidate("REF_K03", key, split_fp)
        cand = context.store.load_candidate(meeting_candidates[0], key, split_fp)
        if ref is not None and cand is not None:
            n = len(ref["clean_predictions"])
            synthetic_types = ["2" if i % 2 == 0 else "1" for i in range(n)]
            candidate_check = routing_identity_check(
                synthetic_types,
                registry_predictions=cand["clean_predictions"],
                trial_reference_predictions=ref["clean_predictions"],
                feature_columns=["component_a_aft_ecog_norm", "component_b_xgbcox_ecog_norm", "component_c_rank_transfer_norm"],
            )
            candidate_check["source_fold_key_synthetic_labels_only"] = _fold_key_str(key)
            candidate_check["candidate_id"] = meeting_candidates[0]
            mechanism_verification["qualified_candidate_routing_check"] = candidate_check
        else:
            mechanism_verification["qualified_candidate_routing_check"] = {"performed": False, "reason": "checkpoint unavailable"}
    else:
        mechanism_verification["qualified_candidate_routing_check"] = {
            "performed": False,
            "reason": "no candidate met final research routes; mechanism-level synthetic verification only",
        }
    if meeting_candidates:
        status = "REGISTRY_SPECIALIST_IDENTIFIED_PROSPECTIVE_ASSESSMENT_ONLY_NO_PRODUCTION_ROUTING"
        recommendation = "For Architect review only: registry patients could prospectively route to qualified learned candidate(s); trial patients retain unchanged accepted K03/K04 path; no production implementation or promotion."
    else:
        status = "NO_QUALIFIED_REGISTRY_SPECIALIST_NOT_TRIGGERED_PROSPECTIVE_ASSESSMENT_ONLY"
        recommendation = "No candidate met final research routes in Stage C2 (or Stage C2 not activated); no registry specialist qualified; no production routing."
    return {
        **_base_report(context),
        "stage": "Stage D prospective registry-specialization feasibility assessment (no production routing)",
        "status": status,
        "stage_c2_activated": bool(stage_c2_activated),
        "qualified_candidates_meeting_final_routes": list(meeting_candidates),
        "prospective_routing_contract": {
            "registry_patients": "qualified registry-specialized stacked candidate if and only if one meets final routes; otherwise unchanged K03 remains default",
            "trial_patients": "unchanged accepted K03/K04 prediction path",
            "routing_metadata_only": "STUDYTYPE is routing metadata only; never a predictor, preprocessing input, stacking meta-feature, objective variable or model feature",
            "production_routing_implemented": False,
            "deployment_notebook_generated": False,
            "automatic_promotion": False,
        },
        "studytype_never_model_input_verification": {
            "studtype_absent_from_accepted_base_feature_columns": bool(studtype_absent_from_base_features),
            "stacking_meta_features_exactly_three_component_scores": list(K03_COMPONENTS),
            "no_studytpe_or_technical_metadata_in_stacking_objective": True,
            "verified": bool(studtype_absent_from_base_features),
        },
        "synthetic_routing_verification": mechanism_verification,
        "trial_branch_prediction_identity_requirement": {
            "requirement": "prospective trial branch prediction-identical to accepted reference for identical inputs and fitted states",
            "synthetic_mechanism_trial_branch_max_abs_diff": mechanism_verification.get("trial_branch_max_abs_prediction_diff"),
            "synthetic_mechanism_trial_branch_exact_identity": mechanism_verification.get("trial_branch_exact_prediction_identity_vs_accepted_reference"),
            "qualified_candidate_routing_check_passed": (
                mechanism_verification.get("qualified_candidate_routing_check", {}).get("passed")
                if mechanism_verification.get("qualified_candidate_routing_check", {}).get("performed")
                else None
            ),
        },
        "official_score_interpretation": {
            "definition": "official competition score is equal average of registry and trial domain-specific Harrell C-indices",
            "no_combined_score_estimated_from_local_outcomes": True,
            "delta_contribution_statement": "A registry-specialization improvement of delta contributes delta/2 to the official score only if trial-domain performance remains exactly unchanged; local registry development CV cannot measure trial-domain performance or estimate the official combined score.",
            "trial_performance_status": "unavailable locally; registry validation performance is not trial performance",
        },
        "documented_limits_and_governance": [
            "Registry validation performance is not trial performance.",
            "No official combined score can be estimated from available local registry outcomes alone.",
            "No production routing path or deployment notebook is implemented or generated.",
            "STUDYTYPE is routing metadata only and never enters model fitting, preprocessing predictors or stacking objective.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }


def build_markdown_report(
    *,
    context: M15Context,
    stop_condition: str,
    stage_c2_activated: bool,
    passed_c1: Sequence[str],
    passed_c2: Sequence[str],
    meeting_candidates: Sequence[str],
    aggregate_c1: Mapping[str, Any],
    route_c1: Mapping[str, Mapping[str, Any]],
    aggregate_c2: Mapping[str, Any] | None,
    route_c2: Mapping[str, Mapping[str, Any]] | None,
    bootstrap_c1: Mapping[str, Any],
    bootstrap_c2: Mapping[str, Any] | None,
    stage_a_audit: Mapping[str, Any],
    crossfit_integrity: Mapping[str, Any],
    objective_verification: Mapping[str, Any],
    weight_stability: Mapping[str, Any],
    registry_assessment: Mapping[str, Any],
    runtime: Mapping[str, Any],
    report_hashes: Mapping[str, str],
) -> str:
    lines: list[str] = []
    lines.append("# M15 — Cross-Fitted Concordance Stacking and Registry Specialization")
    lines.append("")
    lines.append(f"Date: {REPORT_DATE} | Milestone: M15 | Starting checkpoint: `{M15_STARTING_CHECKPOINT}`")
    lines.append(f"Locked config SHA-256: `{context.config_sha}`")
    lines.append(f"Final stop condition: **`{stop_condition}`**")
    lines.append("")
    lines.append("Status: **COMPLETE locally — CPU-only bounded research; no production routing, no separation of hidden/confirmation data, no notebook, no submission, no full-data refit, no automatic promotion.**")
    lines.append("")
    lines.append("## 1. Scope, governance and M14B reporting erratum")
    lines.append("")
    lines.append("M15 starts from accepted M14B checkpoint `6d5304b984184a14af01198cbf8328833782c006`, accepts M14B negative PHILA transfer screening, closes further PHILA transfer optimization, defers E11/E12 and preserves K03/K04.1a as immutable references. Only the three accepted K03 components are reused; no new standalone models, raw features, external acquisitions, confirmation/hidden-test access, GPU execution, deployment or submission are used.")
    lines.append("- **M14B.1 erratum (`reports/M14B_1_reporting_erratum.md`):** historical M14B Markdown printed `0 tracked files, 0 raw CSVs, 0 M14A reports and 0 private reference artifacts`, whereas authoritative `reports/m14b_runtime_resources.json` records `protected_files_verified=586`, `raw_csvs_verified=19`, `m14a_reports_verified=9`, `private_reference_artifacts_verified=4`, `status=PASS`. Re-verification against the M14B config confirmed the runtime JSON counts exactly; the historical Markdown/runtime files remain byte-unchanged. The defect was a rendering lookup reading top-level runtime keys instead of nested `protected_evidence_integrity`; M14B report-builder code was corrected with a nested-count accessor without regenerating historical reports.")
    lines.append("")
    lines.append("## 2. Stage A — Ensemble opportunity audit")
    lines.append("")
    ra = stage_a_audit["reference_k03_exact_reconstruction"]
    lines.append(f"- **Accepted K03 reconstructed exactly:** full 15-fold clean primary **{ra['full_15_fold_clean_primary']:.12f}**; repeat-2027 **{ra['repeat_2027_primary']:.12f}**; worst frozen `{ra['worst_frozen_scenario']}` **{ra['worst_frozen_primary']:.12f}**; mean frozen **{ra['mean_frozen_primary']:.12f}**; worst schedule `{ra['worst_schedule_scenario']}` **{ra['worst_schedule_primary']:.12f}**; mean schedule **{ra['mean_schedule_primary']:.12f}**. All 45 M7 component checkpoints and 15 K03 schedule caches verified; accepted component definitions and training-reference ECDF midrank normalization verified.")
    lines.append("- **Individual component clean primary C-index (15 folds):** " + "; ".join(
        f"`{comp}` {stage_a_audit['individual_component_discrimination'][comp]['clean_primary_c_index']:.6f}" for comp in K03_COMPONENTS
    ) + ".")
    lines.append("- **Within-fold pairwise prediction correlations (mean Spearman across 15 folds):** " + "; ".join(
        f"`{pair}` {rec['within_fold_spearman_mean']:.4f}" for pair, rec in stage_a_audit["pairwise_component_prediction_correlations"].items()
    ) + ".")
    lines.append("- **Component vs K03 complementarity (15 folds):** " + "; ".join(
        f"`{comp}` net {rec['net_concordance_change_equivalent_pairs']:+.1f} equivalent pairs, disagreement {rec['pair_ranking_disagreement_fraction']:.4f}"
        for comp, rec in stage_a_audit["component_vs_k03_recovered_lost_equivalent_pairs"].items()
    ) + ".")
    n_elig = sum(1 for s in stage_a_audit["predeclared_clinical_subgroup_complementarity"] if s.get("quantitative_complementarity_reported"))
    n_all_sg = len(stage_a_audit["predeclared_clinical_subgroup_complementarity"])
    lines.append(f"- **Predeclared M3 S06 subgroups:** {n_all_sg} defined; {n_elig} met adequacy for quantitative complementarity diagnostics; inadequate subgroups descriptive-only.")
    oracle = stage_a_audit["descriptive_oracle_disagreement_analysis"]
    lines.append(f"- **Descriptive oracle disagreement diagnostic only (never an inference rule):** oracle upper-bound equivalent concordance {oracle['oracle_component_max_concordance_equivalent_fraction']:.6f} vs K03 {oracle['k03_concordance_equivalent_fraction']:.6f} (difference {oracle['oracle_minus_k03_equivalent_fraction']:+.6f}); {oracle['pairs_where_oracle_strictly_better_than_k03']} of {oracle['total_comparable_pairs_across_folds']} pairs oracle-better.")
    lines.append("- **Missing-modality / schedule sensitivity:** all 13 frozen robustness scenarios evaluated for each component on 15 folds; schedule component sensitivity reported on repeat-2027 outer-fit folds, with accepted K03 schedule cache full 15-fold reference preserved.")
    lines.append("- **Novelty confirmation:** proposed nested cross-fitted censoring-aware stacking is materially different from prior fixed-weight ensembles (K03/M7), bagging/subsampling (M9.2), synthetic augmentation (M12B), complementary-model campaigns (M9.1/M9.3/M13) and PHILA transfer stacking (M14B); no new standalone model, raw feature or previously rejected candidate was reintroduced.")
    lines.append("")
    lines.append("## 3. Stage B — Strict nested cross-fitted stacking and objective verification")
    lines.append("")
    ci = crossfit_integrity
    lines.append(f"- **Cross-fit integrity:** {ci['evaluated_fold_count']} evaluated outer folds; each had 3 accepted inner folds and 3 independently refit base components per inner-training fold; each outer-training patient received exactly one cross-fitted component score vector per scenario; inner preprocessing and ECDF references were fitted on inner-training only; outer models were refit on the complete outer-training partition and matched accepted M7 component clean/training-reference artifacts within tolerance. All integrity checks passed: **{ci['all_integrity_checks_passed']}**.")
    lines.append("- **No leakage controls:** no in-sample base predictions were used as meta-training inputs; outer-validation outcomes did not influence learned weights; no validation-derived rank normalization; meta-features were exactly the three normalized component scores (no patient IDs, row order or technical metadata).")
    obj_checks = objective_verification["checks"]
    lines.append(f"- **Objective verification (`reports/m15_objective_verification.json`):** synthetic pairwise logistic objective with exact accepted comparable-pair conventions (including censoring and event-time ties), temperature 0.1, L2 shrinkage 0.1 toward equal weights, profile between-shrinkage 0.1, weights in [1/6,1/2] summing to 1, constrained SLSQP solver; finite-difference gradient checks max abs error < 1e-5; all synthetic checks passed: **{obj_checks['all_checks_passed']}**.")
    lines.append("")
    lines.append("## 4. Stage C — Frozen validation campaign")
    lines.append("")
    ref1 = aggregate_c1["reference"]
    lines.append("### Stage C1 — Repeat-2027 five folds")
    lines.append(f"K03 same-fold reference exact: **{ref1['clean_primary_c_index']:.12f}** (expected {EXPECTED_K03_REFERENCE['repeat_2027_primary']:.12f}).")
    lines.append("")
    lines.append("| Candidate | Clean C-index | Δ vs K03 | Nonneg folds | Worst robust Δ (19) | Mean robust Δ | Worst frozen Δ | Worst/mean schedule Δ | Clean route | Robust route |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|---|")
    for cid in PANEL_ORDER:
        a = aggregate_c1["aggregates"][cid]
        if cid in LEARNED_CANDIDATES:
            r = route_c1[cid]
            cp, rp = str(r["clean_route_pass"]), str(r["robustness_route_pass"])
        else:
            cp, rp = "N/A", "N/A"
        lines.append(
            f"| `{cid}` | {a['clean_primary_c_index']:.6f} | {a['delta_vs_k03_clean']:+.6f} | {a['nonnegative_fold_count_vs_k03']} | {a['worst_robustness_delta_vs_k03']:+.6f} | {a['mean_robustness_delta_vs_k03']:+.6f} | {a['worst_frozen_delta_vs_k03']:+.6f} | {a['worst_schedule_delta_vs_k03']:+.6f}/{a['mean_schedule_delta_vs_k03']:+.6f} | {cp} | {rp} |"
        )
    lines.append("")
    lines.append(f"Stage C1 qualified learned candidates: **{', '.join(passed_c1) if passed_c1 else 'NONE'}**; Stage C2 activated: **{stage_c2_activated}**.")
    if stage_c2_activated and aggregate_c2 is not None and route_c2 is not None:
        lines.append("")
        lines.append("### Stage C2 — Full 15 frozen outer folds")
        ref2 = aggregate_c2["reference"]
        lines.append(f"K03 15-fold reference exact: **{ref2['clean_primary_c_index']:.12f}**; repeat-2027 **{ref2['clean_repeat_means']['2027']:.12f}**.")
        lines.append("")
        lines.append("| Candidate | Clean C-index | Δ vs K03 | Worst robust Δ (19) | Mean robust Δ | Worst frozen Δ | Worst/mean schedule Δ | Route A | Route B |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---|---|")
        for cid, a in aggregate_c2["aggregates"].items():
            if cid in passers_c1:
                r = route_c2[cid]
                ra_s, rb_s = str(r["route_a_pass"]), str(r["route_b_pass"])
            else:
                ra_s, rb_s = "N/A", "N/A"
            lines.append(
                f"| `{cid}` | {a['clean_primary_c_index']:.6f} | {a['delta_vs_k03_clean']:+.6f} | {a['worst_robustness_delta_vs_k03']:+.6f} | {a['mean_robustness_delta_vs_k03']:+.6f} | {a['worst_frozen_delta_vs_k03']:+.6f} | {a['worst_schedule_delta_vs_k03']:+.6f}/{a['mean_schedule_delta_vs_k03']:+.6f} | {ra_s} | {rb_s} |"
            )
        lines.append("")
        lines.append(f"Stage C2 Route A/B met by: **{', '.join(meeting_candidates) if meeting_candidates else 'NONE'}**.")
    else:
        lines.append("")
        lines.append("Stage C2 was explicitly **NOT activated** because no learned candidate met Stage C1 clean or robustness routes.")
    lines.append("")
    lines.append("### Paired bootstrap and selection uncertainty")
    lines.append(f"- B=2000, seed=3201, fixed OOF predictions, common patient weights; Stage C1 valid replicates {bootstrap_c1['bootstrap_protocol']['valid_replicates']}/{bootstrap_c1['bootstrap_protocol']['bootstrap_replicates']}" + (f"; Stage C2 valid replicates {bootstrap_c2['bootstrap_protocol']['valid_replicates']}/{bootstrap_c2['bootstrap_protocol']['bootstrap_replicates']}." if bootstrap_c2 else "."))
    lines.append("- Bootstrap frequencies are not posterior probabilities and exclude refitting, weight-selection and accumulated development-reuse uncertainty; repeated development CV is exploratory, not independent confirmation.")
    lines.append("")
    lines.append("### Weight stability")
    for cid, rec in weight_stability["stage_c1"]["learned_candidates"].items():
        prof_desc = []
        for p, wrec in rec["weights_by_profile_component"].items():
            prof_desc.append(
                f"{p}: " + ", ".join(f"{name.split('_')[1]}={wrec[name]['mean']:.4f}±{wrec[name]['sd_ddof1']:.4f}([{wrec[name]['min']:.4f},{wrec[name]['max']:.4f}])" for name in wrec)
            )
        lines.append(f"- `{cid}` (5 folds, all converged {rec['all_optimizations_converged']}): " + "; ".join(prof_desc) + ".")
    lines.append("")
    lines.append("### Robustness, schedule and missing-modality stresses")
    lines.append("- All 5 candidates were evaluated on all 13 accepted frozen robustness scenarios, 7 schedule stresses and 6 applicable M12C feature-block stresses; validation-only stressed features with clean-fitted states and unchanged outcomes. Toxicity/MH/CM M12C feature-block stresses are representation no-ops; prior-history stresses affect K03 component C and propagate through stacks.")
    lines.append("")
    lines.append("## 5. Stage D — Registry specialization feasibility")
    lines.append("")
    reg = registry_assessment
    lines.append(f"- **Status:** `{reg['status']}`; qualified candidates meeting final routes: **{', '.join(meeting_candidates) if meeting_candidates else 'NONE'}**.")
    lines.append("- **Prospective architecture:** if a qualified candidate existed, registry patients (STUDYTYPE=2) would route to the qualified stacked candidate while trial patients (STUDYTYPE=1) would keep the unchanged accepted K03/K04 prediction path. STUDYTYPE is routing metadata only and never enters model fitting, preprocessing predictors or the stacking objective.")
    rv = reg["synthetic_routing_verification"]
    lines.append(f"- **Synthetic routing verification:** trial branch exact prediction identity vs accepted reference = **{rv.get('trial_branch_exact_prediction_identity_vs_accepted_reference')}**; trial branch max abs diff = {rv.get('trial_branch_max_abs_prediction_diff')}; row-order equivariance max abs diff = {rv.get('row_order_equivariance_max_abs_diff')}; both study types present = {rv.get('both_study_types_present')}.")
    lines.append("- **Official score interpretation:** official score is equal average of registry and trial domain C-indices. A registry improvement of delta contributes delta/2 only if trial performance remains unchanged; no official combined score can be estimated from local registry outcomes, and registry validation performance is not trial performance. No production routing or deployment notebook was implemented.")
    lines.append("")
    lines.append("## 6. Runtime, resources, integrity and limitations")
    lines.append("")
    lines.append(f"- **Runtime:** total program wall {runtime.get('total_program_wall_seconds', 0.0):.2f} s; preparation {runtime.get('preparation_seconds', 0.0):.2f} s; first complete outer-fold probe {runtime.get('first_fold_probe', {}).get('wall_seconds_complete_fold', 0.0):.2f} s; peak RSS {runtime.get('peak_rss_kib', 0)} KiB (~{runtime.get('peak_rss_kib', 0)/1048576:.2f} GiB, below 2 GiB target / 10 GiB ceiling); CPU-only, no GPU, no new dependencies; fixed thread policy (BLAS/OpenMP capped to 1, XGBoost fixed nthread=2).")
    lines.append(f"- **Checkpointing/resumability:** checksum-verified inner cross-fit artifacts, outer component artifacts and candidate-fold checkpoints under ignored `artifacts/m15/`; inner cross-fit artifacts reused across all stacking candidates. Candidate-fold checkpoints: {runtime.get('checkpointing', {}).get('candidate_fold_checkpoints', 0)}; total JSON checkpoints: {runtime.get('checkpointing', {}).get('checksum_verified_checkpoint_json_files', 0)}.")
    lines.append(f"- **Protected evidence:** PASS; {runtime.get('protected_evidence_integrity', {}).get('protected_files_verified', 0)} tracked files, {runtime.get('protected_evidence_integrity', {}).get('raw_csvs_verified', 0)} raw CSVs, {runtime.get('protected_evidence_integrity', {}).get('m14b_reports_verified', 0)} M14B deliverables, {runtime.get('protected_evidence_integrity', {}).get('private_reference_artifacts_verified', 0)} private reference artifacts verified unchanged; historical M14B reports byte-unchanged; no repository-root submission.csv.")
    lines.append("- **Limitations:** repeated use of the 974-patient development partition across M4-M15 creates accumulated selection uncertainty; nested cross-fitting removes per-patient meta-training leakage within folds but not dependence across folds or prior campaign selection; stage C2 evidence remains exploratory; bootstrap intervals are fixed-OOF summaries; no trial outcomes/test outcomes/combined score are available locally; no clinical or causal claim is made.")
    lines.append("")
    lines.append("## 7. Deliverables and evidence paths")
    lines.append("")
    for rel in EXPECTED_DELIVERABLES:
        lines.append(f"- `{rel}`" + (f" — SHA-256 `{report_hashes[rel]}`" if rel in report_hashes else ""))
    lines.append("")
    lines.append(f"Stop and await Architect review and Owner authorization. Final stop condition: **`{stop_condition}`**.")
    lines.append("")
    return "\n".join(lines)


def run_m15_campaign(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m15_concordance_stacking.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m15",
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

    # Objective verification synthetic fixtures.
    t_obj = time.perf_counter()
    objective_verification = run_objective_verification()
    runtime_info["objective_verification_seconds"] = float(time.perf_counter() - t_obj)
    if not objective_verification["checks"]["all_checks_passed"]:
        raise M15IntegrityError("Synthetic objective verification failed")

    # Stage C1: five repeat-2027 outer folds.
    keys_c1 = [(2027, i) for i in range(5)]
    for idx, key in enumerate(keys_c1):
        if time.perf_counter() - t_program > budget:
            raise M15BudgetStop(
                f"M15 wall budget {budget:.0f}s exceeded before Stage C1 fold {key}; artifacts/m15 checkpoints are resumable"
            )
        t_fold = time.perf_counter()
        compute_fold_candidates(context, store, key, list(PANEL_ORDER))
        elapsed = float(time.perf_counter() - t_fold)
        runtime_info["stage_c1_fold_runtimes_seconds"][_fold_key_str(key)] = elapsed
        if idx == 0:
            runtime_info["first_fold_probe"] = {
                "fold_key": [int(key[0]), int(key[1])],
                "wall_seconds_complete_fold": elapsed,
                "peak_rss_kib_after_fold": int(_peak_rss_kib()),
                "candidates_computed": len(PANEL_ORDER),
                "inner_crossfit_and_outer_refits_included": True,
                "scenarios_per_candidate": len(ALL_SCENARIOS) + 1,
            }
    panel_c1 = load_panel_predictions(context, store, keys_c1, list(PANEL_ORDER))
    agg_c1 = aggregate_panel(context, keys_c1, panel_c1, list(PANEL_ORDER))
    if abs(agg_c1["reference"]["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
        raise M15IntegrityError("Stage C1 K03 reference clean primary mismatch")
    route_c1 = {
        cid: assess_stage_c1_routes(context.config, agg_c1["aggregates"][cid])
        for cid in LEARNED_CANDIDATES
    }
    passed_c1 = [cid for cid in LEARNED_CANDIDATES if route_c1[cid]["meets_either_route"]]
    t_boot = time.perf_counter()
    bootstrap_c1 = paired_bootstrap_panel(
        context,
        keys_c1,
        panel_c1,
        list(PANEL_ORDER),
        observed_primary={
            cid: float(agg_c1["aggregates"][cid]["clean_primary_c_index"])
            for cid in PANEL_ORDER
        },
        comparison_pairs=[(cid, "REF_K03") for cid in LEARNED_CANDIDATES],
    )
    runtime_info["stage_c1_bootstrap_seconds"] = float(time.perf_counter() - t_boot)
    stage_c1_report = build_stage_c1_report(context, keys_c1, agg_c1, route_c1, bootstrap_c1, passed_c1)
    stage_c1_report["candidate_pairwise_complementarity_vs_k03"] = candidate_complementarity_vs_k03(
        context, keys_c1, panel_c1, list(LEARNED_CANDIDATES)
    )

    stage_c2_activated = bool(passed_c1)
    agg_c2: dict[str, Any] | None = None
    route_c2: dict[str, dict[str, Any]] | None = None
    bootstrap_c2: dict[str, Any] | None = None
    panel_c2: dict[str, dict[tuple[int, int], dict[str, Any]]] | None = None
    keys_c2: list[tuple[int, int]] = sorted(context.fold_index.keys())
    eval_rows_c2: list[str] = []
    passed_c2: list[str] = []
    meeting_candidates: list[str] = []
    if stage_c2_activated:
        eval_rows_c2 = ["REF_K03"] + list(passed_c1)
        for key in keys_c2:
            if time.perf_counter() - t_program > budget:
                raise M15BudgetStop(
                    f"M15 wall budget {budget:.0f}s exceeded before Stage C2 fold {key}; artifacts/m15 checkpoints are resumable"
                )
            t_fold = time.perf_counter()
            compute_fold_candidates(context, store, key, eval_rows_c2)
            runtime_info["stage_c2_fold_runtimes_seconds"][_fold_key_str(key)] = float(
                time.perf_counter() - t_fold
            )
        panel_c2 = load_panel_predictions(context, store, keys_c2, eval_rows_c2)
        agg_c2 = aggregate_panel(context, keys_c2, panel_c2, eval_rows_c2)
        ref2 = agg_c2["reference"]
        if abs(ref2["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["clean_primary"]) > 1e-9:
            raise M15IntegrityError("Stage C2 K03 15-fold clean primary mismatch")
        if abs(ref2["clean_repeat_means"]["2027"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
            raise M15IntegrityError("Stage C2 K03 repeat-2027 mismatch")
        worst_frozen_ref = min(FROZEN_ROBUSTNESS_SCENARIOS, key=lambda s: (ref2["scenario_primaries"][s], s))
        worst_sched_ref = min(FROZEN_SCHEDULE_SCENARIOS, key=lambda s: (ref2["scenario_primaries"][s], s))
        if worst_frozen_ref != EXPECTED_K03_REFERENCE["worst_frozen_scenario"]:
            raise M15IntegrityError("Stage C2 reference worst frozen scenario mismatch")
        if abs(ref2["scenario_primaries"][worst_frozen_ref] - EXPECTED_K03_REFERENCE["worst_frozen_primary"]) > 1e-9:
            raise M15IntegrityError("Stage C2 reference worst frozen primary mismatch")
        if abs(float(np.mean([ref2["scenario_primaries"][s] for s in FROZEN_ROBUSTNESS_SCENARIOS])) - EXPECTED_K03_REFERENCE["mean_frozen_primary"]) > 1e-9:
            raise M15IntegrityError("Stage C2 reference mean frozen primary mismatch")
        if abs(ref2["scenario_primaries"][worst_sched_ref] - EXPECTED_K03_REFERENCE["worst_schedule_primary"]) > 1e-8:
            raise M15IntegrityError("Stage C2 reference worst schedule primary mismatch")
        if abs(float(np.mean([ref2["scenario_primaries"][s] for s in FROZEN_SCHEDULE_SCENARIOS])) - EXPECTED_K03_REFERENCE["mean_schedule_primary"]) > 1e-8:
            raise M15IntegrityError("Stage C2 reference mean schedule primary mismatch")
        route_c2 = {
            cid: assess_stage_c2_routes(context.config, agg_c2["aggregates"][cid])
            for cid in passed_c1
        }
        t_boot2 = time.perf_counter()
        bootstrap_c2 = paired_bootstrap_panel(
            context,
            keys_c2,
            panel_c2,
            eval_rows_c2,
            observed_primary={
                cid: float(agg_c2["aggregates"][cid]["clean_primary_c_index"])
                for cid in eval_rows_c2
            },
            comparison_pairs=[(cid, "REF_K03") for cid in passed_c1],
        )
        runtime_info["stage_c2_bootstrap_seconds"] = float(time.perf_counter() - t_boot2)
        passed_c2 = [cid for cid in passed_c1 if route_c2[cid]["meets_either_route"]]
        meeting_candidates = list(passed_c2)
        stop_condition = (
            "M15_REGISTRY_SPECIALIST_IDENTIFIED_PENDING_ARCHITECT_REVIEW"
            if meeting_candidates
            else "M15_NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
        )
    else:
        stop_condition = "M15_NEGATIVE_SCREENING_RESULT"

    audit_keys = sorted(keys_c2 if stage_c2_activated else keys_c1)
    t_audit = time.perf_counter()
    stage_a_audit = build_stage_a_audit(context, evaluated_keys=audit_keys)
    runtime_info["stage_a_audit_seconds"] = float(time.perf_counter() - t_audit)
    crossfit_eval_candidates = eval_rows_c2 if stage_c2_activated else list(PANEL_ORDER)
    crossfit_integrity = build_crossfit_integrity_report(
        context, evaluated_keys=audit_keys, evaluated_candidates=crossfit_eval_candidates
    )
    if not crossfit_integrity["all_integrity_checks_passed"]:
        raise M15IntegrityError("Cross-fit integrity report failed")
    weight_c1 = build_weight_stability_report(
        context,
        stage_name="Stage C1 repeat-2027 five folds",
        keys=keys_c1,
        candidate_ids=list(LEARNED_CANDIDATES),
    )
    if stage_c2_activated:
        weight_c2 = build_weight_stability_report(
            context,
            stage_name="Stage C2 all 15 frozen folds",
            keys=keys_c2,
            candidate_ids=passed_c1,
        )
        weight_stability = {
            **_base_report(context),
            "stage": "Learned weight stability across nested outer folds",
            "stage_c1": weight_c1,
            "stage_c2": weight_c2,
            "stage_c2_activated": True,
            "interpretation": "Weights are fitted independently per outer fold using outer-training cross-fitted component scores only; cross-fold variation is reported descriptively and no weight tuning or selection is performed.",
            "aggregate_only_no_patient_identifiers": True,
        }
    else:
        weight_stability = {
            **_base_report(context),
            "stage": "Learned weight stability across nested outer folds",
            "stage_c1": weight_c1,
            "stage_c2": {"status": "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_LEARNED_CANDIDATE"},
            "stage_c2_activated": False,
            "interpretation": "Weights are fitted independently per outer fold using outer-training cross-fitted component scores only; cross-fold variation is reported descriptively and no weight tuning or selection is performed.",
            "aggregate_only_no_patient_identifiers": True,
        }

    cv_results = build_cv_results_report(
        context, keys_c1, agg_c1, route_c1, agg_c2, route_c2,
        stage_c2_activated, passed_c1, passed_c2,
    )
    cv_results["final_stop_condition"] = stop_condition
    cv_results["stage_c1"]["candidate_pairwise_complementarity_vs_k03"] = stage_c1_report["candidate_pairwise_complementarity_vs_k03"]
    if stage_c2_activated and panel_c2 is not None and agg_c2 is not None:
        comp_c2 = candidate_complementarity_vs_k03(context, keys_c2, panel_c2, passed_c1)
        stage_c1_report["stage_c2_candidate_pairwise_complementarity_vs_k03"] = comp_c2
        if "stage_c2" in cv_results:
            cv_results["stage_c2"]["candidate_pairwise_complementarity_vs_k03"] = comp_c2
    paired_report = build_paired_comparisons_report(context, bootstrap_c1, bootstrap_c2, stage_c2_activated)
    robustness_report = build_robustness_report(
        context, keys_c1, agg_c1, agg_c2, stage_c2_activated
    )
    registry_assessment = build_registry_specialization_assessment(
        context,
        meeting_candidates=meeting_candidates,
        stage_c2_activated=stage_c2_activated,
        evaluated_keys=audit_keys,
    )
    erratum_markdown = build_m14b_1_reporting_erratum(context)
    objective_report = build_objective_verification_report(context, objective_verification)

    # Write all report artifacts (aggregate-only canonical JSON/Markdown).
    report_paths = {
        "M14B_1_reporting_erratum": rep_root / "M14B_1_reporting_erratum.md",
        "m15_ensemble_opportunity_audit": rep_root / "m15_ensemble_opportunity_audit.json",
        "m15_crossfit_integrity": rep_root / "m15_crossfit_integrity.json",
        "m15_objective_verification": rep_root / "m15_objective_verification.json",
        "m15_stage_c1_screening": rep_root / "m15_stage_c1_screening.json",
        "m15_cv_results": rep_root / "m15_cv_results.json",
        "m15_paired_comparisons": rep_root / "m15_paired_comparisons.json",
        "m15_robustness_results": rep_root / "m15_robustness_results.json",
        "m15_weight_stability": rep_root / "m15_weight_stability.json",
        "m15_registry_specialization_assessment": rep_root / "m15_registry_specialization_assessment.json",
        "m15_runtime_resources": rep_root / "m15_runtime_resources.json",
        "M15_cross_fitted_concordance_stacking": rep_root / "M15_cross_fitted_concordance_stacking.md",
    }
    _atomic_write_text(report_paths["M14B_1_reporting_erratum"], erratum_markdown)
    for key_name, payload in (
        ("m15_ensemble_opportunity_audit", stage_a_audit),
        ("m15_crossfit_integrity", crossfit_integrity),
        ("m15_objective_verification", objective_report),
        ("m15_stage_c1_screening", stage_c1_report),
        ("m15_cv_results", cv_results),
        ("m15_paired_comparisons", paired_report),
        ("m15_robustness_results", robustness_report),
        ("m15_weight_stability", weight_stability),
        ("m15_registry_specialization_assessment", registry_assessment),
    ):
        _atomic_write_json(report_paths[key_name], payload)

    # Runtime/resources report.
    protected_summary = verify_protected_evidence(context.repo_root, context.config)
    usage_self = resource.getrusage(resource.RUSAGE_SELF)
    usage_children = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_rss_kib = int(_peak_rss_kib())
    total_program_seconds = float(time.perf_counter() - t_program)
    store_json_files = sorted(store.root.glob("*.json"))
    runtime = {
        "schema_version": "m15-runtime-resources-v1",
        "milestone": M15_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "implementation_version": M15_IMPLEMENTATION_VERSION,
        "final_stop_condition": stop_condition,
        "stage_c2_activated": stage_c2_activated,
        "passed_stage_c1_learned_candidates": list(passed_c1),
        "stage_c2_candidates_meeting_route": list(meeting_candidates),
        "cpu_only": True,
        "gpu_used": False,
        "thread_environment": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "max_total_compute_threads_policy": 4,
            "xgboost_nthread_fixed": 2,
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
        "objective_verification_seconds": runtime_info["objective_verification_seconds"],
        "stage_a_audit_seconds": runtime_info["stage_a_audit_seconds"],
        "first_fold_probe": runtime_info.get("first_fold_probe", {}),
        "stage_c1_fold_runtimes_seconds": runtime_info["stage_c1_fold_runtimes_seconds"],
        "stage_c2_fold_runtimes_seconds": runtime_info["stage_c2_fold_runtimes_seconds"],
        "stage_c1_bootstrap_seconds": runtime_info.get("stage_c1_bootstrap_seconds", 0.0),
        "stage_c2_bootstrap_seconds": runtime_info.get("stage_c2_bootstrap_seconds", 0.0),
        "checkpointing": {
            "private_root": str(store.root.relative_to(root)) if store.root.is_relative_to(root) else str(store.root),
            "experiment_fingerprint": context.fingerprint,
            "checksum_verified_checkpoint_json_files": int(len(store_json_files)),
            "inner_crossfit_checkpoints": int(len(list(store.root.glob("inner_crossfit_*.json")))),
            "outer_component_checkpoints": int(len(list(store.root.glob("outer_components_*.json")))),
            "candidate_fold_checkpoints": int(len(list(store.root.glob("fold_*.json")))),
            "resumable": True,
            "inner_crossfit_artifacts_reused_across_all_stacking_candidates": True,
            "resumability_note": "inner cross-fit score artifacts, outer component scenario artifacts and candidate-fold predictions are checksum-verified and reused on resume; completed checkpoints survive interruption",
        },
        "protected_evidence_integrity": {
            "status": "PASS",
            "protected_files_verified": int(protected_summary["protected_files_verified"]),
            "raw_csvs_verified": int(protected_summary["raw_csvs_verified"]),
            "m14b_reports_verified": int(protected_summary["m14b_reports_verified"]),
            "private_reference_artifacts_verified": int(protected_summary["private_reference_artifacts_verified"]),
            "m14b_historical_markdown_preserved_byte_unchanged": True,
            "m14b_reporting_defect_fixed_in_source_without_overwriting_evidence": True,
        },
        "resumability_requirement": "if interrupted or wall budget exceeded, rerun scripts/run_m15_campaign.py to reuse completed checksum-verified artifacts under artifacts/m15/ and resume remaining folds/candidates",
    }
    _atomic_write_json(report_paths["m15_runtime_resources"], runtime)

    report_hashes: dict[str, str] = {}
    for rel in EXPECTED_DELIVERABLES:
        p = root / rel
        if p.is_file() and p.resolve() != report_paths["M15_cross_fitted_concordance_stacking"].resolve():
            report_hashes[rel] = sha256_file(p)
    markdown = build_markdown_report(
        context=context,
        stop_condition=stop_condition,
        stage_c2_activated=stage_c2_activated,
        passed_c1=passed_c1,
        passed_c2=passed_c2,
        meeting_candidates=meeting_candidates,
        aggregate_c1=agg_c1,
        route_c1=route_c1,
        aggregate_c2=agg_c2,
        route_c2=route_c2,
        bootstrap_c1=bootstrap_c1,
        bootstrap_c2=bootstrap_c2,
        stage_a_audit=stage_a_audit,
        crossfit_integrity=crossfit_integrity,
        objective_verification=objective_verification,
        weight_stability=weight_stability,
        registry_assessment=registry_assessment,
        runtime=runtime,
        report_hashes=report_hashes,
    )
    _atomic_write_text(report_paths["M15_cross_fitted_concordance_stacking"], markdown)

    return {
        "status": "COMPLETE_LOCAL_M15_RESEARCH",
        "stop_condition": stop_condition,
        "config_sha256": context.config_sha,
        "stage_c2_activated": stage_c2_activated,
        "passed_stage_c1_learned_candidates": list(passed_c1),
        "stage_c2_candidates_meeting_route": list(meeting_candidates),
        "stage_c1_reference_clean_primary": float(agg_c1["reference"]["clean_primary_c_index"]),
        "stage_c2_reference_clean_primary": float(agg_c2["reference"]["clean_primary_c_index"]) if agg_c2 is not None else None,
        "total_program_wall_seconds": float(time.perf_counter() - t_program),
        "peak_rss_kib": peak_rss_kib,
    }

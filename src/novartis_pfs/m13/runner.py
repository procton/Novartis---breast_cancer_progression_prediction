"""M13 CPU-only nonlinear multi-horizon and censoring-aware survival-learning runner.

Implements locked Stage A novelty/objective/horizon-support verification, Stage B
five-repeat-2027 screening of 11 panel rows (reference, five standalone new
models, five fixed K03+new complementary ensembles), Stage C full 15-fold
evaluation of Stage B-qualified panel rows only, robustness/schedule/curve
diagnostics, complementarity and aggregate-only reporting.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import load_k03_config
from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
)
from novartis_pfs.features.m8c4_schedule import schedule_stress_catalog
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.m13.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    ENSEMBLE_BY_STANDALONE,
    ENSEMBLE_CANDIDATES,
    ENSEMBLE_WEIGHTS,
    EXPECTED_DELIVERABLES,
    EXPECTED_K03_REFERENCE,
    FEATURE_BLOCK_DROPOUT_STRESSES,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M13_CHECKPOINT_SCHEMA,
    M13_CONFIG_SCHEMA,
    M13_MILESTONE,
    M13_REPORT_SCHEMA,
    M13_STARTING_CHECKPOINT,
    PANEL_ORDER,
    REFERENCE_ID,
    STANDALONE_CANDIDATES,
    M13ConfigError,
    canonical_json,
    load_m13_config,
    sha256_file,
)
from novartis_pfs.m13.methods import (
    HORIZONS,
    INTERVAL_BOUNDARIES,
    M13HorizonSupportError,
    M13MethodError,
    TERMINAL_HORIZON_DAYS,
    PersonPeriodData,
    build_ipcw_binary_horizon,
    build_person_period_records,
    effective_sample_size,
    fit_censoring_km,
    fit_pseudo_rmst_targets,
    fit_reference_ecdf,
    fit_xgboost_binary_horizon,
    fit_xgboost_poisson,
    fit_xgboost_squared_error,
    ipcw_policy_from_mapping,
    monotone_progression_projection,
    piecewise_exponential_nll,
    predict_pwe_hazards,
    predict_xgboost_probability,
    predict_xgboost_regression,
    reconstruct_piecewise_exponential,
    require_supported_ipcw_horizon,
    rmst_trapezoid_from_survival,
    run_objective_verification,
    weighted_binary_auc,
    weighted_poisson_loss_from_labels,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import _build_scenario_specs
from novartis_pfs.modeling.m6_models import build_comparable_pairs, fit_pairwise_ranking_linear
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor, M5PreprocessingConfig
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.m9.support import pair_complementarity_metrics, within_fold_spearman
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

REPORT_DATE = "2026-12-26"
PACKAGE_VERSION = "m13-runner-v1"


class M13ExperimentError(RuntimeError):
    """Invalid M13 execution, validation, integrity or contract failure."""


class M13CheckpointError(M13ExperimentError):
    """Corrupt or mismatched checkpoint."""


class M13ResourceError(M13ExperimentError):
    """Resource/hard ceiling failure."""


class M13BudgetStop(M13ExperimentError):
    """Initial wall-time budget exceeded; checkpoints remain resumable."""


@dataclass
class M13Context:
    repo_root: Path
    data_root: Path
    artifacts_root: Path
    config: dict[str, Any]
    config_sha: str
    config_fingerprint: str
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
    m7_cache: dict[tuple[str, int, int], dict[str, Any]]
    reference_folds: dict[tuple[int, int], dict[str, Any]]
    reference_metrics: dict[str, Any]
    reference_new_stress_ready: set[tuple[int, int]] = field(default_factory=set)
    strata_by_id: dict[str, str] = field(default_factory=dict)
    preprocessor_fit_count: int = 0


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


def _base_report(context: M13Context) -> dict[str, Any]:
    return {
        "schema_version": M13_REPORT_SCHEMA,
        "milestone": M13_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    integ = config["integrity_requirements"]
    preserved = integ["preserved_tracked_files_sha256"]
    raw = integ["raw_csv_files_sha256"]
    mismatches: list[str] = []
    for rel, expected in preserved.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for rel, expected in raw.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    checks = [
        ("reports/M12A_1_semantic_corrections.md", integ["semantic_erratum_sha256"]),
        ("configs/m12c_clinical_information_recovery.json", integ["m12c_config_sha256"]),
        ("reports/M12C_clinical_information_recovery.md", integ["m12c_markdown_sha256"]),
        ("configs/kaggle_native_runtime_profile_registry.json", integ["runtime_profile_registry_sha256"]),
    ]
    for rel, expected in checks:
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for rel, expected in integ.get("m12c_reports_sha256", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    if mismatches:
        raise M13ExperimentError(f"Protected evidence integrity failure ({len(mismatches)} files), first: {mismatches[:5]}")
    if (root / "submission.csv").exists():
        raise M13ExperimentError("Repository-root submission.csv must be absent")
    return {
        "protected_files_verified": len(preserved),
        "raw_csvs_verified": len(raw),
        "m12c_reports_verified": len(integ.get("m12c_reports_sha256", {})),
        "semantic_erratum_verified": 1,
    }


def verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    return _verify_protected_evidence(root, config)


def _load_m7_checkpoint(context: M13Context, candidate_id: str, key: tuple[int, int]) -> dict[str, Any]:
    cache_key = (candidate_id, key[0], key[1])
    if cache_key in context.m7_cache:
        return context.m7_cache[cache_key]
    ref = context.config["reference_k03"]
    path = context.repo_root / ref["m7_checkpoint_root"] / f"fold_{candidate_id}_{key[0]}_{key[1]}.json"
    if not path.is_file():
        raise M13ExperimentError(f"M7 reference checkpoint missing: {path.name}")
    raw = _load_json(path)
    if "checkpoint_sha256" not in raw:
        raise M13ExperimentError(f"M7 checkpoint missing checksum: {path.name}")
    base = {k: v for k, v in raw.items() if k != "checkpoint_sha256"}
    if _sha256_text(json.dumps(base, sort_keys=True, separators=(",", ":"), allow_nan=False)) != raw["checkpoint_sha256"]:
        raise M13ExperimentError(f"M7 checkpoint checksum mismatch: {path.name}")
    split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
    if (
        raw.get("schema_version") != ref["m7_checkpoint_schema"]
        or str(raw.get("candidate_id")) != candidate_id
        or int(raw.get("repeat_seed", -1)) != key[0]
        or int(raw.get("outer_fold", -1)) != key[1]
        or str(raw.get("experiment_fingerprint")) != ref["m7_experiment_fingerprint"]
        or str(raw.get("split_fingerprint")) != split_fp
    ):
        raise M13ExperimentError(f"M7 checkpoint identity mismatch: {path.name}")
    context.m7_cache[cache_key] = raw
    return raw


def _prediction_map(payload: Any) -> dict[str, float]:
    if isinstance(payload, Mapping):
        payload = payload["clean_predictions"]
    return {str(x["USUBJID"]): float(x["prediction"]) for x in payload}


def _slice_by_ids(frame: pd.DataFrame, ids: Sequence[str], dev_ids: Sequence[str]) -> pd.DataFrame:
    index = {str(p): i for i, p in enumerate(dev_ids)}
    idx = [index[str(p)] for p in ids]
    return frame.iloc[idx].reset_index(drop=True)


def _load_reference_folds(context: M13Context) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, Any]]:
    ref = context.config["reference_k03"]
    comp_order = list(ref["component_order"])
    comp_m7 = {str(k): str(v) for k, v in ref["component_m7_candidate_ids"].items()}
    tol = 1e-9
    frozen = list(FROZEN_ROBUSTNESS_SCENARIOS)
    schedule = list(FROZEN_SCHEDULE_SCENARIOS)
    noop_new = [
        "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
        "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    ]
    prior_new = ["M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE"]
    folds: dict[tuple[int, int], dict[str, Any]] = {}
    clean_entries = []
    scen_entries: dict[str, list[tuple[tuple[int, int], float]]] = {s: [] for s in ALL_SCENARIOS}
    checkpoint_count = 0
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        expected = meta["expected"]
        split_fp = str(expected["fingerprint"])
        comp_norm_clean: dict[str, np.ndarray] = {}
        comp_train_ref: dict[str, np.ndarray] = {}
        comp_raw_clean: dict[str, np.ndarray] = {}
        comp_frozen_norm: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in frozen}
        normalizers: dict[str, TrainingReferenceECDF] = {}
        for comp in comp_order:
            cid = comp_m7[comp]
            raw = _load_m7_checkpoint(context, cid, key)
            checkpoint_count += 1
            cmap = _prediction_map(raw["clean_predictions"])
            val_ids_c = list(meta["val_ids"])
            if sorted(cmap) != val_ids_c:
                raise M13ExperimentError(f"M7 clean prediction IDs mismatch: {cid}:{key}")
            raw_clean = np.asarray([cmap[p] for p in val_ids_c], dtype=float)
            train_ref = np.asarray(raw["training_reference_scores"], dtype=float)
            if len(train_ref) != len(meta["train_ids"]) or not bool(np.isfinite(train_ref).all()):
                raise M13ExperimentError(f"M7 training reference invalid: {cid}:{key}")
            nz = TrainingReferenceECDF.fit(train_ref)
            comp_raw_clean[comp] = raw_clean
            comp_train_ref[comp] = train_ref
            comp_norm_clean[comp] = np.asarray(nz.transform(raw_clean), dtype=float)
            normalizers[comp] = nz
            if set(raw["scenario_predictions"]) != set(frozen):
                raise M13ExperimentError(f"M7 scenario keys mismatch: {cid}:{key}")
            for sid in frozen:
                smap = _prediction_map(raw["scenario_predictions"][sid])
                if sorted(smap) != val_ids_c:
                    raise M13ExperimentError(f"M7 scenario IDs mismatch: {cid}:{key}:{sid}")
                arr = np.asarray([smap[p] for p in val_ids_c], dtype=float)
                comp_frozen_norm[sid][comp] = np.asarray(nz.transform(arr), dtype=float)
        clean_ens = np.mean(np.vstack([comp_norm_clean[c] for c in comp_order]), axis=0)
        clean_score = fold_registry_concordance(
            np.asarray([context.dev_target_lookup[p][1] for p in val_ids]),
            clean_ens,
            np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
        )
        if int(clean_score.n) != int(expected["n_patients"]):
            raise M13ExperimentError(f"Reference clean score count mismatch: {key}")
        clean_entries.append((key, float(clean_score.c_index)))
        scen_preds: dict[str, list[float]] = {}
        for sid in frozen:
            ens = np.mean(np.vstack([comp_frozen_norm[sid][c] for c in comp_order]), axis=0)
            sc = fold_registry_concordance(
                np.asarray([context.dev_target_lookup[p][1] for p in val_ids]),
                ens,
                np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
            )
            scen_entries[sid].append((key, float(sc.c_index)))
            scen_preds[sid] = ens.astype(float).tolist()
        sched_root = context.repo_root / ref["k03_schedule_cache_root"]
        npz_path = sched_root / f"fold_{key[0]}_{key[1]}.npz"
        meta_path = sched_root / f"fold_{key[0]}_{key[1]}.json"
        if not npz_path.is_file() or not meta_path.is_file():
            raise M13ExperimentError(f"K03 schedule cache missing: {key}")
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
            raise M13ExperimentError(f"K03 schedule cache verification failed: {key}")
        z = np.load(npz_path, allow_pickle=False)
        sched_arrays = {str(k): np.asarray(z[k], dtype=float) for k in z.files}
        z.close()
        if set(sched_arrays) != {"clean"} | {f"scenario_{s}" for s in schedule}:
            raise M13ExperimentError(f"K03 schedule cache keys mismatch: {key}")
        if float(np.max(np.abs(sched_arrays["clean"] - clean_ens))) > tol:
            raise M13ExperimentError(f"K03 schedule clean mismatch: {key}")
        for sid in schedule:
            arr = sched_arrays[f"scenario_{sid}"]
            sc = fold_registry_concordance(
                np.asarray([context.dev_target_lookup[p][1] for p in val_ids]),
                arr,
                np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
            )
            scen_entries[sid].append((key, float(sc.c_index)))
            scen_preds[sid] = arr.astype(float).tolist()
        for sid in noop_new:
            sc = fold_registry_concordance(
                np.asarray([context.dev_target_lookup[p][1] for p in val_ids]),
                clean_ens,
                np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
            )
            scen_entries[sid].append((key, float(sc.c_index)))
            scen_preds[sid] = clean_ens.astype(float).tolist()
        for sid in prior_new:
            scen_preds[sid] = []  # lazily filled by component C stressed fit for needed folds
        folds[key] = {
            "clean": clean_ens,
            "clean_score_c_index": float(clean_score.c_index),
            "scenario_predictions": scen_preds,
            "val_ids": val_ids,
            "component_norm_clean": {c: comp_norm_clean[c] for c in comp_order},
            "component_raw_clean": comp_raw_clean,
            "component_train_ref": comp_train_ref,
            "component_normalizers": normalizers,
            "component_raw_c": comp_raw_clean["component_c_rank_transfer"],
            "component_train_ref_c": comp_train_ref["component_c_rank_transfer"],
        }
    if checkpoint_count != ref["expected_component_checkpoints"]:
        raise M13ExperimentError("Expected 45 M7 component checkpoints verified")

    def _primary(rows: Sequence[tuple[tuple[int, int], float]]) -> tuple[float, dict[int, float]]:
        by_rep: dict[int, list[float]] = {}
        for (seed, _fold), value in rows:
            by_rep.setdefault(int(seed), []).append(float(value))
        rep_means = {seed: float(np.mean(vals)) for seed, vals in by_rep.items()}
        return float(np.mean(list(rep_means.values()))), rep_means

    clean_primary, rep_means = _primary(clean_entries)
    scen_primary = {sid: _primary(rows)[0] for sid, rows in scen_entries.items() if rows}
    frozen_primary = {sid: scen_primary[sid] for sid in FROZEN_ROBUSTNESS_SCENARIOS}
    schedule_primary = {sid: scen_primary[sid] for sid in FROZEN_SCHEDULE_SCENARIOS}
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
        raise M13ExperimentError(f"K03 reference reconstruction failed: {checks}")
    metrics = {
        "status": "PASS",
        "all_reference_checks_passed": True,
        "checks": checks,
        "numerical_parity_tolerance": tol,
        "m7_component_checkpoints_verified": 45,
        "k03_schedule_caches_verified": 15,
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
    return folds, metrics


# ---------------------------------------------------------------------------
# Checksum-verified resumable stores
# ---------------------------------------------------------------------------


class M13FoldStore:
    def __init__(self, root: Path, fingerprint: str, config_sha: str) -> None:
        self.root = Path(root) / f"m13-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m13-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
        }
        if self.manifest_path.is_file():
            if _load_json(self.manifest_path) != expected:
                raise M13CheckpointError("Existing M13 experiment manifest mismatch")
        else:
            _atomic_write_json(self.manifest_path, expected)

    def _path_candidate(self, cid: str, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{cid}_{key[0]}_{key[1]}.json"

    def _path_ref_c(self, key: tuple[int, int]) -> Path:
        return self.root / f"ref_c_{key[0]}_{key[1]}.json"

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
            raise M13CheckpointError(f"Checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if _sha256_text(canonical_json(base)) != data["checkpoint_sha256"]:
            raise M13CheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        for k, v in expected.items():
            if data.get(k) != v:
                raise M13CheckpointError(f"Checkpoint identity mismatch {k}: {path.name}")
        return data

    def load_candidate(self, cid: str, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self._path_candidate(cid, key),
            {
                "schema_version": M13_CHECKPOINT_SCHEMA,
                "experiment_fingerprint": self.fingerprint,
                "candidate_id": cid,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_candidate(self, cid: str, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": M13_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": cid,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self._path_candidate(cid, key), base)

    def load_ref_c(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self._path_ref_c(key),
            {
                "schema_version": "m13-k03-ref-c-fold-v1",
                "experiment_fingerprint": self.fingerprint,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_ref_c(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": "m13-k03-ref-c-fold-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self._path_ref_c(key), base)


# ---------------------------------------------------------------------------
# Reference K03 extension for prior-history feature-block stresses
# ---------------------------------------------------------------------------


def _transfer_preprocessor_config(context: M13Context) -> M5PreprocessingConfig:
    prep = context.config["preprocessing"]
    return M5PreprocessingConfig(
        policy=str(prep["policy"]),
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=None,
    )


def _make_m5_preprocessor(raw_columns: Sequence[str], manifest: Mapping[str, Any], context: M13Context) -> M5ClinicalPreprocessor:
    specs = m5_feature_specs()
    kinds = {str(c): str(specs[str(c)].raw_kind) for c in raw_columns}
    return M5ClinicalPreprocessor(
        kinds,
        list(raw_columns),
        config=_transfer_preprocessor_config(context),
        feature_blocks={str(c): str(manifest["feature_blocks"][c]) for c in raw_columns},
        acquisition_sensitive_raw_features=list(manifest.get("acquisition_sensitive_features", [])),
        acquisition_restricted=True,
    )


def _ensure_reference_new_stresses(
    context: M13Context,
    store: M13FoldStore,
    key: tuple[int, int],
) -> dict[str, Any]:
    """Fill K03 reference predictions for the two prior-history feature-block stresses."""
    prior_new = ("M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE")
    if key in context.reference_new_stress_ready:
        return context.reference_folds[key]
    rf = context.reference_folds[key]
    if all(len(rf["scenario_predictions"][sid]) == len(rf["val_ids"]) for sid in prior_new):
        context.reference_new_stress_ready.add(key)
        return rf
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_ref_c(key, split_fp)
    if cached is not None:
        for sid in prior_new:
            vals = cached.get("scenario_predictions", {}).get(sid)
            if vals is None or len(vals) != len(rf["val_ids"]):
                raise M13CheckpointError(f"Invalid ref_c checkpoint predictions for {key}:{sid}")
            rf["scenario_predictions"][sid] = [float(v) for v in vals]
        context.reference_new_stress_ready.add(key)
        return rf
    # Fit fixed accepted K03 component C rank-transfer model on clean outer-training
    # transfer features and predict the two stressed validation transfer matrices.
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    clean_transfer = context.transfer_raw_frames["clean"]
    clean_ds = build_m5_feature_dataset(
        context.dev_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
    )
    manifest = clean_ds.manifest
    cols = list(clean_ds.X.columns)
    train_raw = _slice_by_ids(clean_transfer, train_ids, context.dev_ids)
    val_raw = _slice_by_ids(clean_transfer, val_ids, context.dev_ids)
    pre = _make_m5_preprocessor(cols, manifest, context)
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m13_ref_c:{key}")
    guard.assert_fit_ids(train_ids)
    pre.fit(train_raw)
    X_train = pre.transform(train_raw)
    X_val = pre.transform(val_raw)
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    model = fit_pairwise_ranking_linear(
        X_train, targets_train, model_id="M13_FIXED_K03_COMPONENT_C",
        config_id="M13_FIXED_K03_COMPONENT_C", l2=1.0, max_iter=400,
    )
    if model.diagnostics.get("convergence_status") != "converged":
        raise M13ExperimentError(f"Fixed K03 component C did not converge for reference stress: {key}")
    train_ref_raw = np.asarray(model.predict(X_train), dtype=float).reshape(-1)
    normalizer = TrainingReferenceECDF.fit(train_ref_raw)
    clean_raw_pred = np.asarray(model.predict(X_val), dtype=float).reshape(-1)
    accepted_train_ref = np.asarray(rf["component_train_ref_c"], dtype=float)
    accepted_clean_raw = np.asarray(rf["component_raw_c"], dtype=float)
    parity = {
        "training_reference_max_abs_diff_vs_accepted": float(np.max(np.abs(train_ref_raw - accepted_train_ref))),
        "clean_raw_prediction_max_abs_diff_vs_accepted": float(np.max(np.abs(clean_raw_pred - accepted_clean_raw))),
    }
    if max(parity.values()) > 1e-9:
        raise M13ExperimentError(f"K03 component C parity failed for M13 reference stresses: {key}: {parity}")
    comp_a = np.asarray(rf["component_norm_clean"]["component_a_aft_ecog"], dtype=float)
    comp_b = np.asarray(rf["component_norm_clean"]["component_b_xgbcox_ecog"], dtype=float)
    scenario_preds: dict[str, list[float]] = {}
    for sid in prior_new:
        stressed = context.transfer_raw_frames[sid]
        if stressed is None:
            raise M13ExperimentError(f"Missing stressed transfer frame for reference stress {sid}")
        val_stress_raw = _slice_by_ids(stressed, val_ids, context.dev_ids)
        X_stress = pre.transform(val_stress_raw)
        raw_pred = np.asarray(model.predict(X_stress), dtype=float).reshape(-1)
        c_stress = np.asarray(normalizer.transform(raw_pred), dtype=float)
        ens = (comp_a + comp_b + c_stress) / 3.0
        if not bool(np.isfinite(ens).all()):
            raise M13ExperimentError(f"Non-finite K03 reference stress prediction: {sid}:{key}")
        scenario_preds[sid] = ens.astype(float).tolist()
        rf["scenario_predictions"][sid] = scenario_preds[sid]
    store.save_ref_c(key, split_fp, {
        "component_c_parity": parity,
        "scenario_predictions": scenario_preds,
        "reference_formula": "mean(accepted K03 component A clean normalized, accepted component B clean normalized, fixed K03 component C stressed normalized)",
    })
    context.reference_new_stress_ready.add(key)
    return rf


# ---------------------------------------------------------------------------
# Stress frame construction and context preparation
# ---------------------------------------------------------------------------


def _build_feature_frames(
    context: M13Context,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    def _build(sources: M5FeatureSources, *, representation: str) -> pd.DataFrame:
        rep = context.config["feature_representations"][representation]
        ds = build_m5_feature_dataset(
            sources,
            feature_space=rep.get("feature_space"),
            blocks=list(rep["blocks"]) if rep.get("blocks") is not None else None,
            acquisition_restricted=True,
        )
        if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(context.dev_ids):
            raise M13ExperimentError(f"{representation} stress feature alignment mismatch")
        return ds.X.reset_index(drop=True)
    clean_compact = _build(context.dev_sources, representation="COMPACT")
    clean_transfer = _build(context.dev_sources, representation="TRANSFER")
    compact_frames: dict[str, pd.DataFrame] = {"clean": clean_compact}
    transfer_frames: dict[str, pd.DataFrame] = {"clean": clean_transfer}
    source_unchanged = {
        "S01", "S03_input_ablation", "S04",
        "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
        "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    }
    for sid in ALL_SCENARIOS:
        if sid in source_unchanged:
            compact_frames[sid] = clean_compact
            transfer_frames[sid] = clean_transfer
            continue
        sources = context.stress_sources[sid]
        compact_frames[sid] = _build(sources, representation="COMPACT")
        transfer_frames[sid] = _build(sources, representation="TRANSFER")
    return compact_frames, transfer_frames


def prepare_context(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m13_multihorizon_survival.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m13",
) -> M13Context:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m13_config(cfg_path)
    _verify_protected_evidence(root, config)
    fingerprint = hashlib.sha256((config_sha + "|" + M13_STARTING_CHECKPOINT).encode("utf-8")).hexdigest()
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    art = Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root
    contract, bundle = verify_frozen_m3_framework(
        data, root / config["validation"]["m3_config_path"], root / config["validation"]["m3_fold_manifest_path"]
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M13ExperimentError("Frozen development/confirmation partition mismatch")
    if sha256_file(root / config["validation"]["m3_config_path"]) != config["validation"]["m3_config_sha256"]:
        raise M13ExperimentError("M3 config hash mismatch")
    if sha256_file(root / config["validation"]["m3_fold_manifest_path"]) != config["validation"]["m3_fold_manifest_sha256"]:
        raise M13ExperimentError("M3 manifest hash mismatch")
    k03_config, k03_sha = load_k03_config(root / config["reference_k03"]["config_path"])
    if k03_sha != config["reference_k03"]["config_sha256"]:
        raise M13ExperimentError("K03 config hash mismatch")
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M13ExperimentError("Development source alignment mismatch")
    raw_main = pd.read_csv(data / "train.csv", dtype=str)
    raw_main["USUBJID"] = raw_main["USUBJID"].astype(str)
    raw_map = {str(r["USUBJID"]): r for r in raw_main.to_dict("records")}
    raw_main_clean = pd.DataFrame([raw_map[p] for p in dev_ids], columns=list(raw_main.columns))
    dev_target_lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(dev_sources.alignment.patient_ids, dev_sources.targets.event, dev_sources.targets.time)
    }
    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(bundle.repeats, key=lambda x: int(x.repeat_index)):
        for fold in sorted(repeat.folds, key=lambda x: int(x.outer_fold)):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "train_ids": sorted(str(v) for v in fold.training_ids),
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "expected": contract.expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M13ExperimentError("Frozen fold count mismatch")
    protocol = _load_json(root / config["validation"]["m3_robustness_protocol_path"])
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(FROZEN_ROBUSTNESS_SCENARIOS) != set(scenario_specs):
        raise M13ExperimentError("Frozen robustness scenario set mismatch")
    schedule_defs = schedule_stress_catalog()
    if tuple(schedule_defs.keys()) != tuple(FROZEN_SCHEDULE_SCENARIOS):
        raise M13ExperimentError("Frozen schedule scenario set mismatch")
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
    context = M13Context(
        repo_root=root, data_root=data, artifacts_root=art,
        config=config, config_sha=config_sha, config_fingerprint=fingerprint,
        k03_config=k03_config, k03_config_sha=k03_sha, contract=contract, bundle=bundle,
        dev_ids=dev_ids, confirm_ids=confirm_ids, dev_sources=dev_sources,
        raw_main_clean=raw_main_clean, dev_target_lookup=dev_target_lookup,
        fold_index=fold_index, scenario_specs=scenario_specs, schedule_defs=schedule_defs,
        stress_sources=stress_sources, compact_raw_frames={}, transfer_raw_frames={},
        m7_cache={}, reference_folds={}, reference_metrics={},
        strata_by_id={str(row["USUBJID"]): str(row["cell"]) for _, row in bundle.labeled.iterrows()},
    )
    context.compact_raw_frames, context.transfer_raw_frames = _build_feature_frames(context)
    context.reference_folds, context.reference_metrics = _load_reference_folds(context)
    return context


# ---------------------------------------------------------------------------
# Stage A reports and horizon support audit
# ---------------------------------------------------------------------------


def _compact_support_result(res: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "horizon_days": float(res["horizon_days"]),
        "n_total": int(res["n_total"]),
        "positive_count": int(res["positive_count"]),
        "negative_count": int(res["negative_count"]),
        "excluded_censored_at_or_before_horizon_count": int(res["excluded_censored_at_or_before_horizon_count"]),
        "at_risk_ge_horizon_count": int(res["at_risk_ge_horizon_count"]),
        "min_censoring_survival_used": float(res["min_censoring_survival_used"]),
        "max_ipcw_weight": float(res["max_ipcw_weight"]),
        "effective_sample_size_total": float(res["effective_sample_size_total"]),
        "effective_sample_size_positive": float(res["effective_sample_size_positive"]),
        "effective_sample_size_negative": float(res["effective_sample_size_negative"]),
        "effective_sample_size_fraction": float(res["effective_sample_size_fraction"]),
        "weight_sum": float(res["weight_sum"]),
        "weight_mean_included": float(res["weight_mean_included"]),
        "supported": bool(res["supported"]),
        "failure_reasons": list(res["failure_reasons"]),
    }


def build_horizon_support_report(context: M13Context) -> dict[str, Any]:
    """Audit horizon/person-period/pseudo-RMST support across all 15 training partitions."""
    ipcw_policy = dict(context.config["methods"]["ipcw_multi_horizon"]["support_policy"])
    pwe_policy = dict(context.config["methods"]["piecewise_exponential_xgb"]["support_policy"])
    pseudo_policy = dict(context.config["methods"]["pseudo_rmst_xgb"]["support_policy"])
    per_fold = []
    all_supported = True
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"])
        tau = np.asarray([context.dev_target_lookup[p][1] - 99.0 for p in train_ids], dtype=float)
        ev = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
        ipcw_rows = []
        for H in HORIZONS:
            res = build_ipcw_binary_horizon(tau, ev, float(H), ipcw_policy)
            compact = _compact_support_result(res)
            ipcw_rows.append(compact)
            if not compact["supported"]:
                all_supported = False
        # PWE person-period support using dummy covariate matrix (only exposure/event accounting).
        rec = build_person_period_records(tau, ev, np.zeros((len(tau), 1), dtype=float))
        pwe_rows = []
        total_events_by_terminal = int(rec.event_indicator.sum())
        for k in range(1, len(INTERVAL_BOUNDARIES)):
            mask = rec.interval_index == k
            n_at_start = int(mask.sum())
            n_events = int(rec.event_indicator[mask].sum())
            exposure_sum = float(rec.exposure_days[mask].sum())
            ok = bool(n_events >= int(pwe_policy["min_events_per_interval"]) and n_at_start >= int(pwe_policy["min_at_risk_at_interval_start"]))
            if not ok:
                all_supported = False
            pwe_rows.append(
                {
                    "interval_index": int(k),
                    "interval_start_day": float(INTERVAL_BOUNDARIES[k - 1]),
                    "interval_end_day": float(INTERVAL_BOUNDARIES[k]),
                    "at_risk_at_interval_start": n_at_start,
                    "progression_events_in_interval": n_events,
                    "exposure_sum_days": exposure_sum,
                    "supported": ok,
                }
            )
        pwe_terminal_ok = bool(total_events_by_terminal >= int(pwe_policy["min_total_progression_events_by_terminal_horizon"]))
        if not pwe_terminal_ok:
            all_supported = False
        try:
            pseudo_info = fit_pseudo_rmst_targets(tau, ev, float(context.config["methods"]["pseudo_rmst_xgb"]["horizon_days"]), pseudo_policy)
            pseudo_support = dict(pseudo_info["support"])
            pseudo_summary = dict(pseudo_info["pseudo_summary"])
            pseudo_supported = bool(pseudo_support.get("supported"))
        except Exception as exc:  # explicit fail-closed recording
            pseudo_support = {"supported": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            pseudo_summary = {}
            pseudo_supported = False
        if not pseudo_supported:
            all_supported = False
        per_fold.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "n_training": len(train_ids),
                "ipcw_horizon_support": ipcw_rows,
                "pwe_person_period_support": {
                    "intervals": pwe_rows,
                    "total_progression_events_by_terminal_horizon": total_events_by_terminal,
                    "total_exposure_days": float(rec.exposure_days.sum()),
                    "total_person_period_records": rec.n_records,
                    "zero_exposure_records": 0,
                    "terminal_horizon_support_passed": pwe_terminal_ok,
                    "supported": bool(all(r["supported"] for r in pwe_rows) and pwe_terminal_ok),
                },
                "pseudo_rmst730_support": {"support": pseudo_support, "pseudo_summary": pseudo_summary, "supported": pseudo_supported},
            }
        )
    # Aggregate summary ranges.
    horizons_summary = []
    for j, H in enumerate(HORIZONS):
        vals = [f["ipcw_horizon_support"][j] for f in per_fold]
        horizons_summary.append(
            {
                "horizon_days": float(H),
                "positive_count_min": int(min(v["positive_count"] for v in vals)),
                "positive_count_max": int(max(v["positive_count"] for v in vals)),
                "negative_count_min": int(min(v["negative_count"] for v in vals)),
                "negative_count_max": int(max(v["negative_count"] for v in vals)),
                "at_risk_ge_horizon_min": int(min(v["at_risk_ge_horizon_count"] for v in vals)),
                "min_censoring_survival_used_min": float(min(v["min_censoring_survival_used"] for v in vals)),
                "max_ipcw_weight_max": float(max(v["max_ipcw_weight"] for v in vals)),
                "effective_sample_size_total_min": float(min(v["effective_sample_size_total"] for v in vals)),
                "effective_sample_size_fraction_min": float(min(v["effective_sample_size_fraction"] for v in vals)),
                "all_folds_supported": bool(all(v["supported"] for v in vals)),
            }
        )
    pwe_interval_summary = []
    for j in range(len(INTERVAL_BOUNDARIES) - 1):
        rows = [f["pwe_person_period_support"]["intervals"][j] for f in per_fold]
        pwe_interval_summary.append(
            {
                "interval_index": j + 1,
                "interval_start_day": float(INTERVAL_BOUNDARIES[j]),
                "interval_end_day": float(INTERVAL_BOUNDARIES[j + 1]),
                "progression_events_min": int(min(r["progression_events_in_interval"] for r in rows)),
                "progression_events_max": int(max(r["progression_events_in_interval"] for r in rows)),
                "at_risk_min": int(min(r["at_risk_at_interval_start"] for r in rows)),
                "all_folds_supported": bool(all(r["supported"] for r in rows)),
            }
        )
    pseudo_min_at_risk = int(min(f["pseudo_rmst730_support"]["support"].get("at_risk_at_horizon_ge", 0) for f in per_fold))
    pseudo_min_events = int(min(f["pseudo_rmst730_support"]["support"].get("observed_events_at_or_before_horizon", 0) for f in per_fold))
    return {
        **_base_report(context),
        "stage": "Stage A horizon and target support audit using training outcomes only",
        "horizons_days": [float(h) for h in HORIZONS],
        "interval_boundaries_days": [float(b) for b in INTERVAL_BOUNDARIES],
        "training_outcomes_only": True,
        "validation_or_confirmation_outcomes_used": False,
        "fail_closed_policy": {
            "rule": "Any unsupported horizon/interval/pseudo target on a training fold marks the candidate-fold invalid; no grid change, substitution, clipping or outcome-driven modification is permitted.",
            "unsupported_policy": "fail_closed_candidate_fold_invalid_no_grid_change",
        },
        "support_policies": {
            "ipcw": ipcw_policy,
            "piecewise_exponential": pwe_policy,
            "pseudo_rmst730": pseudo_policy,
        },
        "folds_checked": len(per_fold),
        "all_horizons_and_targets_supported": bool(all_supported),
        "ipcw_horizon_summary": horizons_summary,
        "pwe_interval_summary": pwe_interval_summary,
        "pwe_all_folds_supported": bool(all(f["pwe_person_period_support"]["supported"] for f in per_fold)),
        "pseudo_rmst730_all_folds_supported": bool(all(f["pseudo_rmst730_support"]["supported"] for f in per_fold)),
        "pseudo_rmst730_min_at_risk": pseudo_min_at_risk,
        "pseudo_rmst730_min_observed_events_by_horizon": pseudo_min_events,
        "per_fold": per_fold,
        "interpretation": "All support checks use frozen outer-training outcomes only; fail-closed thresholds are predeclared and no horizon was modified based on results.",
    }


def build_novelty_audit(context: M13Context) -> dict[str, Any]:
    reviewed_paths = [
        "reports/M6_advanced_survival_modeling.md",
        "reports/m6_cv_results.json",
        "reports/M8A_foundation_model_research.md",
        "reports/m8a_cv_results.json",
        "reports/M9_1_robust_ensemble_research.md",
        "reports/M9_2_variance_reduced_survival_ensemble.md",
        "reports/M9_3_complementary_survival_models.md",
        "reports/M9_4B_confirmation_evaluation.md",
        "reports/M12B_survival_aware_augmentation.md",
        "reports/M12C_clinical_information_recovery.md",
        "configs/k03_calibration.json",
        "configs/m8a_foundation_models.json",
        "configs/m9_ensemble_research.json",
        "configs/m12c_clinical_information_recovery.json",
    ]
    reviewed = [
        {"path": rel, "sha256": sha256_file(context.repo_root / rel)}
        for rel in reviewed_paths if (context.repo_root / rel).is_file()
    ]
    return {
        **_base_report(context),
        "stage": "Stage A scientific specification and novelty audit before new model fitting",
        "reviewed_previous_work": reviewed,
        "prior_methods_reviewed": {
            "M6_linear_piecewise_exponential": "Accepted M6 evaluated linear/spline piecewise-exponential RMST/PH-style survival models (lifelines/parametric linear hazard structure), not nonlinear tree-based Poisson hazards.",
            "M8A_discrete_time_neural": "Accepted M8A neural discrete-time comparator used a neural network with logistic discrete hazards; it was not XGBoost count:poisson exposure-weighted piecewise-exponential hazard learning.",
            "M8A_M9_tabicl_pseudo_rmst": "Accepted M8A/M9 TabICLv2 used foundation-model in-context regression on training-only KM jackknife RMST pseudo-observations (horizons 365/730/1095); M13 tests a native CPU tree XGBoost regressor on the same accepted target representation at fixed 730 days without foundation-model dependencies.",
            "M9_foundation_ensembles": "M9 evaluated fixed weighted TabICL/K03 ensembles and M9.3 CatBoost/RSF/ExtraTrees components; M13 uses different objectives (IPCW multi-horizon binary, nonlinear PWE count:poisson, pseudo-RMST tree) and fixed complementary uncertainty evaluation.",
            "M12B_synthetic_augmentation": "M12B tested synthetic augmentation/representation; M13 uses real training rows only and adds no synthetic records.",
            "M12C_feature_recovery": "M12C expanded raw clinical features (toxicity/prior/history/interactions); M13 explicitly adds no new raw features and reuses only accepted COMPACT clinical_baseline+ECOG and TRANSFER F_SHARED_TRANSFER_V2 representations.",
        },
        "proposed_novel_components": {
            "family_A_ipcw_multi_horizon_xgb": {
                "novelty": "First M13 censoring-aware multi-horizon nonlinear XGBoost binary progression probability estimator with marginal training-only KM censoring weights, explicit horizon/tie conventions, deterministic monotone projection and trapezoidal RMST through Day 1095; distinct from K03 scalar AFT/Cox/ranking objectives and M8A neural discrete-time hazards.",
                "inputs": "Accepted COMPACT or TRANSFER fold-local M5 encoded representations.",
                "horizons": [float(h) for h in HORIZONS],
                "objective": "binary:logistic per horizon with IPCW weights; censored at or before H excluded and never labeled negative",
                "risk": "negative trapezoidal RMST through 1095 using projected survival and S(0)=1",
            },
            "family_B_piecewise_exponential_xgb": {
                "novelty": "First accepted-campaign nonlinear person-period XGBoost count:poisson piecewise-exponential hazard model with actual-exposure weights, nonlinear covariate x interval-time interactions and exact piecewise-exponential survival/RMST integration; distinct from M6 linear piecewise-exponential models and M8A neural discrete-time logistic hazards.",
                "inputs": "Accepted COMPACT or TRANSFER fold-local M5 encoded representations plus interval index/midpoint days.",
                "intervals": [float(b) for b in INTERVAL_BOUNDARIES],
                "objective": "count:poisson with label=event/exposure and weight=exposure yielding exact exposure*hazard-event*log(hazard) likelihood",
                "risk": "negative exact piecewise-exponential RMST through 1095",
            },
            "family_C_pseudo_rmst_xgb": {
                "novelty": "Native CPU XGBoost regression on the accepted M8A/M9 training-only Kaplan-Meier jackknife RMST pseudo-observation target at horizon 730 on accepted COMPACT features; preserves the alternative censoring-aware target while removing foundation-model dependencies.",
                "inputs": "Accepted COMPACT fold-local M5 encoded representation.",
                "target": "unclipped training-only KM jackknife pseudo-RMST730 using accepted support policy",
                "risk": "negative predicted pseudo-RMST",
            },
        },
        "predeclared_panel": [dict(p) for p in context.config["candidate_panel"]],
        "frozen_methods": {
            "horizons_days": [float(h) for h in HORIZONS],
            "interval_boundaries_days": [float(b) for b in INTERVAL_BOUNDARIES],
            "feature_representations": ["COMPACT", "TRANSFER"],
            "no_new_raw_features": True,
            "preprocessing": dict(context.config["preprocessing"]),
            "ipcw_model_params": dict(context.config["methods"]["ipcw_multi_horizon"]["model_params"]),
            "pwe_model_params": dict(context.config["methods"]["piecewise_exponential_xgb"]["model_params"]),
            "pseudo_model_params": dict(context.config["methods"]["pseudo_rmst_xgb"]["model_params"]),
            "ensemble_weights": dict(ENSEMBLE_WEIGHTS),
            "ensemble_normalization": "new component raw risk normalized by its own real outer-training-only ECDF reference; K03 reference already normalized; no validation-rank normalization and no second normalization of ensemble weighted average",
            "no_hyperparameter_horizon_weight_seed_or_feature_search": True,
        },
        "evaluation_rules_locked": {
            "primary_metric": context.config["validation"]["primary_metric"],
            "stage_b_folds": context.config["validation"]["stage_b_fold_keys"],
            "stage_b_routes": dict(context.config["stage_b_rules"]),
            "stage_c_routes": dict(context.config["stage_c_rules"]),
            "stress_scenarios": list(ALL_SCENARIOS),
            "bootstrap": {"n_resamples": 2000, "seed": 3201, "fixed_oof_common_weights": True},
        },
        "references": {
            "k03_exact_reference_reproduced": context.reference_metrics["all_reference_checks_passed"],
            "k03_expected": dict(EXPECTED_K03_REFERENCE),
            "k03_reconstructed_clean_primary": context.reference_metrics["reconstructed_clean_primary"],
            "k03_reconstructed_repeat_2027_primary": context.reference_metrics["reconstructed_repeat_means"]["2027"],
            "k03_reconstructed_worst_frozen_primary": context.reference_metrics["reconstructed_worst_frozen_primary"],
            "k03_reconstructed_mean_frozen_primary": context.reference_metrics["reconstructed_mean_frozen_primary"],
        },
        "limitations": [
            "All models are exploratory on the previously used 974-patient development partition; frozen repeated folds are dependent and not independent confirmation.",
            "No clinical-trial outcomes or official combined score are available locally; registry C-index is not a trial-performance estimate.",
            "IPCW relies on marginal non-informative censoring; piecewise-exponential models assume piecewise-constant hazard and correct covariate specification; pseudo-RMST relies on marginal KM non-informative censoring.",
            "No external data, GPU, confirmation partition, full-data refit, notebook or submission is used.",
        ],
    }


# ---------------------------------------------------------------------------
# Fold-local feature representation contexts and candidate model fits
# ---------------------------------------------------------------------------


@dataclass
class RepFoldContext:
    rep_name: str
    raw_columns: tuple[str, ...]
    feature_names: tuple[str, ...]
    preprocessor: M5ClinicalPreprocessor
    X_train: np.ndarray
    X_val_clean: np.ndarray
    X_val_stress: dict[str, np.ndarray]
    stress_same_as_clean: dict[str, bool]
    encoded_feature_count: int
    acquisition_restricted: bool


def _clean_rep_dataset(context: M13Context, rep_name: str):
    cache = getattr(context, "_rep_dataset_cache", None)
    if cache is None:
        cache = {}
        setattr(context, "_rep_dataset_cache", cache)
    if rep_name in cache:
        return cache[rep_name]
    rep_cfg = context.config["feature_representations"][rep_name]
    ds = build_m5_feature_dataset(
        context.dev_sources,
        feature_space=rep_cfg.get("feature_space"),
        blocks=list(rep_cfg["blocks"]) if rep_cfg.get("blocks") is not None else None,
        acquisition_restricted=True,
    )
    if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(context.dev_ids):
        raise M13ExperimentError(f"Clean {rep_name} feature alignment mismatch")
    cache[rep_name] = ds
    return ds


def build_rep_fold_context(context: M13Context, key: tuple[int, int], rep_name: str) -> RepFoldContext:
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    clean_raw = context.compact_raw_frames["clean"] if rep_name == "COMPACT" else context.transfer_raw_frames["clean"]
    clean_ds = _clean_rep_dataset(context, rep_name)
    cols = list(clean_ds.X.columns)
    manifest = clean_ds.manifest
    train_raw = _slice_by_ids(clean_raw, train_ids, context.dev_ids)
    val_raw = _slice_by_ids(clean_raw, val_ids, context.dev_ids)
    pre = _make_m5_preprocessor(cols, manifest, context)
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m13_prep:{rep_name}:{key}")
    guard.assert_fit_ids(train_ids)
    pre.fit(train_raw)
    context.preprocessor_fit_count += 1
    X_train_df = pre.transform(train_raw).reset_index(drop=True)
    X_val_df = pre.transform(val_raw).reset_index(drop=True)
    feature_names = tuple(str(c) for c in X_train_df.columns)
    X_train = X_train_df.to_numpy(dtype=float)
    X_val_clean = X_val_df.to_numpy(dtype=float)
    stress_frames = context.compact_raw_frames if rep_name == "COMPACT" else context.transfer_raw_frames
    X_val_stress: dict[str, np.ndarray] = {}
    stress_same: dict[str, bool] = {}
    clean_frame = clean_raw
    for sid in ALL_SCENARIOS:
        frame = stress_frames[sid]
        if frame is clean_frame or frame.equals(clean_frame):
            X_val_stress[sid] = X_val_clean
            stress_same[sid] = True
            continue
        raw_s = _slice_by_ids(frame, val_ids, context.dev_ids)
        enc = pre.transform(raw_s).reset_index(drop=True)
        arr = enc.to_numpy(dtype=float)
        if arr.shape != X_val_clean.shape:
            raise M13ExperimentError(f"Stress encoded shape mismatch {rep_name}:{sid}:{key}")
        if np.array_equal(arr, X_val_clean) or np.allclose(arr, X_val_clean, rtol=0.0, atol=1e-12, equal_nan=True):
            X_val_stress[sid] = X_val_clean
            stress_same[sid] = True
        else:
            X_val_stress[sid] = arr
            stress_same[sid] = False
    return RepFoldContext(
        rep_name=rep_name,
        raw_columns=tuple(cols),
        feature_names=feature_names,
        preprocessor=pre,
        X_train=X_train,
        X_val_clean=X_val_clean,
        X_val_stress=X_val_stress,
        stress_same_as_clean=stress_same,
        encoded_feature_count=len(feature_names),
        acquisition_restricted=True,
    )


def _raw_training_risk_stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std_ddof0": float(np.std(arr)),
    }


def _value_list(arr: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(arr, dtype=float).reshape(-1)]


def _ipcw_fit_candidate(
    context: M13Context,
    rep: RepFoldContext,
    cid: str,
    key: tuple[int, int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    tau_train = np.asarray([context.dev_target_lookup[p][1] - 99.0 for p in train_ids], dtype=float)
    ev_train = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    ipcw_cfg = context.config["methods"]["ipcw_multi_horizon"]
    params = dict(ipcw_cfg["model_params"])
    policy = dict(ipcw_cfg["support_policy"])
    train_prob_cols: list[np.ndarray] = []
    val_prob_cols: list[np.ndarray] = []
    stress_prob_cols: dict[str, list[np.ndarray]] = {sid: [] for sid in ALL_SCENARIOS}
    horizon_support: list[dict[str, Any]] = []
    for H in HORIZONS:
        hres = build_ipcw_binary_horizon(tau_train, ev_train, float(H), policy)
        require_supported_ipcw_horizon(hres, context=f"{cid}:{key}")
        included = np.asarray(hres["included_mask"], dtype=bool)
        labels = np.asarray(hres["labels"], dtype=int)
        weights = np.asarray(hres["weights"], dtype=float)
        booster = fit_xgboost_binary_horizon(
            rep.X_train[included],
            labels[included],
            weights[included],
            params=params,
            feature_names=list(rep.feature_names),
        )
        p_train = predict_xgboost_probability(booster, rep.X_train, list(rep.feature_names))
        p_val = predict_xgboost_probability(booster, rep.X_val_clean, list(rep.feature_names))
        train_prob_cols.append(p_train)
        val_prob_cols.append(p_val)
        for sid in ALL_SCENARIOS:
            if rep.stress_same_as_clean.get(sid, False):
                p_stress = p_val
            else:
                p_stress = predict_xgboost_probability(booster, rep.X_val_stress[sid], list(rep.feature_names))
            stress_prob_cols[sid].append(p_stress)
        horizon_support.append(_compact_support_result(hres))
        if not bool(np.isfinite(p_train).all() and np.isfinite(p_val).all()):
            raise M13ExperimentError(f"Non-finite IPCW probabilities: {cid}:{key}:{H}")
    probs_train = np.column_stack(train_prob_cols)
    probs_val = np.column_stack(val_prob_cols)
    proj_train = monotone_progression_projection(probs_train)
    proj_val = monotone_progression_projection(probs_val)
    rmst_train = rmst_trapezoid_from_survival(proj_train["survival_probabilities"])
    rmst_val = rmst_trapezoid_from_survival(proj_val["survival_probabilities"])
    raw_risk_train = np.asarray(rmst_train["risk_negative_rmst"], dtype=float)
    raw_risk_val = np.asarray(rmst_val["risk_negative_rmst"], dtype=float)
    ecdf = fit_reference_ecdf(raw_risk_train)
    norm_val = np.asarray(ecdf.transform(raw_risk_val), dtype=float)
    if not bool(np.isfinite(norm_val).all()) or float(norm_val.min()) < 0.0 or float(norm_val.max()) > 1.0:
        raise M13ExperimentError("IPCW normalized validation risk invalid")
    scenario_norm: dict[str, list[float]] = {}
    stress_projection_changed: dict[str, float] = {}
    for sid in ALL_SCENARIOS:
        if rep.stress_same_as_clean.get(sid, False):
            scenario_norm[sid] = _value_list(norm_val)
            continue
        probs_s = np.column_stack(stress_prob_cols[sid])
        proj_s = monotone_progression_projection(probs_s)
        rmst_s = rmst_trapezoid_from_survival(proj_s["survival_probabilities"])
        risk_s = np.asarray(rmst_s["risk_negative_rmst"], dtype=float)
        norm_s = np.asarray(ecdf.transform(risk_s), dtype=float)
        if not bool(np.isfinite(norm_s).all()) or float(norm_s.min()) < 0.0 or float(norm_s.max()) > 1.0:
            raise M13ExperimentError(f"IPCW stress normalized risk invalid: {cid}:{sid}:{key}")
        scenario_norm[sid] = _value_list(norm_s)
        stress_projection_changed[sid] = float(proj_s["monotone_transformed_fraction"])
    diagnostics = {
        "family": "A_ipcw_multi_horizon_xgb",
        "horizons_days": [float(h) for h in HORIZONS],
        "training_horizon_support": horizon_support,
        "projection_checks": proj_val["checks"],
        "raw_progression_probability_min": proj_val["raw_min"],
        "raw_progression_probability_max": proj_val["raw_max"],
        "monotone_transformed_fraction": proj_val["monotone_transformed_fraction"],
        "survival_finite_bounded_nonincreasing": bool(
            np.isfinite(proj_val["survival_probabilities"]).all()
            and (proj_val["survival_probabilities"] >= 0.0).all()
            and (proj_val["survival_probabilities"] <= 1.0).all()
            and (np.diff(proj_val["survival_probabilities"], axis=1) <= 1e-12).all()
        ),
        "rmst_finite_positive_bounded": bool(
            np.isfinite(rmst_val["rmst_days"]).all()
            and rmst_val["rmst_days"].min() >= 0.0
            and rmst_val["rmst_days"].max() <= TERMINAL_HORIZON_DAYS + 1e-9
        ),
        "risk_definition": "negative trapezoidal RMST through Day 1095 over fixed horizons with S(0)=1",
        "survival_curves_clean_at_horizons": [[float(x) for x in row] for row in proj_val["survival_probabilities"]],
        "training_reference_risk_stats": _raw_training_risk_stats(raw_risk_train),
        "stress_monotone_transformed_fraction": stress_projection_changed,
    }
    return {
        "candidate_id": cid,
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "family": "A_ipcw_multi_horizon_xgb",
        "representation": rep.rep_name,
        "model_params": params,
        "training_reference_size": int(len(train_ids)),
        "ecdf_normalization_reference": "real outer-training rows only; training_reference_empirical_cdf_midrank",
        "clean_predictions": _value_list(norm_val),
        "scenario_predictions": scenario_norm,
        "survival_curves_clean": [[float(x) for x in row] for row in proj_val["survival_probabilities"]],
        "diagnostics": diagnostics,
        "fit_runtime_seconds": float(time.perf_counter() - t0),
    }


def _pwe_interval_support(records: PersonPeriodData, policy: Mapping[str, Any]) -> dict[str, Any]:
    intervals = []
    total_events = int(records.event_indicator.sum())
    all_ok = True
    for k in range(1, len(INTERVAL_BOUNDARIES)):
        mask = records.interval_index == k
        n_start = int(mask.sum())
        n_ev = int(records.event_indicator[mask].sum())
        exp_sum = float(records.exposure_days[mask].sum())
        ok = bool(n_ev >= int(policy["min_events_per_interval"]) and n_start >= int(policy["min_at_risk_at_interval_start"]))
        all_ok = all_ok and ok
        intervals.append(
            {
                "interval_index": int(k),
                "at_risk_at_interval_start": n_start,
                "progression_events_in_interval": n_ev,
                "exposure_sum_days": exp_sum,
                "supported": ok,
            }
        )
    terminal_ok = bool(total_events >= int(policy["min_total_progression_events_by_terminal_horizon"]))
    return {
        "intervals": intervals,
        "total_progression_events_by_terminal_horizon": total_events,
        "total_exposure_days": float(records.exposure_days.sum()),
        "total_person_period_records": records.n_records,
        "zero_exposure_records": 0,
        "terminal_support_passed": terminal_ok,
        "supported": bool(all_ok and terminal_ok),
    }


def _pwe_fit_candidate(
    context: M13Context,
    rep: RepFoldContext,
    cid: str,
    key: tuple[int, int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    tau_train = np.asarray([context.dev_target_lookup[p][1] - 99.0 for p in train_ids], dtype=float)
    ev_train = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    pwe_cfg = context.config["methods"]["piecewise_exponential_xgb"]
    params = dict(pwe_cfg["model_params"])
    policy = dict(pwe_cfg["support_policy"])
    records = build_person_period_records(
        tau_train, ev_train, rep.X_train, feature_names=list(rep.feature_names)
    )
    support = _pwe_interval_support(records, policy)
    if not support["supported"]:
        raise M13HorizonSupportError(f"{cid}:{key} PWE person-period support failed: {support}")
    booster = fit_xgboost_poisson(records, params=params)
    hazards_train = predict_pwe_hazards(booster, rep.X_train, records.feature_names)
    if not bool(np.isfinite(hazards_train).all()) or bool(np.any(hazards_train < 0.0)):
        raise M13ExperimentError(f"Invalid PWE training hazards: {cid}:{key}")
    rec_train = reconstruct_piecewise_exponential(hazards_train)
    raw_risk_train = np.asarray(rec_train["risk_negative_rmst"], dtype=float)
    ecdf = fit_reference_ecdf(raw_risk_train)
    hazards_val = predict_pwe_hazards(booster, rep.X_val_clean, records.feature_names)
    rec_val = reconstruct_piecewise_exponential(hazards_val)
    norm_val = np.asarray(ecdf.transform(rec_val["risk_negative_rmst"]), dtype=float)
    if not bool(np.isfinite(norm_val).all()) or float(norm_val.min()) < 0.0 or float(norm_val.max()) > 1.0:
        raise M13ExperimentError("PWE normalized validation risk invalid")
    scenario_norm: dict[str, list[float]] = {}
    for sid in ALL_SCENARIOS:
        if rep.stress_same_as_clean.get(sid, False):
            scenario_norm[sid] = _value_list(norm_val)
            continue
        hazards_s = predict_pwe_hazards(booster, rep.X_val_stress[sid], records.feature_names)
        rec_s = reconstruct_piecewise_exponential(hazards_s)
        norm_s = np.asarray(ecdf.transform(rec_s["risk_negative_rmst"]), dtype=float)
        if not bool(np.isfinite(norm_s).all()) or float(norm_s.min()) < 0.0 or float(norm_s.max()) > 1.0:
            raise M13ExperimentError(f"PWE stress normalized risk invalid: {cid}:{sid}:{key}")
        scenario_norm[sid] = _value_list(norm_s)
    # Poission likelihood equivalence diagnostic at constant hazard 1e-3 on training records.
    const_hazard = np.full(records.n_records, 1e-3, dtype=float)
    nll_check = piecewise_exponential_nll(records, const_hazard)
    wpl_check = weighted_poisson_loss_from_labels(records.poisson_label, records.poisson_weight, const_hazard)
    diagnostics = {
        "family": "B_piecewise_exponential_xgb",
        "interval_boundaries_days": [float(b) for b in INTERVAL_BOUNDARIES],
        "person_period_support": support,
        "training_exposure_sum_days": float(records.exposure_days.sum()),
        "training_event_count": int(records.event_indicator.sum()),
        "training_poisson_weight_sum": float(records.poisson_weight.sum()),
        "hazard_training_min": float(hazards_train.min()),
        "hazard_training_max": float(hazards_train.max()),
        "hazard_validation_min": float(hazards_val.min()),
        "hazard_validation_max": float(hazards_val.max()),
        "hazards_finite_nonnegative": bool(np.isfinite(hazards_train).all() and (hazards_train >= 0.0).all() and np.isfinite(hazards_val).all() and (hazards_val >= 0.0).all()),
        "survival_finite_bounded_nonincreasing": bool(
            np.isfinite(rec_val["survival"]).all()
            and rec_val["survival"].min() >= 0.0
            and rec_val["survival"].max() <= 1.0
            and (np.diff(rec_val["survival"], axis=1) <= 1e-12).all()
        ),
        "rmst_finite_positive_bounded": bool(
            np.isfinite(rec_val["rmst_days"]).all()
            and rec_val["rmst_days"].min() >= 0.0
            and rec_val["rmst_days"].max() <= TERMINAL_HORIZON_DAYS + 1e-9
        ),
        "poisson_likelihood_equivalence_abs_error": float(abs(nll_check - wpl_check)),
        "poisson_likelihood_equivalence_verified": bool(abs(nll_check - wpl_check) < 1e-9),
        "survival_integration_method": rec_val["integration_method"],
        "survival_curves_clean_at_horizons": [[float(x) for x in row] for row in rec_val["survival"]],
        "training_reference_risk_stats": _raw_training_risk_stats(raw_risk_train),
    }
    return {
        "candidate_id": cid,
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "family": "B_piecewise_exponential_xgb",
        "representation": rep.rep_name,
        "model_params": params,
        "training_reference_size": int(len(train_ids)),
        "ecdf_normalization_reference": "real outer-training rows only; training_reference_empirical_cdf_midrank",
        "clean_predictions": _value_list(norm_val),
        "scenario_predictions": scenario_norm,
        "survival_curves_clean": [[float(x) for x in row] for row in rec_val["survival"]],
        "diagnostics": diagnostics,
        "fit_runtime_seconds": float(time.perf_counter() - t0),
    }


def _pseudo_fit_candidate(
    context: M13Context,
    rep: RepFoldContext,
    cid: str,
    key: tuple[int, int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    tau_train = np.asarray([context.dev_target_lookup[p][1] - 99.0 for p in train_ids], dtype=float)
    ev_train = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    cfg = context.config["methods"]["pseudo_rmst_xgb"]
    params = dict(cfg["model_params"])
    horizon = float(cfg["horizon_days"])
    policy = dict(cfg["support_policy"])
    target_info = fit_pseudo_rmst_targets(tau_train, ev_train, horizon, policy)
    pseudo = np.asarray(target_info["pseudo"], dtype=float)
    if not bool(np.isfinite(pseudo).all()):
        raise M13ExperimentError("Non-finite pseudo-RMST targets")
    booster = fit_xgboost_squared_error(rep.X_train, pseudo, params=params, feature_names=list(rep.feature_names))
    pred_train = predict_xgboost_regression(booster, rep.X_train, list(rep.feature_names))
    raw_risk_train = -pred_train
    ecdf = fit_reference_ecdf(raw_risk_train)
    pred_val = predict_xgboost_regression(booster, rep.X_val_clean, list(rep.feature_names))
    norm_val = np.asarray(ecdf.transform(-pred_val), dtype=float)
    if not bool(np.isfinite(norm_val).all()) or float(norm_val.min()) < 0.0 or float(norm_val.max()) > 1.0:
        raise M13ExperimentError("Pseudo-RMST normalized validation risk invalid")
    scenario_norm: dict[str, list[float]] = {}
    for sid in ALL_SCENARIOS:
        if rep.stress_same_as_clean.get(sid, False):
            scenario_norm[sid] = _value_list(norm_val)
            continue
        pred_s = predict_xgboost_regression(booster, rep.X_val_stress[sid], list(rep.feature_names))
        norm_s = np.asarray(ecdf.transform(-pred_s), dtype=float)
        if not bool(np.isfinite(norm_s).all()) or float(norm_s.min()) < 0.0 or float(norm_s.max()) > 1.0:
            raise M13ExperimentError(f"Pseudo-RMST stress normalized risk invalid: {cid}:{sid}:{key}")
        scenario_norm[sid] = _value_list(norm_s)
    diagnostics = {
        "family": "C_pseudo_rmst_xgb",
        "pseudo_rmst_horizon_days": horizon,
        "pseudo_target_support": dict(target_info["support"]),
        "pseudo_target_summary": dict(target_info["pseudo_summary"]),
        "pseudo_target_no_clipping": True,
        "censored_to_event_conversion": False,
        "training_reference_risk_stats": _raw_training_risk_stats(raw_risk_train),
    }
    return {
        "candidate_id": cid,
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "family": "C_pseudo_rmst_xgb",
        "representation": rep.rep_name,
        "model_params": params,
        "training_reference_size": int(len(train_ids)),
        "ecdf_normalization_reference": "real outer-training rows only; training_reference_empirical_cdf_midrank",
        "clean_predictions": _value_list(norm_val),
        "scenario_predictions": scenario_norm,
        "survival_curves_clean": None,
        "diagnostics": diagnostics,
        "fit_runtime_seconds": float(time.perf_counter() - t0),
    }


def fit_standalone_candidate_fold(
    context: M13Context,
    rep: RepFoldContext,
    cid: str,
    key: tuple[int, int],
) -> dict[str, Any]:
    if cid.startswith("M13_IPCW_XGB_"):
        return _ipcw_fit_candidate(context, rep, cid, key)
    if cid.startswith("M13_PWE_XGB_"):
        return _pwe_fit_candidate(context, rep, cid, key)
    if cid.startswith("M13_PSEUDO_RMST730_XGB_"):
        return _pseudo_fit_candidate(context, rep, cid, key)
    raise M13ExperimentError(f"Unsupported standalone candidate: {cid}")


def _candidate_representation(cid: str) -> str:
    if cid.endswith("_COMPACT"):
        return "COMPACT"
    if cid.endswith("_TRANSFER"):
        return "TRANSFER"
    raise M13ExperimentError(f"Cannot infer representation for {cid}")


# ---------------------------------------------------------------------------
# Stage B/C fold execution and panel aggregation
# ---------------------------------------------------------------------------


def _execute_standalone_checkpoint(
    context: M13Context,
    store: M13FoldStore,
    cid: str,
    key: tuple[int, int],
    rep_cache: dict[str, RepFoldContext],
) -> tuple[dict[str, Any], bool]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    existing = store.load_candidate(cid, key, split_fp)
    if existing is not None:
        expected_n = len(meta["val_ids"])
        if len(existing.get("clean_predictions", [])) != expected_n:
            raise M13CheckpointError(f"Checkpoint clean prediction length mismatch: {cid}:{key}")
        if set(existing.get("scenario_predictions", {})) != set(ALL_SCENARIOS):
            raise M13CheckpointError(f"Checkpoint scenario keys mismatch: {cid}:{key}")
        for sid in ALL_SCENARIOS:
            if len(existing["scenario_predictions"][sid]) != expected_n:
                raise M13CheckpointError(f"Checkpoint scenario length mismatch: {cid}:{key}:{sid}")
        return existing, True
    rep_name = _candidate_representation(cid)
    if rep_name not in rep_cache:
        rep_cache[rep_name] = build_rep_fold_context(context, key, rep_name)
    payload = fit_standalone_candidate_fold(context, rep_cache[rep_name], cid, key)
    # Validate finite bounded normalized predictions and lengths before persisting.
    expected_n = len(meta["val_ids"])
    if len(payload["clean_predictions"]) != expected_n:
        raise M13ExperimentError(f"Candidate clean prediction length mismatch: {cid}:{key}")
    arr = np.asarray(payload["clean_predictions"], dtype=float)
    if not bool(np.isfinite(arr).all()) or arr.min() < 0.0 or arr.max() > 1.0:
        raise M13ExperimentError(f"Candidate clean prediction invalid: {cid}:{key}")
    if set(payload["scenario_predictions"]) != set(ALL_SCENARIOS):
        raise M13ExperimentError(f"Candidate scenario keys mismatch: {cid}:{key}")
    for sid in ALL_SCENARIOS:
        sa = np.asarray(payload["scenario_predictions"][sid], dtype=float)
        if len(sa) != expected_n or not bool(np.isfinite(sa).all()) or sa.min() < 0.0 or sa.max() > 1.0:
            raise M13ExperimentError(f"Candidate scenario prediction invalid: {cid}:{sid}:{key}")
    saved = store.save_candidate(cid, key, split_fp, payload)
    return saved, False


def _run_standalone_components(
    context: M13Context,
    store: M13FoldStore,
    cids: Sequence[str],
    keys: Sequence[tuple[int, int]],
    *,
    campaign_start: float,
    budget_seconds: float,
    probe_key: tuple[int, int] | None = None,
    check_budget: bool = True,
) -> dict[str, Any]:
    cids_order = list(cids)
    ordered_keys = list(keys)
    if probe_key is not None and probe_key in ordered_keys:
        ordered_keys.remove(probe_key)
        ordered_keys = [probe_key] + ordered_keys
    payloads: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in cids_order}
    probe_info: dict[str, Any] = {}
    for key in ordered_keys:
        if check_budget and (time.perf_counter() - campaign_start) > budget_seconds:
            raise M13BudgetStop(
                f"M13 wall budget {budget_seconds:.0f}s exceeded before starting fold {key}; completed checkpoints are resumable"
            )
        fold_start = time.perf_counter()
        rep_cache: dict[str, RepFoldContext] = {}
        per_candidate: dict[str, float] = {}
        for cid in cids_order:
            if check_budget and (time.perf_counter() - campaign_start) > budget_seconds:
                raise M13BudgetStop(
                    f"M13 wall budget {budget_seconds:.0f}s exceeded before candidate {cid} fold {key}; checkpoints are resumable"
                )
            t_c = time.perf_counter()
            payload, _reused = _execute_standalone_checkpoint(context, store, cid, key, rep_cache)
            payloads[cid][key] = payload
            per_candidate[cid] = float(time.perf_counter() - t_c)
        fold_wall = float(time.perf_counter() - fold_start)
        if probe_key is not None and key == probe_key:
            probe_info = {
                "fold_key": [int(key[0]), int(key[1])],
                "wall_seconds_complete_fold": fold_wall,
                "peak_rss_kib_after_fold": int(_peak_rss_kib()),
                "per_candidate_runtime_seconds": per_candidate,
            }
    return {"payloads": payloads, "first_fold_probe": probe_info}


def _reference_predictions_for_keys(context: M13Context, keys: Sequence[tuple[int, int]]) -> dict[tuple[int, int], dict[str, Any]]:
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for key in keys:
        rf = context.reference_folds[key]
        val_ids = list(context.fold_index[key]["val_ids"])
        clean = np.asarray(rf["clean"], dtype=float)
        scen = {}
        for sid in ALL_SCENARIOS:
            vals = rf["scenario_predictions"].get(sid)
            if vals is None or len(vals) != len(val_ids):
                raise M13ExperimentError(
                    f"K03 reference predictions missing for new stress {sid}:{key}; ensure reference stress fit was run"
                )
            scen[sid] = np.asarray(vals, dtype=float)
        out[key] = {"clean": clean, "scenarios": scen, "val_ids": val_ids}
    return out


def _build_panel_predictions(
    context: M13Context,
    keys: Sequence[tuple[int, int]],
    standalone_payloads: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    panel_rows: Sequence[str] = PANEL_ORDER,
) -> dict[str, dict[tuple[int, int], dict[str, Any]]]:
    ref_preds = _reference_predictions_for_keys(context, keys)
    panel: dict[str, dict[tuple[int, int], dict[str, Any]]] = {REFERENCE_ID: {}}
    for key in keys:
        panel[REFERENCE_ID][key] = {
            "clean": ref_preds[key]["clean"],
            "scenarios": ref_preds[key]["scenarios"],
        }
    needed_standalones = set(c for c in STANDALONE_CANDIDATES if c in panel_rows)
    for ens in ENSEMBLE_CANDIDATES:
        if ens in panel_rows:
            needed_standalones.add(next(k for k, v in ENSEMBLE_BY_STANDALONE.items() if v == ens))
    for cid in STANDALONE_CANDIDATES:
        if cid not in needed_standalones:
            continue
        panel[cid] = {}
        if cid not in standalone_payloads:
            raise M13ExperimentError(f"Missing standalone payloads for {cid}")
        for key in keys:
            payload = standalone_payloads[cid][key]
            expected_n = len(context.fold_index[key]["val_ids"])
            clean = np.asarray(payload["clean_predictions"], dtype=float)
            if len(clean) != expected_n:
                raise M13ExperimentError(f"Standalone clean prediction length mismatch {cid}:{key}")
            scen = {}
            for sid in ALL_SCENARIOS:
                vals = payload["scenario_predictions"].get(sid)
                if vals is None or len(vals) != expected_n:
                    raise M13ExperimentError(f"Standalone scenario prediction missing {cid}:{sid}:{key}")
                scen[sid] = np.asarray(vals, dtype=float)
            panel[cid][key] = {"clean": clean, "scenarios": scen}
    for cid in ENSEMBLE_CANDIDATES:
        if cid not in panel_rows:
            continue
        component = next(k for k, v in ENSEMBLE_BY_STANDALONE.items() if v == cid)
        panel[cid] = {}
        for key in keys:
            ref = panel[REFERENCE_ID][key]
            new = panel[component][key]
            panel[cid][key] = {
                "clean": (ENSEMBLE_WEIGHTS["k03_reference"] * ref["clean"] + ENSEMBLE_WEIGHTS["new_component"] * new["clean"]),
                "scenarios": {
                    sid: (ENSEMBLE_WEIGHTS["k03_reference"] * ref["scenarios"][sid] + ENSEMBLE_WEIGHTS["new_component"] * new["scenarios"][sid])
                    for sid in ALL_SCENARIOS
                },
            }
    return {cid: preds for cid, preds in panel.items() if cid == REFERENCE_ID or cid in panel_rows}


def _score_fold_array(
    context: M13Context,
    key: tuple[int, int],
    preds: np.ndarray,
    context_label: str,
) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    expected = meta["expected"]
    pred = np.asarray(preds, dtype=float).reshape(-1)
    if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
        raise M13ExperimentError(f"{context_label}: non-finite/length-mismatched predictions at {key}")
    score = fold_registry_concordance(
        np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float),
        pred,
        np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
    )
    for field_name in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field_name == "n_patients" else field_name)
        if int(actual) != int(expected[field_name]):
            raise M13ExperimentError(f"{context_label}: fold count mismatch {field_name} at {key}")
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


def _aggregate_panel(
    context: M13Context,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
) -> dict[str, Any]:
    ref_clean_rows = []
    ref_scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
    for key in keys:
        ref = panel_predictions[REFERENCE_ID][key]
        sc = _score_fold_array(context, key, ref["clean"], f"{REFERENCE_ID}:clean")
        ref_clean_rows.append((key, sc["c_index"]))
        for sid in ALL_SCENARIOS:
            ss = _score_fold_array(context, key, ref["scenarios"][sid], f"{REFERENCE_ID}:{sid}")
            ref_scen_rows[sid].append((key, ss["c_index"]))
    ref_clean_primary, ref_repeat_means = _primary_from_rows(ref_clean_rows)
    ref_scen_primary = {sid: _primary_from_rows(rows)[0] for sid, rows in ref_scen_rows.items()}
    ref_scores = {
        "clean_primary_c_index": ref_clean_primary,
        "clean_repeat_means": {str(k): v for k, v in sorted(ref_repeat_means.items())},
        "clean_fold_scores": {f"{k[0]}:{k[1]}": float(v) for k, v in ref_clean_rows},
        "scenario_primaries": ref_scen_primary,
        "scenario_fold_scores": {
            sid: {f"{k[0]}:{k[1]}": float(v) for k, v in rows} for sid, rows in ref_scen_rows.items()
        },
    }
    aggregates: dict[str, Any] = {}
    for cid in PANEL_ORDER:
        if cid not in panel_predictions:
            continue
        clean_rows = []
        scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
        for key in keys:
            preds = panel_predictions[cid][key]
            sc = _score_fold_array(context, key, preds["clean"], f"{cid}:clean")
            clean_rows.append((key, sc["c_index"]))
            for sid in ALL_SCENARIOS:
                ss = _score_fold_array(context, key, preds["scenarios"][sid], f"{cid}:{sid}")
                scen_rows[sid].append((key, ss["c_index"]))
        clean_primary, repeat_means = _primary_from_rows(clean_rows)
        clean_folds = {f"{k[0]}:{k[1]}": float(v) for k, v in clean_rows}
        clean_deltas = {k: float(v - ref_scores["clean_fold_scores"][k]) for k, v in clean_folds.items()}
        scen_primary = {sid: _primary_from_rows(rows)[0] for sid, rows in scen_rows.items()}
        scen_folds = {sid: {f"{k[0]}:{k[1]}": float(v) for k, v in rows} for sid, rows in scen_rows.items()}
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
            "delta_vs_k03_clean": float(clean_primary - ref_scores["clean_primary_c_index"]),
            "nonnegative_fold_count_vs_k03": int(sum(1 for v in clean_deltas.values() if v >= -1e-12)),
            "scenario_primaries": scen_primary,
            "scenario_fold_scores": scen_folds,
            "scenario_deltas_vs_k03": scen_deltas,
            "worst_robustness_scenario": worst_rob,
            "worst_robustness_delta": float(scen_deltas[worst_rob]),
            "mean_robustness_delta": float(np.mean([scen_deltas[s] for s in robust])),
            "worst_existing_frozen_scenario": worst_frozen,
            "worst_existing_frozen_delta": float(scen_deltas[worst_frozen]),
            "mean_existing_frozen_delta": float(np.mean([scen_deltas[s] for s in frozen])),
            "worst_feature_block_dropout_scenario": worst_feat,
            "worst_feature_block_dropout_delta": float(scen_deltas[worst_feat]),
            "mean_feature_block_dropout_delta": float(np.mean([scen_deltas[s] for s in feat])),
            "worst_schedule_scenario": worst_sched,
            "worst_schedule_delta": float(scen_deltas[worst_sched]),
            "mean_schedule_delta": float(np.mean([scen_deltas[s] for s in sched])),
        }
    return {"reference_scores": ref_scores, "aggregates": aggregates}


def _panel_metadata(context: M13Context, cid: str) -> dict[str, Any]:
    panel = next(p for p in context.config["candidate_panel"] if p["candidate_id"] == cid)
    return {
        "role": panel["role"],
        "family": panel.get("family"),
        "representation": panel.get("representation"),
        "new_component_candidate": panel.get("new_component_candidate"),
        "ensemble_weights": panel.get("ensemble_weights"),
    }


def _route_assessment_stage_b(
    config: Mapping[str, Any],
    agg: Mapping[str, Any],
    role: str,
) -> tuple[bool, bool, list[str], list[str]]:
    rules = config["stage_b_rules"]
    cr = rules["clean_route"]
    rr = rules["robustness_route"]
    clean_reasons: list[str] = []
    clean_pass = True
    if agg["delta_vs_k03_clean"] < float(cr["clean_delta_min"]):
        clean_pass = False
        clean_reasons.append("clean_delta_below_+0.001")
    if agg["nonnegative_fold_count_vs_k03"] < int(cr["minimum_nonnegative_folds"]):
        clean_pass = False
        clean_reasons.append("fewer_than_4_nonnegative_folds")
    if agg["worst_robustness_delta"] < float(cr["worst_robustness_delta_min"]):
        clean_pass = False
        clean_reasons.append("worst_robustness_delta_below_-0.003")
    if agg["mean_robustness_delta"] < float(cr["mean_robustness_delta_min"]):
        clean_pass = False
        clean_reasons.append("mean_robustness_delta_below_-0.001")
    if agg["worst_schedule_delta"] < float(cr["worst_schedule_delta_min"]):
        clean_pass = False
        clean_reasons.append("worst_schedule_delta_below_-0.004")
    if agg["mean_schedule_delta"] < float(cr["mean_schedule_delta_min"]):
        clean_pass = False
        clean_reasons.append("mean_schedule_delta_below_-0.001")
    robust_reasons: list[str] = []
    robust_pass = True
    if agg["worst_robustness_delta"] < float(rr["worst_robustness_delta_min"]):
        robust_pass = False
        robust_reasons.append("worst_robustness_improvement_below_+0.005")
    if agg["delta_vs_k03_clean"] < float(rr["clean_delta_min"]):
        robust_pass = False
        robust_reasons.append("clean_degradation_exceeds_0.002")
    if agg["mean_robustness_delta"] < float(rr["mean_robustness_delta_min"]):
        robust_pass = False
        robust_reasons.append("mean_robustness_delta_below_-0.002")
    if agg["mean_schedule_delta"] < float(rr["mean_schedule_delta_min"]):
        robust_pass = False
        robust_reasons.append("mean_schedule_adverse")
    if agg["worst_schedule_delta"] < float(rr["worst_schedule_delta_min"]):
        robust_pass = False
        robust_reasons.append("worst_schedule_adverse")
    if role != "standalone_candidate" and role != "complementary_ensemble":
        clean_pass = False
        robust_pass = False
        clean_reasons.append("not_eligible_panel_candidate")
        robust_reasons.append("not_eligible_panel_candidate")
    return bool(clean_pass), bool(robust_pass), clean_reasons, robust_reasons


def _route_assessment_stage_c(config: Mapping[str, Any], agg: Mapping[str, Any]) -> dict[str, Any]:
    sc = config["stage_c_rules"]
    reasons_a: list[str] = []
    ok_a = True
    if agg["delta_vs_k03_clean"] < float(sc["route_a_clean_delta_min"]):
        ok_a = False
        reasons_a.append("clean_delta_below_+0.003")
    else:
        reasons_a.append("clean_delta_meets_>=+0.003")
    if agg["worst_robustness_delta"] < float(sc["route_a_worst_robustness_delta_min"]):
        ok_a = False
        reasons_a.append("worst_robustness_deterioration_exceeds_0.002")
    else:
        reasons_a.append("worst_robustness_within_0.002")
    if agg["mean_robustness_delta"] < float(sc["route_a_mean_robustness_delta_min"]):
        ok_a = False
        reasons_a.append("mean_robustness_deterioration_exceeds_0.002")
    else:
        reasons_a.append("mean_robustness_within_0.002")
    reasons_b: list[str] = []
    ok_b = True
    if agg["worst_robustness_delta"] < float(sc["route_b_worst_robustness_delta_min"]):
        ok_b = False
        reasons_b.append("worst_robustness_improvement_below_+0.005")
    else:
        reasons_b.append("worst_robustness_improvement_meets_>=+0.005")
    if agg["delta_vs_k03_clean"] < float(sc["route_b_clean_delta_min"]):
        ok_b = False
        reasons_b.append("clean_degradation_exceeds_0.002")
    else:
        reasons_b.append("clean_degradation_within_0.002")
    if agg["mean_schedule_delta"] < float(sc["route_b_mean_schedule_delta_min"]):
        ok_b = False
        reasons_b.append("mean_schedule_contradicts_materially")
    else:
        reasons_b.append("mean_schedule_within_contradiction_bound")
    if agg["worst_schedule_delta"] < float(sc["route_b_worst_schedule_delta_min"]):
        ok_b = False
        reasons_b.append("worst_schedule_below_guardrail")
    else:
        reasons_b.append("worst_schedule_within_guardrail")
    return {
        "route_a_clean_improvement": bool(ok_a),
        "route_a_reasons": reasons_a,
        "route_b_robustness_improvement": bool(ok_b),
        "route_b_reasons": reasons_b,
        "meets_either_route": bool(ok_a or ok_b),
    }


def _paired_bootstrap_panel(
    context: M13Context,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
    observed_primary: Mapping[str, float],
) -> dict[str, Any]:
    fold_specs = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        preds_by_model = {}
        for cid in model_ids:
            arr = np.asarray(panel_predictions[cid][key]["clean"], dtype=float)
            if len(arr) != len(val_ids):
                raise M13ExperimentError(f"Bootstrap prediction length mismatch {cid}:{key}")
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
    comparisons = [{"candidate": cid, "champion": REFERENCE_ID} for cid in model_ids if cid != REFERENCE_ID]
    boot = paired_patient_bootstrap(
        development_ids=context.dev_ids,
        event=np.asarray([context.dev_target_lookup[p][0] for p in context.dev_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in context.dev_ids], dtype=float),
        strata=[context.strata_by_id[p] for p in context.dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=dict(observed_primary),
        comparisons=comparisons,
        n_resamples=int(context.config["stage_c_rules"]["bootstrap"]["n_resamples"]),
        seed=int(context.config["stage_c_rules"]["bootstrap"]["seed"]),
    )
    return {
        "schema_version": "m13-paired-bootstrap-v1",
        "date": REPORT_DATE,
        "bootstrap_protocol": {
            "method": boot.get("method"),
            "bootstrap_replicates": boot.get("bootstrap_replicates"),
            "valid_replicates": boot.get("valid_replicates"),
            "skipped_degenerate_replicates": boot.get("skipped_degenerate_replicates"),
            "seed": boot.get("seed"),
            "paired_candidate_champion_resamples": boot.get("paired_candidate_champion_resamples"),
            "common_weights_across_models_and_repeats": boot.get("common_weights_across_models_and_repeats"),
            "fixed_oof_resampling_not_refitting_or_selection": boot.get("fixed_oof_resampling_not_refitting_or_selection"),
        },
        "models": boot.get("models", {}),
        "comparisons": boot.get("comparisons", []),
        "limitations": boot.get("limitations", []),
    }


def _build_stage_b_panel_report(
    context: M13Context,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    horizon_support: Mapping[str, Any],
) -> dict[str, Any]:
    agg_result = _aggregate_panel(context, keys, panel_predictions)
    ref = agg_result["reference_scores"]
    if abs(ref["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
        raise M13ExperimentError(f"Stage B K03 same-fold reference mismatch: {ref['clean_primary_c_index']}")
    model_ids = list(PANEL_ORDER)
    observed_primary = {
        cid: float(agg_result["aggregates"][cid]["clean_primary_c_index"])
        for cid in model_ids
        if cid in agg_result["aggregates"]
    }
    bootstrap = _paired_bootstrap_panel(context, keys, panel_predictions, model_ids, observed_primary)
    boot_lookup = {(c["candidate"], c["champion"]): c for c in bootstrap["comparisons"]}
    passed_rows: list[str] = []
    panel_payload: dict[str, Any] = {}
    robustness_summary: dict[str, Any] = {}
    schedule_summary: dict[str, Any] = {}
    feature_stress_summary: dict[str, Any] = {}
    for cid in model_ids:
        agg = agg_result["aggregates"][cid]
        meta = _panel_metadata(context, cid)
        clean_pass, robust_pass, clean_reasons, robust_reasons = _route_assessment_stage_b(
            context.config, agg, meta["role"]
        )
        hard_pass = bool(horizon_support.get("all_horizons_and_targets_supported")) and bool(horizon_support.get("pwe_all_folds_supported")) and bool(horizon_support.get("pseudo_rmst730_all_folds_supported"))
        passed = bool(meta["role"] != "reference" and hard_pass and (clean_pass or robust_pass))
        if passed:
            passed_rows.append(cid)
        panel_payload[cid] = {
            **agg,
            **meta,
            "hard_diagnostics_passed": hard_pass,
            "eligible_panel_candidate": meta["role"] != "reference",
            "clean_route_pass": bool(clean_pass),
            "clean_route_reasons": clean_reasons,
            "robustness_route_pass": bool(robust_pass),
            "robustness_route_reasons": robust_reasons,
            "passed_stage_b": passed,
            "bootstrap_comparison_vs_k03": boot_lookup.get((cid, REFERENCE_ID)) if cid != REFERENCE_ID else None,
        }
        robustness_summary[cid] = {
            "candidate_id": cid,
            "role": meta["role"],
            "worst_robustness_scenario": agg["worst_robustness_scenario"],
            "worst_robustness_delta": agg["worst_robustness_delta"],
            "mean_robustness_delta": agg["mean_robustness_delta"],
            "worst_existing_frozen_scenario": agg["worst_existing_frozen_scenario"],
            "worst_existing_frozen_delta": agg["worst_existing_frozen_delta"],
            "mean_existing_frozen_delta": agg["mean_existing_frozen_delta"],
            "worst_feature_block_dropout_scenario": agg["worst_feature_block_dropout_scenario"],
            "worst_feature_block_dropout_delta": agg["worst_feature_block_dropout_delta"],
            "scenarios": {
                sid: {"primary_c_index": agg["scenario_primaries"][sid], "delta_vs_k03": agg["scenario_deltas_vs_k03"][sid]}
                for sid in ALL_ROBUSTNESS_SCENARIOS
            },
        }
        schedule_summary[cid] = {
            "candidate_id": cid,
            "role": meta["role"],
            "worst_schedule_scenario": agg["worst_schedule_scenario"],
            "worst_schedule_delta": agg["worst_schedule_delta"],
            "mean_schedule_delta": agg["mean_schedule_delta"],
            "scenarios": {
                sid: {"primary_c_index": agg["scenario_primaries"][sid], "delta_vs_k03": agg["scenario_deltas_vs_k03"][sid]}
                for sid in FROZEN_SCHEDULE_SCENARIOS
            },
        }
        feature_stress_summary[cid] = {
            "candidate_id": cid,
            "role": meta["role"],
            "worst_feature_block_dropout_scenario": agg["worst_feature_block_dropout_scenario"],
            "worst_feature_block_dropout_delta": agg["worst_feature_block_dropout_delta"],
            "mean_feature_block_dropout_delta": agg["mean_feature_block_dropout_delta"],
            "scenarios": {
                sid: {"primary_c_index": agg["scenario_primaries"][sid], "delta_vs_k03": agg["scenario_deltas_vs_k03"][sid]}
                for sid in FEATURE_BLOCK_DROPOUT_STRESSES
            },
            "representation_noop_note": "Toxicity/MH/CM stresses are representation no-ops for accepted COMPACT/TRANSFER; prior stresses change TRANSFER prior-history features and are no-ops for COMPACT.",
        }
    return {
        **_base_report(context),
        "stage": "Stage B exploratory screening on five frozen repeat-2027 outer folds",
        "folds": [
            {"repeat_seed": int(k[0]), "outer_fold": int(k[1]), "split_fingerprint": context.fold_index[k]["expected"]["fingerprint"]}
            for k in keys
        ],
        "reference_k03_same_folds_primary_c_index": ref["clean_primary_c_index"],
        "reference_k03_expected_same_fold_primary": EXPECTED_K03_REFERENCE["repeat_2027_primary"],
        "reference_k03_repeat_means": ref["clean_repeat_means"],
        "reference_k03_scenario_primaries": ref["scenario_primaries"],
        "candidates": panel_payload,
        "robustness_summary": robustness_summary,
        "schedule_summary": schedule_summary,
        "feature_block_stress_summary": feature_stress_summary,
        "paired_bootstrap": bootstrap,
        "hard_diagnostics_passed": bool(horizon_support.get("all_horizons_and_targets_supported") and horizon_support.get("pwe_all_folds_supported") and horizon_support.get("pseudo_rmst730_all_folds_supported")),
        "passed_candidates": passed_rows,
        "stage_c_activation_rule": "Stage C activates iff at least one non-reference panel row passes Stage B clean or robustness route with all hard diagnostics; qualified rows are evaluated across all 15 folds.",
        "stage_c_activated": bool(passed_rows),
        "standalone_and_ensemble_reported_independently": True,
        "conclusion": (
            "Stage B qualified panel row(s): " + ", ".join(passed_rows)
            if passed_rows
            else "No non-reference panel row passed either predeclared Stage B route; campaign closed after Stage B with negative evidence and Stage C explicitly not activated."
        ),
        "limitations": [
            "Stage B results are exploratory registry development evidence on five dependent repeated folds; no trial performance or official combined score is claimed.",
            "Fixed complementary ensembles are derived from standalone components and K03 with locked weights; no weight/horizon/seed/feature search was performed.",
            "Feature-block stresses on toxicity/MH/CM are no-ops for accepted COMPACT/TRANSFER representations and are retained only as explicit representation-scope checks.",
        ],
    }


# ---------------------------------------------------------------------------
# Survival-curve, horizon and complementarity diagnostics
# ---------------------------------------------------------------------------


def _validation_horizon_ipcw_diagnostic(tau: np.ndarray, event: np.ndarray, horizon: float) -> dict[str, Any]:
    policy = {
        "min_positive_events": 1,
        "min_negative_events": 1,
        "min_at_risk_at_horizon": 1,
        "min_censoring_survival": 0.05,
        "max_ipcw_weight": 10.0,
        "min_effective_sample_size": 1.0,
    }
    return build_ipcw_binary_horizon(tau, event, horizon, policy)


def _horizon_discrimination_diagnostics(
    context: M13Context,
    keys: Sequence[tuple[int, int]],
    payload_by_cid: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for cid in model_ids:
        if cid not in payload_by_cid:
            continue
        if any(payload_by_cid[cid][k].get("survival_curves_clean") is None for k in keys if k in payload_by_cid[cid]):
            results[cid] = {"status": "not_applicable_scalar_risk_only", "reason": "No predicted survival curves stored for this model family (pseudo-RMST scalar risk)."}
            continue
        per_horizon: dict[str, list[float]] = {f"H{int(h)}": [] for h in HORIZONS}
        failures: dict[str, int] = {f"H{int(h)}": 0 for h in HORIZONS}
        fold_details = []
        for key in keys:
            if key not in payload_by_cid[cid]:
                continue
            payload = payload_by_cid[cid][key]
            val_ids = list(context.fold_index[key]["val_ids"])
            curves = payload.get("survival_curves_clean")
            if curves is None:
                continue
            surv = np.asarray(curves, dtype=float)
            if surv.shape != (len(val_ids), len(HORIZONS)):
                raise M13ExperimentError(f"Survival curve shape mismatch {cid}:{key}")
            tau = np.asarray([context.dev_target_lookup[p][1] - 99.0 for p in val_ids], dtype=float)
            event = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            fold_row = {"repeat_seed": int(key[0]), "outer_fold": int(key[1]), "horizons": {}}
            for j, H in enumerate(HORIZONS):
                hkey = f"H{int(H)}"
                diag = _validation_horizon_ipcw_diagnostic(tau, event, float(H))
                if not bool(diag.get("supported")):
                    failures[hkey] += 1
                    fold_row["horizons"][hkey] = {"available": False, "failure_reasons": diag.get("failure_reasons")}
                    continue
                labels = np.asarray(diag["labels"], dtype=int)
                weights = np.asarray(diag["weights"], dtype=float)
                inc = labels >= 0
                if not bool(inc.any()):
                    failures[hkey] += 1
                    fold_row["horizons"][hkey] = {"available": False, "failure_reasons": ["no_included_rows"]}
                    continue
                f_h = 1.0 - surv[inc, j]
                auc = weighted_binary_auc(labels[inc], f_h, weights[inc])
                if auc is None:
                    failures[hkey] += 1
                    fold_row["horizons"][hkey] = {"available": False, "failure_reasons": ["auc_undefined"]}
                    continue
                per_horizon[hkey].append(float(auc))
                fold_row["horizons"][hkey] = {
                    "available": True,
                    "ipcw_weighted_auc": float(auc),
                    "positive_count": int(np.sum(labels[inc] == 1)),
                    "negative_count": int(np.sum(labels[inc] == 0)),
                    "effective_sample_size": float(effective_sample_size(weights[inc])),
                }
            fold_details.append(fold_row)
        summary = {}
        for hkey, vals in per_horizon.items():
            summary[hkey] = {
                "fold_count_available": len(vals),
                "fold_count_unavailable": int(failures[hkey]),
                "mean_ipcw_weighted_auc": float(np.mean(vals)) if vals else None,
                "min_ipcw_weighted_auc": float(np.min(vals)) if vals else None,
                "max_ipcw_weighted_auc": float(np.max(vals)) if vals else None,
            }
        results[cid] = {
            "status": "descriptive_horizon_discrimination_from_stored_survival_curves",
            "censoring_handling": "validation-only marginal IPCW binary weights from validation censoring KM; censored<=H excluded; descriptive only and never used for model selection; official primary metric remains Harrell C-index",
            "horizons": summary,
            "fold_details": fold_details,
        }
    return {
        "schema_version": M13_REPORT_SCHEMA,
        "milestone": M13_MILESTONE,
        "date": REPORT_DATE,
        "status": "evaluated_descriptively",
        "models": results,
        "limitations": [
            "Horizon-specific IPCW AUC uses validation censoring distribution only for descriptive weighting and assumes non-informative censoring; it is not used for eligibility or tuning.",
            "Validation fold sizes are small, so early/late horizon AUC estimates are noisy and incomplete for horizons where IPCW stability fails.",
        ],
    }


def _curve_crossing_diagnostics(
    context: M13Context,
    keys: Sequence[tuple[int, int]],
    payload_by_cid: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for cid in model_ids:
        if cid not in payload_by_cid:
            continue
        if payload_by_cid[cid][next(iter(keys))].get("survival_curves_clean") is None:
            results[cid] = {"status": "not_applicable_no_curve_model"}
            continue
        folds = []
        total_pairs = 0
        crossing_pairs = 0
        for key in keys:
            if key not in payload_by_cid[cid]:
                continue
            payload = payload_by_cid[cid][key]
            val_ids = list(context.fold_index[key]["val_ids"])
            surv = np.asarray(payload["survival_curves_clean"], dtype=float)
            tau = np.asarray([context.dev_target_lookup[p][1] - 99.0 for p in val_ids], dtype=float)
            ev = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            # Official comparable pairs operate on original times; build_comparable_pairs is shift invariant.
            a_idx, b_idx = build_comparable_pairs(ev, np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float))
            n_pairs = int(len(a_idx))
            if n_pairs == 0:
                folds.append({"repeat_seed": int(key[0]), "outer_fold": int(key[1]), "comparable_pairs": 0, "crossing_pairs": 0, "crossing_fraction": None})
                continue
            diff = surv[a_idx] - surv[b_idx]
            pos = (diff > 1e-12).any(axis=1)
            neg = (diff < -1e-12).any(axis=1)
            cross = pos & neg
            c = int(cross.sum())
            total_pairs += n_pairs
            crossing_pairs += c
            folds.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "comparable_pairs": n_pairs,
                    "crossing_pairs": c,
                    "crossing_fraction": float(c / n_pairs),
                }
            )
        valid_folds = [f for f in folds if f["crossing_fraction"] is not None]
        results[cid] = {
            "status": "evaluated_descriptively",
            "crossing_frequency_definition": "fraction of official comparable validation pairs whose predicted survival curve difference changes sign across fixed horizon grid",
            "total_comparable_pairs": int(total_pairs),
            "total_crossing_pairs": int(crossing_pairs),
            "pooled_crossing_fraction": float(crossing_pairs / total_pairs) if total_pairs else None,
            "fold_mean_crossing_fraction": float(np.mean([f["crossing_fraction"] for f in valid_folds])) if valid_folds else None,
            "fold_min_crossing_fraction": float(np.min([f["crossing_fraction"] for f in valid_folds])) if valid_folds else None,
            "fold_max_crossing_fraction": float(np.max([f["crossing_fraction"] for f in valid_folds])) if valid_folds else None,
            "fold_details": folds,
        }
    return results


def _risk_separation_diagnostics(
    context: M13Context,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for cid in model_ids:
        if cid not in panel_predictions:
            continue
        total_pairs = 0
        signed_sum = 0.0
        abs_sum = 0.0
        positive_count = 0
        folds = []
        for key in keys:
            val_ids = list(context.fold_index[key]["val_ids"])
            risk = np.asarray(panel_predictions[cid][key]["clean"], dtype=float)
            ev = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            a_idx, b_idx = build_comparable_pairs(ev, times)
            n_pairs = int(len(a_idx))
            if n_pairs == 0:
                folds.append({"repeat_seed": int(key[0]), "outer_fold": int(key[1]), "comparable_pairs": 0})
                continue
            diff = risk[a_idx] - risk[b_idx]
            total_pairs += n_pairs
            signed_sum += float(diff.sum())
            abs_sum += float(np.abs(diff).sum())
            positive_count += int((diff > 0.0).sum())
            folds.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "comparable_pairs": n_pairs,
                    "mean_signed_risk_difference_earlier_minus_later": float(np.mean(diff)),
                    "mean_absolute_risk_difference": float(np.mean(np.abs(diff))),
                    "fraction_positive_outcome_correct": float(np.mean(diff > 0.0)),
                }
            )
        results[cid] = {
            "total_comparable_pairs": int(total_pairs),
            "pooled_mean_signed_risk_difference_earlier_minus_later": float(signed_sum / total_pairs) if total_pairs else None,
            "pooled_mean_absolute_risk_difference": float(abs_sum / total_pairs) if total_pairs else None,
            "pooled_fraction_positive_outcome_correct": float(positive_count / total_pairs) if total_pairs else None,
            "fold_details": folds,
            "definition": "normalized risk difference risk_earlier_event - risk_later_comparable_patient over official comparable pairs; positive signed difference is outcome-correct direction; absolute difference measures separation magnitude independent of direction",
        }
    return results


def _training_support_from_payloads(
    payload_by_cid: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cid in model_ids:
        if cid not in payload_by_cid:
            continue
        keys = sorted(payload_by_cid[cid])
        fam = payload_by_cid[cid][keys[0]].get("family")
        if fam == "A_ipcw_multi_horizon_xgb":
            summary = []
            for j, H in enumerate(HORIZONS):
                rows = [payload_by_cid[cid][k]["diagnostics"]["training_horizon_support"][j] for k in keys]
                summary.append(
                    {
                        "horizon_days": float(H),
                        "positive_count_min": int(min(r["positive_count"] for r in rows)),
                        "negative_count_min": int(min(r["negative_count"] for r in rows)),
                        "min_censoring_survival_used_min": float(min(r["min_censoring_survival_used"] for r in rows)),
                        "max_ipcw_weight_max": float(max(r["max_ipcw_weight"] for r in rows)),
                        "effective_sample_size_total_min": float(min(r["effective_sample_size_total"] for r in rows)),
                        "effective_sample_size_fraction_min": float(min(r["effective_sample_size_fraction"] for r in rows)),
                        "all_folds_supported": bool(all(r["supported"] for r in rows)),
                    }
                )
            out[cid] = {"family": fam, "fold_count": len(keys), "horizon_support_summary": summary}
        elif fam == "B_piecewise_exponential_xgb":
            intervals = []
            for j in range(len(INTERVAL_BOUNDARIES) - 1):
                rows = [payload_by_cid[cid][k]["diagnostics"]["person_period_support"]["intervals"][j] for k in keys]
                intervals.append(
                    {
                        "interval_index": j + 1,
                        "progression_events_min": int(min(r["progression_events_in_interval"] for r in rows)),
                        "progression_events_max": int(max(r["progression_events_in_interval"] for r in rows)),
                        "at_risk_min": int(min(r["at_risk_at_interval_start"] for r in rows)),
                        "all_folds_supported": bool(all(r["supported"] for r in rows)),
                    }
                )
            out[cid] = {
                "family": fam,
                "fold_count": len(keys),
                "intervals": intervals,
                "poisson_likelihood_equivalence_verified_all_folds": bool(all(payload_by_cid[cid][k]["diagnostics"]["poisson_likelihood_equivalence_verified"] for k in keys)),
                "hazards_finite_nonnegative_all_folds": bool(all(payload_by_cid[cid][k]["diagnostics"]["hazards_finite_nonnegative"] for k in keys)),
                "survival_finite_bounded_nonincreasing_all_folds": bool(all(payload_by_cid[cid][k]["diagnostics"]["survival_finite_bounded_nonincreasing"] for k in keys)),
            }
        elif fam == "C_pseudo_rmst_xgb":
            rows = [payload_by_cid[cid][k]["diagnostics"] for k in keys]
            out[cid] = {
                "family": fam,
                "fold_count": len(keys),
                "horizon_days": 730.0,
                "min_at_risk_at_horizon": int(min(r["pseudo_target_support"]["at_risk_at_horizon_ge"] for r in rows)),
                "min_observed_events_at_or_before_horizon": int(min(r["pseudo_target_support"]["observed_events_at_or_before_horizon"] for r in rows)),
                "all_folds_supported": bool(all(r["pseudo_target_support"]["supported"] for r in rows)),
                "pseudo_values_never_clipped": bool(all(r["pseudo_target_no_clipping"] for r in rows)),
                "pseudo_min_min": float(min(r["pseudo_target_summary"]["min"] for r in rows)),
                "pseudo_max_max": float(max(r["pseudo_target_summary"]["max"] for r in rows)),
                "count_below_zero_total": int(sum(r["pseudo_target_summary"]["count_below_zero"] for r in rows)),
                "count_above_horizon_total": int(sum(r["pseudo_target_summary"]["count_above_horizon"] for r in rows)),
            }
    return out


def _compute_complementarity(
    context: M13Context,
    keys: Sequence[tuple[int, int]],
    panel_predictions: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
    primary_reference: str = REFERENCE_ID,
) -> dict[str, Any]:
    ref_maps = {}
    ref_meta = {}
    for key in keys:
        val_ids = sorted(context.fold_index[key]["val_ids"])
        ref_arr = np.asarray(panel_predictions[primary_reference][key]["clean"], dtype=float)
        ref_maps[key] = ref_arr
        ref_meta[key] = {
            "val_ids": val_ids,
            "times": np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float),
            "events": np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
        }
    by_candidate: dict[str, Any] = {}
    for cid in model_ids:
        if cid not in panel_predictions:
            continue
        rows = []
        for key in keys:
            val_ids = ref_meta[key]["val_ids"]
            ref = ref_maps[key]
            cand = np.asarray(panel_predictions[cid][key]["clean"], dtype=float)
            if len(cand) != len(val_ids):
                raise M13ExperimentError(f"Complementarity prediction length mismatch {cid}:{key}")
            sp = 1.0 if cid == primary_reference else within_fold_spearman(cand, ref)
            comp = pair_complementarity_metrics(candidate=cand, reference=ref, event=ref_meta[key]["events"], time=ref_meta[key]["times"])
            rows.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "n_patients": len(val_ids),
                    "within_fold_spearman_with_reference": sp,
                    **comp,
                }
            )
        sps = [r["within_fold_spearman_with_reference"] for r in rows if r["within_fold_spearman_with_reference"] is not None]
        total_pairs = sum(int(r["total_comparable_pairs"]) for r in rows)
        disagreement = sum(int(r["pair_ranking_disagreement_count"]) for r in rows)
        cand_conc = sum(float(r["candidate_concordance_on_ranking_disagreement_pairs"] or 0.0) * int(r["pair_ranking_disagreement_count"]) for r in rows)
        ref_conc = sum(float(r["reference_concordance_on_ranking_disagreement_pairs"] or 0.0) * int(r["pair_ranking_disagreement_count"]) for r in rows)
        recovered = sum(float(r["concordant_pairs_recovered_equivalent"]) for r in rows)
        lost = sum(float(r["concordant_pairs_lost_equivalent"]) for r in rows)
        by_candidate[cid] = {
            "candidate_id": cid,
            "reference_id": primary_reference,
            "fold_count": len(rows),
            "mean_within_fold_spearman_vs_reference": float(np.mean(sps)) if sps else None,
            "min_within_fold_spearman_vs_reference": float(np.min(sps)) if sps else None,
            "max_within_fold_spearman_vs_reference": float(np.max(sps)) if sps else None,
            "total_comparable_pairs": int(total_pairs),
            "total_disagreement_pairs": int(disagreement),
            "fraction_comparable_pairs_with_rank_disagreement": float(disagreement / total_pairs) if total_pairs else None,
            "concordant_pairs_recovered_equivalent_total": float(recovered),
            "concordant_pairs_lost_equivalent_total": float(lost),
            "net_concordance_change_equivalent_pairs_total": float(recovered - lost),
            "candidate_concordance_on_reference_disagreement_pairs_pooled": float(cand_conc / disagreement) if disagreement else None,
            "reference_concordance_on_disagreement_pairs_pooled": float(ref_conc / disagreement) if disagreement else None,
            "fold_details": rows,
        }
    return {
        "schema_version": M13_REPORT_SCHEMA,
        "milestone": M13_MILESTONE,
        "date": REPORT_DATE,
        "primary_reference": primary_reference,
        "fold_count": len(keys),
        "by_candidate": by_candidate,
        "scope": {
            "within_fold_only": True,
            "no_cross_fold_pooling_of_raw_risk_scores": True,
            "comparable_pair_convention": "accepted official lifelines-compatible comparable pairs",
            "no_ensemble_weight_optimization": True,
        },
        "limitations": ["Complementarity diagnostics are descriptive development-partition analyses; no weights optimized and no trial claim."],
    }


# ---------------------------------------------------------------------------
# Stage C
# ---------------------------------------------------------------------------


def _required_standalone_components(passed_rows: Sequence[str]) -> list[str]:
    req: set[str] = set()
    for row in passed_rows:
        if row in STANDALONE_CANDIDATES:
            req.add(row)
        elif row in ENSEMBLE_CANDIDATES:
            comp = next(k for k, v in ENSEMBLE_BY_STANDALONE.items() if v == row)
            req.add(comp)
        else:
            raise M13ExperimentError(f"Unknown Stage B passed panel row: {row}")
    return sorted(req, key=lambda c: STANDALONE_CANDIDATES.index(c))


def _build_stage_c_result(
    context: M13Context,
    store: M13FoldStore,
    stage_b_report: Mapping[str, Any],
    stage_b_payloads: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    *,
    campaign_start: float,
    budget_seconds: float,
    keys_c: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    passed = list(stage_b_report["passed_candidates"])
    if not passed:
        raise M13ExperimentError("Stage C requires at least one Stage B qualified row")
    required_components = _required_standalone_components(passed)
    for key in keys_c:
        _ensure_reference_new_stresses(context, store, key)
    c_run = _run_standalone_components(
        context, store, required_components, keys_c,
        campaign_start=campaign_start, budget_seconds=budget_seconds,
        probe_key=None, check_budget=True,
    )
    c_payloads = c_run["payloads"]
    panel_preds_c = _build_panel_predictions(context, keys_c, c_payloads, panel_rows=passed)
    agg_c = _aggregate_panel(context, keys_c, panel_preds_c)
    ref = agg_c["reference_scores"]
    expected = context.config["expected_k03_reference"]
    if abs(ref["clean_primary_c_index"] - expected["clean_primary"]) > 1e-9:
        raise M13ExperimentError(f"Stage C K03 clean reference mismatch: {ref['clean_primary_c_index']}")
    ref_scen = ref["scenario_primaries"]
    worst_frozen = min(FROZEN_ROBUSTNESS_SCENARIOS, key=lambda s: (ref_scen[s], s))
    if abs(ref_scen[worst_frozen] - expected["worst_frozen_primary"]) > 1e-9:
        raise M13ExperimentError("Stage C K03 worst frozen reference mismatch")
    model_ids = [REFERENCE_ID] + passed
    observed = {cid: agg_c["aggregates"][cid]["clean_primary_c_index"] for cid in model_ids}
    bootstrap = _paired_bootstrap_panel(context, keys_c, panel_preds_c, model_ids, observed)
    boot_lookup = {(c["candidate"], c["champion"]): c for c in bootstrap["comparisons"]}
    assessments: dict[str, Any] = {}
    route_assessment: dict[str, Any] = {}
    for cid in passed:
        ag = agg_c["aggregates"][cid]
        route = _route_assessment_stage_c(context.config, ag)
        route_assessment[cid] = route
        meta = _panel_metadata(context, cid)
        assessments[cid] = {
            **ag,
            **meta,
            "route_assessment": route,
            "meets_route_a": route["route_a_clean_improvement"],
            "meets_route_b": route["route_b_robustness_improvement"],
            "meets_either_route": route["meets_either_route"],
            "recommended_exploratory_improvement": route["meets_either_route"],
            "bootstrap_comparison_vs_k03": boot_lookup.get((cid, REFERENCE_ID)),
        }
    return {
        "keys": list(keys_c),
        "passed_candidates": passed,
        "required_standalone_components": required_components,
        "payloads": c_payloads,
        "panel_predictions": panel_preds_c,
        "aggregates": agg_c["aggregates"],
        "reference_scores": ref,
        "bootstrap": bootstrap,
        "assessments": assessments,
        "route_assessment": route_assessment,
    }


# ---------------------------------------------------------------------------
# Reports, CSV, Markdown and campaign entrypoint
# ---------------------------------------------------------------------------


def _build_survival_curve_diagnostics_report(
    context: M13Context,
    keys_b: Sequence[tuple[int, int]],
    stage_b_panel_preds: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    stage_b_payloads: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    horizon_support: Mapping[str, Any],
    stage_c_result: Mapping[str, Any] | None,
) -> dict[str, Any]:
    stage_b_diag = {
        "horizon_discrimination": _horizon_discrimination_diagnostics(
            context, keys_b, stage_b_payloads, STANDALONE_CANDIDATES
        ),
        "survival_curve_crossing_frequency": _curve_crossing_diagnostics(
            context, keys_b, stage_b_payloads, STANDALONE_CANDIDATES
        ),
        "risk_separation_between_comparable_pairs": _risk_separation_diagnostics(
            context, keys_b, stage_b_panel_preds, PANEL_ORDER
        ),
        "training_support_from_checkpoints": _training_support_from_payloads(
            stage_b_payloads, STANDALONE_CANDIDATES
        ),
    }
    report = {
        **_base_report(context),
        "stage": "M13 survival-curve, horizon, censoring and risk-separation diagnostics",
        "primary_metric_reminder": "Official registry Harrell C-index remains the only primary discrimination metric; all horizon/curve diagnostics are descriptive and never replace it or drive selection.",
        "training_censoring_weight_and_horizon_support": {
            "source_report": "reports/m13_horizon_support.json",
            "all_horizons_and_targets_supported": bool(horizon_support.get("all_horizons_and_targets_supported")),
            "ipcw_horizon_summary": horizon_support.get("ipcw_horizon_summary", []),
            "pwe_interval_summary": horizon_support.get("pwe_interval_summary", []),
            "pseudo_rmst730_all_folds_supported": bool(horizon_support.get("pseudo_rmst730_all_folds_supported")),
            "censoring_weight_interpretation": "IPCW weights are fitted only on outer-training outcomes per fold; min censoring survival, max weight and effective sample size are reported fail-closed; no clipping or validation outcome use.",
        },
        "stage_b_repeat_2027": stage_b_diag,
        "stage_c_activated": bool(stage_c_result is not None),
    }
    if stage_c_result is not None:
        keys_c = list(stage_c_result["keys"])
        c_payloads = stage_c_result["payloads"]
        c_component_ids = list(stage_c_result["required_standalone_components"])
        stage_c_diag = {
            "horizon_discrimination": _horizon_discrimination_diagnostics(
                context, keys_c, c_payloads, c_component_ids
            ),
            "survival_curve_crossing_frequency": _curve_crossing_diagnostics(
                context, keys_c, c_payloads, c_component_ids
            ),
            "risk_separation_between_comparable_pairs": _risk_separation_diagnostics(
                context, keys_c, stage_c_result["panel_predictions"], [REFERENCE_ID] + list(stage_c_result["passed_candidates"])
            ),
            "training_support_from_checkpoints": _training_support_from_payloads(c_payloads, c_component_ids),
        }
        report["stage_c_full_15_folds"] = stage_c_diag
        report["stage_c_component_scope"] = {
            "reported_qualified_panel_rows": list(stage_c_result["passed_candidates"]),
            "required_standalone_components_diagnosed": c_component_ids,
            "note": "Standalone component curve diagnostics may include an unqualified component only when needed to construct a Stage B-qualified fixed ensemble; reported Stage C candidate assessments contain qualified panel rows only.",
        }
    return report


def _write_candidate_comparison_csv(
    context: M13Context,
    path: Path,
    stage_b: Mapping[str, Any],
    stage_c_result: Mapping[str, Any] | None,
) -> None:
    fields = [
        "candidate_id", "role", "family", "representation", "new_component_candidate",
        "stage_b_clean_primary", "stage_b_clean_delta_vs_k03", "stage_b_nonnegative_folds",
        "stage_b_worst_robustness_delta", "stage_b_mean_robustness_delta",
        "stage_b_worst_frozen13_delta", "stage_b_worst_feature_block_delta",
        "stage_b_worst_schedule_delta", "stage_b_mean_schedule_delta",
        "stage_b_clean_route_pass", "stage_b_robustness_route_pass", "stage_b_passed",
        "stage_c_activated", "stage_c_clean_primary", "stage_c_clean_delta_vs_k03",
        "stage_c_worst_robustness_delta", "stage_c_mean_robustness_delta",
        "stage_c_worst_schedule_delta", "stage_c_mean_schedule_delta",
        "stage_c_route_a_pass", "stage_c_route_b_pass", "stage_c_recommended_exploratory_improvement",
    ]
    rows = []
    for cid in PANEL_ORDER:
        b = stage_b["candidates"][cid]
        c = stage_c_result["assessments"].get(cid) if stage_c_result is not None else None
        rows.append(
            {
                "candidate_id": cid,
                "role": b["role"],
                "family": b["family"],
                "representation": b["representation"] or "",
                "new_component_candidate": b["new_component_candidate"] or "",
                "stage_b_clean_primary": f"{b['clean_primary_c_index']:.12f}",
                "stage_b_clean_delta_vs_k03": f"{b['delta_vs_k03_clean']:+.12f}",
                "stage_b_nonnegative_folds": f"{b['nonnegative_fold_count_vs_k03']}/5",
                "stage_b_worst_robustness_delta": f"{b['worst_robustness_delta']:+.12f}",
                "stage_b_mean_robustness_delta": f"{b['mean_robustness_delta']:+.12f}",
                "stage_b_worst_frozen13_delta": f"{b['worst_existing_frozen_delta']:+.12f}",
                "stage_b_worst_feature_block_delta": f"{b['worst_feature_block_dropout_delta']:+.12f}",
                "stage_b_worst_schedule_delta": f"{b['worst_schedule_delta']:+.12f}",
                "stage_b_mean_schedule_delta": f"{b['mean_schedule_delta']:+.12f}",
                "stage_b_clean_route_pass": str(b["clean_route_pass"]),
                "stage_b_robustness_route_pass": str(b["robustness_route_pass"]),
                "stage_b_passed": str(b["passed_stage_b"]),
                "stage_c_activated": str(stage_c_result is not None),
                "stage_c_clean_primary": f"{c['clean_primary_c_index']:.12f}" if c else "",
                "stage_c_clean_delta_vs_k03": f"{c['delta_vs_k03_clean']:+.12f}" if c else "",
                "stage_c_worst_robustness_delta": f"{c['worst_robustness_delta']:+.12f}" if c else "",
                "stage_c_mean_robustness_delta": f"{c['mean_robustness_delta']:+.12f}" if c else "",
                "stage_c_worst_schedule_delta": f"{c['worst_schedule_delta']:+.12f}" if c else "",
                "stage_c_mean_schedule_delta": f"{c['mean_schedule_delta']:+.12f}" if c else "",
                "stage_c_route_a_pass": str(c["meets_route_a"]) if c else "",
                "stage_c_route_b_pass": str(c["meets_route_b"]) if c else "",
                "stage_c_recommended_exploratory_improvement": str(c["recommended_exploratory_improvement"]) if c else "",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _build_markdown_report(
    *,
    context: M13Context,
    novelty: Mapping[str, Any],
    objective: Mapping[str, Any],
    horizon_support: Mapping[str, Any],
    stage_b: Mapping[str, Any],
    stage_c_result: Mapping[str, Any] | None,
    cv_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    complementarity: Mapping[str, Any],
    domain_assessment: Mapping[str, Any],
    runtime: Mapping[str, Any],
    stop_condition: str,
) -> str:
    L: list[str] = []
    L.append("# M13 — Nonlinear Multi-Horizon and Censoring-Aware Survival Learning")
    L.append("")
    L.append(f"Date: {REPORT_DATE} | Milestone: M13 | Status: **COMPLETE locally (exploratory research)**")
    L.append("")
    L.append(f"- Starting checkpoint: `{context.config['starting_checkpoint']}`")
    L.append(f"- Locked config: `configs/m13_multihorizon_survival.json` SHA-256 `{context.config_sha}`")
    L.append(f"- Stop condition: **`{stop_condition}`**")
    L.append("- K03 and K04.1a remain immutable reference deployment solutions. CPU-only, no GPU, no new dependencies, no external data, no hidden-test or confirmation access, no full-data refit, no notebook or submission.")
    L.append("")
    L.append("## 1. Stage A — Novelty, objective verification and K03 reference")
    L.append("")
    L.append("- Reviewed accepted M6 linear piecewise-exponential models, M8A neural discrete-time comparator and TabICL pseudo-RMST adaptation, M9 foundation/CatBoost/RSF/ET ensembles, M12B synthetic augmentation and M12C feature recovery.")
    L.append("- **Family A IPCW multi-horizon XGBoost:** per-horizon binary:logistic cumulative progression probabilities with training-only marginal KM censoring weights, right-censored-at-or-before-H patients excluded (never labeled negative), deterministic monotone projection and trapezoidal negative RMST through Day 1095. Distinct from K03 scalar AFT/Cox/ranking objectives and M8A neural discrete-time hazards.")
    L.append("- **Family B nonlinear piecewise-exponential XGBoost:** person-period count:poisson exposure-weighted hazards with actual exposure weights, label=event/exposure, interval index/midpoint-time covariates, exact piecewise-exponential survival and RMST integration. Distinct from M6 linear piecewise-exponential models and M8A neural discrete-time logistic hazards.")
    L.append("- **Family C pseudo-RMST XGBoost:** native XGBoost squared-error regression on accepted M8A/M9 training-only KM jackknife RMST730 pseudo-observations (no clipping, no censored-to-event conversion); tests the alternative target without foundation-model dependencies.")
    L.append(f"- Objective/support verification checks passed: `{objective['checks']['all_checks_passed']}`; see `reports/m13_objective_verification.json` for event/censoring horizon boundaries, ties, zero-exposure rejection, exposure accounting, IPCW weight correctness, explicit support failures, likelihood equivalence, finite hazards, monotone survival, RMST accuracy, risk direction and prediction invariance.")
    L.append(f"- K03 reference reproduced exactly: clean `{context.reference_metrics['reconstructed_clean_primary']:.12f}`, repeat-2027 `{context.reference_metrics['reconstructed_repeat_means']['2027']:.12f}`, worst frozen `{context.reference_metrics['reconstructed_worst_frozen_scenario']}` `{context.reference_metrics['reconstructed_worst_frozen_primary']:.12f}`, mean frozen `{context.reference_metrics['reconstructed_mean_frozen_primary']:.12f}`, worst/mean schedule `{context.reference_metrics['reconstructed_worst_schedule_scenario']}` `{context.reference_metrics['reconstructed_worst_schedule_primary']:.12f}`/`{context.reference_metrics['reconstructed_mean_schedule_primary']:.12f}` from 45 verified M7 checkpoints + 15 schedule caches.")
    L.append(f"- Horizon/target support across all 15 training partitions: all supported `{horizon_support['all_horizons_and_targets_supported']}`; fail-closed policy applicable; no grid modification.")
    L.append("")
    L.append("## 2. Stage B — Five repeat-2027 folds")
    L.append("")
    L.append("Locked panel: `REF_K03_CLEAN`, five standalone candidates (IPCW compact/transfer, PWE compact/transfer, pseudo-RMST730 compact) and five fixed complementary ensembles `(2/3)*R_K03 + (1/3)*R_new` using each new component's real outer-training-only ECDF normalization. No weight, horizon, seed or feature search.")
    L.append("")
    L.append("| Panel row | Role | Clean primary | Δ vs K03 | Nonneg folds | Worst robustness Δ | Mean robustness Δ | Worst frozen13 Δ | Worst feature-block Δ | Worst schedule Δ | Mean schedule Δ | Clean route | Robust route | Stage B pass |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for cid in PANEL_ORDER:
        c = stage_b["candidates"][cid]
        L.append(
            f"| `{cid}` | {c['role']} | {c['clean_primary_c_index']:.12f} | {c['delta_vs_k03_clean']:+.12f} | "
            f"{c['nonnegative_fold_count_vs_k03']}/5 | {c['worst_robustness_delta']:+.12f} | {c['mean_robustness_delta']:+.12f} | "
            f"{c['worst_existing_frozen_delta']:+.12f} | {c['worst_feature_block_dropout_delta']:+.12f} | "
            f"{c['worst_schedule_delta']:+.12f} | {c['mean_schedule_delta']:+.12f} | {c['clean_route_pass']} | {c['robustness_route_pass']} | {c['passed_stage_b']} |"
        )
    L.append("")
    L.append(f"- Stage B conclusion: {stage_b['conclusion']}")
    L.append(f"- Stage C activated: **{stage_b['stage_c_activated']}** (qualified panel rows: {', '.join(stage_b['passed_candidates']) if stage_b['passed_candidates'] else 'none'}).")
    L.append("- Stress panel: 13 frozen robustness + 7 schedule + 6 feature-block dropout stresses (19 robustness total); outcomes unchanged; clean-fitted states reused for all stressed validation.")
    L.append("- Paired patient-level stratified bootstrap B=2000 seed=3201 fixed-OOF common weights reported in `reports/m13_stage_b_screening.json`; frequencies are not posterior probabilities.")
    L.append("")
    L.append("## 3. Stage C — Full repeated validation status")
    L.append("")
    if stage_c_result is None:
        L.append("- **Stage C was NOT activated** because no non-reference panel row passed Stage B route with all hard diagnostics; campaign closed after Stage B per locked rule.")
        L.append("- `m13_cv_results.json` and `m13_robustness_results.json` explicitly record `stage_c_activated: false`; no Stage C full-CV results are fabricated.")
    else:
        L.append("- Stage C activated for qualified panel rows only: " + ", ".join(stage_c_result["passed_candidates"]) + ". All 15 frozen folds and all 19 robustness + 7 schedule stresses evaluated; required standalone components: " + ", ".join(stage_c_result["required_standalone_components"]) + ".")
        for cid, ca in stage_c_result["assessments"].items():
            L.append(
                f"- `{cid}`: clean `{ca['clean_primary_c_index']:.12f}` (Δ vs K03 `{ca['delta_vs_k03_clean']:+.12f}`), worst robustness Δ `{ca['worst_robustness_delta']:+.12f}`, mean robustness Δ `{ca['mean_robustness_delta']:+.12f}`, worst/mean schedule Δ `{ca['worst_schedule_delta']:+.12f}`/`{ca['mean_schedule_delta']:+.12f}`, Route A `{ca['meets_route_a']}`, Route B `{ca['meets_route_b']}`."
            )
        L.append("- Paired bootstrap CI and fold details are in `reports/m13_cv_results.json`; no automatic promotion and no trial-performance claim.")
    L.append("")
    L.append("## 4. Robustness, survival-curve diagnostics and complementarity")
    L.append("")
    L.append("- All 13 frozen robustness, 7 schedule and 6 feature-block dropout stresses are reported in `reports/m13_robustness_results.json`; feature-block prior stresses affect TRANSFER prior-history and are no-ops for COMPACT; toxicity/MH/CM stresses are representation no-ops.")
    L.append("- Horizon-specific validation IPCW-weighted discrimination, censoring weight/ESS distributions, survival curve crossing frequency, risk separation between comparable pairs, recovered/lost K03 disagreement pairs and within-fold rank correlation are in `reports/m13_survival_curve_diagnostics.json` and `reports/m13_complementarity.json`.")
    L.append("- Horizon/curve diagnostics are descriptive only and use validation censoring distribution with documented handling; official registry C-index remains sole primary metric and no diagnostic drove selection.")
    L.append("")
    L.append("## 5. Domain specialization assessment")
    L.append("")
    L.append(f"- {domain_assessment['statement']}")
    L.append("- STUDYTYPE remains routing metadata only and is never a model predictor; no deployment routing, no public leaderboard subscore inference and no trial-performance claim are made. This is not an independent confirmation or deployment authorization.")
    L.append("")
    L.append("## 6. Runtime, resources and limitations")
    L.append("")
    L.append(f"- CPU-only fresh campaign GNU wall `{runtime['gnu_wall_hms']}` (program wall `{runtime['total_campaign_wall_seconds']:.2f} s`; preparation `{runtime['preparation_wall_seconds']:.2f} s`; Stage B `{runtime['stage_b_wall_seconds']:.2f} s`; Stage C `{runtime['stage_c_wall_seconds']:.2f} s`); peak RSS `{runtime['peak_rss_kib']} KiB` (`{runtime['peak_rss_gib']:.3f} GiB`); first complete outer-fold probe `{runtime['first_fold_probe']['wall_seconds_complete_fold']:.2f} s` / `{runtime['first_fold_probe']['peak_rss_kib_after_fold']} KiB`; initial wall-time budget 2700 s; target 2 GiB exceeded `{runtime['target_2gib_exceeded']}`; hard 10 GiB exceeded `{runtime['hard_ceiling_exceeded']}`.")
    L.append("- Versions: " + ", ".join(f"{k}={v}" for k, v in runtime["library_versions"].items()) + "; no new dependencies; Kaggle Install dependencies empty.")
    L.append("- Limitations: exploratory development-partition evidence only; dependent repeated folds and accumulated prior model-selection; marginal IPCW assumes non-informative censoring; PWE piecewise-constant hazard and pseudo-RMST KM assumptions; horizon/curve diagnostics descriptive; no clinical-trial or combined-score validation; no promotion.")
    L.append("")
    L.append("## 7. Decision and deliverables")
    L.append("")
    L.append(f"**Stop condition:** `{stop_condition}`")
    L.append("- Retain K03/K04.1a immutable; no automatic promotion, notebook generation, full-data refit, confirmation rescoring or further milestone advancement.")
    L.append("- Deliverables: `configs/m13_multihorizon_survival.json`, `reports/m13_novelty_audit.json`, `reports/m13_objective_verification.json`, `reports/m13_horizon_support.json`, `reports/m13_stage_b_screening.json`, `reports/m13_cv_results.json`, `reports/m13_robustness_results.json`, `reports/m13_survival_curve_diagnostics.json`, `reports/m13_complementarity.json`, `reports/m13_candidate_comparison.csv`, `reports/m13_runtime_resources.json`, `reports/M13_multihorizon_survival_learning.md`.")
    L.append("")
    return "\n".join(L)


def _format_hms(seconds: float) -> str:
    s = float(seconds)
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    rem = s - 3600 * h - 60 * m
    return f"{h}:{m:02d}:{rem:05.2f}"


def run_m13_campaign(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m13_multihorizon_survival.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m13",
    reports_dir: Path | str | None = None,
    budget_seconds: float | None = None,
) -> dict[str, Any]:
    campaign_start = time.perf_counter()
    t_prep = time.perf_counter()
    context = prepare_context(
        repo_root=repo_root, config_path=config_path, data_root=data_root, artifacts_root=artifacts_root
    )
    prep_wall = time.perf_counter() - t_prep
    reports_path = context.repo_root / "reports" if reports_dir is None else Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    store = M13FoldStore(context.artifacts_root, context.config_fingerprint, context.config_sha)
    budget = float(context.config["resource_policy"]["initial_campaign_wall_budget_seconds"] if budget_seconds is None else budget_seconds)
    # Stage A static verification/reports.
    t_stage_a = time.perf_counter()
    novelty = build_novelty_audit(context)
    horizon_support = build_horizon_support_report(context)
    objective_checks = run_objective_verification()
    if not bool(objective_checks["all_checks_passed"]):
        raise M13ExperimentError("Stage A synthetic objective verification failed")
    if not bool(horizon_support["all_horizons_and_targets_supported"]):
        raise M13HorizonSupportError("Predeclared horizon/target support failed on at least one training fold; fail-closed stop")
    _atomic_write_json(reports_path / "m13_novelty_audit.json", novelty)
    _atomic_write_json(reports_path / "m13_horizon_support.json", horizon_support)
    # Stage B: probe complete first fold for all standalone components before scaling.
    keys_b = [(2027, i) for i in range(5)]
    probe_key = keys_b[0]
    t_stage_b = time.perf_counter()
    probe_run = _run_standalone_components(
        context, store, STANDALONE_CANDIDATES, [probe_key],
        campaign_start=campaign_start, budget_seconds=budget,
        probe_key=probe_key, check_budget=True,
    )
    first_fold_probe = probe_run["first_fold_probe"]
    peak_after_probe = int(first_fold_probe["peak_rss_kib_after_fold"])
    target_kib = int(context.config["resource_policy"]["process_tree_memory_target_gib"] * 1024 * 1024)
    hard_kib = int(context.config["resource_policy"]["hard_process_tree_ceiling_gib"] * 1024 * 1024)
    if peak_after_probe > hard_kib:
        raise M13ResourceError(f"First complete outer fold peak RSS {peak_after_probe} KiB exceeds hard ceiling {hard_kib} KiB")
    if (time.perf_counter() - campaign_start) > budget:
        raise M13BudgetStop("Wall-time budget exceeded after first complete outer fold; checkpoints resumable")
    # Write Stage A objective verification with K03 reference + first-fold probe.
    objective_report = {
        **_base_report(context),
        "stage": "Stage A synthetic objective, support, invariance and mathematical verification",
        "checks": objective_checks,
        "k03_reference": context.reference_metrics,
        "horizontal_support_report": "reports/m13_horizon_support.json",
        "first_complete_outer_fold_probe": {
            **first_fold_probe,
            "target_2gib_exceeded": bool(peak_after_probe > target_kib),
            "hard_ceiling_exceeded": False,
        },
    }
    _atomic_write_json(reports_path / "m13_objective_verification.json", objective_report)
    # Complete remaining Stage B folds (probe checkpoints reused by store).
    rest_out = _run_standalone_components(
        context, store, STANDALONE_CANDIDATES, keys_b,
        campaign_start=campaign_start, budget_seconds=budget,
        probe_key=None, check_budget=True,
    )
    stage_b_payloads = rest_out["payloads"]
    for key in keys_b:
        _ensure_reference_new_stresses(context, store, key)
    panel_preds_b = _build_panel_predictions(context, keys_b, stage_b_payloads, PANEL_ORDER)
    stage_b_report = _build_stage_b_panel_report(context, keys_b, panel_preds_b, horizon_support)
    stage_b_wall = time.perf_counter() - t_stage_b
    # Stage C only for qualified rows.
    t_stage_c = time.perf_counter()
    stage_c_result = None
    if stage_b_report["stage_c_activated"]:
        stage_c_result = _build_stage_c_result(
            context, store, stage_b_report, stage_b_payloads,
            campaign_start=campaign_start, budget_seconds=budget,
            keys_c=sorted(context.fold_index),
        )
    stage_c_wall = time.perf_counter() - t_stage_c
    stage_a_wall = time.perf_counter() - t_stage_a
    # Diagnostics, complementarity, domain assessment.
    diagnostics = _build_survival_curve_diagnostics_report(
        context, keys_b, panel_preds_b, stage_b_payloads, horizon_support, stage_c_result
    )
    comp_stage_b = _compute_complementarity(context, keys_b, panel_preds_b, PANEL_ORDER)
    if stage_c_result is not None:
        comp_stage_c = _compute_complementarity(
            context, stage_c_result["keys"], stage_c_result["panel_predictions"],
            [REFERENCE_ID] + list(stage_c_result["passed_candidates"])
        )
        complementarity_payload = {
            **_base_report(context),
            "stage_c_activated": True,
            "stage_b_passed_candidates": stage_b_report["passed_candidates"],
            "basis": "stage B five repeat-2027 folds for all 11 panel rows; stage C all 15 frozen folds for qualified panel rows only",
            "stage_b_repeat_2027_exploratory": comp_stage_b,
            "stage_c_full_validation": comp_stage_c,
            "note": "Descriptive complementarity vs K03; no weights optimized.",
        }
    else:
        complementarity_payload = {
            **_base_report(context),
            "stage_c_activated": False,
            "stage_c_inactivation_reason": "No non-reference panel row passed Stage B; campaign closed after Stage B.",
            "stage_b_passed_candidates": [],
            "basis": "stage B five repeat-2027 folds exploratory only; Stage C not activated",
            "stage_b_repeat_2027_exploratory": comp_stage_b,
            "stage_c_full_validation": {"activated": False, "reason": "Stage C not activated."},
            "note": "Descriptive complementarity vs K03; no weights optimized.",
        }
    domain_assessment = {
        **_base_report(context),
        "status": "PROSPECTIVE_ASSESSMENT_ONLY_NO_ROUTING_IMPLEMENTED",
        "statement": "M13 does not implement deployment routing. If a genuinely improved nonlinear/horizon candidate were later validated, it could motivate evaluating a future registry-specific architecture while retaining K03 unchanged for interventional-trial patients; this remains a prospective hypothesis only.",
        "k03_unchanged_for_interventional_trial_patients": True,
        "studietype_routing_metadata_only_never_predictor": True,
        "studietype_used_as_predictor": False,
        "no_deployment_routing_implemented": True,
        "no_public_leaderboard_subscore_inference": True,
        "no_trial_performance_claim_from_registry_validation": True,
        "representation_domain_notes": {
            "COMPACT": "Accepted shared clinical-value baseline + ECOG features; any improvement here would be most portable in principle but remains registry-only evidence.",
            "TRANSFER": "Accepted acquisition-restricted F_SHARED_TRANSFER_V2 includes registry-documented prior history and longitudinal variables with uncertain trial portability; no explicit acquisition proxy features are used.",
        },
        "limitations": [
            "No trial labels are available; registry CV cannot measure interventional-trial performance or justify routing.",
            "Public leaderboard score is not decomposed into trial/registry subscores and was not used.",
            "Any registry-specific architecture would require separate predeclared validation and Owner/Architect authorization; none is authorized by M13.",
        ],
    }
    _atomic_write_json(reports_path / "m13_domain_specialization_assessment.json", domain_assessment)
    # Stop condition and CV/robustness reports.
    if stage_c_result is not None:
        any_route = any(ca["meets_either_route"] for ca in stage_c_result["assessments"].values())
        stop_condition = "M13_EXPLORATORY_IMPROVEMENT_FOUND" if any_route else "M13_NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
        cv_payload = {
            **_base_report(context),
            "stage_c_activated": True,
            "stage_b_passed_candidates": stage_b_report["passed_candidates"],
            "qualified_panel_rows_only_reported": True,
            "reference_k03_clean_primary_c_index": stage_c_result["reference_scores"]["clean_primary_c_index"],
            "reference_k03_clean_repeat_means": stage_c_result["reference_scores"]["clean_repeat_means"],
            "candidate_assessments": stage_c_result["assessments"],
            "route_assessment": stage_c_result["route_assessment"],
            "paired_comparisons": stage_c_result["bootstrap"],
            "stage_b_paired_bootstrap": stage_b_report["paired_bootstrap"],
            "domain_specialization_assessment": domain_assessment,
            "stop_condition": stop_condition,
            "limitations": [
                "All results are exploratory local registry development evidence on dependent repeated folds; no clinical-trial outcome validation or official combined score.",
                "Fixed OOF paired bootstrap B=2000 seed=3201 does not quantify model-selection uncertainty from extensive prior exploration of the development partition.",
                "IPCW/PWE/pseudo-RMST censoring and functional assumptions limit interpretation; horizon/curve diagnostics are descriptive only.",
                "No automatic promotion, notebook generation, full-data refit, confirmation rescoring or deployment routing is authorized.",
            ],
        }
        robustness_payload = {
            **_base_report(context),
            "stage_c_activated": True,
            "stage_b_passed_candidates": stage_b_report["passed_candidates"],
            "reference_k03_scenario_primaries": stage_c_result["reference_scores"]["scenario_primaries"],
            "stage_c_candidates": {
                cid: {
                    "candidate_id": cid,
                    "role": ca["role"],
                    "scenario_primaries": ca["scenario_primaries"],
                    "scenario_deltas_vs_k03": ca["scenario_deltas_vs_k03"],
                    "worst_robustness_scenario": ca["worst_robustness_scenario"],
                    "worst_robustness_delta": ca["worst_robustness_delta"],
                    "mean_robustness_delta": ca["mean_robustness_delta"],
                    "worst_existing_frozen_scenario": ca["worst_existing_frozen_scenario"],
                    "worst_existing_frozen_delta": ca["worst_existing_frozen_delta"],
                    "mean_existing_frozen_delta": ca["mean_existing_frozen_delta"],
                    "worst_feature_block_dropout_scenario": ca["worst_feature_block_dropout_scenario"],
                    "worst_feature_block_dropout_delta": ca["worst_feature_block_dropout_delta"],
                    "mean_feature_block_dropout_delta": ca["mean_feature_block_dropout_delta"],
                    "worst_schedule_scenario": ca["worst_schedule_scenario"],
                    "worst_schedule_delta": ca["worst_schedule_delta"],
                    "mean_schedule_delta": ca["mean_schedule_delta"],
                }
                for cid, ca in stage_c_result["assessments"].items()
            },
            "stage_b_robustness": stage_b_report["robustness_summary"],
            "stage_b_schedule": stage_b_report["schedule_summary"],
            "stage_b_feature_block_stress": stage_b_report["feature_block_stress_summary"],
            "note": "All 19 robustness (13 frozen + 6 feature-block) and 7 schedule stresses evaluated with clean-fitted states and unchanged outcomes; hypothetical stresses are not trial data.",
        }
    else:
        stop_condition = "M13_NEGATIVE_SCREENING_RESULT"
        cv_payload = {
            **_base_report(context),
            "stage_c_activated": False,
            "stage_c_inactivation_reason": "No non-reference panel row passed Stage B clean or robustness route with all hard diagnostics; campaign closed after Stage B per locked rule.",
            "stage_b_passed_candidates": [],
            "stage_b_clean_summary": {
                cid: {
                    "role": stage_b_report["candidates"][cid]["role"],
                    "family": stage_b_report["candidates"][cid]["family"],
                    "representation": stage_b_report["candidates"][cid]["representation"],
                    "clean_primary_c_index": stage_b_report["candidates"][cid]["clean_primary_c_index"],
                    "delta_vs_k03_clean": stage_b_report["candidates"][cid]["delta_vs_k03_clean"],
                    "nonnegative_fold_count_vs_k03": stage_b_report["candidates"][cid]["nonnegative_fold_count_vs_k03"],
                    "passed_stage_b": stage_b_report["candidates"][cid]["passed_stage_b"],
                }
                for cid in PANEL_ORDER
            },
            "stage_b_paired_bootstrap": stage_b_report["paired_bootstrap"],
            "candidate_assessments": {},
            "route_assessment": {},
            "pseudo_domain_diagnostics": {"activated": False, "reason": "Stage C not activated."},
            "component_importance_and_contribution": {"activated": False, "reason": "Stage C not activated."},
            "domain_specialization_assessment": domain_assessment,
            "stop_condition": stop_condition,
            "limitations": [
                "Stage C was not activated because no qualified panel row passed Stage B progression routes.",
                "Stage B results are exploratory registry development evidence only; no clinical-trial performance or official combined score is claimed.",
            ],
        }
        robustness_payload = {
            **_base_report(context),
            "stage_c_activated": False,
            "stage_c_inactivation_reason": "No non-reference panel row passed Stage B; Stage C full robustness/schedule not activated.",
            "stage_b_passed_candidates": [],
            "stage_b_robustness": stage_b_report["robustness_summary"],
            "stage_b_schedule": stage_b_report["schedule_summary"],
            "stage_b_feature_block_stress": stage_b_report["feature_block_stress_summary"],
            "note": "Stage C full robustness/schedule not activated; Stage B five-fold screening stress results are preserved here and in m13_stage_b_screening.json.",
        }
    # Runtime report.
    program_wall = time.perf_counter() - campaign_start
    peak_rss = int(_peak_rss_kib())
    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__,
        "xgboost": __import__("xgboost").__version__,
    }
    runtime = {
        **_base_report(context),
        "cpu_only": True,
        "no_cuda_or_gpu": True,
        "preparation_wall_seconds": float(prep_wall),
        "stage_a_wall_seconds": float(stage_a_wall),
        "stage_b_wall_seconds": float(stage_b_wall),
        "stage_c_wall_seconds": float(stage_c_wall),
        "total_campaign_wall_seconds": float(program_wall),
        "gnu_wall_hms": _format_hms(program_wall),
        "peak_rss_kib": peak_rss,
        "peak_rss_gib": float(peak_rss / (1024 * 1024)),
        "first_fold_probe": {
            **first_fold_probe,
            "target_2gib_exceeded": bool(peak_after_probe > target_kib),
            "hard_ceiling_exceeded": False,
        },
        "target_2gib_exceeded": bool(peak_rss > target_kib),
        "hard_ceiling_exceeded": bool(peak_rss > hard_kib),
        "initial_campaign_wall_budget_seconds": budget,
        "budget_exceeded": False,
        "resource_policy": dict(context.config["resource_policy"]),
        "library_versions": versions,
        "checkpoint_root_relative_ignored": str(Path(context.artifacts_root).relative_to(context.repo_root) / f"m13-{context.config_fingerprint[:16]}") if Path(context.artifacts_root).is_relative_to(context.repo_root) else str(context.artifacts_root / f"m13-{context.config_fingerprint[:16]}"),
        "preprocessor_fit_count": int(context.preprocessor_fit_count),
        "resource_notes": "Single CPU-only process; no child workers; XGBoost fixed nthread=2 per model; BLAS/OpenMP single-thread env; peak RSS is process ru_maxrss; initial wall budget 2700s with resumable checksum-verified fold checkpoints.",
    }
    # Write all deliverables.
    _atomic_write_json(reports_path / "m13_stage_b_screening.json", stage_b_report)
    _atomic_write_json(reports_path / "m13_cv_results.json", cv_payload)
    _atomic_write_json(reports_path / "m13_robustness_results.json", robustness_payload)
    _atomic_write_json(reports_path / "m13_survival_curve_diagnostics.json", diagnostics)
    _atomic_write_json(reports_path / "m13_complementarity.json", complementarity_payload)
    _atomic_write_json(reports_path / "m13_runtime_resources.json", runtime)
    _write_candidate_comparison_csv(context, reports_path / "m13_candidate_comparison.csv", stage_b_report, stage_c_result)
    md = _build_markdown_report(
        context=context, novelty=novelty, objective=objective_report,
        horizon_support=horizon_support, stage_b=stage_b_report,
        stage_c_result=stage_c_result, cv_payload=cv_payload,
        robustness_payload=robustness_payload, diagnostics=diagnostics,
        complementarity=complementarity_payload, domain_assessment=domain_assessment,
        runtime=runtime, stop_condition=stop_condition,
    )
    _atomic_write_text(reports_path / "M13_multihorizon_survival_learning.md", md)
    return {
        "milestone": M13_MILESTONE,
        "status": "COMPLETE_LOCALLY",
        "stop_condition": stop_condition,
        "config_sha256": context.config_sha,
        "stage_c_activated": bool(stage_c_result is not None),
        "stage_b_passed_candidates": stage_b_report["passed_candidates"],
        "first_complete_outer_fold_probe": first_fold_probe,
        "runtime_resources": runtime,
        "reports_written": sorted(
            [
                "reports/m13_novelty_audit.json",
                "reports/m13_objective_verification.json",
                "reports/m13_horizon_support.json",
                "reports/m13_stage_b_screening.json",
                "reports/m13_cv_results.json",
                "reports/m13_robustness_results.json",
                "reports/m13_survival_curve_diagnostics.json",
                "reports/m13_complementarity.json",
                "reports/m13_domain_specialization_assessment.json",
                "reports/m13_candidate_comparison.csv",
                "reports/m13_runtime_resources.json",
                "reports/M13_multihorizon_survival_learning.md",
            ]
        ),
    }

"""M16.1 CPU-only independent empirical Bayes survival screening runner.

Stage A: independently verify committed M16 measurement evidence/checkpoints and
apply the unchanged numerical qualification thresholds to the already implemented
independent empirical Bayes representation (qualification rule explicitly applied
after M16 measurement evidence review and before any survival outcome evaluation).

Stage B: locked three-row survival panel on five frozen repeat-2027 outer folds:
REF_K03, M16_1_LEGACY_QOL_CONTROL, M16_1_INDEPENDENT_EB. All longitudinal
population fits, fold-local preprocessing and survival fits use outer-training
patients only; validation/stress posterior summaries use each patient's remaining
permitted observations only. Stage C (complete 15 folds) is activated only if the
independent candidate passes Stage B.

Patient-level scores/checkpoints stay under ignored artifacts/m16_1/. Committed
reports are aggregate-only without patient identifiers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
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

from novartis_pfs.deployment.k03_pipeline import development_membership_sha256, load_k03_config
from novartis_pfs.features.m5_factory import M5FeatureSources, build_m5_feature_dataset, load_m5_feature_sources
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
from novartis_pfs.m16.eb import IndependentEBModel
from novartis_pfs.m16.longitudinal import (
    build_measurement_observations,
    fit_standardization,
    load_raw_tables,
)
from novartis_pfs.m16.store import M16CheckpointError, M16Store, atomic_write_json as m16_atomic_write_json
from novartis_pfs.m16.config import (
    M16_STARTING_CHECKPOINT,
    load_m16_config,
)
from novartis_pfs.m16_1.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CANDIDATE_MATCHED_CONTROL,
    CHANNELS,
    COMPONENT_C_SCENARIOS,
    EXPECTED_DELIVERABLES,
    EXPECTED_K03_REFERENCE,
    FEATURE_BLOCK_STRESSES,
    FROZEN_ROBUSTNESS,
    INDEPENDENT_BASIS,
    INDEPENDENT_CANDIDATE,
    K03_COMPONENT_M7_IDS,
    K03_COMPONENTS,
    LEGACY_CONTROL_CANDIDATE,
    M16_1_IMPLEMENTATION_VERSION,
    M16_1_MILESTONE,
    M16_1_REPORT_SCHEMA,
    M16_1_STARTING_CHECKPOINT,
    PANEL_ORDER,
    PRIOR_STRESSES,
    REFERENCE_CANDIDATE,
    SCHEDULE_STRESSES,
    M16_1ConfigError,
    canonical_json,
    load_m16_1_config,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m16_1.features import (
    FeatureError,
    build_candidate_preprocessor,
    build_feature_manifest,
    compute_eb_feature_frame,
    group_observations_by_patient,
)
from novartis_pfs.m16_1.qualification import QualificationError, verify_and_qualify_independent_representation
from novartis_pfs.m16_1.store import M16_1CheckpointError, M16_1Store, atomic_write_json, atomic_write_text, load_json
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import _build_scenario_specs
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

REPORT_DATE = "2026-12-28"


class M16_1ExperimentError(RuntimeError):
    """Invalid M16.1 experiment execution or integrity failure."""


class M16_1IntegrityError(M16_1ExperimentError):
    """Protected evidence or frozen-partition integrity failure."""


class M16_1BudgetStop(M16_1ExperimentError):
    """Campaign wall budget exceeded; completed checkpoints remain resumable."""


@dataclass
class M16_1Context:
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
    dev_sources: M5FeatureSources
    stress_sources: dict[str, M5FeatureSources]
    legacy_raw_frames: dict[str, pd.DataFrame]
    transfer_raw_frames: dict[str, pd.DataFrame]
    base_columns: list[str]
    legacy_columns: list[str]
    legacy_blocks: dict[str, str]
    transfer_blocks: dict[str, str]
    observations: pd.DataFrame
    clean_grouped: dict[str, list[tuple[str, float, float]]]
    stress_grouped: dict[str, dict[str, list[tuple[str, float, float]]]]
    stress_observations_same_as_clean: dict[str, bool]
    reference_folds: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    reference_metrics: dict[str, Any] = field(default_factory=dict)
    component_c_ready: set[tuple[int, int]] = field(default_factory=set)
    longitudinal_models: dict[tuple[int, int], tuple[IndependentEBModel, dict[str, Any]]] = field(default_factory=dict)
    m16_store: M16Store | None = None
    store: M16_1Store | None = None
    timings: dict[str, float] = field(default_factory=dict)
    cache_hits: list[str] = field(default_factory=list)
    cache_misses: list[str] = field(default_factory=list)


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _library_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "xgboost-cpu", "xgboost"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    versions["m16_1_implementation_version"] = M16_1_IMPLEMENTATION_VERSION
    return versions


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            raise M16_1ExperimentError("Non-finite numeric value in aggregate report")
        return float(value)
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    raise M16_1ExperimentError(f"Unsupported report value type: {type(value).__name__}")


def _base_report(context: M16_1Context) -> dict[str, Any]:
    return {
        "schema_version": M16_1_REPORT_SCHEMA,
        "milestone": M16_1_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "starting_checkpoint": M16_1_STARTING_CHECKPOINT,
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
    for section in ("raw_csv_files_sha256", "m16_reports_sha256", "private_reference_artifacts_sha256"):
        for rel, expected in dict(integ.get(section, {})).items():
            p = root / rel
            if not p.is_file() or sha256_file(p) != expected:
                mismatches.append(rel)
    for rel in ("configs/m16_joint_longitudinal_modeling.json", "configs/m3_validation.json", "configs/k03_calibration.json", "configs/m15_concordance_stacking.json"):
        p = root / rel
        if not p.is_file():
            mismatches.append(rel)
    if mismatches:
        raise M16_1IntegrityError(f"Protected evidence integrity failure ({len(mismatches)} files), first: {mismatches[:5]}")
    if bool(integ.get("submission_csv_must_be_absent", True)) and (root / "submission.csv").exists():
        raise M16_1IntegrityError("Repository-root submission.csv must be absent")
    return {
        "protected_tracked_files_verified": len(integ["preserved_tracked_files_sha256"]),
        "raw_csv_files_verified": len(integ["raw_csv_files_sha256"]),
        "m16_reports_verified": len(integ["m16_reports_sha256"]),
        "private_reference_artifacts_verified": len(integ.get("private_reference_artifacts_sha256", {})),
        "m16_config_sha256_verified": True,
    }


def _score_fold_preds(context: M16_1Context, key: tuple[int, int], preds: np.ndarray, label: str) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    expected = meta["expected"]
    pred = np.asarray(preds, dtype=float).reshape(-1)
    if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
        raise M16_1ExperimentError(f"{label}: non-finite/length-mismatched predictions at {key}")
    score = fold_registry_concordance(
        np.asarray([context.targets_lookup[p][1] for p in val_ids], dtype=float),
        pred,
        np.asarray([context.targets_lookup[p][0] for p in val_ids], dtype=int),
    )
    for field_name in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field_name == "n_patients" else field_name)
        if int(actual) != int(expected[field_name]):
            raise M16_1ExperimentError(f"{label}: fold count mismatch {field_name} at {key}")
    return {"c_index": float(score.c_index), "n_patients": int(score.n), "events": int(score.events), "censored": int(score.censored), "comparable_pairs": int(score.comparable_pairs)}


def _primary_from_rows(rows: Sequence[tuple[tuple[int, int], float]]) -> tuple[float, dict[int, float]]:
    by_rep: dict[int, list[float]] = {}
    for (seed, _fold), value in rows:
        by_rep.setdefault(int(seed), []).append(float(value))
    rep_means = {seed: float(np.mean(vals)) for seed, vals in by_rep.items()}
    return float(np.mean(list(rep_means.values()))), rep_means


# ---------------------------------------------------------------------------
# K03 accepted reference reconstruction
# ---------------------------------------------------------------------------

def load_reference_folds(context: M16_1Context) -> None:
    ref = context.config["reference_k03"]
    comp_order = list(K03_COMPONENTS)
    comp_map = dict(K03_COMPONENT_M7_IDS)
    tol = 1e-9
    checkpoint_count = 0
    schedule_count = 0
    folds: dict[tuple[int, int], dict[str, Any]] = {}
    clean_entries: list[tuple[tuple[int, int], float]] = []
    scen_entries: dict[str, list[tuple[tuple[int, int], float]]] = {
        sid: [] for sid in FROZEN_ROBUSTNESS + SCHEDULE_STRESSES
    }
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        split_fp = str(meta["expected"]["fingerprint"])
        comp_norm_clean: dict[str, np.ndarray] = {}
        comp_raw_clean: dict[str, np.ndarray] = {}
        comp_train_ref: dict[str, np.ndarray] = {}
        comp_frozen_norm: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in FROZEN_ROBUSTNESS}
        comp_frozen_raw_c: dict[str, np.ndarray] = {}
        normalizers: dict[str, TrainingReferenceECDF] = {}
        for comp in comp_order:
            cid = comp_map[comp]
            raw = load_m7_checkpoint(context.repo_root, ref, cid, key, split_fp)
            checkpoint_count += 1
            cmap = prediction_map(raw["clean_predictions"])
            if sorted(cmap) != val_ids:
                raise M16_1IntegrityError(f"M7 clean prediction IDs mismatch: {cid}:{key}")
            raw_clean = np.asarray([cmap[p] for p in val_ids], dtype=float)
            train_ref = np.asarray(raw["training_reference_scores"], dtype=float)
            if len(train_ref) != len(meta["train_ids"]) or not bool(np.isfinite(train_ref).all()):
                raise M16_1IntegrityError(f"M7 training reference invalid: {cid}:{key}")
            nz = TrainingReferenceECDF.fit(train_ref)
            comp_raw_clean[comp] = raw_clean
            comp_train_ref[comp] = train_ref
            comp_norm_clean[comp] = np.asarray(nz.transform(raw_clean), dtype=float)
            normalizers[comp] = nz
            if set(raw["scenario_predictions"]) != set(FROZEN_ROBUSTNESS):
                raise M16_1IntegrityError(f"M7 frozen scenario keys mismatch: {cid}:{key}")
            for sid in FROZEN_ROBUSTNESS:
                smap = prediction_map(raw["scenario_predictions"][sid])
                if sorted(smap) != val_ids:
                    raise M16_1IntegrityError(f"M7 scenario IDs mismatch: {cid}:{key}:{sid}")
                raw_arr = np.asarray([smap[p] for p in val_ids], dtype=float)
                comp_frozen_norm[sid][comp] = np.asarray(nz.transform(raw_arr), dtype=float)
                if comp == "component_c_rank_transfer":
                    comp_frozen_raw_c[sid] = raw_arr
        clean_ens = np.mean(np.vstack([comp_norm_clean[c] for c in comp_order]), axis=0)
        clean_score = _score_fold_preds(context, key, clean_ens, f"REF_K03:clean:{key}")
        clean_entries.append((key, clean_score["c_index"]))
        scenario_predictions: dict[str, np.ndarray | None] = {}
        for sid in FROZEN_ROBUSTNESS:
            ens = np.mean(np.vstack([comp_frozen_norm[sid][c] for c in comp_order]), axis=0)
            scenario_predictions[sid] = ens.astype(float)
            scen_entries[sid].append((key, _score_fold_preds(context, key, ens, f"REF_K03:{sid}:{key}")["c_index"]))
        sched = load_k03_schedule_cache(context.repo_root, ref, key, split_fp)
        schedule_count += 1
        if float(np.max(np.abs(sched["clean"] - clean_ens))) > tol:
            raise M16_1IntegrityError(f"K03 schedule cache clean mismatch: {key}")
        for sid in SCHEDULE_STRESSES:
            arr = np.asarray(sched[f"scenario_{sid}"], dtype=float)
            scenario_predictions[sid] = arr.astype(float)
            scen_entries[sid].append((key, _score_fold_preds(context, key, arr, f"REF_K03:{sid}:{key}")["c_index"]))
        for sid in FEATURE_BLOCK_STRESSES:
            if sid in PRIOR_STRESSES:
                scenario_predictions[sid] = None
            else:
                scenario_predictions[sid] = clean_ens.astype(float)
        folds[key] = {
            "clean": clean_ens,
            "clean_score": clean_score,
            "scenario_predictions": scenario_predictions,
            "val_ids": val_ids,
            "component_norm_clean": comp_norm_clean,
            "component_raw_clean": comp_raw_clean,
            "component_train_ref": comp_train_ref,
            "component_frozen_norm": comp_frozen_norm,
            "component_frozen_raw_c": comp_frozen_raw_c,
            "component_normalizers": normalizers,
        }
    if checkpoint_count != int(ref["expected_component_checkpoints"]):
        raise M16_1IntegrityError("Expected 45 M7 component checkpoints verified")
    if schedule_count != int(ref["expected_schedule_caches"]):
        raise M16_1IntegrityError("Expected 15 K03 schedule caches verified")
    clean_primary, rep_means = _primary_from_rows(clean_entries)
    frozen_primary = {sid: _primary_from_rows(scen_entries[sid])[0] for sid in FROZEN_ROBUSTNESS}
    schedule_primary = {sid: _primary_from_rows(scen_entries[sid])[0] for sid in SCHEDULE_STRESSES}
    worst_frozen = min(frozen_primary, key=lambda s: (frozen_primary[s], s))
    worst_schedule = min(schedule_primary, key=lambda s: (schedule_primary[s], s))
    mean_frozen = float(np.mean(list(frozen_primary.values())))
    mean_schedule = float(np.mean(list(schedule_primary.values())))
    exp = context.config["expected_k03_reference"]
    checks = {
        "clean_primary": abs(clean_primary - exp["clean_primary"]) <= tol,
        "repeat_2027_primary": abs(rep_means[2027] - exp["repeat_2027_primary"]) <= tol,
        "worst_frozen_scenario": worst_frozen == exp["worst_frozen_scenario"],
        "worst_frozen_primary": abs(frozen_primary[worst_frozen] - exp["worst_frozen_primary"]) <= tol,
        "mean_frozen_primary": abs(mean_frozen - exp["mean_frozen_primary"]) <= tol,
        "worst_schedule_scenario": worst_schedule == exp["worst_schedule_scenario"],
        "worst_schedule_primary": abs(schedule_primary[worst_schedule] - exp["worst_schedule_primary"]) <= 1e-8,
        "mean_schedule_primary": abs(mean_schedule - exp["mean_schedule_primary"]) <= 1e-8,
    }
    if not all(checks.values()):
        raise M16_1IntegrityError(f"K03 reference reconstruction failed: {checks}")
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


def ensure_component_c(context: M16_1Context, key: tuple[int, int]) -> dict[str, Any]:
    if key in context.component_c_ready:
        cached = context.store.load_component_c(key, str(context.fold_index[key]["expected"]["fingerprint"]))
        if cached is None:
            raise M16_1CheckpointError(f"Component C cache missing in memory: {key}")
        return cached
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = context.store.load_component_c(key, split_fp)
    if cached is not None and set(cached.get("normalized_by_scenario", {}).keys()) >= set(COMPONENT_C_SCENARIOS):
        # Fill reference prior stress predictions from cached component C.
        rf = context.reference_folds[key]
        val_ids = list(rf["val_ids"])
        for sid in PRIOR_STRESSES:
            c = np.asarray(cached["normalized_by_scenario"][sid], dtype=float)
            a = np.asarray(rf["component_norm_clean"]["component_a_aft_ecog"], dtype=float)
            b = np.asarray(rf["component_norm_clean"]["component_b_xgbcox_ecog"], dtype=float)
            rf["scenario_predictions"][sid] = ((a + b + c) / 3.0).astype(float)
        context.component_c_ready.add(key)
        context.cache_hits.append(f"component_c:{key[0]}:{key[1]}")
        return cached
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    clean_transfer = context.transfer_raw_frames["clean"]
    cols = list(clean_transfer.columns)
    train_raw = slice_by_ids(clean_transfer, train_ids, context.dev_ids)
    val_raw = slice_by_ids(clean_transfer, val_ids, context.dev_ids)
    pre = build_clean_preprocessor(cols, feature_blocks=context.transfer_blocks, extra_aux_feature=False)
    pre.fit(train_raw)
    X_train = pre.transform(train_raw)
    targets = SurvivalTargets(
        event=np.asarray([context.targets_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.targets_lookup[p][1] for p in train_ids], dtype=float),
    )
    model = fit_component_c_linear(X_train, targets, prefix=f"M16_1_COMP_C_{key[0]}_{key[1]}")
    raw_train_ref = np.asarray(model.predict(X_train), dtype=float)
    accepted_train_ref = np.asarray(context.reference_folds[key]["component_train_ref"]["component_c_rank_transfer"], dtype=float)
    diff_train = float(np.max(np.abs(raw_train_ref - accepted_train_ref)))
    norm_c = TrainingReferenceECDF.fit(raw_train_ref)
    X_val = pre.transform(val_raw)
    clean_raw = np.asarray(model.predict(X_val), dtype=float)
    accepted_clean_raw = np.asarray(context.reference_folds[key]["component_raw_clean"]["component_c_rank_transfer"], dtype=float)
    diff_clean = float(np.max(np.abs(clean_raw - accepted_clean_raw)))
    clean_norm = np.asarray(norm_c.transform(clean_raw), dtype=float)
    accepted_clean_norm = np.asarray(context.reference_folds[key]["component_norm_clean"]["component_c_rank_transfer"], dtype=float)
    diff_clean_norm = float(np.max(np.abs(clean_norm - accepted_clean_norm)))
    parity = {
        "training_reference_max_abs_diff_vs_accepted": diff_train,
        "clean_raw_prediction_max_abs_diff_vs_accepted": diff_clean,
        "clean_normalized_prediction_max_abs_diff_vs_accepted": diff_clean_norm,
        "parity_tolerance": 1e-9,
    }
    if max(diff_train, diff_clean, diff_clean_norm) > 1e-9:
        raise M16_1IntegrityError(f"K03 component C clean parity failed for {key}: {parity}")
    normalized: dict[str, list[float]] = {}
    for sid in COMPONENT_C_SCENARIOS:
        val_raw_s = slice_by_ids(context.transfer_raw_frames[sid], val_ids, context.dev_ids)
        if list(val_raw_s.columns) != cols:
            raise M16_1IntegrityError(f"Transfer stress columns mismatch for component C: {sid}")
        raw_s = np.asarray(model.predict(pre.transform(val_raw_s)), dtype=float)
        norm_s = np.asarray(norm_c.transform(raw_s), dtype=float)
        if not bool(np.isfinite(norm_s).all()):
            raise M16_1IntegrityError(f"Non-finite component C stress prediction: {key}:{sid}")
        normalized[sid] = norm_s.astype(float).tolist()
    saved = context.store.save_component_c(key, split_fp, {
        "component_c_parity": parity,
        "normalized_by_scenario": normalized,
        "reference_formula": "accepted K03 component C clean/frozen normalized predictions; schedule/prior stresses from deterministic clean-fitted accepted component C refit",
    })
    rf = context.reference_folds[key]
    for sid in PRIOR_STRESSES:
        c = np.asarray(saved["normalized_by_scenario"][sid], dtype=float)
        a = np.asarray(rf["component_norm_clean"]["component_a_aft_ecog"], dtype=float)
        b = np.asarray(rf["component_norm_clean"]["component_b_xgbcox_ecog"], dtype=float)
        rf["scenario_predictions"][sid] = ((a + b + c) / 3.0).astype(float)
    context.component_c_ready.add(key)
    context.cache_misses.append(f"component_c:{key[0]}:{key[1]}")
    return saved


def _component_c_for_scenario(context: M16_1Context, key: tuple[int, int], sid: str) -> np.ndarray:
    rf = context.reference_folds[key]
    if sid in COMPONENT_C_SCENARIOS:
        comp_c = ensure_component_c(context, key)
        return np.asarray(comp_c["normalized_by_scenario"][sid], dtype=float)
    if sid in FROZEN_ROBUSTNESS:
        return np.asarray(rf["component_frozen_norm"][sid]["component_c_rank_transfer"], dtype=float)
    # remaining feature-block 4 and clean use accepted clean component C
    return np.asarray(rf["component_norm_clean"]["component_c_rank_transfer"], dtype=float)


# ---------------------------------------------------------------------------
# Context preparation
# ---------------------------------------------------------------------------

def _same_supplementary_tables(a: Mapping[str, pd.DataFrame], b: Mapping[str, pd.DataFrame]) -> bool:
    for table in ("ECOG", "QS1", "QS2"):
        if table not in a or table not in b:
            return False
        if not a[table].equals(b[table]):
            return False
    return True


def prepare_context(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m16_1_independent_eb_survival.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m16_1",
) -> M16_1Context:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m16_1_config(cfg_path)
    verify_protected_evidence(root, config)
    fingerprint = hashlib.sha256((config_sha + "|" + M16_1_STARTING_CHECKPOINT).encode("utf-8")).hexdigest()
    art = Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root
    store = M16_1Store(art, fingerprint, config_sha)
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    contract, bundle = verify_frozen_m3_framework(
        data,
        root / config["validation"]["m3_config_path"],
        root / config["validation"]["m3_fold_manifest_path"],
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M16_1ExperimentError("Frozen development/confirmation partition mismatch")
    if development_membership_sha256(dev_ids) != config["validation"]["development_membership_sha256"]:
        raise M16_1IntegrityError("Development membership SHA mismatch")
    for path_key, sha_key in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        if sha256_file(root / config["validation"][path_key]) != config["validation"][sha_key]:
            raise M16_1IntegrityError(f"M3 validation file hash mismatch: {path_key}")
    k03_config, k03_sha = load_k03_config(root / config["reference_k03"]["config_path"])
    if k03_sha != config["reference_k03"]["config_sha256"]:
        raise M16_1IntegrityError("K03 config hash mismatch")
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
        raise M16_1IntegrityError("Frozen fold count mismatch")
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M16_1IntegrityError("Development source alignment mismatch")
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
        raise M16_1IntegrityError("Frozen robustness scenario set mismatch")
    schedule_defs = schedule_stress_catalog()
    if tuple(schedule_defs.keys()) != tuple(SCHEDULE_STRESSES):
        raise M16_1IntegrityError("Frozen schedule scenario set mismatch")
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

    # Build 55-feature legacy frame (K03 compact 30 + legacy QoL 25) for clean and all scenarios.
    probe_legacy = build_m5_feature_dataset(
        dev_sources, blocks=["clinical_baseline", "ecog", "qs1", "qs2"], acquisition_restricted=True
    )
    legacy_columns = list(probe_legacy.X.columns)
    if len(legacy_columns) != 55:
        raise M16_1IntegrityError(f"Expected 55 legacy control raw features, got {len(legacy_columns)}")
    base_columns = legacy_columns[:30]
    legacy_blocks = {str(k): str(v) for k, v in probe_legacy.manifest["feature_blocks"].items()}
    legacy_raw_frames: dict[str, pd.DataFrame] = {"clean": probe_legacy.X.reset_index(drop=True)}
    for sid in ALL_SCENARIOS:
        ds_s = build_m5_feature_dataset(
            stress_sources[sid], blocks=["clinical_baseline", "ecog", "qs1", "qs2"], acquisition_restricted=True
        )
        if tuple(str(v) for v in ds_s.alignment.patient_ids) != tuple(dev_ids):
            raise M16_1IntegrityError(f"Legacy stress feature alignment mismatch: {sid}")
        if list(ds_s.X.columns) != legacy_columns:
            raise M16_1IntegrityError(f"Legacy stress feature column order mismatch: {sid}")
        legacy_raw_frames[sid] = ds_s.X.reset_index(drop=True)
    # Build transfer frame only for clean + component C refit scenarios (schedule 7 + prior 2).
    probe_transfer = build_m5_feature_dataset(
        dev_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
    )
    transfer_columns = list(probe_transfer.X.columns)
    transfer_blocks = {str(k): str(v) for k, v in probe_transfer.manifest["feature_blocks"].items()}
    transfer_raw_frames: dict[str, pd.DataFrame] = {"clean": probe_transfer.X.reset_index(drop=True)}
    for sid in COMPONENT_C_SCENARIOS:
        ds_t = build_m5_feature_dataset(
            stress_sources[sid], feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
        )
        if tuple(str(v) for v in ds_t.alignment.patient_ids) != tuple(dev_ids):
            raise M16_1IntegrityError(f"Transfer stress feature alignment mismatch: {sid}")
        if list(ds_t.X.columns) != transfer_columns:
            raise M16_1IntegrityError(f"Transfer stress column order mismatch: {sid}")
        transfer_raw_frames[sid] = ds_t.X.reset_index(drop=True)

    # Clean and stress longitudinal observations.
    raw_tables = load_raw_tables(data, dev_ids)
    observations, _meta = build_measurement_observations(raw_tables, dev_ids)
    clean_grouped = group_observations_by_patient(observations)
    stress_grouped: dict[str, dict[str, list[tuple[str, float, float]]]] = {}
    stress_same: dict[str, bool] = {}
    clean_supp = dev_sources.supplementary_sources
    for sid in ALL_SCENARIOS:
        stressed = stress_sources[sid].supplementary_sources
        if _same_supplementary_tables(clean_supp, stressed):
            stress_grouped[sid] = clean_grouped
            stress_same[sid] = True
            continue
        rb = {t: stressed[t].copy(deep=True) for t in ("ECOG", "QS1", "QS2")}
        obs_s, _meta_s = build_measurement_observations(rb, dev_ids)
        stress_grouped[sid] = group_observations_by_patient(obs_s)
        stress_same[sid] = False

    m16_cfg_path = root / config["measurement_qualification"]["source_m16_config_path"]
    m16_cfg, m16_sha = load_m16_config(m16_cfg_path)
    m16_fp = hashlib.sha256((m16_sha + "|" + M16_STARTING_CHECKPOINT).encode("utf-8")).hexdigest()
    m16_store = M16Store(root / "artifacts/m16", m16_fp, m16_sha)
    context = M16_1Context(
        repo_root=root, data_root=data, artifacts_root=art, config=config, config_sha=config_sha,
        fingerprint=fingerprint, k03_config=k03_config, k03_config_sha=k03_sha, contract=contract,
        bundle=bundle, dev_ids=dev_ids, confirm_ids=confirm_ids, fold_index=fold_index,
        targets_lookup=targets_lookup, strata_by_id=strata_by_id, dev_sources=dev_sources,
        stress_sources=stress_sources, legacy_raw_frames=legacy_raw_frames,
        transfer_raw_frames=transfer_raw_frames, base_columns=base_columns,
        legacy_columns=legacy_columns, legacy_blocks=legacy_blocks,
        transfer_blocks=transfer_blocks, observations=observations, clean_grouped=clean_grouped,
        stress_grouped=stress_grouped, stress_observations_same_as_clean=stress_same,
        m16_store=m16_store, store=store,
    )
    load_reference_folds(context)
    return context


# ---------------------------------------------------------------------------
# Longitudinal independent EB model reuse / deterministic fitting
# ---------------------------------------------------------------------------

def _m16_checkpoint_model(context: M16_1Context, key: tuple[int, int]) -> tuple[IndependentEBModel, dict[str, Any]] | None:
    if key[0] != 2027:
        return None
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    train_ids = list(meta["train_ids"])
    try:
        ckpt = context.m16_store.load_reconstruction(key, split_fp)
    except M16CheckpointError:
        return None
    if ckpt is None or not bool(ckpt.get("fit_converged")):
        return None
    ind = ckpt["model_fit_diagnostics"]["independent"]
    if not bool(ind.get("converged")):
        return None
    train_set = set(train_ids)
    train_obs = context.observations.loc[context.observations["USUBJID"].astype(str).isin(train_set)].reset_index(drop=True)
    standardization = fit_standardization(train_obs, train_ids)
    channels_diag = ind["channels"]
    alpha = {ch: float(channels_diag[ch]["alpha"]) for ch in CHANNELS}
    beta = {ch: float(channels_diag[ch]["beta"]) for ch in CHANNELS}
    D = {ch: [[float(x) for x in row] for row in channels_diag[ch]["D"]] for ch in CHANNELS}
    sigma2 = {ch: float(channels_diag[ch]["sigma2"]) for ch in CHANNELS}
    model = IndependentEBModel(
        standardization=standardization, alpha=alpha, beta=beta, D=D, sigma2=sigma2,
        diagnostics=dict(ind),
    )
    # Independent verification that reconstructed state reproduces M16 private independent forecasts exactly.
    max_diff = 0.0
    checked = 0
    for r in ckpt.get("private_forecast_rows", []):
        pid = str(r["USUBJID"])
        day = float(r["target_day"])
        ch = str(r["channel"])
        earlier = [(c, float(d), float(v)) for c, d, v in context.clean_grouped.get(pid, []) if float(d) < day]
        pred = float(model.predict_observation_expected(earlier, ch, day / 99.0))
        stored = float(r["metrics"]["independent_eb"]["pred"])
        max_diff = max(max_diff, abs(pred - stored))
        checked += 1
    if checked == 0 or max_diff > 1e-9:
        return None
    meta_info = {
        "source": "M16_VERIFIED_CHECKPOINT_REUSED",
        "m16_checkpoint_sha256": ckpt["checkpoint_sha256"],
        "m16_checkpoint_split_fingerprint": split_fp,
        "reconstruction_parity_checked_forecasts": int(checked),
        "reconstruction_parity_max_abs_diff": float(max_diff),
        "standardization_derived_from_outer_training_observations": True,
        "model_parameters_from_verified_m16_checkpoint": True,
    }
    return model, meta_info


def ensure_longitudinal_model(context: M16_1Context, key: tuple[int, int]) -> tuple[IndependentEBModel, dict[str, Any]]:
    if key in context.longitudinal_models:
        return context.longitudinal_models[key]
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    result = _m16_checkpoint_model(context, key)
    if result is not None:
        context.longitudinal_models[key] = result
        return result
    cached = context.store.load_longitudinal(key, split_fp)
    if cached is not None:
        model = IndependentEBModel.from_dict(cached["model"])
        if not bool(model.diagnostics.get("converged")):
            raise M16_1CheckpointError(f"Cached longitudinal model not converged: {key}")
        info = dict(cached.get("source_info", {}))
        context.longitudinal_models[key] = (model, info)
        context.cache_hits.append(f"longitudinal_eb:{key[0]}:{key[1]}")
        return model, info
    train_ids = list(meta["train_ids"])
    train_set = set(train_ids)
    train_obs = context.observations.loc[context.observations["USUBJID"].astype(str).isin(train_set)].reset_index(drop=True)
    t0 = time.perf_counter()
    model = IndependentEBModel.fit(train_obs, train_ids)
    runtime = float(time.perf_counter() - t0)
    if not bool(model.diagnostics.get("converged")):
        raise M16_1ExperimentError(f"Independent EB fit did not converge: {key}")
    source_info = {
        "source": "M16_1_DETERMINISTIC_FIT",
        "fit_runtime_seconds": runtime,
        "training_only_outer_training_observations": True,
        "reproduced_deterministically_when_m16_checkpoint_not_applicable_or_unavailable": True,
    }
    context.store.save_longitudinal(key, split_fp, {
        "model": model.to_dict(), "source_info": source_info,
    })
    context.cache_misses.append(f"longitudinal_eb:{key[0]}:{key[1]}")
    context.longitudinal_models[key] = (model, source_info)
    return model, source_info


# ---------------------------------------------------------------------------
# Candidate fold fitting and stress prediction
# ---------------------------------------------------------------------------

def _validate_candidate_payload(payload: Mapping[str, Any], expected_n: int, cid: str, key: tuple[int, int]) -> None:
    clean = np.asarray(payload.get("clean_predictions", []), dtype=float)
    if len(clean) != expected_n or not bool(np.isfinite(clean).all()):
        raise M16_1CheckpointError(f"Invalid clean predictions: {cid}:{key}")
    if clean.min() < -1e-12 or clean.max() > 1.0 + 1e-12:
        raise M16_1CheckpointError(f"Clean prediction outside [0,1]: {cid}:{key}")
    scenarios = payload.get("scenario_predictions", {})
    if set(scenarios) != set(ALL_SCENARIOS):
        raise M16_1CheckpointError(f"Scenario keys mismatch: {cid}:{key}")
    for sid in ALL_SCENARIOS:
        arr = np.asarray(scenarios[sid], dtype=float)
        if len(arr) != expected_n or not bool(np.isfinite(arr).all()):
            raise M16_1CheckpointError(f"Invalid scenario predictions: {cid}:{sid}:{key}")
        if arr.min() < -1e-12 or arr.max() > 1.0 + 1e-12:
            raise M16_1CheckpointError(f"Scenario prediction outside [0,1]: {cid}:{sid}:{key}")


def _to_float_list(arr: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(arr, dtype=float).reshape(-1)]


def _feature_stability_metrics(clean_frame: pd.DataFrame, stress_frame: pd.DataFrame) -> dict[str, Any]:
    c = clean_frame.to_numpy(dtype=float)
    s = stress_frame.to_numpy(dtype=float)
    diff = s - c
    out: dict[str, Any] = {
        "n_validation_rows": int(len(c)),
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "exact_unchanged_fraction": float(np.mean(np.all(np.abs(diff) <= 1e-12, axis=1))),
        "clean_mean": [float(x) for x in np.mean(c, axis=0)],
        "clean_std": [float(x) for x in np.std(c, axis=0)],
        "stress_mean": [float(x) for x in np.mean(s, axis=0)],
        "stress_std": [float(x) for x in np.std(s, axis=0)],
        "correlations": [],
    }
    for j in range(c.shape[1]):
        if len(c) > 2 and float(np.std(c[:, j])) > 0.0 and float(np.std(s[:, j])) > 0.0:
            out["correlations"].append(float(np.corrcoef(c[:, j], s[:, j])[0, 1]))
        else:
            out["correlations"].append(None)
    return out


def _fit_ab_and_predict(
    *,
    context: M16_1Context,
    key: tuple[int, int],
    pre,
    train_raw: pd.DataFrame,
    val_raw_by_label: Mapping[str, pd.DataFrame],
    prefix: str,
    apply_s03_ablation: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    targets = SurvivalTargets(
        event=np.asarray([context.targets_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.targets_lookup[p][1] for p in train_ids], dtype=float),
    )
    pre.fit(train_raw)
    X_train = pre.transform(train_raw)
    model_a = fit_component_a(X_train, targets, prefix=f"{prefix}_A")
    raw_a_train = np.asarray(model_a.predict(X_train), dtype=float)
    ecdf_a = TrainingReferenceECDF.fit(raw_a_train)
    model_b = fit_component_b(X_train, targets, prefix=f"{prefix}_B")
    raw_b_train = np.asarray(model_b.predict(X_train), dtype=float)
    ecdf_b = TrainingReferenceECDF.fit(raw_b_train)
    norm_a: dict[str, np.ndarray] = {}
    norm_b: dict[str, np.ndarray] = {}
    for label, val_raw in val_raw_by_label.items():
        if list(val_raw.columns) != list(train_raw.columns):
            raise M16_1ExperimentError(f"Validation raw columns mismatch: {label}:{key}")
        X_val = pre.transform(val_raw)
        if label == "S03_input_ablation" and apply_s03_ablation:
            X_val = pre.ablate_acquisition_inputs(X_val)
        raw_a = np.asarray(model_a.predict(X_val), dtype=float)
        raw_b = np.asarray(model_b.predict(X_val), dtype=float)
        norm_a[label] = np.asarray(ecdf_a.transform(raw_a), dtype=float)
        norm_b[label] = np.asarray(ecdf_b.transform(raw_b), dtype=float)
        if not bool(np.isfinite(norm_a[label]).all() and np.isfinite(norm_b[label]).all()):
            raise M16_1ExperimentError(f"Non-finite A/B prediction: {prefix}:{label}:{key}")
    diagnostics = {
        "preprocessor": pre.describe(),
        "encoded_feature_count": int(X_train.shape[1]),
        "training_reference_sizes": {"component_a": int(len(raw_a_train)), "component_b": int(len(raw_b_train))},
        "training_reference_ecdf_metadata": {"component_a": ecdf_a.metadata(), "component_b": ecdf_b.metadata()},
        "component_a_params": dict(context.config["survival_modeling"]["component_a_params"]),
        "component_b_params": dict(context.config["survival_modeling"]["component_b_params"]),
        "component_a_diagnostics": dict(model_a.diagnostics),
        "component_b_diagnostics": dict(model_b.diagnostics),
        "training_ids_outer_training_only": True,
        "validation_rows_used_for_preprocessing_fit": False,
    }
    return norm_a, norm_b, X_train, diagnostics


def compute_candidate_fold(context: M16_1Context, cid: str, key: tuple[int, int]) -> dict[str, Any]:
    if cid not in PANEL_ORDER:
        raise M16_1ExperimentError(f"Unknown candidate: {cid}")
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    val_ids = list(meta["val_ids"])
    train_ids = list(meta["train_ids"])
    expected_n = len(val_ids)
    cached = context.store.load_candidate(cid, key, split_fp)
    if cached is not None:
        _validate_candidate_payload(cached, expected_n, cid, key)
        context.cache_hits.append(f"candidate:{cid}:{key[0]}:{key[1]}")
        return cached
    context.cache_misses.append(f"candidate:{cid}:{key[0]}:{key[1]}")
    ensure_component_c(context, key)
    if cid == REFERENCE_CANDIDATE:
        rf = context.reference_folds[key]
        clean = np.asarray(rf["clean"], dtype=float)
        scen = {}
        for sid in ALL_SCENARIOS:
            arr = rf["scenario_predictions"][sid]
            if arr is None:
                raise M16_1ExperimentError(f"Reference scenario missing: {sid}:{key}")
            scen[sid] = _to_float_list(np.asarray(arr, dtype=float))
        payload = {
            "clean_predictions": _to_float_list(clean),
            "scenario_predictions": scen,
            "diagnostics": {
                "family": "unchanged_accepted_k03_reference",
                "reference_reconstruction": "accepted M7 component clean/frozen normalized predictions; accepted K03 schedule cache for schedule stresses; refit accepted component C with accepted clean A/B for prior stresses",
                "component_c_policy": "unchanged accepted K03 component C",
            },
        }
        _validate_candidate_payload(payload, expected_n, cid, key)
        return context.store.save_candidate(cid, key, split_fp, payload)

    if cid == LEGACY_CONTROL_CANDIDATE:
        cols = list(context.legacy_columns)
        clean_frame = context.legacy_raw_frames["clean"]
        train_raw = slice_by_ids(clean_frame, train_ids, context.dev_ids)[cols]
        val_raw_by_label: dict[str, pd.DataFrame] = {
            "clean": slice_by_ids(clean_frame, val_ids, context.dev_ids)[cols]
        }
        for sid in ALL_SCENARIOS:
            frame = clean_frame if sid == "S03_input_ablation" else context.legacy_raw_frames[sid]
            val_raw_by_label[sid] = slice_by_ids(frame, val_ids, context.dev_ids)[cols]
        pre = build_candidate_preprocessor(cols, context.legacy_blocks, candidate_label=f"{cid}:{key}")
        norm_a, norm_b, _X_train, diag = _fit_ab_and_predict(
            context=context, key=key, pre=pre, train_raw=train_raw,
            val_raw_by_label=val_raw_by_label, prefix=f"M16_1_LEGACY_{key[0]}_{key[1]}",
        )
        c_clean = _component_c_for_scenario(context, key, "clean")
        clean_pred = (norm_a["clean"] + norm_b["clean"] + c_clean) / 3.0
        scenario_pred: dict[str, np.ndarray] = {}
        for sid in ALL_SCENARIOS:
            c_s = _component_c_for_scenario(context, key, sid)
            scenario_pred[sid] = (norm_a[sid] + norm_b[sid] + c_s) / 3.0
            if not bool(np.isfinite(scenario_pred[sid]).all()):
                raise M16_1ExperimentError(f"Non-finite legacy scenario prediction: {sid}:{key}")
        payload = {
            "clean_predictions": _to_float_list(clean_pred),
            "scenario_predictions": {sid: _to_float_list(scenario_pred[sid]) for sid in ALL_SCENARIOS},
            "diagnostics": {
                "family": "k03_ab_augmented_legacy_m5_qol_summaries",
                **diag,
                "raw_feature_count": len(cols),
                "legacy_qol_feature_count": len(cols) - len(context.base_columns),
                "component_c_policy": "unchanged accepted K03 component C normalized predictions; schedule/prior stresses from accepted clean-fitted component C refit",
            },
        }
        _validate_candidate_payload(payload, expected_n, cid, key)
        return context.store.save_candidate(cid, key, split_fp, payload)

    if cid == INDEPENDENT_CANDIDATE:
        model_eb, model_info = ensure_longitudinal_model(context, key)
        base_cols = list(context.base_columns)
        full_cols = base_cols + list(INDEPENDENT_BASIS)
        clean_frame = context.legacy_raw_frames["clean"]
        train_base = slice_by_ids(clean_frame, train_ids, context.dev_ids)[base_cols]
        train_eb = compute_eb_feature_frame(model_eb, context.clean_grouped, train_ids)
        train_raw = pd.concat([train_base.reset_index(drop=True), train_eb.reset_index(drop=True)], axis=1)
        if list(train_raw.columns) != full_cols:
            raise M16_1ExperimentError("Independent EB training raw column order mismatch")
        val_base_by_label: dict[str, pd.DataFrame] = {
            "clean": slice_by_ids(clean_frame, val_ids, context.dev_ids)[base_cols]
        }
        val_eb_by_label: dict[str, pd.DataFrame] = {
            "clean": compute_eb_feature_frame(model_eb, context.clean_grouped, val_ids)
        }
        for sid in ALL_SCENARIOS:
            frame = clean_frame if sid == "S03_input_ablation" else context.legacy_raw_frames[sid]
            val_base_by_label[sid] = slice_by_ids(frame, val_ids, context.dev_ids)[base_cols]
            grouped = context.clean_grouped if context.stress_observations_same_as_clean.get(sid, False) else context.stress_grouped[sid]
            val_eb_by_label[sid] = compute_eb_feature_frame(model_eb, grouped, val_ids)
        val_raw_by_label: dict[str, pd.DataFrame] = {}
        for label in ["clean"] + list(ALL_SCENARIOS):
            df = pd.concat(
                [val_base_by_label[label].reset_index(drop=True), val_eb_by_label[label].reset_index(drop=True)],
                axis=1,
            )
            if list(df.columns) != full_cols:
                raise M16_1ExperimentError(f"Independent EB validation raw column order mismatch: {label}")
            val_raw_by_label[label] = df
        blocks = {c: context.legacy_blocks[c] for c in base_cols}
        blocks.update({name: "longitudinal_eb" for name in INDEPENDENT_BASIS})
        pre = build_candidate_preprocessor(full_cols, blocks, candidate_label=f"{cid}:{key}")
        norm_a, norm_b, _X_train, diag = _fit_ab_and_predict(
            context=context, key=key, pre=pre, train_raw=train_raw,
            val_raw_by_label=val_raw_by_label, prefix=f"M16_1_INDEP_EB_{key[0]}_{key[1]}",
        )
        c_clean = _component_c_for_scenario(context, key, "clean")
        clean_pred = (norm_a["clean"] + norm_b["clean"] + c_clean) / 3.0
        scenario_pred: dict[str, np.ndarray] = {}
        feature_stability: dict[str, Any] = {}
        clean_eb = val_eb_by_label["clean"]
        for sid in ALL_SCENARIOS:
            c_s = _component_c_for_scenario(context, key, sid)
            scenario_pred[sid] = (norm_a[sid] + norm_b[sid] + c_s) / 3.0
            if not bool(np.isfinite(scenario_pred[sid]).all()):
                raise M16_1ExperimentError(f"Non-finite independent EB scenario prediction: {sid}:{key}")
            feature_stability[sid] = _feature_stability_metrics(clean_eb, val_eb_by_label[sid])
        feature_stability["clean_reference"] = {
            "mean": [float(x) for x in clean_eb.to_numpy(dtype=float).mean(axis=0)],
            "std": [float(x) for x in clean_eb.to_numpy(dtype=float).std(axis=0)],
        }
        payload = {
            "clean_predictions": _to_float_list(clean_pred),
            "scenario_predictions": {sid: _to_float_list(scenario_pred[sid]) for sid in ALL_SCENARIOS},
            "diagnostics": {
                "family": "k03_ab_augmented_locked_independent_eb_basis",
                **diag,
                "raw_feature_count": len(full_cols),
                "independent_eb_feature_count": len(INDEPENDENT_BASIS),
                "independent_eb_feature_names": list(INDEPENDENT_BASIS),
                "longitudinal_model": model_info,
                "component_c_policy": "unchanged accepted K03 component C normalized predictions; schedule/prior stresses from accepted clean-fitted component C refit",
                "latent_feature_stability": feature_stability,
            },
        }
        _validate_candidate_payload(payload, expected_n, cid, key)
        return context.store.save_candidate(cid, key, split_fp, payload)
    raise M16_1ExperimentError(f"Candidate path not implemented: {cid}")


# ---------------------------------------------------------------------------
# Panel aggregation, routes, bootstrap and reports
# ---------------------------------------------------------------------------

def _fold_key_str(key: tuple[int, int]) -> str:
    return f"{int(key[0])}:{int(key[1])}"


def aggregate_panel(
    context: M16_1Context,
    keys: Sequence[tuple[int, int]],
    panel_ids: Sequence[str],
) -> dict[str, Any]:
    keys = list(keys)
    ref_rows_clean = []
    ref_rows_scen: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ref = context.store.load_candidate(REFERENCE_CANDIDATE, key, split_fp)
        if ref is None:
            raise M16_1CheckpointError(f"Missing REF_K03 checkpoint: {key}")
        _validate_candidate_payload(ref, len(context.fold_index[key]["val_ids"]), REFERENCE_CANDIDATE, key)
        ref_clean = np.asarray(ref["clean_predictions"], dtype=float)
        ref_rows_clean.append((key, _score_fold_preds(context, key, ref_clean, f"REF_K03:clean")["c_index"]))
        for sid in ALL_SCENARIOS:
            arr = np.asarray(ref["scenario_predictions"][sid], dtype=float)
            ref_rows_scen[sid].append((key, _score_fold_preds(context, key, arr, f"REF_K03:{sid}")["c_index"]))
    ref_clean_primary, ref_rep = _primary_from_rows(ref_rows_clean)
    ref_scen_primary = {sid: _primary_from_rows(ref_rows_scen[sid])[0] for sid in ALL_SCENARIOS}
    reference = {
        "clean_primary_c_index": float(ref_clean_primary),
        "clean_repeat_means": {str(k): v for k, v in sorted(ref_rep.items())},
        "clean_fold_scores": {_fold_key_str(k): float(v) for k, v in ref_rows_clean},
        "scenario_primaries": {sid: float(v) for sid, v in ref_scen_primary.items()},
        "scenario_fold_scores": {sid: {_fold_key_str(k): float(v) for k, v in rows} for sid, rows in ref_rows_scen.items()},
    }
    base: dict[str, dict[str, Any]] = {}
    for cid in panel_ids:
        clean_rows = []
        scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
        for key in keys:
            split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
            payload = context.store.load_candidate(cid, key, split_fp)
            if payload is None:
                raise M16_1CheckpointError(f"Missing candidate checkpoint: {cid}:{key}")
            _validate_candidate_payload(payload, len(context.fold_index[key]["val_ids"]), cid, key)
            clean_arr = np.asarray(payload["clean_predictions"], dtype=float)
            clean_rows.append((key, _score_fold_preds(context, key, clean_arr, f"{cid}:clean")["c_index"]))
            for sid in ALL_SCENARIOS:
                arr = np.asarray(payload["scenario_predictions"][sid], dtype=float)
                scen_rows[sid].append((key, _score_fold_preds(context, key, arr, f"{cid}:{sid}")["c_index"]))
        clean_primary, repeat_means = _primary_from_rows(clean_rows)
        clean_folds = {_fold_key_str(k): float(v) for k, v in clean_rows}
        clean_deltas = {k: float(v - reference["clean_fold_scores"][k]) for k, v in clean_folds.items()}
        scen_primary = {sid: float(_primary_from_rows(scen_rows[sid])[0]) for sid in ALL_SCENARIOS}
        scen_folds = {sid: {_fold_key_str(k): float(v) for k, v in scen_rows[sid]} for sid in ALL_SCENARIOS}
        scen_deltas = {sid: float(scen_primary[sid] - ref_scen_primary[sid]) for sid in ALL_SCENARIOS}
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
            "role": "reference" if cid == REFERENCE_CANDIDATE else "candidate",
            "matched_control": CANDIDATE_MATCHED_CONTROL.get(cid),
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
            "reference_scenario_primaries": {sid: float(v) for sid, v in ref_scen_primary.items()},
        }
    # Matched-control deltas for candidate rows.
    for cid, rec in base.items():
        mc = rec.get("matched_control")
        if mc is None or mc not in base:
            continue
        mc_rec = base[mc]
        clean_delta = float(rec["clean_primary_c_index"] - mc_rec["clean_primary_c_index"])
        fold_deltas = {
            k: float(rec["clean_fold_c_index"][k] - mc_rec["clean_fold_c_index"][k])
            for k in rec["clean_fold_c_index"]
        }
        scen_deltas = {
            sid: float(rec["scenario_primaries"][sid] - mc_rec["scenario_primaries"][sid])
            for sid in ALL_SCENARIOS
        }
        robust = list(ALL_ROBUSTNESS_SCENARIOS)
        frozen = list(FROZEN_ROBUSTNESS)
        sched = list(SCHEDULE_STRESSES)
        worst_rob = min(robust, key=lambda s: (scen_deltas[s], s))
        worst_frozen = min(frozen, key=lambda s: (scen_deltas[s], s))
        worst_sched = min(sched, key=lambda s: (scen_deltas[s], s))
        rec.update({
            "delta_vs_matched_control_clean": clean_delta,
            "clean_fold_delta_vs_matched_control": fold_deltas,
            "nonnegative_fold_count_vs_matched_control": int(sum(1 for v in fold_deltas.values() if v >= -1e-12)),
            "scenario_deltas_vs_matched_control": scen_deltas,
            "worst_robustness_scenario_vs_matched_control": worst_rob,
            "worst_robustness_delta_vs_matched_control": float(scen_deltas[worst_rob]),
            "mean_robustness_delta_vs_matched_control": float(np.mean([scen_deltas[s] for s in robust])),
            "worst_frozen_scenario_vs_matched_control": worst_frozen,
            "worst_frozen_delta_vs_matched_control": float(scen_deltas[worst_frozen]),
            "mean_frozen_delta_vs_matched_control": float(np.mean([scen_deltas[s] for s in frozen])),
            "worst_schedule_scenario_vs_matched_control": worst_sched,
            "worst_schedule_delta_vs_matched_control": float(scen_deltas[worst_sched]),
            "mean_schedule_delta_vs_matched_control": float(np.mean([scen_deltas[s] for s in sched])),
        })
    return {"reference": reference, "aggregates": base}


def _check_entry(name: str, value: float, comparator: str, threshold: float, passed: bool) -> dict[str, Any]:
    return {"check": name, "value": float(value), "comparator": comparator, "threshold": float(threshold), "passed": bool(passed)}


def assess_routes(config: Mapping[str, Any], agg: Mapping[str, Any], stage: str) -> dict[str, Any]:
    table = agg["aggregates"]
    rules = config["evaluation"]["stage_b_rules" if stage == "stage_b" else "stage_c_rules"]
    out: dict[str, Any] = {}
    for cid in PANEL_ORDER:
        if cid == REFERENCE_CANDIDATE:
            continue
        a = table[cid]
        checks: list[dict[str, Any]] = []
        if stage == "stage_b":
            cr = rules["clean_route"]
            rb = rules["robustness_route"]
            clean_checks = [
                _check_entry("clean_delta_vs_k03", a["delta_vs_k03_clean"], ">=", cr["clean_delta_vs_k03_min"], a["delta_vs_k03_clean"] >= cr["clean_delta_vs_k03_min"]),
                _check_entry("nonnegative_folds_vs_k03", a["nonnegative_fold_count_vs_k03"], ">=", cr["minimum_nonnegative_folds_vs_k03"], a["nonnegative_fold_count_vs_k03"] >= cr["minimum_nonnegative_folds_vs_k03"]),
                _check_entry("clean_delta_vs_matched_control", a["delta_vs_matched_control_clean"], ">", cr["clean_delta_vs_matched_control_min_exclusive"], a["delta_vs_matched_control_clean"] > cr["clean_delta_vs_matched_control_min_exclusive"]),
                _check_entry("worst_robustness_delta_vs_k03", a["worst_robustness_delta_vs_k03"], ">=", cr["worst_robustness_delta_vs_k03_min"], a["worst_robustness_delta_vs_k03"] >= cr["worst_robustness_delta_vs_k03_min"]),
                _check_entry("mean_robustness_delta_vs_k03", a["mean_robustness_delta_vs_k03"], ">=", cr["mean_robustness_delta_vs_k03_min"], a["mean_robustness_delta_vs_k03"] >= cr["mean_robustness_delta_vs_k03_min"]),
                _check_entry("worst_schedule_delta_vs_k03", a["worst_schedule_delta_vs_k03"], ">=", cr["worst_schedule_delta_vs_k03_min"], a["worst_schedule_delta_vs_k03"] >= cr["worst_schedule_delta_vs_k03_min"]),
                _check_entry("mean_schedule_delta_vs_k03", a["mean_schedule_delta_vs_k03"], ">=", cr["mean_schedule_delta_vs_k03_min"], a["mean_schedule_delta_vs_k03"] >= cr["mean_schedule_delta_vs_k03_min"]),
            ]
            robust_checks = [
                _check_entry("worst_frozen_robustness_delta_vs_k03", a["worst_frozen_delta_vs_k03"], ">=", rb["worst_frozen_robustness_delta_vs_k03_min"], a["worst_frozen_delta_vs_k03"] >= rb["worst_frozen_robustness_delta_vs_k03_min"]),
                _check_entry("clean_delta_vs_k03", a["delta_vs_k03_clean"], ">=", rb["clean_delta_vs_k03_min"], a["delta_vs_k03_clean"] >= rb["clean_delta_vs_k03_min"]),
                _check_entry("worst_frozen_robustness_delta_vs_matched_control", a["worst_frozen_delta_vs_matched_control"], ">", rb["worst_frozen_robustness_delta_vs_matched_control_min_exclusive"], a["worst_frozen_delta_vs_matched_control"] > rb["worst_frozen_robustness_delta_vs_matched_control_min_exclusive"]),
                _check_entry("worst_schedule_delta_vs_k03", a["worst_schedule_delta_vs_k03"], ">=", rb["worst_schedule_delta_vs_k03_min"], a["worst_schedule_delta_vs_k03"] >= rb["worst_schedule_delta_vs_k03_min"]),
                _check_entry("mean_schedule_delta_vs_k03", a["mean_schedule_delta_vs_k03"], ">=", rb["mean_schedule_delta_vs_k03_min"], a["mean_schedule_delta_vs_k03"] >= rb["mean_schedule_delta_vs_k03_min"]),
            ]
            clean_pass = all(c["passed"] for c in clean_checks)
            robust_pass = all(c["passed"] for c in robust_checks)
            out[cid] = {
                "matched_control": a["matched_control"],
                "clean_route": {"checks": clean_checks, "passed": bool(clean_pass)},
                "robustness_route": {"checks": robust_checks, "passed": bool(robust_pass)},
                "passed_any_route": bool(clean_pass or robust_pass),
            }
        else:
            ra = rules["route_a"]
            rb = rules["route_b"]
            route_a_checks = [
                _check_entry("clean_delta_vs_k03", a["delta_vs_k03_clean"], ">=", ra["clean_delta_vs_k03_min"], a["delta_vs_k03_clean"] >= ra["clean_delta_vs_k03_min"]),
                _check_entry("clean_delta_vs_matched_control", a["delta_vs_matched_control_clean"], ">", ra["clean_delta_vs_matched_control_min_exclusive"], a["delta_vs_matched_control_clean"] > ra["clean_delta_vs_matched_control_min_exclusive"]),
                _check_entry("worst_robustness_delta_vs_k03", a["worst_robustness_delta_vs_k03"], ">=", ra["worst_robustness_delta_vs_k03_min"], a["worst_robustness_delta_vs_k03"] >= ra["worst_robustness_delta_vs_k03_min"]),
                _check_entry("mean_robustness_delta_vs_k03", a["mean_robustness_delta_vs_k03"], ">=", ra["mean_robustness_delta_vs_k03_min"], a["mean_robustness_delta_vs_k03"] >= ra["mean_robustness_delta_vs_k03_min"]),
                _check_entry("worst_schedule_delta_vs_k03", a["worst_schedule_delta_vs_k03"], ">=", ra["worst_schedule_delta_vs_k03_min"], a["worst_schedule_delta_vs_k03"] >= ra["worst_schedule_delta_vs_k03_min"]),
                _check_entry("mean_schedule_delta_vs_k03", a["mean_schedule_delta_vs_k03"], ">=", ra["mean_schedule_delta_vs_k03_min"], a["mean_schedule_delta_vs_k03"] >= ra["mean_schedule_delta_vs_k03_min"]),
            ]
            route_b_checks = [
                _check_entry("worst_frozen_robustness_delta_vs_k03", a["worst_frozen_delta_vs_k03"], ">=", rb["worst_frozen_robustness_delta_vs_k03_min"], a["worst_frozen_delta_vs_k03"] >= rb["worst_frozen_robustness_delta_vs_k03_min"]),
                _check_entry("clean_delta_vs_k03", a["delta_vs_k03_clean"], ">=", rb["clean_delta_vs_k03_min"], a["delta_vs_k03_clean"] >= rb["clean_delta_vs_k03_min"]),
                _check_entry("worst_frozen_robustness_delta_vs_matched_control", a["worst_frozen_delta_vs_matched_control"], ">", rb["worst_frozen_robustness_delta_vs_matched_control_min_exclusive"], a["worst_frozen_delta_vs_matched_control"] > rb["worst_frozen_robustness_delta_vs_matched_control_min_exclusive"]),
                _check_entry("worst_schedule_delta_vs_k03", a["worst_schedule_delta_vs_k03"], ">=", rb["worst_schedule_delta_vs_k03_min"], a["worst_schedule_delta_vs_k03"] >= rb["worst_schedule_delta_vs_k03_min"]),
                _check_entry("mean_schedule_delta_vs_k03", a["mean_schedule_delta_vs_k03"], ">=", rb["mean_schedule_delta_vs_k03_min"], a["mean_schedule_delta_vs_k03"] >= rb["mean_schedule_delta_vs_k03_min"]),
            ]
            ra_pass = all(c["passed"] for c in route_a_checks)
            rb_pass = all(c["passed"] for c in route_b_checks)
            out[cid] = {
                "matched_control": a["matched_control"],
                "route_a": {"checks": route_a_checks, "passed": bool(ra_pass)},
                "route_b": {"checks": route_b_checks, "passed": bool(rb_pass)},
                "passed_any_route": bool(ra_pass or rb_pass),
            }
    out["independent_candidate_passed"] = bool(out[INDEPENDENT_CANDIDATE]["passed_any_route"]) if INDEPENDENT_CANDIDATE in out else False
    out["qualified_candidates"] = [cid for cid in (LEGACY_CONTROL_CANDIDATE, INDEPENDENT_CANDIDATE) if out.get(cid, {}).get("passed_any_route")]
    return out


def build_bootstrap_report(
    context: M16_1Context,
    keys: Sequence[tuple[int, int]],
    panel_ids: Sequence[str],
    agg: Mapping[str, Any],
    stage_label: str,
) -> dict[str, Any]:
    fold_specs = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        preds_by_model = {}
        for cid in panel_ids:
            split_fp = str(meta["expected"]["fingerprint"])
            payload = context.store.load_candidate(cid, key, split_fp)
            if payload is None:
                raise M16_1CheckpointError(f"Missing bootstrap predictions: {cid}:{key}")
            preds_by_model[cid] = [float(v) for v in payload["clean_predictions"]]
        fold_specs.append({
            "repeat_index": int(meta["repeat_index"]),
            "repeat_seed": int(meta["repeat_seed"]),
            "outer_fold": int(meta["outer_fold"]),
            "validation_ids": val_ids,
            "event": np.asarray([context.targets_lookup[p][0] for p in val_ids], dtype=int),
            "time": np.asarray([context.targets_lookup[p][1] for p in val_ids], dtype=float),
            "predictions_by_model": preds_by_model,
        })
    observed = {cid: float(agg["aggregates"][cid]["clean_primary_c_index"]) for cid in panel_ids}
    comparisons = [
        {"candidate": INDEPENDENT_CANDIDATE, "champion": REFERENCE_CANDIDATE},
        {"candidate": INDEPENDENT_CANDIDATE, "champion": LEGACY_CONTROL_CANDIDATE},
        {"candidate": LEGACY_CONTROL_CANDIDATE, "champion": REFERENCE_CANDIDATE},
    ]
    boot = paired_patient_bootstrap(
        development_ids=context.dev_ids,
        event=np.asarray([context.targets_lookup[p][0] for p in context.dev_ids], dtype=int),
        time=np.asarray([context.targets_lookup[p][1] for p in context.dev_ids], dtype=float),
        strata=[context.strata_by_id[p] for p in context.dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed,
        comparisons=comparisons,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "stage": stage_label,
        "bootstrap_protocol": {
            "method": boot["method"],
            "resampling_unit": boot["resampling_unit"],
            "stratification": boot["stratification"],
            "paired_candidate_champion_resamples": True,
            "common_weights_across_models_and_repeats": True,
            "fixed_oof_predictions_resampling_not_refitting_or_selection": True,
            "bootstrap_replicates": boot["bootstrap_replicates"],
            "valid_replicates": boot["valid_replicates"],
            "skipped_degenerate_replicates": boot["skipped_degenerate_replicates"],
            "seed": boot["seed"],
            "frequencies_not_posterior_probabilities": True,
        },
        "models": boot["models"],
        "comparisons": boot["comparisons"],
        "limitations": boot["limitations"],
    }


def _aggregate_latent_stability(context: M16_1Context, keys: Sequence[tuple[int, int]]) -> dict[str, Any]:
    per_sid: dict[str, list[dict[str, Any]]] = {sid: [] for sid in ALL_SCENARIOS}
    for key in keys:
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        payload = context.store.load_candidate(INDEPENDENT_CANDIDATE, key, split_fp)
        if payload is None:
            continue
        stab = payload.get("diagnostics", {}).get("latent_feature_stability", {})
        for sid in ALL_SCENARIOS:
            if sid in stab:
                per_sid[sid].append(stab[sid])
    aggregated: dict[str, Any] = {}
    for sid in ALL_SCENARIOS:
        vals = per_sid[sid]
        if not vals:
            continue
        corr_arrays: list[list[float]] = [[], []]
        for v in vals:
            for j, c in enumerate(v.get("correlations", [])):
                if c is not None and j < 2:
                    corr_arrays[j].append(float(c))
        aggregated[sid] = {
            "n_folds": int(len(vals)),
            "mean_abs_diff": float(np.mean([v["mean_abs_diff"] for v in vals])),
            "max_abs_diff": float(np.max([v["max_abs_diff"] for v in vals])),
            "mean_exact_unchanged_fraction": float(np.mean([v["exact_unchanged_fraction"] for v in vals])),
            "mean_correlation_by_feature": [
                float(np.mean(arr)) if arr else None for arr in corr_arrays
            ],
            "mean_clean_mean": [float(x) for x in np.mean(np.asarray([v["clean_mean"] for v in vals], dtype=float), axis=0)],
            "mean_clean_std": [float(x) for x in np.mean(np.asarray([v["clean_std"] for v in vals], dtype=float), axis=0)],
            "mean_stress_mean": [float(x) for x in np.mean(np.asarray([v["stress_mean"] for v in vals], dtype=float), axis=0)],
            "mean_stress_std": [float(x) for x in np.mean(np.asarray([v["stress_std"] for v in vals], dtype=float), axis=0)],
        }
    missing_modality = [
        "S05a_ecg_absent", "S05b_qol_absent", "S05c_ecg_and_qol_absent",
        "S05d_longitudinal_absent", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY",
        "K01_S_ECOG_FOLLOWUP_ONLY", *SCHEDULE_STRESSES,
    ]
    return {
        "schema_version": "m16-1-latent-feature-stability-v1",
        "independent_candidate": INDEPENDENT_CANDIDATE,
        "features": list(INDEPENDENT_BASIS),
        "definition": "Validation-row posterior summary changes when the clean-fitted M16 independent EB model is reused and summaries are recomputed from each scenario's remaining permitted observations only; higher relative changes under missingness/schedule stresses indicate representation sensitivity.",
        "per_scenario_aggregated_over_folds": aggregated,
        "missing_modality_and_schedule_scenarios": missing_modality,
        "missing_modality_schedule_summary": {
            sid: aggregated[sid] for sid in missing_modality if sid in aggregated
        },
        "aggregate_only_no_patient_identifiers": True,
    }


def build_robustness_report(
    context: M16_1Context,
    keys: Sequence[tuple[int, int]],
    agg: Mapping[str, Any],
    stage_label: str,
) -> dict[str, Any]:
    ref = agg["reference"]
    return {
        "stage": stage_label,
        "status": "COMPLETE",
        "scenario_contract": {
            "frozen_robustness_scenarios": list(FROZEN_ROBUSTNESS),
            "feature_block_dropout_scenarios": list(FEATURE_BLOCK_STRESSES),
            "schedule_scenarios": list(SCHEDULE_STRESSES),
            "all_robustness_scenarios": list(ALL_ROBUSTNESS_SCENARIOS),
            "all_scenarios": list(ALL_SCENARIOS),
            "outcomes_unchanged": True,
            "clean_fitted_states_reused_for_validation_stress": True,
            "no_fabricated_observations": True,
        },
        "reference_k03_scenario_primaries": ref["scenario_primaries"],
        "reference_k03_clean_primary": ref["clean_primary_c_index"],
        "candidate_results": {
            cid: {
                "candidate_id": cid,
                "matched_control": agg["aggregates"][cid].get("matched_control"),
                "clean_primary_c_index": agg["aggregates"][cid]["clean_primary_c_index"],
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
                "worst_frozen_scenario_vs_matched_control": agg["aggregates"][cid].get("worst_frozen_scenario_vs_matched_control"),
                "worst_frozen_delta_vs_matched_control": agg["aggregates"][cid].get("worst_frozen_delta_vs_matched_control"),
                "mean_frozen_delta_vs_matched_control": agg["aggregates"][cid].get("mean_frozen_delta_vs_matched_control"),
                "worst_schedule_delta_vs_matched_control": agg["aggregates"][cid].get("worst_schedule_delta_vs_matched_control"),
                "mean_schedule_delta_vs_matched_control": agg["aggregates"][cid].get("mean_schedule_delta_vs_matched_control"),
            }
            for cid in (LEGACY_CONTROL_CANDIDATE, INDEPENDENT_CANDIDATE)
        },
        "latent_feature_stability": _aggregate_latent_stability(context, keys),
        "aggregate_only_no_patient_identifiers": True,
    }


def build_markdown_report(
    *,
    context: M16_1Context,
    qualification: Mapping[str, Any],
    feature_manifest: Mapping[str, Any],
    screening: Mapping[str, Any],
    cv_results: Mapping[str, Any],
    paired: Mapping[str, Any],
    robustness: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> str:
    q = qualification["recalculated"]
    lines: list[str] = []
    lines.append("# M16.1 — Independent Empirical Bayes Survival Screening")
    lines.append("")
    lines.append("## Status")
    lines.append("")
    lines.append(f"**{runtime['status']}**")
    lines.append("")
    lines.append(f"- Stop condition: `{runtime['stop_condition']}`")
    lines.append("- Starting checkpoint: `ba7423e9ba8f3afbbeda2bc040775c139d54dd67`")
    lines.append(f"- Config: `configs/m16_1_independent_eb_survival.json` SHA-256 `{context.config_sha}`")
    lines.append("- Scope: CPU-only, frozen 974-patient development partition only; confirmation partition not accessed; no hidden-test access, external acquisition, GPU, new dependencies, notebook generation/execution, submission, full-data refit, parameter search or automatic promotion.")
    lines.append("- M16 negative joint-model gate preserved; joint empirical Bayes branch remains closed. K03/K04.1a remain immutable reference deployment solutions.")
    lines.append("")
    lines.append("## Stage A — Independent representation qualification")
    lines.append("")
    lines.append("- Qualification rule was explicitly applied **after** reviewing M16 measurement reconstruction evidence and **before** evaluating any survival outcomes; M16 negative gate is unchanged and joint branch remains closed.")
    lines.append("- Independent EB qualified: **" + str(qualification["independent_model_qualified"]) + "** (M16 committed evidence/checkpoint hashes and internal checks verified; recalculation consistent).")
    lines.append(f"- Pooled patient-balanced standardized RMSE: independent EB {q['independent_eb_patient_balanced_standardized_rmse']:.6f} vs best fixed simple comparator {q['best_fixed_simple_patient_balanced_standardized_rmse']:.6f} (`{q['best_fixed_simple_comparator_pooled']}`): relative improvement **{q['pooled_relative_rmse_improvement_percent']:.4f}%** (threshold >= 2%).")
    lines.append(f"- Improved folds: **{q['improved_folds_count']}/5** (threshold >= 3); all six channels improved: **{q['all_six_channels_improved']}**.")
    lines.append(f"- ECOG standardized RMSE relative improvement {q['ecog_standardized_rmse']['relative_improvement_percent']:.4f}% (degradation {q['ecog_standardized_rmse']['relative_degradation']:.4%}; limit <= 2%); ECOG ordinal RMSE degradation {q['ecog_ordinal_rmse']['relative_degradation']:.4%} (limit <= 5%).")
    lines.append(f"- Secondary contradictory evidence explicitly acknowledged: patient-balanced standardized MAE relative change {q['secondary_mae']['relative_change']:.4%} (degradation; not a predeclared qualification threshold).")
    lines.append("- Numerical convergence, covariance positive definiteness, support, finiteness and posterior isolation checks PASS; no survival outcomes used in qualification.")
    lines.append("")
    lines.append("## Stage B — Locked three-candidate survival screening (repeat-2027, five outer folds)")
    lines.append("")
    lines.append("Locked panel: `REF_K03`, `M16_1_LEGACY_QOL_CONTROL` (K03 A/B + accepted M5 QoL summaries), `M16_1_INDEPENDENT_EB` (K03 A/B + locked two-feature independent EB basis); K03 baseline clinical/ECOG features preserved; component C unchanged; accepted AFT/Cox families/params/objectives/seeds/budget/training-reference ECDF normalization and equal 1/3 weights preserved.")
    lines.append("")
    lines.append("| Candidate | Clean primary C-index | Δ vs K03 | Nonneg folds vs K03 | Δ vs matched control | Worst robustness Δ vs K03 | Worst frozen Δ vs K03 | Worst schedule Δ vs K03 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for cid in PANEL_ORDER:
        a = screening["aggregates"][cid]
        matched = a.get("delta_vs_matched_control_clean")
        lines.append(
            f"| `{cid}` | {a['clean_primary_c_index']:.6f} | {a['delta_vs_k03_clean']:+.6f} | {a['nonnegative_fold_count_vs_k03']}/5 | "
            f"{'N/A' if matched is None else f'{matched:+.6f}'} | {a['worst_robustness_delta_vs_k03']:+.6f} | "
            f"{a['worst_frozen_delta_vs_k03']:+.6f} | {a['worst_schedule_delta_vs_k03']:+.6f} |"
        )
    lines.append("")
    lines.append(f"- Stage B route assessment: independent candidate passed screening: **{screening['routes']['independent_candidate_passed']}**; Stage C activated: **{screening['stage_c_activated']}**.")
    lines.append(f"- Reference K03 repeat-2027 clean primary: {screening['reference']['clean_primary_c_index']:.9f} (exact accepted reference).")
    lines.append("")
    lines.append("## Stage C — Conditional repeated validation (15 frozen folds)")
    lines.append("")
    if not screening["stage_c_activated"]:
        lines.append("- **NOT ACTIVATED**: independent candidate failed both Stage B screening routes; no 15-fold survival validation was launched (branch closed per predeclared rule).")
    elif cv_results.get("status") == "COMPLETE":
        lines.append("| Candidate | Full 15-fold clean primary | Δ vs K03 | Δ vs matched control | Worst robustness Δ vs K03 | Worst frozen Δ vs K03 | Worst schedule Δ vs K03 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for cid in PANEL_ORDER:
            a = cv_results["aggregates"][cid]
            matched = a.get("delta_vs_matched_control_clean")
            lines.append(
                f"| `{cid}` | {a['clean_primary_c_index']:.6f} | {a['delta_vs_k03_clean']:+.6f} | "
                f"{'N/A' if matched is None else f'{matched:+.6f}'} | {a['worst_robustness_delta_vs_k03']:+.6f} | "
                f"{a['worst_frozen_delta_vs_k03']:+.6f} | {a['worst_schedule_delta_vs_k03']:+.6f} |"
            )
        lines.append("")
        lines.append(f"- Stage C route assessment: independent candidate passed final route: **{cv_results['routes']['independent_candidate_passed']}**; no automatic promotion or confirmation claim is made.")
    lines.append("")
    lines.append("## Resources, evidence and limitations")
    lines.append("")
    lines.append(f"- CPU-only; peak RSS {runtime['peak_rss_kib']:.0f} KiB ({runtime['peak_rss_gib']:.3f} GiB; target <2 GiB, hard ceiling 10 GiB); campaign wall {runtime['timings_seconds']['total_campaign_wall_seconds']:.2f} s (budget 1800 s); first-fold runtime {runtime['first_fold_runtime_seconds']:.2f} s; Stage B fresh folds {runtime['stage_b_runtime_seconds']:.2f} s; Stage C activated: {screening['stage_c_activated']}.")
    lines.append(f"- Runtime: Python {runtime['library_versions']['python']}, numpy {runtime['library_versions']['numpy']}, pandas {runtime['library_versions']['pandas']}, scipy {runtime['library_versions']['scipy']}, xgboost {runtime['library_versions'].get('xgboost') or runtime['library_versions'].get('xgboost-cpu')}; no new dependencies; Kaggle Install dependencies empty.")
    lines.append("- Stage B paired bootstrap B=2000 seed=3201 fixed OOF common patient weights; frequencies are not posterior probabilities. Repeated development CV is exploratory and not independent confirmation; accumulated development-set selection uncertainty is disclosed. No trial performance, clinical effectiveness or official combined-score claim is made.")
    lines.append("- Latent feature stability under missing-modality/schedule perturbations is reported aggregate-only in `m16_1_robustness_results.json`; patient-level predictions/checkpoints remain only in ignored `artifacts/m16_1/`.")
    lines.append("- Protected historical M16 evidence (including its negative gate), K03/K04.1a, raw CSVs, frozen M3 partitions and notebooks were verified unchanged before execution; confirmation partition untouched.")
    lines.append("")
    lines.append("## Recommended next action")
    lines.append("")
    lines.append(f"Stop at `{runtime['stop_condition']}` and await Architect review and Owner authorization; do not automatically promote a candidate, expand the panel, reopen the joint model, access confirmation, refit on all competition patients, generate a notebook or submit.")
    lines.append("")
    return "\n".join(lines)


def run_m16_1_campaign(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m16_1_independent_eb_survival.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m16_1",
    budget_seconds: float = 1800.0,
) -> dict[str, Any]:
    t_campaign = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m16_1_config(cfg_path)
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    # Stage A qualification first; no survival outcome evaluation occurs before this.
    t0 = time.perf_counter()
    qualification = verify_and_qualify_independent_representation(repo_root=root, config=config, data_root=data)
    qualification_seconds = float(time.perf_counter() - t0)
    qualification = {
        **qualification,
        "schema_version": "m16-1-measurement-gate-v1",
        "milestone": M16_1_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": config_sha,
        "starting_checkpoint": M16_1_STARTING_CHECKPOINT,
        "source_m16_starting_checkpoint": M16_STARTING_CHECKPOINT,
    }
    qualification = _jsonable(qualification)
    gate_path = root / "reports/m16_1_measurement_gate.json"
    atomic_write_json(gate_path, qualification)
    if not bool(qualification["independent_model_qualified"]):
        runtime = {
            "schema_version": M16_1_REPORT_SCHEMA, "milestone": M16_1_MILESTONE, "date": REPORT_DATE,
            "config_sha256": config_sha, "starting_checkpoint": M16_1_STARTING_CHECKPOINT,
            "status": "BLOCKED_QUALIFICATION", "stop_condition": "M16_1_BLOCKED_QUALIFICATION",
            "qualification_runtime_seconds": qualification_seconds, "peak_rss_kib": float(_peak_rss_kib()),
        }
        atomic_write_json(root / "reports/m16_1_runtime_resources.json", _jsonable(runtime))
        return {"status": "BLOCKED_QUALIFICATION", "stop_condition": "M16_1_BLOCKED_QUALIFICATION"}

    t_prep = time.perf_counter()
    context = prepare_context(repo_root=root, config_path=cfg_path, data_root=data, artifacts_root=artifacts_root)
    prep_seconds = float(time.perf_counter() - t_prep)
    feature_manifest = build_feature_manifest(
        config=config, config_sha=config_sha,
        base_columns=context.base_columns, legacy_qol_columns=context.legacy_columns[30:],
        base_blocks=context.legacy_blocks, qualification_summary=qualification,
    )
    feature_manifest = _jsonable({**_base_report(context), "schema_version": "m16-1-feature-manifest-v1", **feature_manifest})
    manifest_path = root / "reports/m16_1_feature_manifest.json"
    atomic_write_json(manifest_path, feature_manifest)

    def _check_budget(start: float, label: str) -> None:
        if time.perf_counter() - start > float(budget_seconds):
            raise M16_1BudgetStop(f"M16.1 wall budget exceeded before {label}")

    def _compute_keys(keys: Sequence[tuple[int, int]]) -> tuple[list[dict[str, Any]], float | None]:
        timings = []
        first_runtime: float | None = None
        for key in keys:
            _check_budget(t_campaign, f"fold {key}")
            t_fold = time.perf_counter()
            fresh_before = len(context.cache_misses)
            for cid in PANEL_ORDER:
                compute_candidate_fold(context, cid, key)
            dt = float(time.perf_counter() - t_fold)
            is_fresh = len(context.cache_misses) > fresh_before
            if first_runtime is None and is_fresh:
                first_runtime = dt
            timings.append({
                "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
                "runtime_seconds": dt, "fresh": bool(is_fresh),
            })
        return timings, first_runtime

    # Stage B: five repeat-2027 folds.
    t_stage_b = time.perf_counter()
    stage_b_keys = [(2027, i) for i in range(5)]
    stage_b_fold_timings, stage_b_first_fold_runtime = _compute_keys(stage_b_keys)
    stage_b_runtime = float(time.perf_counter() - t_stage_b)
    screening_agg = aggregate_panel(context, stage_b_keys, PANEL_ORDER)
    if abs(screening_agg["reference"]["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
        raise M16_1IntegrityError("REF_K03 repeat-2027 reference primary mismatch")
    stage_b_routes = assess_routes(config, screening_agg, "stage_b")
    stage_b_bootstrap = build_bootstrap_report(context, stage_b_keys, PANEL_ORDER, screening_agg, "stage_b")
    stage_b_robustness = build_robustness_report(context, stage_b_keys, screening_agg, "stage_b")
    stage_c_activated = bool(stage_b_routes["independent_candidate_passed"])
    screening_report = _jsonable({
        **_base_report(context),
        "schema_version": "m16-1-screening-results-v1",
        "stage": "Stage B repeat-2027 five-fold survival screening",
        "status": "COMPLETE",
        "qualification_confirmed_before_survival_outcome_evaluation": True,
        "repeat_seed": 2027,
        "outer_folds": 5,
        "folds": [f"{a}:{b}" for a, b in stage_b_keys],
        "reference": screening_agg["reference"],
        "aggregates": screening_agg["aggregates"],
        "routes": stage_b_routes,
        "stage_c_activated": stage_c_activated,
        "stage_b_fold_timings": stage_b_fold_timings,
        "first_fold_runtime_seconds": stage_b_first_fold_runtime,
        "stage_b_runtime_seconds": stage_b_runtime,
        "bootstrap": stage_b_bootstrap,
        "reference_metrics": context.reference_metrics,
        "aggregate_only_no_patient_identifiers": True,
    })
    screening_path = root / "reports/m16_1_screening_results.json"
    atomic_write_json(screening_path, screening_report)

    cv_report: dict[str, Any]
    paired_report: dict[str, Any]
    robustness_report: dict[str, Any]
    stage_c_runtime = 0.0
    stage_c_fold_timings: list[dict[str, Any]] = []
    if not stage_c_activated:
        stop_condition = "M16_1_NEGATIVE_SURVIVAL_SCREENING"
        cv_report = _jsonable({
            **_base_report(context), "schema_version": "m16-1-cv-results-v1",
            "stage": "Stage C conditional repeated 15-fold validation",
            "status": "NOT_ACTIVATED", "activated": False,
            "reason": "M16_1_INDEPENDENT_EB failed both Stage B screening routes; branch closed",
            "stage_b_screening_report_path": "reports/m16_1_screening_results.json",
            "candidates_evaluated": [], "routes": {},
            "stop_condition": stop_condition,
        })
        paired_report = _jsonable({
            **_base_report(context), "schema_version": "m16-1-paired-comparisons-v1",
            "stage_b": stage_b_bootstrap,
            "stage_c": {"status": "NOT_ACTIVATED", "activated": False, "reason": "Stage B independent candidate screening failed", "comparisons": []},
            "disclose_accumulated_development_selection_uncertainty": True,
            "aggregate_only_no_patient_identifiers": True,
        })
        robustness_report = _jsonable({
            **_base_report(context), "schema_version": "m16-1-robustness-results-v1",
            "stage_b": stage_b_robustness,
            "stage_c": {"status": "NOT_ACTIVATED", "activated": False, "reason": "Stage B independent candidate screening failed"},
            "aggregate_only_no_patient_identifiers": True,
        })
        qualification_final = "NO_FURTHER_SURVIVAL_VALIDATION"
        routes_stage_c = {}
    else:
        t_stage_c = time.perf_counter()
        all_keys = sorted(context.fold_index)
        stage_c_keys_new = [k for k in all_keys if k not in stage_b_keys]
        stage_c_fold_timings, stage_c_first = _compute_keys(all_keys)
        stage_c_runtime = float(time.perf_counter() - t_stage_c)
        stage_c_agg = aggregate_panel(context, all_keys, PANEL_ORDER)
        if abs(stage_c_agg["reference"]["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["clean_primary"]) > 1e-9:
            raise M16_1IntegrityError("REF_K03 full 15-fold clean primary mismatch")
        if abs(stage_c_agg["reference"]["scenario_primaries"][EXPECTED_K03_REFERENCE["worst_frozen_scenario"]] - EXPECTED_K03_REFERENCE["worst_frozen_primary"]) > 1e-9:
            raise M16_1IntegrityError("REF_K03 full 15-fold worst frozen reference mismatch")
        if abs(stage_c_agg["reference"]["scenario_primaries"][EXPECTED_K03_REFERENCE["worst_schedule_scenario"]] - EXPECTED_K03_REFERENCE["worst_schedule_primary"]) > 1e-8:
            raise M16_1IntegrityError("REF_K03 full 15-fold worst schedule reference mismatch")
        routes_stage_c = assess_routes(config, stage_c_agg, "stage_c")
        stage_c_bootstrap = build_bootstrap_report(context, all_keys, PANEL_ORDER, stage_c_agg, "stage_c")
        stage_c_robustness = build_robustness_report(context, all_keys, stage_c_agg, "stage_c")
        independent_passed = bool(routes_stage_c["independent_candidate_passed"])
        stop_condition = "M16_1_CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW" if independent_passed else "M16_1_NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
        qualification_final = "CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW" if independent_passed else "NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
        cv_report = _jsonable({
            **_base_report(context), "schema_version": "m16-1-cv-results-v1",
            "stage": "Stage C conditional 15-fold repeated validation",
            "status": "COMPLETE", "activated": True,
            "repeat_seeds": [2027, 2028, 2029], "outer_folds_per_repeat": 5,
            "folds": [f"{a}:{b}" for a, b in all_keys],
            "reference": stage_c_agg["reference"],
            "aggregates": stage_c_agg["aggregates"],
            "routes": routes_stage_c,
            "stage_c_activated": True,
            "stage_c_fold_timings": stage_c_fold_timings,
            "first_fold_runtime_seconds_stage_c": stage_c_first,
            "stage_c_runtime_seconds": stage_c_runtime,
            "stop_condition": stop_condition,
            "reference_metrics": context.reference_metrics,
            "repeated_development_cv_is_exploratory_not_independent_confirmation": True,
            "aggregate_only_no_patient_identifiers": True,
        })
        paired_report = _jsonable({
            **_base_report(context), "schema_version": "m16-1-paired-comparisons-v1",
            "stage_b": stage_b_bootstrap,
            "stage_c": stage_c_bootstrap,
            "disclose_accumulated_development_selection_uncertainty": True,
            "aggregate_only_no_patient_identifiers": True,
        })
        robustness_report = _jsonable({
            **_base_report(context), "schema_version": "m16-1-robustness-results-v1",
            "stage_b": stage_b_robustness,
            "stage_c": stage_c_robustness,
            "aggregate_only_no_patient_identifiers": True,
        })

    cv_path = root / "reports/m16_1_cv_results.json"
    paired_path = root / "reports/m16_1_paired_comparisons.json"
    robustness_path = root / "reports/m16_1_robustness_results.json"
    atomic_write_json(cv_path, cv_report)
    atomic_write_json(paired_path, paired_report)
    atomic_write_json(robustness_path, robustness_report)

    total_wall = float(time.perf_counter() - t_campaign)
    peak_kib = _peak_rss_kib()
    runtime_report = _jsonable({
        **_base_report(context), "schema_version": "m16-1-runtime-resources-v1",
        "status": qualification_final,
        "stop_condition": stop_condition,
        "cpu_only": True, "gpu_or_cuda_used": False,
        "platform": platform.platform(),
        "library_versions": _library_versions(),
        "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "resource_policy_limits": config["resource_policy"],
        "timings_seconds": {
            "qualification": qualification_seconds,
            "prepare_context": prep_seconds,
            "stage_b": stage_b_runtime,
            "stage_c": stage_c_runtime,
            "total_campaign_wall_seconds": total_wall,
        },
        "first_fold_runtime_seconds": stage_b_first_fold_runtime if stage_b_first_fold_runtime is not None else 0.0,
        "stage_b_runtime_seconds": stage_b_runtime,
        "stage_c_activated": bool(stage_c_activated),
        "stage_c_runtime_seconds": stage_c_runtime,
        "stage_b_fold_timings": stage_b_fold_timings,
        "stage_c_fold_timings": stage_c_fold_timings,
        "peak_rss_kib": float(peak_kib),
        "peak_rss_gib": float(peak_kib / (1024.0 * 1024.0)),
        "memory_targets_satisfied": bool(peak_kib / (1024.0 * 1024.0) < 2.0),
        "hard_memory_ceiling_satisfied": bool(peak_kib / (1024.0 * 1024.0) < 10.0),
        "wall_budget_seconds": float(budget_seconds),
        "wall_budget_satisfied": bool(total_wall <= float(budget_seconds)),
        "cache_hits": list(context.cache_hits),
        "cache_misses": list(context.cache_misses),
        "fresh_candidate_fold_checkpoints": len([c for c in context.cache_misses if c.startswith("candidate:")]),
        "fresh_physical_folds": len({tuple(c.split(":")[2:4]) for c in context.cache_misses if c.startswith("candidate:")}),
        "protected_evidence": verify_protected_evidence(root, config),
        "deliverables_written": list(EXPECTED_DELIVERABLES),
        "m16_negative_gate_preserved": True,
        "joint_branch_closed": True,
        "aggregate_only_no_patient_identifiers": True,
    })
    runtime_path = root / "reports/m16_1_runtime_resources.json"
    atomic_write_json(runtime_path, runtime_report)
    markdown = build_markdown_report(
        context=context, qualification=qualification, feature_manifest=feature_manifest,
        screening={**screening_report, "aggregates": screening_agg["aggregates"]},
        cv_results=cv_report, paired=paired_report, robustness=robustness_report,
        runtime=runtime_report,
    )
    md_path = root / "reports/M16_1_independent_eb_survival_screening.md"
    atomic_write_text(md_path, markdown)
    return {
        "status": qualification_final,
        "stop_condition": stop_condition,
        "independent_model_qualified": True,
        "stage_c_activated": bool(stage_c_activated),
        "total_campaign_wall_seconds": total_wall,
        "peak_rss_kib": float(peak_kib),
        "deliverables": list(EXPECTED_DELIVERABLES),
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Run M16.1 independent EB survival screening")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config", default="configs/m16_1_independent_eb_survival.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m16_1")
    parser.add_argument("--budget-seconds", type=float, default=1800.0)
    args = parser.parse_args(argv)
    result = run_m16_1_campaign(
        repo_root=args.repo_root, config_path=args.config, data_root=args.data_root,
        artifacts_root=args.artifacts_root, budget_seconds=args.budget_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0

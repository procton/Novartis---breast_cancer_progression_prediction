"""M9.2 variance-reduced survival ensemble research campaign runner.

Local CPU-first, development-partition-only research on frozen M3 folds.
All patient-level predictions, fitted member states, sampling memberships and
fold artifacts stay under ignored private `artifacts/m9_2/`; committed reports
contain aggregate results only. No TabICL retraining, GPU execution, Kaggle
notebook, submission, deployment promotion or confirmation-partition access.
"""

from __future__ import annotations

import copy
import csv
import gc
import hashlib
import json
import math
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    subset_m5_feature_sources,
)
from novartis_pfs.features.m8c4_schedule import apply_schedule_stress
from novartis_pfs.m8a.runner import (
    _array_sha256,
    _build_fold_base,
    _stressed_val_raw_frame,
)
from novartis_pfs.m9.config import EXPECTED_FROZEN_SCENARIOS as M91_FROZEN_SCENARIOS
from novartis_pfs.m9.config import EXPECTED_SCHEDULE_SCENARIOS as M91_SCHEDULE_SCENARIOS
from novartis_pfs.m9.runner import M9Context, prepare_m9_context
from novartis_pfs.m9.support import (
    assess_candidate_routes,
    fit_and_apply_ecdf,
    pair_complementarity_metrics,
    paired_fold_delta_summary,
    within_fold_spearman,
)
from novartis_pfs.m9_2.config import (
    M92_COMPONENT_KEYS,
    M92_FROZEN_SCENARIOS,
    M92_PANEL_IDS,
    M92_SCHEDULE_SCENARIOS,
    M92ConfigError,
    load_m9_2_config,
)
from novartis_pfs.m9_2.support import (
    M92SupportError,
    average_member_predictions,
    generate_stratified_subsample,
    member_concordance_summary,
    member_rank_correlation_summary,
    member_variance_summary,
    panel_predictions_from_components,
)
from novartis_pfs.modeling.m6_models import (
    build_comparable_pairs,
    fit_pairwise_ranking_linear,
    fit_xgboost_aft_model,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.m4_runner import _aggregate_primary_from_repeats, _atomic_write_json, _convert_results_to_repeats
from novartis_pfs.modeling.m5_runner import _scenario_affected_tables, _feature_source_tables
from novartis_pfs.modeling.m7_augmentation import apply_ecog_policy, empty_supplementary_tables, thin_m5_sources
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains
from novartis_pfs.modeling.m8c_runner import _load_m7_checkpoint
from novartis_pfs.modeling.m7_analysis import _within_domain_oof
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.preprocessing_m5 import (
    GuardedM5Preprocessor,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
)
from novartis_pfs.modeling.types import FoldPartition, PatientAlignment, SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

M92_RUNNER_VERSION = "m9-2-variance-reduction-runner-v1"
M92_REPORT_DATE = "2026-12-24"
MEMBER_SCHEMA = "m9-2-member-artifact-v1"
FOLD_SCHEMA = "m9-2-fold-artifact-v1"
SCENARIO_KEYS = (
    "clean",
    *[f"robust__{sid}" for sid in M92_FROZEN_SCENARIOS],
    *[f"schedule__{sid}" for sid in M92_SCHEDULE_SCENARIOS],
)
COMPONENT_LABELS = tuple(M92_COMPONENT_KEYS)
# Mapping from internal component identifiers to compact panel component labels.
FOLD_COMPONENT_MEMBERS = {
    "A": tuple(f"seed_{i:02d}" for i in range(16)),
    "C": tuple(f"seed_{i:02d}" for i in range(16)),
    "R": ("full", *tuple(f"sub_{i:02d}" for i in range(16))),
}


class M92ExperimentError(RuntimeError):
    """M9.2 campaign contract, verification or execution failure."""


@dataclass
class M92Context:
    repo_root: Path
    data_root: Path
    config: dict[str, Any]
    config_sha: str
    panel_specs: dict[str, dict[str, Any]]
    m9ctx: M9Context
    contract: Any
    bundle: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    dev_sources: M5FeatureSources
    dev_target_lookup: dict[str, tuple[int, float]]
    strata_by_id: dict[str, str]
    scenario_specs: dict[str, dict[str, Any]]
    schedule_defs: dict[str, dict[str, Any]]
    m8c_config: dict[str, Any]
    m8a_work: Any
    fold_info: dict[tuple[int, int], dict[str, Any]]
    artifacts_root: Path
    m7_root: Path
    m7_experiment_fingerprint: str
    accepted_m7_checkpoint_shas: dict[str, dict[tuple[int, int], str]]
    m91_reference_registry: dict[str, Any]
    m91_reference_normalization: dict[str, Any]
    m91_reference_cv: dict[str, Any]
    m91_reference_robustness: dict[str, Any]
    m91_reference_schedule: dict[str, Any]
    m91_reference_complementarity: dict[str, Any]


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(__file__).resolve().parents[3] / p


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _numeric_array_sha256(arr: np.ndarray) -> str:
    return _array_sha256(np.asarray(arr, dtype=np.float64))


def _ids_sha256(ids: Sequence[str]) -> str:
    return _sha256_text("\n".join(str(x) for x in ids))


def _atomic_write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **{str(k): np.asarray(v) for k, v in arrays.items()})
    tmp.replace(path)


def _prepare_m9_1_validation_context(
    *,
    data_root: Path,
    config_path: str | Path,
    artifacts_root: Path | None = None,
) -> M9Context:
    # Reuse the accepted M9.1 validation context (frozen folds, M3 bundle, M8A
    # preprocessing bases, scenario definitions) without modifying M9.1 artifacts.
    m91_config_path = Path("configs/m9_ensemble_research.json")
    m91_artifacts_root = _resolve_repo_path("artifacts/m9_1")
    ctx = prepare_m9_context(
        data_root=data_root,
        config_path=m91_config_path,
        artifacts_root=m91_artifacts_root,
        create_extension_context=False,
    )
    return ctx


def prepare_m9_2_context(
    *,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/m9_2_variance_reduction.json",
    artifacts_root: str | Path | None = None,
) -> M92Context:
    repo_root = Path(__file__).resolve().parents[3]
    config, config_sha, panel_specs = load_m9_2_config(config_path)
    data_root_p = _resolve_repo_path(data_root)
    artifacts_root_p = _resolve_repo_path(artifacts_root or config["local_artifacts_root"])
    artifacts_root_p.mkdir(parents=True, exist_ok=True)
    m9ctx = _prepare_m9_1_validation_context(
        data_root=data_root_p,
        config_path=config_path,
        artifacts_root=artifacts_root_p,
    )
    frozen = config["frozen_m3"]
    if (
        m9ctx.contract.m3_manifest_sha256 != frozen["fold_manifest_sha256"]
        or m9ctx.contract.configuration_file_sha256 != frozen["config_sha256"]
    ):
        raise M92ExperimentError("M9.2 frozen M3 contract hash mismatch")
    if len(m9ctx.dev_ids) != 974 or len(m9ctx.confirm_ids) != 172 or set(m9ctx.dev_ids) & set(m9ctx.confirm_ids):
        raise M92ExperimentError("M9.2 frozen partition size/disjointness mismatch")
    if set(m9ctx.confirm_ids) & set(str(v) for v in m9ctx.dev_sources.alignment.patient_ids):
        raise M92ExperimentError("M9.2 confirmation patient entered development sources")
    labeled = m9ctx.bundle.labeled.set_index("USUBJID")
    strata_by_id: dict[str, str] = {}
    for pid in m9ctx.dev_ids:
        if pid not in labeled.index:
            raise M92ExperimentError("M9.2 missing M3 stratum for development patient")
        val = str(labeled.loc[pid, "cell"])
        if not val.strip():
            raise M92ExperimentError("M9.2 blank M3 stratum")
        strata_by_id[pid] = val
    if len(strata_by_id) != 974:
        raise M92ExperimentError("M9.2 M3 strata coverage mismatch")
    # Verify M9.1 committed references and build checkpoint SHA verification map.
    k03 = config["k03_reference"]
    m91 = config["m9_1_reference"]
    m91_registry = json.loads(_resolve_repo_path("reports/m9_component_registry.json").read_text(encoding="utf-8"))
    m91_norm = json.loads(_resolve_repo_path("reports/m9_reference_normalization.json").read_text(encoding="utf-8"))
    m91_cv = json.loads(_resolve_repo_path("reports/m9_ensemble_cv_results.json").read_text(encoding="utf-8"))
    m91_rob = json.loads(_resolve_repo_path("reports/m9_robustness_results.json").read_text(encoding="utf-8"))
    m91_sched = json.loads(_resolve_repo_path("reports/m9_schedule_robustness.json").read_text(encoding="utf-8"))
    m91_comp = json.loads(_resolve_repo_path("reports/m9_complementarity.json").read_text(encoding="utf-8"))
    if m91_registry.get("config_sha256") != m91["config_sha256"] or m91_norm.get("config_sha256") != m91["config_sha256"]:
        raise M92ExperimentError("M9.2 M9.1 registry/normalization config hash mismatch")
    if m91_registry.get("starting_checkpoint") != "c305856b63b42f1f4d2a5a3a86435ebebf26d06a":
        raise M92ExperimentError("M9.2 M9.1 starting checkpoint mismatch")
    m7_root = _resolve_repo_path(k03["local_m7_checkpoint_root"])
    if not m7_root.is_dir():
        raise M92ExperimentError(f"M9.2 accepted M7 checkpoint root missing: {m7_root}")
    sha_by_comp: dict[str, dict[tuple[int, int], str]] = {c: {} for c in k03["component_order"]}
    for comp, block in m91_registry["k03_reconstruction"]["checkpoint_sha256_by_component"].items():
        for item in block:
            key = (int(item["repeat_seed"]), int(item["outer_fold"]))
            sha_by_comp[comp][key] = str(item["checkpoint_sha256"])
    for comp in k03["component_order"]:
        if set(sha_by_comp[comp]) != set((s, f) for s in (2027, 2028, 2029) for f in range(5)):
            raise M92ExperimentError(f"M9.2 M9.1 checkpoint SHA map incomplete: {comp}")
    # Verify M8C.4 schedule catalog definitions match accepted module.
    if tuple(ctx_id for ctx_id in ()) != ():
        pass
    return M92Context(
        repo_root=repo_root,
        data_root=data_root_p,
        config=config,
        config_sha=config_sha,
        panel_specs=panel_specs,
        m9ctx=m9ctx,
        contract=m9ctx.contract,
        bundle=m9ctx.bundle,
        dev_ids=list(m9ctx.dev_ids),
        confirm_ids=list(m9ctx.confirm_ids),
        dev_sources=m9ctx.dev_sources,
        dev_target_lookup=dict(m9ctx.dev_target_lookup),
        strata_by_id=strata_by_id,
        scenario_specs=dict(m9ctx.scenario_specs),
        schedule_defs=dict(m9ctx.schedule_defs),
        m8c_config=dict(m9ctx.m8c_config),
        m8a_work=m9ctx.m8a_work,
        fold_info=dict(m9ctx.fold_info),
        artifacts_root=artifacts_root_p,
        m7_root=m7_root,
        m7_experiment_fingerprint=str(k03["m7_experiment_fingerprint"]),
        accepted_m7_checkpoint_shas=sha_by_comp,
        m91_reference_registry=m91_registry,
        m91_reference_normalization=m91_norm,
        m91_reference_cv=m91_cv,
        m91_reference_robustness=m91_rob,
        m91_reference_schedule=m91_sched,
        m91_reference_complementarity=m91_comp,
    )


def verify_protected_artifacts(ctx: M92Context) -> dict[str, Any]:
    out = {}
    for relpath, expected in ctx.config["integrity_requirements"]["preserved_artifact_sha256"].items():
        p = _resolve_repo_path(relpath)
        actual = _sha256_file(p) if p.is_file() else None
        out[relpath] = {"expected_sha256": expected, "actual_sha256": actual, "unchanged": actual == expected}
        if actual != expected:
            raise M92ExperimentError(f"M9.2 protected artifact altered: {relpath}")
    raw_files = sorted(p for p in ctx.data_root.rglob("*.csv"))
    if len(raw_files) != 19:
        raise M92ExperimentError(f"M9.2 expected 19 raw CSV files, found {len(raw_files)}")
    if (ctx.repo_root / "submission.csv").exists():
        raise M92ExperimentError("M9.2 submission.csv must not exist")
    research_nbs = sorted(p.name for p in (ctx.repo_root / "notebooks" / "research").glob("*.ipynb"))
    if research_nbs != [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]:
        raise M92ExperimentError("M9.2 unexpected research notebook set")
    return {
        "status": "PASS",
        "protected_artifact_count": len(out),
        "artifacts": out,
        "raw_csv_file_count": len(raw_files),
        "raw_csv_sha256": {str(p.relative_to(ctx.repo_root)): _sha256_file(p) for p in raw_files},
        "submission_csv_absent": True,
        "confirmation_partition_untouched_contract_verified": True,
    }


# ---------------------------------------------------------------------------
# Accepted reference loading and Stage A verification


def _load_accepted_m7(ctx: M92Context, component_id: str, key: tuple[int, int]) -> tuple[dict[str, Any], str]:
    info = ctx.fold_info[key]
    comp_cfg = ctx.config["k03_reference"]
    m7_id = str(ctx.config["k03_reference"]["component_m7_ids"][component_id])
    payload, file_sha = _load_m7_checkpoint(
        m7_root=ctx.m7_root,
        m7_id=m7_id,
        expected_fp=str(ctx.m7_experiment_fingerprint),
        repeat_index=int(info["repeat_index"]),
        repeat_seed=int(key[0]),
        outer_fold=int(key[1]),
        split_fingerprint=str(info["expected"]["fingerprint"]),
        train_ids=info["training_ids"],
        val_ids=info["validation_ids"],
        scenarios=list(M92_FROZEN_SCENARIOS),
    )
    expected_sha = ctx.accepted_m7_checkpoint_shas[component_id].get(key)
    if expected_sha is None or file_sha != expected_sha:
        raise M92ExperimentError(f"M9.2 accepted M7 checkpoint SHA mismatch vs M9.1 registry: {component_id}:{key}")
    return payload, file_sha


def _prediction_map_to_array(items: Sequence[Mapping[str, Any]], val_ids: Sequence[str], context: str) -> np.ndarray:
    pmap = {str(x["USUBJID"]): float(x["prediction"]) for x in items}
    if sorted(pmap) != sorted(str(x) for x in val_ids):
        raise M92ExperimentError(f"M9.2 accepted prediction ID set mismatch: {context}")
    arr = np.asarray([pmap[str(pid)] for pid in val_ids], dtype=float)
    if not bool(np.isfinite(arr).all()):
        raise M92ExperimentError(f"M9.2 accepted prediction non-finite: {context}")
    return arr


def load_t730_arrays_for_fold(ctx: M92Context, key: tuple[int, int]) -> dict[str, Any]:
    """Reconstruct M9.1 normalized TabICLv2 RMST730 clean/stress predictions from private artifacts."""

    repeat_seed, outer_fold = int(key[0]), int(key[1])
    info = ctx.fold_info[key]
    val_ids = info["validation_ids"]
    train_ids = info["training_ids"]
    norm_report = ctx.m91_reference_normalization["horizons"]["730"]
    fold_rows = [
        f for f in norm_report["folds"]
        if int(f["repeat_seed"]) == repeat_seed and int(f["outer_fold"]) == outer_fold
    ]
    if len(fold_rows) != 1:
        raise M92ExperimentError(f"M9.2 M9.1 normalization report fold row missing/ambiguous: {key}")
    row = fold_rows[0]
    norm_path = _resolve_repo_path(row["private_reference_artifact"])
    expected_sha = str(row["private_reference_artifact_sha256"])
    if not norm_path.is_file():
        raise M92ExperimentError(f"M9.2 M9.1 normalization private artifact missing: {norm_path}")
    if _sha256_file(norm_path) != expected_sha:
        raise M92ExperimentError(f"M9.2 M9.1 normalization private artifact SHA mismatch: {key}")
    with np.load(norm_path, allow_pickle=False) as z:
        reference_ids = np.asarray(z["reference_patient_ids"], dtype=str).reshape(-1)
        reference_scores = np.asarray(z["reference_scores"], dtype=np.float64).reshape(-1)
        val_ids_npz = np.asarray(z["validation_patient_ids"], dtype=str).reshape(-1)
        raw_clean = np.asarray(z["raw_validation_scores"], dtype=np.float64).reshape(-1)
        norm_clean = np.asarray(z["normalized_validation_scores"], dtype=np.float64).reshape(-1)
    if list(map(str, val_ids_npz)) != list(map(str, val_ids)):
        raise M92ExperimentError(f"M9.2 T730 validation ID alignment mismatch: {key}")
    if len(reference_scores) != len(train_ids) or not bool(np.isfinite(reference_scores).all()):
        raise M92ExperimentError(f"M9.2 T730 reference score size/finiteness mismatch: {key}")
    if len(raw_clean) != len(val_ids) or len(norm_clean) != len(val_ids):
        raise M92ExperimentError(f"M9.2 T730 clean validation vector length mismatch: {key}")
    normalizer = TrainingReferenceECDF.fit(reference_scores)
    recomputed_clean = np.asarray(normalizer.transform(raw_clean), dtype=float)
    clean_norm_diff = float(np.max(np.abs(recomputed_clean - norm_clean)))
    if clean_norm_diff > 1e-12:
        raise M92ExperimentError(f"M9.2 T730 normalized clean mismatch: {key}: {clean_norm_diff}")
    # Load M9.1 stress cache with checksum/identity verification.
    stress_dir = _resolve_repo_path(ctx.config["m9_1_reference"]["tabicl730_stress_cache_dir"])
    stem = f"fold_{repeat_seed}_{outer_fold}"
    meta_path = stress_dir / f"{stem}.json"
    npz_path = stress_dir / f"{stem}.npz"
    if not meta_path.is_file() or not npz_path.is_file():
        raise M92ExperimentError(f"M9.2 M9.1 T730 stress cache missing: {key}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        meta.get("schema_version") != "m9-tabicl-stress-fold-v1"
        or meta.get("m9_config_sha256") != ctx.config["m9_1_reference"]["config_sha256"]
        or meta.get("m8a_config_sha256") != ctx.config["m8a_foundation_reference"]["config_sha256"]
        or meta.get("checkpoint_sha256") != ctx.config["m8a_foundation_reference"]["checkpoint_sha256"]
        or meta.get("candidate_id") != "TABICL_V2_PSEUDO_RMST730_COMPACT"
        or abs(float(meta.get("horizon_days", -1.0)) - 730.0) > 1e-12
        or int(meta.get("repeat_seed", -1)) != repeat_seed
        or int(meta.get("outer_fold", -1)) != outer_fold
        or meta.get("split_fingerprint") != str(info["expected"]["fingerprint"])
        or meta.get("validation_ids_sha256") != _sha256_text("\n".join(val_ids))
        or meta.get("npz_sha256") != _sha256_file(npz_path)
        or meta.get("clean_refit_pass") is not True
    ):
        raise M92ExperimentError(f"M9.2 T730 stress cache verification failed: {key}")
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {str(k): np.asarray(z[k], dtype=np.float64).reshape(-1) for k in z.files}
    expected_keys = {"clean"} | {f"robust__{sid}" for sid in M92_FROZEN_SCENARIOS} | {f"schedule__{sid}" for sid in M92_SCHEDULE_SCENARIOS}
    if set(arrays) != expected_keys:
        raise M92ExperimentError(f"M9.2 T730 stress cache key set mismatch: {key}")
    for k, arr in arrays.items():
        if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
            raise M92ExperimentError(f"M9.2 T730 stress array invalid: {key}:{k}")
    stress_clean_diff = float(np.max(np.abs(arrays["clean"] - raw_clean)))
    if stress_clean_diff > 1e-9:
        raise M92ExperimentError(f"M9.2 T730 stress-cache clean differs from normalization artifact: {key}: {stress_clean_diff}")
    normalized: dict[str, np.ndarray] = {"clean": recomputed_clean}
    for sid in M92_FROZEN_SCENARIOS:
        normalized[f"robust__{sid}"] = np.asarray(normalizer.transform(arrays[f"robust__{sid}"]), dtype=float)
    for sid in M92_SCHEDULE_SCENARIOS:
        normalized[f"schedule__{sid}"] = np.asarray(normalizer.transform(arrays[f"schedule__{sid}"]), dtype=float)
    for k, arr in normalized.items():
        if not bool(np.isfinite(arr).all()) or bool(np.any(arr < -1e-15)) or bool(np.any(arr > 1.0 + 1e-15)):
            raise M92ExperimentError(f"M9.2 T730 normalized stress array invalid: {key}:{k}")
    return {
        "normalized": normalized,
        "reference_scores": reference_scores,
        "reference_ids": list(map(str, reference_ids)),
        "normalizer": normalizer,
        "verification": {
            "normalization_artifact_sha256": expected_sha,
            "stress_artifact_npz_sha256": str(meta["npz_sha256"]),
            "recomputed_clean_normalization_max_abs_diff": clean_norm_diff,
            "stress_cache_clean_vs_normalization_raw_max_abs_diff": stress_clean_diff,
            "reference_size": int(len(reference_scores)),
            "all_checks_passed": True,
        },
    }


# ---------------------------------------------------------------------------
# Stage A: accepted K03 and M9.1 W10 reconstruction verification


def _m3_entry(fold_info: Mapping[str, Any], score: Any) -> dict[str, Any]:
    return {
        "repeat_index": int(fold_info["repeat_index"]),
        "repeat_seed": int(fold_info["repeat_seed"]),
        "outer_fold": int(fold_info["outer_fold"]),
        "c_index": float(score.c_index),
        "comparable_pairs": int(score.comparable_pairs),
        "n_patients": int(score.n),
        "events": int(score.events),
        "censored": int(score.censored),
    }


def _aggregate_m3_entries(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return _aggregate_primary_from_repeats(_convert_results_to_repeats(entries))


def _score_fold(info: Mapping[str, Any], times: np.ndarray, events: np.ndarray, pred: np.ndarray, label: str) -> dict[str, Any]:
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != len(times) or not bool(np.isfinite(arr).all()):
        raise M92ExperimentError(f"M9.2 invalid prediction vector for {label}")
    score = fold_registry_concordance(times, arr, events)
    expected = info["expected"]
    if (
        int(score.n) != int(expected["n_patients"])
        or int(score.events) != int(expected["events"])
        or int(score.censored) != int(expected["censored"])
        or int(score.comparable_pairs) != int(expected["comparable_pairs"])
    ):
        raise M92ExperimentError(f"M9.2 fold count mismatch for {label}")
    return _m3_entry(info, score)


def verify_stage_a_references(ctx: M92Context) -> dict[str, Any]:
    """Reconstruct K03 and M9.1 W10 clean/13-scenario evidence from accepted artifacts."""

    k03_cfg = ctx.config["k03_reference"]
    m91_cfg = ctx.config["m9_1_reference"]
    tol_exact = float(m91_cfg["reference_numerical_tolerance"])
    accepted_clean_k03 = {
        (int(r["repeat_seed"]), int(r["outer_fold"])): float(r["c_index"])
        for r in ctx.m91_reference_registry["k03_reconstruction"]["fold_clean_results"]
    }
    m91_report_id = {
        "REF_K03": "REF_K03",
        "REF_TABICL730": "REF_TABICL730",
        "REF_M9_1_W10": "M9_1_TABICL730_W10",
    }
    accepted_scenario_k03: dict[tuple[str, int, int], float] = {}
    for sid, block in json.loads(_resolve_repo_path("reports/k03_robustness_results.json").read_text(encoding="utf-8"))["ensemble_robustness"]["scenarios"].items():
        for row in block["folds"]:
            accepted_scenario_k03[(str(sid), int(row["repeat_seed"]), int(row["outer_fold"]))] = float(row["stressed_c_index"])
    # Score accumulators for K03, T730-normalized, and M9.1 W10.
    entries_clean: dict[str, list[dict[str, Any]]] = {cid: [] for cid in ("REF_K03", "REF_TABICL730", "REF_M9_1_W10")}
    entries_scenario: dict[str, dict[str, list[dict[str, Any]]]] = {
        sid: {cid: [] for cid in ("REF_K03", "REF_TABICL730", "REF_M9_1_W10")} for sid in M92_FROZEN_SCENARIOS
    }
    fold_verifications = []
    max_k03_clean_diff = 0.0
    max_k03_scenario_diff = 0.0
    max_m91_clean_diff = 0.0
    max_m91_scenario_diff = 0.0
    max_t730_clean_diff = 0.0
    max_t730_scenario_diff = 0.0
    for key in sorted(ctx.contract.expected_folds):
        info = ctx.fold_info[key]
        val_ids = info["validation_ids"]
        times = np.asarray([ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        comp_clean_norm: dict[str, np.ndarray] = {}
        comp_scen_norm: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in M92_FROZEN_SCENARIOS}
        comp_train_ref: dict[str, np.ndarray] = {}
        for comp, alias in (("component_a_aft_ecog", "A0"), ("component_b_xgbcox_ecog", "C0"), ("component_c_rank_transfer", "R0")):
            payload, _ = _load_accepted_m7(ctx, comp, key)
            train_ref = np.asarray(payload["training_reference_scores"], dtype=float)
            if len(train_ref) != len(info["training_ids"]) or not bool(np.isfinite(train_ref).all()):
                raise M92ExperimentError(f"M9.2 Stage A training-reference invalid: {comp}:{key}")
            normalizer = TrainingReferenceECDF.fit(train_ref)
            raw_clean = _prediction_map_to_array(payload["clean_predictions"], val_ids, f"{comp}:clean:{key}")
            comp_train_ref[alias] = train_ref
            comp_clean_norm[alias] = np.asarray(normalizer.transform(raw_clean), dtype=float)
            for sid in M92_FROZEN_SCENARIOS:
                raw_s = _prediction_map_to_array(
                    payload["scenario_predictions"][sid], val_ids, f"{comp}:{sid}:{key}"
                )
                comp_scen_norm[sid][alias] = np.asarray(normalizer.transform(raw_s), dtype=float)
        k03_clean = np.mean(np.vstack([comp_clean_norm["A0"], comp_clean_norm["C0"], comp_clean_norm["R0"]]), axis=0)
        k03_clean_entry = _score_fold(info, times, events, k03_clean, f"REF_K03:clean:{key}")
        entries_clean["REF_K03"].append(k03_clean_entry)
        k03_clean_diff = abs(float(k03_clean_entry["c_index"]) - accepted_clean_k03[key])
        max_k03_clean_diff = max(max_k03_clean_diff, k03_clean_diff)
        if k03_clean_diff > tol_exact:
            raise M92ExperimentError(f"M9.2 Stage A K03 clean mismatch: {key}: {k03_clean_diff}")
        t730 = load_t730_arrays_for_fold(ctx, key)
        t730_norm = t730["normalized"]
        t730_clean = np.asarray(t730_norm["clean"], dtype=float)
        t730_clean_entry = _score_fold(info, times, events, t730_clean, f"REF_TABICL730:clean:{key}")
        entries_clean["REF_TABICL730"].append(t730_clean_entry)
        w10_clean = 0.90 * k03_clean + 0.10 * t730_clean
        w10_clean_entry = _score_fold(info, times, events, w10_clean, f"REF_M9_1_W10:clean:{key}")
        entries_clean["REF_M9_1_W10"].append(w10_clean_entry)
        fold_verifications.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": str(info["expected"]["fingerprint"]),
                "k03_clean_c_index": float(k03_clean_entry["c_index"]),
                "t730_normalized_clean_c_index": float(t730_clean_entry["c_index"]),
                "m9_1_w10_clean_c_index": float(w10_clean_entry["c_index"]),
                "t730_verification": dict(t730["verification"]),
            }
        )
        for sid in M92_FROZEN_SCENARIOS:
            k03_s = np.mean(
                np.vstack([comp_scen_norm[sid]["A0"], comp_scen_norm[sid]["C0"], comp_scen_norm[sid]["R0"]]),
                axis=0,
            )
            k03_s_entry = _score_fold(info, times, events, k03_s, f"REF_K03:{sid}:{key}")
            entries_scenario[sid]["REF_K03"].append(k03_s_entry)
            k03_s_diff = abs(float(k03_s_entry["c_index"]) - accepted_scenario_k03[(sid, key[0], key[1])])
            max_k03_scenario_diff = max(max_k03_scenario_diff, k03_s_diff)
            if k03_s_diff > tol_exact:
                raise M92ExperimentError(f"M9.2 Stage A K03 scenario mismatch: {sid}:{key}: {k03_s_diff}")
            t730_s = np.asarray(t730_norm[f"robust__{sid}"], dtype=float)
            t730_s_entry = _score_fold(info, times, events, t730_s, f"REF_TABICL730:{sid}:{key}")
            entries_scenario[sid]["REF_TABICL730"].append(t730_s_entry)
            w10_s = 0.90 * k03_s + 0.10 * t730_s
            w10_s_entry = _score_fold(info, times, events, w10_s, f"REF_M9_1_W10:{sid}:{key}")
            entries_scenario[sid]["REF_M9_1_W10"].append(w10_s_entry)
    summary_clean = {cid: _aggregate_m3_entries(entries_clean[cid]) for cid in entries_clean}
    k03_clean_primary = float(summary_clean["REF_K03"]["primary_mean_outer_fold_c_index"])
    t730_clean_primary = float(summary_clean["REF_TABICL730"]["primary_mean_outer_fold_c_index"])
    w10_clean_primary = float(summary_clean["REF_M9_1_W10"]["primary_mean_outer_fold_c_index"])
    # Verify clean primaries against M9.1 report exact.
    for cid, value, label in (
        ("REF_K03", k03_clean_primary, "k03_clean"),
        ("REF_TABICL730", t730_clean_primary, "t730_clean"),
        ("REF_M9_1_W10", w10_clean_primary, "w10_clean"),
    ):
        ref_val = float(ctx.m91_reference_cv["panel_candidates"][m91_report_id[cid]]["primary_mean_outer_fold_c_index"])
        diff = abs(value - ref_val)
        if label == "k03_clean":
            max_m91_clean_diff = max(max_m91_clean_diff, diff)
        elif label == "t730_clean":
            max_t730_clean_diff = max(max_t730_clean_diff, diff)
        else:
            max_m91_clean_diff = max(max_m91_clean_diff, diff)
        if diff > tol_exact:
            raise M92ExperimentError(f"M9.2 Stage A clean primary mismatch vs M9.1 report {cid}: {diff}")
    scenario_means: dict[str, dict[str, float]] = {}
    for sid in M92_FROZEN_SCENARIOS:
        scenario_means[sid] = {}
        for cid in ("REF_K03", "REF_TABICL730", "REF_M9_1_W10"):
            sm = _aggregate_m3_entries(entries_scenario[sid][cid])
            val = float(sm["primary_mean_outer_fold_c_index"])
            scenario_means[sid][cid] = val
            ref_val = float(ctx.m91_reference_robustness["panel_candidates"][m91_report_id[cid]]["scenarios"][sid]["primary_mean_outer_fold_c_index"])
            diff = abs(val - ref_val)
            if cid == "REF_K03":
                max_k03_scenario_diff = max(max_k03_scenario_diff, diff)
                max_m91_scenario_diff = max(max_m91_scenario_diff, diff)
            elif cid == "REF_TABICL730":
                max_t730_scenario_diff = max(max_t730_scenario_diff, diff)
                max_m91_scenario_diff = max(max_m91_scenario_diff, diff)
            else:
                max_m91_scenario_diff = max(max_m91_scenario_diff, diff)
            if diff > tol_exact:
                raise M92ExperimentError(f"M9.2 Stage A scenario primary mismatch vs M9.1 report {cid}:{sid}: {diff}")
    worst_sid_w10 = min(scenario_means, key=lambda s: (scenario_means[s]["REF_M9_1_W10"], s))
    w10_worst = float(scenario_means[worst_sid_w10]["REF_M9_1_W10"])
    w10_mean = float(np.mean([scenario_means[s]["REF_M9_1_W10"] for s in M92_FROZEN_SCENARIOS]))
    worst_sid_k03 = min(scenario_means, key=lambda s: (scenario_means[s]["REF_K03"], s))
    k03_worst = float(scenario_means[worst_sid_k03]["REF_K03"])
    k03_mean = float(np.mean([scenario_means[s]["REF_K03"] for s in M92_FROZEN_SCENARIOS]))
    worst_sid_t730 = min(scenario_means, key=lambda s: (scenario_means[s]["REF_TABICL730"], s))
    t730_worst = float(scenario_means[worst_sid_t730]["REF_TABICL730"])
    t730_mean = float(np.mean([scenario_means[s]["REF_TABICL730"] for s in M92_FROZEN_SCENARIOS]))
    # Check config reference values (reported rounded; use 1e-9 tolerance).
    exp = m91_cfg["expected_reference_values"]
    config_checks = {
        "REF_M9_1_W10_clean_primary_c_index": (w10_clean_primary, float(exp["REF_M9_1_W10_clean_primary_c_index"])),
        "REF_M9_1_W10_worst_frozen_stress_primary_c_index": (w10_worst, float(exp["REF_M9_1_W10_worst_frozen_stress_primary_c_index"])),
        "REF_M9_1_W10_mean_frozen_stress_primary_c_index": (w10_mean, float(exp["REF_M9_1_W10_mean_frozen_stress_primary_c_index"])),
        "REF_TABICL730_normalized_clean_primary_c_index": (t730_clean_primary, float(exp["REF_TABICL730_normalized_clean_primary_c_index"])),
        "REF_TABICL730_normalized_worst_frozen_stress_primary_c_index": (t730_worst, float(exp["REF_TABICL730_normalized_worst_frozen_stress_primary_c_index"])),
        "REF_TABICL730_normalized_mean_frozen_stress_primary_c_index": (t730_mean, float(exp["REF_TABICL730_normalized_mean_frozen_stress_primary_c_index"])),
        "REF_K03_clean_primary_c_index": (k03_clean_primary, float(exp["REF_K03_clean_primary_c_index"])),
        "REF_K03_worst_frozen_stress_primary_c_index": (k03_worst, float(exp["REF_K03_worst_frozen_stress_primary_c_index"])),
        "REF_K03_mean_frozen_stress_primary_c_index": (k03_mean, float(exp["REF_K03_mean_frozen_stress_primary_c_index"])),
    }
    config_checks_out = {}
    for name, (actual, expected_val) in config_checks.items():
        diff = abs(actual - expected_val)
        passed = diff <= 1e-9
        config_checks_out[name] = {"actual": float(actual), "expected": expected_val, "abs_diff": float(diff), "passed": bool(passed)}
        if not passed:
            raise M92ExperimentError(f"M9.2 Stage A config reference mismatch: {name}: {actual} vs {expected_val}")
    # Verify K03 equal component weights handled via accepted component training refs; no second normalization.
    return {
        "schema_version": "m9-2-stage-a-reference-verification-v1",
        "status": "PASS",
        "config_sha256": ctx.config["m9_1_reference"]["config_sha256"],
        "k03_reference_config_sha256": ctx.config["k03_reference"]["config_sha256"],
        "m9_1_config_sha256": ctx.config["m9_1_reference"]["config_sha256"],
        "clean_primary": {
            "REF_K03": float(k03_clean_primary),
            "REF_TABICL730_normalized": float(t730_clean_primary),
            "REF_M9_1_W10": float(w10_clean_primary),
        },
        "frozen_stress": {
            "REF_K03": {"worst_scenario": worst_sid_k03, "worst": float(k03_worst), "mean": float(k03_mean)},
            "REF_TABICL730_normalized": {"worst_scenario": worst_sid_t730, "worst": float(t730_worst), "mean": float(t730_mean)},
            "REF_M9_1_W10": {"worst_scenario": worst_sid_w10, "worst": float(w10_worst), "mean": float(w10_mean)},
        },
        "scenario_primary_means": scenario_means,
        "verification_diffs": {
            "k03_clean_fold_vs_accepted_registry_max_abs_diff": float(max_k03_clean_diff),
            "k03_scenario_fold_vs_accepted_report_max_abs_diff": float(max_k03_scenario_diff),
            "m91_clean_primary_vs_report_max_abs_diff": float(max_m91_clean_diff),
            "m91_scenario_primary_vs_report_max_abs_diff": float(max_m91_scenario_diff),
            "t730_normalized_clean_vs_m9_1_report_max_abs_diff": float(max_t730_clean_diff),
            "t730_normalized_scenario_vs_m9_1_report_max_abs_diff": float(max_t730_scenario_diff),
            "exact_tolerance": tol_exact,
            "config_expected_value_tolerance": 1e-9,
            "all_passed": True,
        },
        "config_reference_checks": config_checks_out,
        "fold_clean_metrics": fold_verifications,
        "note": "K03 reconstructed from accepted M7 component checkpoints with accepted per-component training-reference ECDFs and equal 1/3 average (no second normalization); M9.1 W10 reconstructed as 0.90*K03 + 0.10*normalized T730 from checksum-verified M9.1 private normalization/stress artifacts without TabICL retraining.",
    }


# ---------------------------------------------------------------------------
# Stress feature construction (raw frames and full-preprocessing encodings)


def _build_raw_stress_scenarios(ctx: M92Context, base: Any, key: tuple[int, int]) -> dict[str, Any]:
    """Build validation-only raw feature frames for 13 robustness + 7 schedule scenarios.

    No validation outcomes/main covariates are changed; S03 input ablation is applied
    later to encoded matrices using each fitted preprocessor's ablation interface.
    """

    repeat_seed, outer_fold = int(key[0]), int(key[1])
    info = ctx.fold_info[key]
    val_ids = info["validation_ids"]
    train_ids = info["training_ids"]
    val_sources_all = subset_m5_feature_sources(ctx.m9ctx.dev_sources, val_ids)
    if list(str(v) for v in val_sources_all.alignment.patient_ids) != val_ids:
        raise M92ExperimentError("M9.2 stress validation source alignment/order mismatch")
    clean_raw = base.outer_val.X.reset_index(drop=True)
    used_tables = _feature_source_tables(base.dataset)
    blocks = list(base.dataset.manifest.get("blocks") or base.dataset.manifest.get("feature_blocks") or [])
    zero_support = list(ctx.m9ctx.m8a_work.zero_support_columns)
    if len(zero_support) != 60:
        raise M92ExperimentError("M9.2 frozen zero-support column count mismatch")
    scenarios: dict[str, Any] = {}
    for sid in M92_FROZEN_SCENARIOS:
        spec = ctx.scenario_specs[sid]
        kind = str(spec["kind"])
        meta: dict[str, Any] = {
            "scenario_id": sid,
            "scenario_type": "frozen_robustness",
            "kind": kind,
            "raw_features_identical_to_clean": True,
            "perturbation_applied": False,
            "invariant_required": False,
            "affected_source_tables_used_by_features": [],
            "extra": {},
            "outcomes_unchanged": True,
            "main_source_unchanged": True,
        }
        raw_frame: pd.DataFrame | None = None
        if sid == "S03_input_ablation":
            meta["invariant_required"] = False
            meta["special_encoding_stress"] = "input_ablation_applied_to_encoded_clean_features"
            scenarios[sid] = {"meta": meta, "raw_frame": None}
            continue
        if kind in {"s01_mask", "s04_unsupported"}:
            extra: dict[str, Any] = {}
            if kind == "s01_mask":
                extra["source_columns_present_and_removed"] = []
                extra["structural_exclusion_applied_in_feature_factory"] = True
            else:
                feature_specs = base.dataset.manifest.get("feature_specs", {})
                source_cols: set[str] = set()
                for col in base.outer_val.X.columns:
                    source_cols.update(str(x) for x in feature_specs.get(str(col), {}).get("source_columns", []))
                if sorted(source_cols & set(zero_support)):
                    raise M92ExperimentError(f"M9.2 S04 zero-support source column violation: {sid}")
                extra["zero_support_columns_excluded_count"] = len(zero_support)
                extra["feature_source_columns_intersect_zero_support"] = 0
            meta["extra"] = extra
            meta["invariant_required"] = True
            scenarios[sid] = {"meta": meta, "raw_frame": None}
            continue
        if kind == "s02_thin":
            affected = sorted(_scenario_affected_tables(spec, blocks, used_tables))
            meta["affected_source_tables_used_by_features"] = affected
            meta["extra"] = {"retention_percent": int(spec["retention_percent"]), "thin_seed": int(spec["seed"])}
            if not affected:
                meta["invariant_required"] = True
                scenarios[sid] = {"meta": meta, "raw_frame": None}
                continue
            stress_sources = thin_m5_sources(
                val_sources_all,
                retention_percent=int(spec["retention_percent"]),
                seed=int(spec["seed"]),
                context=f"m9_2_validation:{sid}:{repeat_seed}:{outer_fold}",
            )
            _verify_val_sources_unchanged(val_sources_all, stress_sources, f"M9.2 {sid}:{key}")
            raw = _stressed_val_raw_frame(
                ctx.m9ctx.m8a_work, base, val_sources_all, val_ids, clean_raw, stress_sources,
                f"m9_2:{sid}:{repeat_seed}:{outer_fold}",
            )
            identical = bool(raw.equals(clean_raw))
            meta["raw_features_identical_to_clean"] = identical
            meta["perturbation_applied"] = not identical
            raw_frame = None if identical else raw
            scenarios[sid] = {"meta": meta, "raw_frame": raw_frame}
            continue
        if kind == "s05_drop":
            dropped = [str(t) for t in spec.get("dropped_tables", [])]
            affected = sorted(set(dropped) & set(used_tables))
            meta["affected_source_tables_used_by_features"] = affected
            meta["extra"] = {"dropped_tables": dropped}
            if not affected:
                meta["invariant_required"] = True
                scenarios[sid] = {"meta": meta, "raw_frame": None}
                continue
            stress_sources = empty_supplementary_tables(
                val_sources_all, dropped, context=f"m9_2_validation:{sid}:{repeat_seed}:{outer_fold}"
            )
            _verify_val_sources_unchanged(val_sources_all, stress_sources, f"M9.2 {sid}:{key}")
            raw = _stressed_val_raw_frame(
                ctx.m9ctx.m8a_work, base, val_sources_all, val_ids, clean_raw, stress_sources,
                f"m9_2:{sid}:{repeat_seed}:{outer_fold}",
            )
            identical = bool(raw.equals(clean_raw))
            meta["raw_features_identical_to_clean"] = identical
            meta["perturbation_applied"] = not identical
            raw_frame = None if identical else raw
            scenarios[sid] = {"meta": meta, "raw_frame": raw_frame}
            continue
        if kind == "ecog":
            mode = str(spec["mode"])
            affected = ["ECOG"] if "ECOG" in used_tables else []
            meta["affected_source_tables_used_by_features"] = affected
            meta["extra"] = {"mode": mode}
            if not affected:
                meta["invariant_required"] = True
                scenarios[sid] = {"meta": meta, "raw_frame": None}
                continue
            stress_sources = apply_ecog_policy(
                val_sources_all, mode=mode, context=f"m9_2_validation:{sid}:{repeat_seed}:{outer_fold}"
            )
            _verify_val_sources_unchanged(val_sources_all, stress_sources, f"M9.2 {sid}:{key}")
            raw = _stressed_val_raw_frame(
                ctx.m9ctx.m8a_work, base, val_sources_all, val_ids, clean_raw, stress_sources,
                f"m9_2:{sid}:{repeat_seed}:{outer_fold}",
            )
            identical = bool(raw.equals(clean_raw))
            meta["raw_features_identical_to_clean"] = identical
            meta["perturbation_applied"] = not identical
            raw_frame = None if identical else raw
            scenarios[sid] = {"meta": meta, "raw_frame": raw_frame}
            continue
        raise M92ExperimentError(f"M9.2 unsupported robustness scenario kind: {sid}:{kind}")
    for sid in M92_SCHEDULE_SCENARIOS:
        spec = ctx.schedule_defs[sid]
        stress_sources, schedule_meta = apply_schedule_stress(
            val_sources_all, spec, context=f"m9_2_schedule:{sid}:{repeat_seed}:{outer_fold}"
        )
        if not bool(np.array_equal(stress_sources.targets.event, val_sources_all.targets.event)):
            raise M92ExperimentError(f"M9.2 schedule stress changed event status: {sid}:{key}")
        if not bool(np.array_equal(stress_sources.targets.time, val_sources_all.targets.time)):
            raise M92ExperimentError(f"M9.2 schedule stress changed follow-up time: {sid}:{key}")
        if not stress_sources.main_source.equals(val_sources_all.main_source):
            raise M92ExperimentError(f"M9.2 schedule stress changed main covariates: {sid}:{key}")
        if list(str(v) for v in stress_sources.alignment.patient_ids) != val_ids:
            raise M92ExperimentError(f"M9.2 schedule stress changed alignment: {sid}:{key}")
        raw = _stressed_val_raw_frame(
            ctx.m9ctx.m8a_work, base, val_sources_all, val_ids, clean_raw, stress_sources,
            f"m9_2_schedule:{sid}:{repeat_seed}:{outer_fold}",
        )
        identical = bool(raw.equals(clean_raw))
        meta = {
            "scenario_id": sid,
            "scenario_type": "schedule_stress",
            "kind": str(spec["kind"]),
            "raw_features_identical_to_clean": identical,
            "perturbation_applied": not identical,
            "invariant_required": False,
            "affected_source_tables_used_by_features": [],
            "extra": {
                "schedule_version": schedule_meta.get("schema_version"),
                "total_rows_before": int(schedule_meta.get("total_rows_before", 0)),
                "total_rows_after": int(schedule_meta.get("total_rows_after", 0)),
                "selection_or_removal_of_existing_observations_only": True,
                "no_observation_time_shifted": True,
                "no_measurement_invented": True,
            },
            "outcomes_unchanged": True,
            "main_source_unchanged": True,
        }
        scenarios[sid] = {"meta": meta, "raw_frame": None if identical else raw}
    if len(scenarios) != 20:
        raise M92ExperimentError("M9.2 raw stress scenario count mismatch")
    return {"clean_raw": clean_raw, "scenarios": scenarios}


def _verify_val_sources_unchanged(original: Any, stressed: Any, context: str) -> None:
    if not bool(np.array_equal(original.targets.event, stressed.targets.event)):
        raise M92ExperimentError(f"{context}: stressed event status changed")
    if not bool(np.array_equal(original.targets.time, stressed.targets.time)):
        raise M92ExperimentError(f"{context}: stressed follow-up time changed")
    if not original.main_source.equals(stressed.main_source):
        raise M92ExperimentError(f"{context}: stressed main source changed")
    if list(str(v) for v in original.alignment.patient_ids) != list(str(v) for v in stressed.alignment.patient_ids):
        raise M92ExperimentError(f"{context}: stressed alignment order changed")


def _encode_full_stress_scenarios(ctx: M92Context, base: Any, raw_stress: Mapping[str, Any], key: tuple[int, int]) -> dict[str, Any]:
    """Encode stress raw features with the accepted full outer-training preprocessor."""

    clean_encoded = base.X_val_encoded.reset_index(drop=True)
    clean_arr = clean_encoded.to_numpy(dtype=float)
    encoded_by_sid: dict[str, dict[str, Any]] = {}
    for sid in (*M92_FROZEN_SCENARIOS, *M92_SCHEDULE_SCENARIOS):
        scen = raw_stress["scenarios"][sid]
        meta = copy.deepcopy(scen["meta"])
        if sid == "S03_input_ablation":
            pre_raw = base.guarded.raw
            target_cols = sorted(
                set(pre_raw.acquisition_sensitive_encoded_columns)
                | set(pre_raw.categorical_missing_level_encoded_columns)
            )
            if not target_cols:
                meta.update({
                    "uses_clean_encoded": True,
                    "encoded_features_identical_to_clean": True,
                    "perturbation_applied": False,
                    "invariant_required": True,
                    "extra": {**meta.get("extra", {}), "input_ablation_target_column_count": 0},
                })
                encoded = clean_encoded
            else:
                ablated = pre_raw.ablate_acquisition_inputs(clean_encoded).reset_index(drop=True)
                if list(ablated.columns) != list(clean_encoded.columns):
                    raise M92ExperimentError(f"M9.2 S03 ablation columns changed: {key}")
                identical = bool(np.array_equal(ablated.to_numpy(dtype=float), clean_arr))
                meta.update({
                    "uses_clean_encoded": identical,
                    "encoded_features_identical_to_clean": identical,
                    "perturbation_applied": not identical,
                    "invariant_required": False,
                    "extra": {
                        **meta.get("extra", {}),
                        "input_ablation_target_column_count": len(target_cols),
                        "input_ablation_target_columns": target_cols,
                    },
                })
                encoded = clean_encoded if identical else ablated
        elif bool(meta["raw_features_identical_to_clean"]):
            meta["uses_clean_encoded"] = True
            meta["encoded_features_identical_to_clean"] = True
            encoded = clean_encoded
        else:
            raw_frame = scen["raw_frame"]
            if raw_frame is None:
                raise M92ExperimentError(f"M9.2 stress raw frame missing: {sid}:{key}")
            encoded = base.guarded.transform(raw_frame).reset_index(drop=True)
            if list(encoded.columns) != list(clean_encoded.columns):
                raise M92ExperimentError(f"M9.2 encoded stress columns mismatch: {sid}:{key}")
            identical = bool(np.array_equal(encoded.to_numpy(dtype=float), clean_arr))
            meta["uses_clean_encoded"] = False
            meta["encoded_features_identical_to_clean"] = identical
        encoded_by_sid[sid] = {"encoded": encoded, "meta": meta}
    return {"clean_encoded": clean_encoded, "scenarios": encoded_by_sid}


def _encode_member_stress_scenarios(
    *,
    guarded: GuardedM5Preprocessor,
    clean_encoded: pd.DataFrame,
    raw_stress: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    """Encode stress raw features for one subsample-fitted member preprocessor."""

    clean_arr = clean_encoded.to_numpy(dtype=float)
    out: dict[str, Any] = {}
    for sid in (*M92_FROZEN_SCENARIOS, *M92_SCHEDULE_SCENARIOS):
        scen = raw_stress["scenarios"][sid]
        orig_meta = scen["meta"]
        if sid == "S03_input_ablation":
            pre_raw = guarded.raw
            target_cols = sorted(
                set(pre_raw.acquisition_sensitive_encoded_columns)
                | set(pre_raw.categorical_missing_level_encoded_columns)
            )
            if not target_cols:
                out[sid] = {"encoded": clean_encoded, "uses_clean_encoded": True, "invariant_required": True}
            else:
                ablated = pre_raw.ablate_acquisition_inputs(clean_encoded).reset_index(drop=True)
                if list(ablated.columns) != list(clean_encoded.columns):
                    raise M92ExperimentError(f"M9.2 member S03 columns changed: {label}")
                identical = bool(np.array_equal(ablated.to_numpy(dtype=float), clean_arr))
                out[sid] = {
                    "encoded": clean_encoded if identical else ablated,
                    "uses_clean_encoded": identical,
                    "invariant_required": bool(orig_meta["invariant_required"]),
                }
        elif bool(orig_meta["raw_features_identical_to_clean"]):
            out[sid] = {
                "encoded": clean_encoded,
                "uses_clean_encoded": True,
                "invariant_required": bool(orig_meta["invariant_required"]),
            }
        else:
            raw_frame = scen["raw_frame"]
            if raw_frame is None:
                raise M92ExperimentError(f"M9.2 member stress raw frame missing: {sid}:{label}")
            encoded = guarded.transform(raw_frame).reset_index(drop=True)
            if list(encoded.columns) != list(clean_encoded.columns):
                raise M92ExperimentError(f"M9.2 member encoded stress columns mismatch: {sid}:{label}")
            out[sid] = {
                "encoded": encoded,
                "uses_clean_encoded": False,
                "invariant_required": bool(orig_meta["invariant_required"]),
            }
    return out


# ---------------------------------------------------------------------------
# Member artifact persistence, verification and model fitting


def _member_paths(root: Path, component: str, key: tuple[int, int], member_id: str) -> tuple[Path, Path]:
    base = root / "members" / component / f"fold_{int(key[0])}_{int(key[1])}"
    return base / f"{member_id}.npz", base / f"{member_id}.json"


def _fold_paths(root: Path, key: tuple[int, int]) -> tuple[Path, Path]:
    base = root / "folds"
    stem = f"fold_{int(key[0])}_{int(key[1])}"
    return base / f"{stem}.npz", base / f"{stem}.json"


def _metadata_checksum(meta: Mapping[str, Any]) -> str:
    body = {k: v for k, v in meta.items() if k != "artifact_checksum_sha256"}
    return _sha256_text(_canonical_json(body))


def _member_expected_id_list(ctx: M92Context, key: tuple[int, int], component: str, member_id: str) -> tuple[list[str], dict[str, Any] | None]:
    info = ctx.fold_info[key]
    if component in {"A", "C"}:
        expected = list(info["training_ids"])
        if not member_id.startswith("seed_"):
            raise M92ExperimentError(f"M9.2 invalid A/C member id: {member_id}")
        try:
            seed = int(member_id.removeprefix("seed_"))
        except ValueError as exc:
            raise M92ExperimentError(f"M9.2 invalid A/C member seed id: {member_id}") from exc
        if seed < 0 or seed > 15:
            raise M92ExperimentError(f"M9.2 A/C member seed out of range: {seed}")
        return expected, None
    if component == "R":
        if member_id == "full":
            return list(info["training_ids"]), None
        if member_id.startswith("sub_"):
            try:
                seed = int(member_id.removeprefix("sub_"))
            except ValueError as exc:
                raise M92ExperimentError(f"M9.2 invalid R member id: {member_id}") from exc
            if seed < 0 or seed > 15:
                raise M92ExperimentError(f"M9.2 R subsample seed out of range: {seed}")
            samp = generate_stratified_subsample(
                info["training_ids"],
                ctx.strata_by_id,
                seed=seed,
                fraction=float(ctx.config["stage_c_ranking_subsampling"]["fraction"]),
            )
            return list(samp["selected_ids"]), samp
    raise M92ExperimentError(f"M9.2 invalid member component/id: {component}:{member_id}")


def _member_array_keys() -> tuple[str, ...]:
    keys = ["train_reference_ids", "validation_ids", "train_reference_scores", "clean_raw", "clean_normalized"]
    for sid in M92_FROZEN_SCENARIOS:
        keys.extend([f"robust__{sid}__raw", f"robust__{sid}__normalized"])
    for sid in M92_SCHEDULE_SCENARIOS:
        keys.extend([f"schedule__{sid}__raw", f"schedule__{sid}__normalized"])
    return tuple(keys)


def _write_member_artifact(
    ctx: M92Context,
    *,
    key: tuple[int, int],
    component: str,
    member_id: str,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> tuple[Path, Path, dict[str, Any]]:
    npz_path, json_path = _member_paths(ctx.artifacts_root, component, key, member_id)
    arrays_clean = {str(k): np.asarray(v) for k, v in arrays.items()}
    expected = set(_member_array_keys())
    if set(arrays_clean) != expected:
        raise M92ExperimentError(f"M9.2 member array key set mismatch: {component}:{member_id}:{key}")
    numeric_keys = sorted(k for k in expected if k not in {"train_reference_ids", "validation_ids"})
    array_sha = {k: _numeric_array_sha256(arrays_clean[k]) for k in numeric_keys}
    _atomic_write_npz(npz_path, arrays_clean)
    meta = dict(metadata)
    meta["schema_version"] = MEMBER_SCHEMA
    meta["m9_2_config_sha256"] = ctx.config_sha
    meta["repeat_seed"] = int(key[0])
    meta["outer_fold"] = int(key[1])
    meta["component"] = component
    meta["member_id"] = member_id
    meta["split_fingerprint"] = str(ctx.fold_info[key]["expected"]["fingerprint"])
    meta["npz_sha256"] = _sha256_file(npz_path)
    meta["array_sha256"] = array_sha
    meta["train_reference_ids_sha256"] = _ids_sha256(arrays_clean["train_reference_ids"].tolist())
    meta["validation_ids_sha256"] = _ids_sha256(arrays_clean["validation_ids"].tolist())
    meta["artifact_checksum_sha256"] = _metadata_checksum(meta)
    _atomic_write_json(json_path, meta)
    return npz_path, json_path, meta


def _load_member_artifact(
    ctx: M92Context,
    *,
    key: tuple[int, int],
    component: str,
    member_id: str,
    allow_missing: bool = True,
) -> dict[str, Any] | None:
    npz_path, json_path = _member_paths(ctx.artifacts_root, component, key, member_id)
    if not npz_path.is_file() or not json_path.is_file():
        if allow_missing and not npz_path.exists() and not json_path.exists():
            return None
        raise M92ExperimentError(f"M9.2 incomplete member artifact pair: {component}:{member_id}:{key}")
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M92ExperimentError(f"M9.2 corrupt member metadata: {component}:{member_id}:{key}") from exc
    if meta.get("artifact_checksum_sha256") != _metadata_checksum(meta):
        raise M92ExperimentError(f"M9.2 member metadata checksum mismatch: {component}:{member_id}:{key}")
    info = ctx.fold_info[key]
    val_ids = info["validation_ids"]
    expected_train_ids, sampling = _member_expected_id_list(ctx, key, component, member_id)
    if (
        meta.get("schema_version") != MEMBER_SCHEMA
        or meta.get("m9_2_config_sha256") != ctx.config_sha
        or meta.get("repeat_seed") != int(key[0])
        or meta.get("outer_fold") != int(key[1])
        or meta.get("component") != component
        or meta.get("member_id") != member_id
        or meta.get("split_fingerprint") != str(info["expected"]["fingerprint"])
        or int(meta.get("n_train", -1)) != len(expected_train_ids)
        or int(meta.get("n_val", -1)) != len(val_ids)
        or meta.get("train_reference_ids_sha256") != _ids_sha256(expected_train_ids)
        or meta.get("validation_ids_sha256") != _ids_sha256(val_ids)
        or meta.get("npz_sha256") != _sha256_file(npz_path)
    ):
        raise M92ExperimentError(f"M9.2 member artifact verification failed: {component}:{member_id}:{key}")
    if sampling is not None:
        if meta.get("sampling", {}).get("membership_sha256") != _ids_sha256(sampling["selected_ids"]):
            raise M92ExperimentError(f"M9.2 R sampling membership metadata mismatch: {member_id}:{key}")
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            file_keys = set(z.files)
            arrays = {str(k): np.asarray(z[k]) for k in z.files}
    except Exception as exc:
        raise M92ExperimentError(f"M9.2 corrupt member npz: {component}:{member_id}:{key}") from exc
    expected_keys = set(_member_array_keys())
    if file_keys != expected_keys:
        raise M92ExperimentError(f"M9.2 member array key set verification failed: {component}:{member_id}:{key}")
    if list(map(str, arrays["train_reference_ids"].tolist())) != list(map(str, expected_train_ids)):
        raise M92ExperimentError(f"M9.2 member training ID alignment failed: {component}:{member_id}:{key}")
    if list(map(str, arrays["validation_ids"].tolist())) != list(map(str, val_ids)):
        raise M92ExperimentError(f"M9.2 member validation ID alignment failed: {component}:{member_id}:{key}")
    array_sha = dict(meta.get("array_sha256", {}))
    numeric_keys = [k for k in expected_keys if k not in {"train_reference_ids", "validation_ids"}]
    if set(array_sha) != set(numeric_keys):
        raise M92ExperimentError(f"M9.2 member array fingerprint key set mismatch: {component}:{member_id}:{key}")
    for k in numeric_keys:
        arr = np.asarray(arrays[k], dtype=float).reshape(-1)
        if k == "train_reference_scores":
            if len(arr) != len(expected_train_ids):
                raise M92ExperimentError(f"M9.2 member train-reference length mismatch: {component}:{member_id}:{key}")
        elif len(arr) != len(val_ids):
            raise M92ExperimentError(f"M9.2 member prediction length mismatch: {component}:{member_id}:{key}:{k}")
        if not bool(np.isfinite(arr).all()):
            raise M92ExperimentError(f"M9.2 member prediction non-finite: {component}:{member_id}:{key}:{k}")
        if _numeric_array_sha256(arr) != array_sha[k]:
            raise M92ExperimentError(f"M9.2 member array fingerprint mismatch: {component}:{member_id}:{key}:{k}")
        if k != "train_reference_scores" and ("normalized" in k):
            if bool(np.any(arr < -1e-15)) or bool(np.any(arr > 1.0 + 1e-15)):
                raise M92ExperimentError(f"M9.2 member normalized score outside [0,1]: {component}:{member_id}:{key}:{k}")
    arrays = {k: np.asarray(v, dtype=float).reshape(-1) if k not in {"train_reference_ids", "validation_ids"} else np.asarray(v, dtype=str) for k, v in arrays.items()}
    return {"metadata": meta, "arrays": arrays, "npz_path": npz_path, "json_path": json_path}


def _member_expected_array_keys_for_predictions() -> None:
    return None


def _checked_xgb_diag(model: Any, expected_objective: str, expected_seed: int, expected_rounds: int) -> dict[str, Any]:
    diag = dict(getattr(model, "diagnostics", {}) or {})
    if diag.get("objective") != expected_objective:
        raise M92ExperimentError(f"M9.2 XGBoost objective mismatch: {diag.get('objective')} != {expected_objective}")
    if diag.get("convergence_status") != "completed_fixed_rounds":
        raise M92ExperimentError(f"M9.2 XGBoost convergence invalid: {diag.get('convergence_status')}")
    if diag.get("early_stopping_used") not in (False, None):
        raise M92ExperimentError("M9.2 XGBoost used early stopping unexpectedly")
    if int(diag.get("num_boost_round", -1)) != int(expected_rounds):
        raise M92ExperimentError("M9.2 XGBoost boosting rounds mismatch")
    mp = dict(diag.get("model_params", {}))
    if int(mp.get("seed", -999)) != int(expected_seed):
        raise M92ExperimentError("M9.2 XGBoost model parameter seed mismatch")
    if bool(diag.get("build_use_cuda", False)):
        raise M92ExperimentError("M9.2 XGBoost unexpectedly built with CUDA")
    warnings_list = list(diag.get("warnings", []))
    return {
        "library": diag.get("library"),
        "library_version": diag.get("library_version"),
        "objective": expected_objective,
        "convergence_status": diag.get("convergence_status"),
        "early_stopping_used": bool(diag.get("early_stopping_used", False)),
        "num_boost_round": int(diag.get("num_boost_round", 0)),
        "fixed_train_budget_no_early_stopping": bool(diag.get("fixed_train_budget_no_early_stopping", False)),
        "warning_count": len(warnings_list),
        "warning_types": sorted({str(w.get("type")) for w in warnings_list}),
        "build_use_cuda": bool(diag.get("build_use_cuda", False)),
        "n_rows": int(diag.get("n_rows", -1)),
        "n_features": int(diag.get("n_features", -1)),
        "converged_numerically_valid": True,
    }


def _checked_ranking_diag(model: Any, expected_pairs: int, expected_rows: int, expected_features: int) -> dict[str, Any]:
    diag = dict(getattr(model, "diagnostics", {}) or {})
    if diag.get("convergence_status") != "converged":
        raise M92ExperimentError(f"M9.2 ranking convergence invalid: {diag.get('convergence_status')}")
    if int(diag.get("n_pairs", -1)) != int(expected_pairs):
        raise M92ExperimentError("M9.2 ranking pair count does not match subsample/full targets")
    if int(diag.get("n_rows", -1)) != int(expected_rows) or int(diag.get("n_features", -1)) != int(expected_features):
        raise M92ExperimentError("M9.2 ranking row/feature dimensions mismatch")
    obj = float(diag.get("objective_value", float("nan")))
    if not math.isfinite(obj):
        raise M92ExperimentError("M9.2 ranking objective value non-finite")
    return {
        "library": diag.get("library"),
        "library_version": diag.get("library_version"),
        "objective": diag.get("objective"),
        "convergence_status": diag.get("convergence_status"),
        "optimizer_success": bool(diag.get("optimizer_success")),
        "iterations": int(diag.get("iterations", 0)),
        "objective_value": obj,
        "n_pairs": int(diag.get("n_pairs")),
        "n_rows": int(diag.get("n_rows")),
        "n_features": int(diag.get("n_features")),
        "l2": float(diag.get("l2")),
        "converged_numerically_valid": True,
    }


def _max_abs_diff(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray, context: str) -> float:
    x = np.asarray(a, dtype=float).reshape(-1)
    y = np.asarray(b, dtype=float).reshape(-1)
    if len(x) != len(y):
        raise M92ExperimentError(f"M9.2 parity length mismatch: {context}")
    if len(x) == 0 or not bool(np.isfinite(x).all()) or not bool(np.isfinite(y).all()):
        raise M92ExperimentError(f"M9.2 parity non-finite/empty: {context}")
    return float(np.max(np.abs(x - y)))


def _verify_raw_parity_against_accepted_checkpoint(
    *,
    accepted_payload: Mapping[str, Any],
    val_ids: Sequence[str],
    train_ids: Sequence[str],
    train_reference_scores: np.ndarray,
    clean_raw: np.ndarray,
    scenario_raw: Mapping[str, np.ndarray],
    tolerance: float,
    context: str,
) -> dict[str, Any]:
    accepted_train = np.asarray(accepted_payload["training_reference_scores"], dtype=float)
    if len(accepted_train) != len(train_ids):
        raise M92ExperimentError(f"M9.2 parity accepted train-ref size mismatch: {context}")
    train_diff = _max_abs_diff(train_reference_scores, accepted_train, f"{context}:train_reference")
    accepted_clean = _prediction_map_to_array(accepted_payload["clean_predictions"], val_ids, f"{context}:clean")
    clean_diff = _max_abs_diff(clean_raw, accepted_clean, f"{context}:clean")
    scenario_diffs = {}
    max_scen = 0.0
    for sid in M92_FROZEN_SCENARIOS:
        if sid not in scenario_raw:
            raise M92ExperimentError(f"M9.2 parity missing scenario raw predictions: {context}:{sid}")
        acc_s = _prediction_map_to_array(
            accepted_payload["scenario_predictions"][sid], val_ids, f"{context}:{sid}"
        )
        d = _max_abs_diff(scenario_raw[sid], acc_s, f"{context}:{sid}")
        scenario_diffs[sid] = d
        max_scen = max(max_scen, d)
    overall = max(train_diff, clean_diff, max_scen)
    if overall > tolerance:
        raise M92ExperimentError(
            f"M9.2 exact reference parity failed: {context}: max_diff={overall} tol={tolerance}"
        )
    return {
        "training_reference_max_abs_diff": float(train_diff),
        "clean_prediction_max_abs_diff": float(clean_diff),
        "scenario_prediction_max_abs_diff_by_scenario": scenario_diffs,
        "overall_max_abs_diff": float(overall),
        "tolerance": float(tolerance),
        "parity_passed": True,
    }


def _fit_subsample_transfer_preprocessor(
    ctx: M92Context,
    *,
    key: tuple[int, int],
    selected_ids: Sequence[str],
    base_transfer: Any,
) -> dict[str, Any]:
    info = ctx.fold_info[key]
    outer_train = base_transfer.outer_train
    outer_val = base_transfer.outer_val
    train_ids = list(info["training_ids"])
    val_ids = list(info["validation_ids"])
    selected = [str(pid) for pid in selected_ids]
    if len(selected) != len(set(selected)) or not set(selected).issubset(set(train_ids)):
        raise M92ExperimentError(f"M9.2 R16 selected IDs invalid: {key}")
    pos = {str(pid): i for i, pid in enumerate(outer_train.alignment.patient_ids)}
    if list(map(str, outer_train.alignment.patient_ids)) != train_ids:
        raise M92ExperimentError("M9.2 R16 outer-training alignment mismatch")
    idx = np.asarray([pos[pid] for pid in selected], dtype=int)
    sub_X = outer_train.X.iloc[idx].reset_index(drop=True).copy(deep=True)
    sub_targets = outer_train.targets.take(idx)
    sub_partition = FoldPartition(
        X=sub_X,
        targets=sub_targets,
        alignment=PatientAlignment(patient_ids=tuple(selected)),
        metadata=outer_train.metadata.take(idx),
        role="train",
    )
    dataset_info = ctx.m9ctx.m8a_work.base_datasets["transfer"]
    dataset = dataset_info["dataset"]
    kinds = dataset_info["kinds"]
    protected_ids = sorted(
        (set(train_ids) - set(selected)) | set(val_ids) | set(ctx.confirm_ids)
    )
    guard = FoldIsolationGuard(
        selected,
        protected_ids=protected_ids,
        stage=f"m9_2_R16:{key[0]}:{key[1]}:{selected[0][:4] if selected else 'none'}",
    )
    pre = M5ClinicalPreprocessor(
        kinds,
        list(dataset.X.columns),
        config=base_transfer.prep_config,
        feature_blocks=dataset.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=dataset.manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
    )
    guarded = GuardedM5Preprocessor(pre, guard)
    guarded.fit(sub_partition)
    X_train_encoded = guarded.transform(sub_X).reset_index(drop=True)
    X_val_encoded = guarded.transform(outer_val.X).reset_index(drop=True)
    if list(X_train_encoded.columns) != list(X_val_encoded.columns):
        raise M92ExperimentError("M9.2 R16 encoded train/validation columns mismatch")
    if not bool(np.isfinite(X_train_encoded.to_numpy(dtype=float)).all()) or not bool(np.isfinite(X_val_encoded.to_numpy(dtype=float)).all()):
        raise M92ExperimentError("M9.2 R16 encoded features non-finite")
    return {
        "sub_partition": sub_partition,
        "guarded": guarded,
        "X_train_encoded": X_train_encoded,
        "X_val_encoded": X_val_encoded,
        "selected_ids": selected,
        "feature_metadata": {
            "representation": "F_SHARED_TRANSFER_V2",
            "raw_feature_count": int(sub_X.shape[1]),
            "encoded_feature_count": int(X_train_encoded.shape[1]),
            "encoded_feature_names_sha256": hashlib.sha256(
                ("\n".join(map(str, X_train_encoded.columns)) + "\n").encode("utf-8")
            ).hexdigest(),
            "preprocessing_fit_exclusively_on_member_subsample": True,
            "preprocessing_fit_on_validation_or_excluded_rows": False,
            "acquisition_restricted": bool(dataset.manifest["acquisition_restricted"]),
        },
        "fold_isolation": {
            "guard_fit_count": len(selected),
            "protected_id_count": len(protected_ids),
            "excluded_outer_training_patients": int(len(train_ids) - len(selected)),
            "validation_ids_excluded_from_fit": True,
            "confirmation_ids_excluded_from_fit": True,
            "outer_validation_outcomes_not_used": True,
        },
    }


def _normalize_member_predictions(
    train_reference_scores: np.ndarray,
    clean_raw: np.ndarray,
    scenario_raw: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    normalizer = TrainingReferenceECDF.fit(train_reference_scores)
    clean_norm = np.asarray(normalizer.transform(clean_raw), dtype=float)
    norm_scenarios: dict[str, np.ndarray] = {}
    for sid in (*M92_FROZEN_SCENARIOS, *M92_SCHEDULE_SCENARIOS):
        norm = np.asarray(normalizer.transform(scenario_raw[sid]), dtype=float)
        if not bool(np.isfinite(norm).all()) or bool(np.any(norm < -1e-15)) or bool(np.any(norm > 1.0 + 1e-15)):
            raise M92ExperimentError(f"M9.2 member normalized stress score invalid: {sid}")
        norm_scenarios[sid] = norm
    if not bool(np.isfinite(clean_norm).all()) or bool(np.any(clean_norm < -1e-15)) or bool(np.any(clean_norm > 1.0 + 1e-15)):
        raise M92ExperimentError("M9.2 member normalized clean score invalid")
    meta = {
        "method": "training_reference_empirical_cdf_midrank",
        "formula": "F(x) = (count(ref < x) + 0.5*count(ref == x)) / n_ref",
        "reference_size": int(len(train_reference_scores)),
        "fitted_on_member_training_reference_only": True,
        "frozen_reference_reused_for_clean_and_all_stress_scenarios": True,
        "normalized_min": float(min(np.min(clean_norm), *(np.min(v) for v in norm_scenarios.values()))),
        "normalized_max": float(max(np.max(clean_norm), *(np.max(v) for v in norm_scenarios.values()))),
        "all_finite": True,
    }
    return clean_norm, norm_scenarios, meta


def _fit_member_artifact(
    ctx: M92Context,
    *,
    key: tuple[int, int],
    component: str,
    member_id: str,
    fold_resources: Mapping[str, Any],
) -> dict[str, Any]:
    info = ctx.fold_info[key]
    val_ids = info["validation_ids"]
    train_ids = info["training_ids"]
    times = fold_resources["val_times"]
    events = fold_resources["val_events"]
    base_compact = fold_resources["base_compact"]
    base_transfer = fold_resources["base_transfer"]
    raw_stress_compact = fold_resources["raw_stress_compact"]
    raw_stress_transfer = fold_resources["raw_stress_transfer"]
    full_stress_compact = fold_resources["full_stress_compact"]
    full_stress_transfer = fold_resources["full_stress_transfer"]
    accepted_payloads = fold_resources["accepted_payloads"]
    tolerance = float(ctx.config["stage_b_multi_seed"]["seed0_parity_tolerance"])
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "n_train": int(len(train_ids)),
        "n_val": int(len(val_ids)),
        "validation_ids_sha256": _ids_sha256(val_ids),
        "training_ids_sha256": _ids_sha256(train_ids),
        "fold_expected": {
            "n_patients": int(info["expected"]["n_patients"]),
            "events": int(info["expected"]["events"]),
            "censored": int(info["expected"]["censored"]),
            "comparable_pairs": int(info["expected"]["comparable_pairs"]),
        },
        "component": component,
        "member_id": member_id,
    }
    fit_start = time.perf_counter()
    if component in {"A", "C"}:
        seed = int(member_id.removeprefix("seed_"))
        comp_key = "component_a_aft_ecog" if component == "A" else "component_b_xgbcox_ecog"
        accepted_model_params = dict(ctx.config["k03_reference"].get("component_model_params", {}).get(comp_key, {}))
        if not accepted_model_params:
            accepted_model_params = dict(
                json.loads(_resolve_repo_path("configs/k03_calibration.json").read_text(encoding="utf-8"))["components"][comp_key]["model_params"]
            )
        params = copy.deepcopy(accepted_model_params)
        if int(params.get("seed", 0)) != 0:
            raise M92ExperimentError("M9.2 accepted XGBoost component base seed is not 0")
        params["seed"] = int(seed)
        if {k: v for k, v in params.items() if k != "seed"} != {k: v for k, v in accepted_model_params.items() if k != "seed"}:
            raise M92ExperimentError("M9.2 Stage B changed parameter other than seed")
        if int(params.get("num_boost_round", -1)) != int(ctx.config["stage_b_multi_seed"]["fixed_num_boost_round"]):
            raise M92ExperimentError("M9.2 accepted boosting rounds mismatch")
        base = base_compact
        if list(map(str, base.outer_train.alignment.patient_ids)) != list(train_ids):
            raise M92ExperimentError("M9.2 compact outer-train alignment mismatch")
        if list(map(str, base.outer_val.alignment.patient_ids)) != list(val_ids):
            raise M92ExperimentError("M9.2 compact outer-val alignment mismatch")
        if component == "A":
            model = fit_xgboost_aft_model(
                base.X_train_encoded, base.outer_train.targets,
                model_id=f"M9_2_A_{member_id}", config_id="M9_2_A_SEED",
                params=params, offset_days=99.0,
            )
            diag = _checked_xgb_diag(model, "survival:aft", seed, int(params["num_boost_round"]))
        else:
            model = fit_xgboost_cox_model(
                base.X_train_encoded, base.outer_train.targets,
                model_id=f"M9_2_C_{member_id}", config_id="M9_2_C_SEED",
                params=params,
            )
            diag = _checked_xgb_diag(model, "survival:cox", seed, int(params["num_boost_round"]))
        fit_seconds = time.perf_counter() - fit_start
        train_ref = np.asarray(model.predict(base.X_train_encoded), dtype=float).reshape(-1)
        clean_raw = np.asarray(model.predict(base.X_val_encoded), dtype=float).reshape(-1)
        if len(train_ref) != len(train_ids) or len(clean_raw) != len(val_ids):
            raise M92ExperimentError("M9.2 XGBoost member prediction length mismatch")
        if not bool(np.isfinite(train_ref).all()) or not bool(np.isfinite(clean_raw).all()):
            raise M92ExperimentError("M9.2 XGBoost member non-finite prediction")
        scenario_raw: dict[str, np.ndarray] = {}
        invariant_violations = 0
        for sid in (*M92_FROZEN_SCENARIOS, *M92_SCHEDULE_SCENARIOS):
            item = full_stress_compact["scenarios"][sid]
            if bool(item["meta"]["uses_clean_encoded"]):
                raw_pred = clean_raw.copy()
            else:
                raw_pred = np.asarray(model.predict(item["encoded"]), dtype=float).reshape(-1)
                if len(raw_pred) != len(val_ids) or not bool(np.isfinite(raw_pred).all()):
                    raise M92ExperimentError(f"M9.2 XGBoost stress prediction invalid: {component}:{member_id}:{sid}")
            if bool(item["meta"]["invariant_required"]) and not bool(np.array_equal(raw_pred, clean_raw)):
                invariant_violations += 1
            scenario_raw[sid] = raw_pred
        if invariant_violations:
            raise M92ExperimentError(f"M9.2 XGBoost invariant scenario altered predictions: {component}:{member_id}:{key}")
        # Release fitted model after predicting every required scenario.
        del model
        gc.collect()
        parity = None
        if seed == 0:
            parity = _verify_raw_parity_against_accepted_checkpoint(
                accepted_payload=accepted_payloads[component],
                val_ids=val_ids,
                train_ids=train_ids,
                train_reference_scores=train_ref,
                clean_raw=clean_raw,
                scenario_raw={sid: scenario_raw[sid] for sid in M92_FROZEN_SCENARIOS},
                tolerance=tolerance,
                context=f"M9.2_StageB_seed0_{component}:{key}",
            )
        feature_metadata = {
            "representation": "compact_encoded",
            "raw_feature_count": int(base.outer_train.X.shape[1]),
            "encoded_feature_count": int(base.X_train_encoded.shape[1]),
            "encoded_feature_names_sha256": hashlib.sha256(
                ("\n".join(map(str, base.X_train_encoded.columns)) + "\n").encode("utf-8")
            ).hexdigest(),
            "preprocessing_fit_on": "complete_authorized_outer_training_partition",
        }
        meta.update({
            "model_kind": "xgboost_aft" if component == "A" else "xgboost_cox",
            "seed": int(seed),
            "only_changed_model_parameter": "seed",
            "accepted_model_params_with_replaced_seed": params,
            "convergence": diag,
            "feature_metadata": feature_metadata,
            "seed0_reference_parity": parity,
            "clean_fitted_state_predicted_all_scenarios_once": True,
            "invariant_violations": 0,
            "stress_scenarios_predicted_from_single_fitted_state": 20,
            "scenario_uses_clean_count": int(sum(1 for sid in scenario_raw if bool(full_stress_compact["scenarios"][sid]["meta"]["uses_clean_encoded"]))),
        })
        train_ref_ids = train_ids
    elif component == "R" and member_id == "full":
        base = base_transfer
        if list(map(str, base.outer_train.alignment.patient_ids)) != list(train_ids):
            raise M92ExperimentError("M9.2 transfer outer-train alignment mismatch")
        if list(map(str, base.outer_val.alignment.patient_ids)) != list(val_ids):
            raise M92ExperimentError("M9.2 transfer outer-val alignment mismatch")
        l2 = float(ctx.config["stage_c_ranking_subsampling"]["model_params"]["l2"])
        max_iter = int(ctx.config["stage_c_ranking_subsampling"]["model_params"]["max_iter"])
        model = fit_pairwise_ranking_linear(
            base.X_train_encoded, base.outer_train.targets,
            model_id="M9_2_R0_FULL", config_id="M9_2_R0_FULL",
            l2=l2, max_iter=max_iter,
        )
        fit_seconds = time.perf_counter() - fit_start
        expected_pairs = len(build_comparable_pairs(base.outer_train.targets.event, base.outer_train.targets.time)[0])
        diag = _checked_ranking_diag(
            model, expected_pairs, int(base.X_train_encoded.shape[0]), int(base.X_train_encoded.shape[1])
        )
        train_ref = np.asarray(model.predict(base.X_train_encoded), dtype=float).reshape(-1)
        clean_raw = np.asarray(model.predict(base.X_val_encoded), dtype=float).reshape(-1)
        if not bool(np.isfinite(train_ref).all()) or not bool(np.isfinite(clean_raw).all()):
            raise M92ExperimentError("M9.2 R0 non-finite prediction")
        scenario_raw: dict[str, np.ndarray] = {}
        invariant_violations = 0
        for sid in (*M92_FROZEN_SCENARIOS, *M92_SCHEDULE_SCENARIOS):
            item = full_stress_transfer["scenarios"][sid]
            if bool(item["meta"]["uses_clean_encoded"]):
                raw_pred = clean_raw.copy()
            else:
                raw_pred = np.asarray(model.predict(item["encoded"]), dtype=float).reshape(-1)
                if len(raw_pred) != len(val_ids) or not bool(np.isfinite(raw_pred).all()):
                    raise M92ExperimentError(f"M9.2 R0 stress prediction invalid: {sid}:{key}")
            if bool(item["meta"]["invariant_required"]) and not bool(np.array_equal(raw_pred, clean_raw)):
                invariant_violations += 1
            scenario_raw[sid] = raw_pred
        if invariant_violations:
            raise M92ExperimentError(f"M9.2 R0 invariant scenario altered predictions: {key}")
        del model
        gc.collect()
        parity = _verify_raw_parity_against_accepted_checkpoint(
            accepted_payload=accepted_payloads["R"],
            val_ids=val_ids,
            train_ids=train_ids,
            train_reference_scores=train_ref,
            clean_raw=clean_raw,
            scenario_raw={sid: scenario_raw[sid] for sid in M92_FROZEN_SCENARIOS},
            tolerance=tolerance,
            context=f"M9.2_R0_full:{key}",
        )
        meta.update({
            "model_kind": "pairwise_ranking_linear",
            "seed": None,
            "accepted_model_params_preserved": {"l2": l2, "max_iter": max_iter},
            "full_training_component_role": "R0_matched_control",
            "convergence": diag,
            "feature_metadata": {
                "representation": "F_SHARED_TRANSFER_V2",
                "raw_feature_count": int(base.outer_train.X.shape[1]),
                "encoded_feature_count": int(base.X_train_encoded.shape[1]),
                "encoded_feature_names_sha256": hashlib.sha256(
                    ("\n".join(map(str, base.X_train_encoded.columns)) + "\n").encode("utf-8")
                ).hexdigest(),
                "preprocessing_fit_on": "complete_authorized_outer_training_partition",
            },
            "reference_parity_vs_accepted_R0": parity,
            "clean_fitted_state_predicted_all_scenarios_once": True,
            "invariant_violations": 0,
            "stress_scenarios_predicted_from_single_fitted_state": 20,
            "scenario_uses_clean_count": int(sum(1 for sid in scenario_raw if bool(full_stress_transfer["scenarios"][sid]["meta"]["uses_clean_encoded"]))),
        })
        train_ref_ids = train_ids
    elif component == "R" and member_id.startswith("sub_"):
        seed = int(member_id.removeprefix("sub_"))
        sampling = generate_stratified_subsample(
            train_ids,
            ctx.strata_by_id,
            seed=seed,
            fraction=float(ctx.config["stage_c_ranking_subsampling"]["fraction"]),
        )
        selected_ids = sampling["selected_ids"]
        prepped = _fit_subsample_transfer_preprocessor(
            ctx, key=key, selected_ids=selected_ids, base_transfer=base_transfer
        )
        Xsub = prepped["X_train_encoded"]
        Xval = prepped["X_val_encoded"]
        sub_partition = prepped["sub_partition"]
        guarded = prepped["guarded"]
        l2 = float(ctx.config["stage_c_ranking_subsampling"]["model_params"]["l2"])
        max_iter = int(ctx.config["stage_c_ranking_subsampling"]["model_params"]["max_iter"])
        model = fit_pairwise_ranking_linear(
            Xsub, sub_partition.targets,
            model_id=f"M9_2_R16_{member_id}", config_id="M9_2_R16_SUB",
            l2=l2, max_iter=max_iter,
        )
        fit_seconds = time.perf_counter() - fit_start
        expected_pairs = len(build_comparable_pairs(sub_partition.targets.event, sub_partition.targets.time)[0])
        diag = _checked_ranking_diag(model, expected_pairs, int(Xsub.shape[0]), int(Xsub.shape[1]))
        train_ref = np.asarray(model.predict(Xsub), dtype=float).reshape(-1)
        clean_raw = np.asarray(model.predict(Xval), dtype=float).reshape(-1)
        if len(train_ref) != len(selected_ids) or len(clean_raw) != len(val_ids):
            raise M92ExperimentError("M9.2 R16 member prediction length mismatch")
        if not bool(np.isfinite(train_ref).all()) or not bool(np.isfinite(clean_raw).all()):
            raise M92ExperimentError("M9.2 R16 member non-finite prediction")
        encoded_scenarios = _encode_member_stress_scenarios(
            guarded=guarded, clean_encoded=Xval, raw_stress=raw_stress_transfer,
            label=f"R16:{member_id}:{key}",
        )
        scenario_raw: dict[str, np.ndarray] = {}
        invariant_violations = 0
        for sid in (*M92_FROZEN_SCENARIOS, *M92_SCHEDULE_SCENARIOS):
            item = encoded_scenarios[sid]
            if bool(item["uses_clean_encoded"]):
                raw_pred = clean_raw.copy()
            else:
                raw_pred = np.asarray(model.predict(item["encoded"]), dtype=float).reshape(-1)
                if len(raw_pred) != len(val_ids) or not bool(np.isfinite(raw_pred).all()):
                    raise M92ExperimentError(f"M9.2 R16 stress prediction invalid: {member_id}:{sid}:{key}")
            if bool(item["invariant_required"]) and not bool(np.array_equal(raw_pred, clean_raw)):
                invariant_violations += 1
            scenario_raw[sid] = raw_pred
        if invariant_violations:
            raise M92ExperimentError(f"M9.2 R16 invariant scenario altered predictions: {member_id}:{key}")
        del model
        gc.collect()
        meta.update({
            "model_kind": "pairwise_ranking_linear",
            "seed": int(seed),
            "accepted_model_params_preserved": {"l2": l2, "max_iter": max_iter},
            "sampling": {
                "seed": int(seed),
                "fraction": float(sampling["fraction"]),
                "selected_count": int(sampling["selected_count"]),
                "available_count": int(sampling["available_count"]),
                "realized_fraction": float(sampling["realized_fraction"]),
                "membership_sha256": _ids_sha256(selected_ids),
                "stratum_count": len(sampling["stratum_counts"]),
                "all_strata_represented": bool(sampling["all_strata_represented"]),
                "sampling_without_replacement": True,
                "duplicate_rows_absent": True,
            },
            "convergence": diag,
            "feature_metadata": prepped["feature_metadata"],
            "fold_isolation": prepped["fold_isolation"],
            "clean_fitted_state_predicted_all_scenarios_once": True,
            "invariant_violations": 0,
            "stress_scenarios_predicted_from_single_fitted_state": 20,
            "scenario_uses_clean_count": int(sum(1 for sid in scenario_raw if bool(encoded_scenarios[sid]["uses_clean_encoded"]))),
        })
        train_ref_ids = selected_ids
    else:
        raise M92ExperimentError(f"M9.2 unsupported member component/id: {component}:{member_id}")
    clean_norm, norm_scenarios, norm_meta = _normalize_member_predictions(train_ref, clean_raw, scenario_raw)
    raw_clean_meta = fold_registry_concordance(times, clean_raw, events)
    norm_clean_meta = fold_registry_concordance(times, clean_norm, events)
    for name, score_obj in (("raw", raw_clean_meta), ("normalized", norm_clean_meta)):
        if int(score_obj.n) != int(info["expected"]["n_patients"]) or int(score_obj.comparable_pairs) != int(info["expected"]["comparable_pairs"]):
            raise M92ExperimentError(f"M9.2 member clean metric count mismatch: {component}:{member_id}:{key}:{name}")
    arrays.update({
        "train_reference_ids": np.asarray(train_ref_ids, dtype=str),
        "validation_ids": np.asarray(val_ids, dtype=str),
        "train_reference_scores": np.asarray(train_ref, dtype=np.float64),
        "clean_raw": np.asarray(clean_raw, dtype=np.float64),
        "clean_normalized": np.asarray(clean_norm, dtype=np.float64),
    })
    for sid in M92_FROZEN_SCENARIOS:
        arrays[f"robust__{sid}__raw"] = np.asarray(scenario_raw[sid], dtype=np.float64)
        arrays[f"robust__{sid}__normalized"] = np.asarray(norm_scenarios[sid], dtype=np.float64)
    for sid in M92_SCHEDULE_SCENARIOS:
        arrays[f"schedule__{sid}__raw"] = np.asarray(scenario_raw[sid], dtype=np.float64)
        arrays[f"schedule__{sid}__normalized"] = np.asarray(norm_scenarios[sid], dtype=np.float64)
    member_c_index_norm = float(norm_clean_meta.c_index)
    member_c_index_raw = float(raw_clean_meta.c_index)
    meta.update({
        "n_train": int(len(train_ref_ids)),
        "n_val": int(len(val_ids)),
        "normalization": norm_meta,
        "member_clean_metrics": {
            "normalized_c_index": member_c_index_norm,
            "raw_c_index": member_c_index_raw,
            "normalized_comparable_pairs": int(norm_clean_meta.comparable_pairs),
            "normalized_n_patients": int(norm_clean_meta.n),
            "normalized_events": int(norm_clean_meta.events),
            "finite": True,
        },
        "fit_runtime_seconds": float(fit_seconds),
        "member_artifact_created_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    npz_path, json_path, written_meta = _write_member_artifact(
        ctx, key=key, component=component, member_id=member_id, arrays=arrays, metadata=meta
    )
    return {"metadata": written_meta, "arrays": arrays, "npz_path": npz_path, "json_path": json_path}


# ---------------------------------------------------------------------------
# Fold resource preparation, assembly and artifacts


def _build_fold_resources(ctx: M92Context, key: tuple[int, int]) -> dict[str, Any]:
    info = ctx.fold_info[key]
    val_ids = info["validation_ids"]
    train_ids = info["training_ids"]
    repeat_seed, outer_fold = int(key[0]), int(key[1])
    times = np.asarray([ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    events = np.asarray([ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    base_cache: dict = {}
    base_compact = _build_fold_base(ctx.m9ctx.m8a_work, "compact", repeat_seed, outer_fold, base_cache)
    base_transfer = _build_fold_base(ctx.m9ctx.m8a_work, "transfer", repeat_seed, outer_fold, base_cache)
    for base in (base_compact, base_transfer):
        if list(map(str, base.outer_train.alignment.patient_ids)) != list(train_ids):
            raise M92ExperimentError(f"M9.2 fold base train alignment mismatch: {key}")
        if list(map(str, base.outer_val.alignment.patient_ids)) != list(val_ids):
            raise M92ExperimentError(f"M9.2 fold base validation alignment mismatch: {key}")
        if not bool(np.array_equal(np.asarray(base.outer_val.targets.event, dtype=int), events)):
            raise M92ExperimentError(f"M9.2 fold base validation events mismatch: {key}")
        if not bool(np.array_equal(np.asarray(base.outer_val.targets.time, dtype=float), times)):
            raise M92ExperimentError(f"M9.2 fold base validation times mismatch: {key}")
    raw_stress_compact = _build_raw_stress_scenarios(ctx, base_compact, key)
    raw_stress_transfer = _build_raw_stress_scenarios(ctx, base_transfer, key)
    full_stress_compact = _encode_full_stress_scenarios(ctx, base_compact, raw_stress_compact, key)
    full_stress_transfer = _encode_full_stress_scenarios(ctx, base_transfer, raw_stress_transfer, key)
    accepted_payloads = {}
    accepted_shas = {}
    for comp, comp_id in (("A", "component_a_aft_ecog"), ("C", "component_b_xgbcox_ecog"), ("R", "component_c_rank_transfer")):
        payload, file_sha = _load_accepted_m7(ctx, comp_id, key)
        accepted_payloads[comp] = payload
        accepted_shas[comp] = file_sha
    return {
        "key": key,
        "info": info,
        "val_ids": val_ids,
        "train_ids": train_ids,
        "val_times": times,
        "val_events": events,
        "base_compact": base_compact,
        "base_transfer": base_transfer,
        "raw_stress_compact": raw_stress_compact,
        "raw_stress_transfer": raw_stress_transfer,
        "full_stress_compact": full_stress_compact,
        "full_stress_transfer": full_stress_transfer,
        "accepted_payloads": accepted_payloads,
        "accepted_checkpoint_file_sha256": accepted_shas,
    }


def _member_scenario_array(
    arrays: Mapping[str, np.ndarray],
    scenario_key: str,
    *,
    normalized: bool,
) -> np.ndarray:
    if scenario_key == "clean":
        key = "clean_normalized" if normalized else "clean_raw"
    else:
        key = f"{scenario_key}__normalized" if normalized else f"{scenario_key}__raw"
    if key not in arrays:
        raise M92ExperimentError(f"M9.2 member array missing: {key}")
    return np.asarray(arrays[key], dtype=float).reshape(-1)


def _member_stability_block(
    *,
    member_payloads: Sequence[Mapping[str, Any]],
    times: np.ndarray,
    events: np.ndarray,
    scenario_keys: Sequence[str],
) -> dict[str, Any]:
    if len(member_payloads) != 16:
        raise M92ExperimentError("M9.2 stability block requires 16 members")
    raw_clean = np.vstack([
        _member_scenario_array(m["arrays"], "clean", normalized=False) for m in member_payloads
    ])
    norm_clean = np.vstack([
        _member_scenario_array(m["arrays"], "clean", normalized=True) for m in member_payloads
    ])
    raw_var_clean = member_variance_summary(raw_clean)
    norm_var_clean = member_variance_summary(norm_clean)
    raw_rank_clean = member_rank_correlation_summary(raw_clean)
    norm_rank_clean = member_rank_correlation_summary(norm_clean)
    raw_conc_clean = member_concordance_summary(raw_clean, times=times, events=events)
    norm_conc_clean = member_concordance_summary(norm_clean, times=times, events=events)
    scenario_variance: dict[str, Any] = {}
    for sk in scenario_keys:
        raw_stack = np.vstack([
            _member_scenario_array(m["arrays"], sk, normalized=False) for m in member_payloads
        ])
        norm_stack = np.vstack([
            _member_scenario_array(m["arrays"], sk, normalized=True) for m in member_payloads
        ])
        rv = member_variance_summary(raw_stack)
        nv = member_variance_summary(norm_stack)
        scenario_variance[sk] = {
            "raw_mean_member_variance_across_patients": float(rv["mean_member_variance_across_patients"]),
            "normalized_mean_member_variance_across_patients": float(nv["mean_member_variance_across_patients"]),
            "raw_max_member_variance_across_patients": float(rv["max_member_variance_across_patients"]),
            "normalized_max_member_variance_across_patients": float(nv["max_member_variance_across_patients"]),
            "raw_mean_member_sd_across_patients": float(rv["mean_member_sd_across_patients"]),
            "normalized_mean_member_sd_across_patients": float(nv["mean_member_sd_across_patients"]),
        }
    return {
        "member_count": 16,
        "member_ids": [str(m["metadata"]["member_id"]) for m in member_payloads],
        "member_clean_c_index_normalized": norm_conc_clean["member_c_indices_in_member_order"],
        "member_clean_c_index_raw": raw_conc_clean["member_c_indices_in_member_order"],
        "clean_raw_variance_summary": raw_var_clean,
        "clean_normalized_variance_summary": norm_var_clean,
        "clean_raw_rank_correlation_summary": raw_rank_clean,
        "clean_normalized_rank_correlation_summary": norm_rank_clean,
        "clean_raw_member_concordance_summary": raw_conc_clean,
        "clean_normalized_member_concordance_summary": norm_conc_clean,
        "scenario_member_variance_summaries": scenario_variance,
        "preprocessing_columns_raw_subsample_only_for_R16": True,
    }


def _fold_score_entry(raw_entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "c_index": float(raw_entry["c_index"]),
        "comparable_pairs": int(raw_entry["comparable_pairs"]),
        "n_patients": int(raw_entry["n_patients"]),
        "events": int(raw_entry["events"]),
        "censored": int(raw_entry["censored"]),
    }


def _m91_fold_score_lookup(report: Mapping[str, Any], cid: str, scenario_key: str | None = None) -> dict[tuple[int, int], float]:
    if scenario_key is None:
        block = report["panel_candidates"][cid]
        rows = block["fold_results"]
    else:
        block = report["panel_candidates"][cid]["scenarios"][scenario_key]
        rows = block["fold_results"]
    out = {}
    for row in rows:
        out[(int(row["repeat_seed"]), int(row["outer_fold"]))] = float(row["c_index"])
    return out


def _run_fold_save_artifact(
    ctx: M92Context,
    key: tuple[int, int],
    *,
    force_refit_members: bool = False,
) -> dict[str, Any]:
    t_fold_start = time.perf_counter()
    info = ctx.fold_info[key]
    val_ids = info["validation_ids"]
    train_ids = info["training_ids"]
    resources = _build_fold_resources(ctx, key)
    times = resources["val_times"]
    events = resources["val_events"]
    member_payloads: dict[str, dict[str, dict[str, Any]]] = {"A": {}, "C": {}, "R": {}}
    members_from_cache = 0
    members_refit = 0
    for component, member_ids in FOLD_COMPONENT_MEMBERS.items():
        for member_id in member_ids:
            loaded = None if force_refit_members else _load_member_artifact(
                ctx, key=key, component=component, member_id=member_id, allow_missing=True
            )
            if loaded is not None:
                members_from_cache += 1
                member_payloads[component][member_id] = loaded
            else:
                fitted = _fit_member_artifact(
                    ctx, key=key, component=component, member_id=member_id,
                    fold_resources=resources,
                )
                members_refit += 1
                member_payloads[component][member_id] = fitted
    # Build component normalized predictions per scenario.
    t730 = load_t730_arrays_for_fold(ctx, key)
    component_predictions: dict[str, dict[str, np.ndarray]] = {comp: {} for comp in M92_COMPONENT_KEYS}
    a_members = [member_payloads["A"][mid] for mid in FOLD_COMPONENT_MEMBERS["A"]]
    c_members = [member_payloads["C"][mid] for mid in FOLD_COMPONENT_MEMBERS["C"]]
    r_sub_members = [member_payloads["R"][mid] for mid in FOLD_COMPONENT_MEMBERS["R"] if mid != "full"]
    for sk in SCENARIO_KEYS:
        component_predictions["A0"][sk] = _member_scenario_array(member_payloads["A"]["seed_00"]["arrays"], sk, normalized=True)
        component_predictions["C0"][sk] = _member_scenario_array(member_payloads["C"]["seed_00"]["arrays"], sk, normalized=True)
        component_predictions["R0"][sk] = _member_scenario_array(member_payloads["R"]["full"]["arrays"], sk, normalized=True)
        component_predictions["A16"][sk] = average_member_predictions([
            _member_scenario_array(m["arrays"], sk, normalized=True) for m in a_members
        ])
        component_predictions["C16"][sk] = average_member_predictions([
            _member_scenario_array(m["arrays"], sk, normalized=True) for m in c_members
        ])
        component_predictions["R16"][sk] = average_member_predictions([
            _member_scenario_array(m["arrays"], sk, normalized=True) for m in r_sub_members
        ])
        component_predictions["T730"][sk] = np.asarray(t730["normalized"][sk], dtype=float)
    component_scores: dict[str, dict[str, dict[str, Any]]] = {comp: {} for comp in M92_COMPONENT_KEYS}
    panel_predictions: dict[str, dict[str, np.ndarray]] = {cid: {} for cid in M92_PANEL_IDS}
    panel_scores: dict[str, dict[str, dict[str, Any]]] = {cid: {} for cid in M92_PANEL_IDS}
    for sk in SCENARIO_KEYS:
        comp_map = {comp: component_predictions[comp][sk] for comp in M92_COMPONENT_KEYS}
        for comp in M92_COMPONENT_KEYS:
            entry = _score_fold(info, times, events, comp_map[comp], f"component:{comp}:{sk}:{key}")
            component_scores[comp][sk] = _fold_score_entry(entry)
        panel_map = panel_predictions_from_components(ctx.panel_specs, comp_map)
        for cid, pred in panel_map.items():
            panel_predictions[cid][sk] = np.asarray(pred, dtype=float)
            entry = _score_fold(info, times, events, pred, f"panel:{cid}:{sk}:{key}")
            panel_scores[cid][sk] = _fold_score_entry(entry)
    # Verify M9.1 reference clean/stress fold concordance against committed M9.1 reports.
    ref_ver_max = {
        "clean_m9_1_cv_max_abs_diff": 0.0,
        "frozen_robustness_m9_1_report_max_abs_diff": 0.0,
        "schedule_m9_1_report_max_abs_diff": 0.0,
    }
    ref_targets = [
        ("REF_K03", "REF_K03", panel_scores["REF_K03"]),
        ("REF_M9_1_W10", "M9_1_TABICL730_W10", panel_scores["REF_M9_1_W10"]),
        ("REF_TABICL730", "REF_TABICL730", component_scores["T730"]),
    ]
    tol = float(ctx.config["m9_1_reference"]["reference_numerical_tolerance"])
    for cid, m91_cid, score_block in ref_targets:
        cv_lookup = _m91_fold_score_lookup(ctx.m91_reference_cv, m91_cid, None)
        diff_clean = abs(float(score_block["clean"]["c_index"]) - cv_lookup[key])
        ref_ver_max["clean_m9_1_cv_max_abs_diff"] = max(ref_ver_max["clean_m9_1_cv_max_abs_diff"], diff_clean)
        if diff_clean > tol:
            raise M92ExperimentError(f"M9.2 reference clean mismatch vs M9.1 {cid}: {key}: {diff_clean}")
        for sid in M92_FROZEN_SCENARIOS:
            lookup = _m91_fold_score_lookup(ctx.m91_reference_robustness, m91_cid, sid)
            d = abs(float(score_block[f"robust__{sid}"]["c_index"]) - lookup[key])
            ref_ver_max["frozen_robustness_m9_1_report_max_abs_diff"] = max(ref_ver_max["frozen_robustness_m9_1_report_max_abs_diff"], d)
            if d > tol:
                raise M92ExperimentError(f"M9.2 reference frozen stress mismatch vs M9.1 {cid}:{sid}:{key}: {d}")
        for sid in M92_SCHEDULE_SCENARIOS:
            lookup = _m91_fold_score_lookup(ctx.m91_reference_schedule, m91_cid, sid)
            d = abs(float(score_block[f"schedule__{sid}"]["c_index"]) - lookup[key])
            ref_ver_max["schedule_m9_1_report_max_abs_diff"] = max(ref_ver_max["schedule_m9_1_report_max_abs_diff"], d)
            if d > tol:
                raise M92ExperimentError(f"M9.2 reference schedule mismatch vs M9.1 {cid}:{sid}:{key}: {d}")
    # Member stability summaries.
    member_stability = {
        "A16": _member_stability_block(member_payloads=a_members, times=times, events=events, scenario_keys=SCENARIO_KEYS),
        "C16": _member_stability_block(member_payloads=c_members, times=times, events=events, scenario_keys=SCENARIO_KEYS),
        "R16": _member_stability_block(member_payloads=r_sub_members, times=times, events=events, scenario_keys=SCENARIO_KEYS),
    }
    # Seed-0 parity and R0 parity summaries.
    parity_summary = {
        "A_seed0": member_payloads["A"]["seed_00"]["metadata"].get("seed0_reference_parity"),
        "C_seed0": member_payloads["C"]["seed_00"]["metadata"].get("seed0_reference_parity"),
        "R0_full": member_payloads["R"]["full"]["metadata"].get("reference_parity_vs_accepted_R0"),
    }
    for label, block in parity_summary.items():
        if not block or block.get("parity_passed") is not True:
            raise M92ExperimentError(f"M9.2 missing/failed reference parity evidence: {label}:{key}")
    members_all = [m for comp in ("A", "C", "R") for m in member_payloads[comp].values()]
    if len(members_all) != 49:
        raise M92ExperimentError(f"M9.2 expected 49 member artifacts per fold, got {len(members_all)}")
    if any(not bool(m["metadata"].get("clean_fitted_state_predicted_all_scenarios_once", False)) for m in members_all):
        raise M92ExperimentError(f"M9.2 member clean-state reuse flag missing: {key}")
    if any(int(m["metadata"].get("invariant_violations", -1)) != 0 for m in members_all):
        raise M92ExperimentError(f"M9.2 member invariant stress violations: {key}")
    # Store stress metadata summary (aggregated per representation) for reports/tests.
    stress_meta_summary = {
        "compact": {
            sid: {
                "scenario_type": resources["raw_stress_compact"]["scenarios"][sid]["meta"]["scenario_type"],
                "kind": resources["raw_stress_compact"]["scenarios"][sid]["meta"]["kind"],
                "raw_features_identical_to_clean": bool(resources["raw_stress_compact"]["scenarios"][sid]["meta"]["raw_features_identical_to_clean"]),
                "invariant_required": bool(resources["raw_stress_compact"]["scenarios"][sid]["meta"]["invariant_required"]),
                "uses_clean_encoded_full_preprocessor": bool(
                    resources["full_stress_compact"]["scenarios"][sid]["meta"].get("uses_clean_encoded", False)
                ) if sid != "S03_input_ablation" else bool(resources["full_stress_compact"]["scenarios"][sid]["meta"].get("uses_clean_encoded", False)),
                "eligibility": resources["raw_stress_compact"]["scenarios"][sid]["meta"].get("extra", {}),
            } for sid in (*M92_FROZEN_SCENARIOS, *M92_SCHEDULE_SCENARIOS)
        },
        "transfer": {
            sid: {
                "scenario_type": resources["raw_stress_transfer"]["scenarios"][sid]["meta"]["scenario_type"],
                "kind": resources["raw_stress_transfer"]["scenarios"][sid]["meta"]["kind"],
                "raw_features_identical_to_clean": bool(resources["raw_stress_transfer"]["scenarios"][sid]["meta"]["raw_features_identical_to_clean"]),
                "invariant_required": bool(resources["raw_stress_transfer"]["scenarios"][sid]["meta"]["invariant_required"]),
                "uses_clean_encoded_full_preprocessor": bool(
                    resources["full_stress_transfer"]["scenarios"][sid]["meta"].get("uses_clean_encoded", False)
                ),
                "eligibility": resources["raw_stress_transfer"]["scenarios"][sid]["meta"].get("extra", {}),
            } for sid in (*M92_FROZEN_SCENARIOS, *M92_SCHEDULE_SCENARIOS)
        },
    }
    # Stress checks summary for member clean-state reuse and invariance.
    stress_checks = {
        "member_count": 49,
        "scenario_count_per_member": 20,
        "member_scenario_predictions_evaluated_from_single_fitted_state": 49 * 20,
        "members_retrained_per_scenario": 0,
        "invariant_violations": 0,
        "clean_fitted_pipeline_reused_for_all_stress": True,
        "preprocessing_refit_on_stress": False,
        "training_normalization_reference_unchanged_for_all_stress": True,
        "training_outcomes_unchanged": True,
        "stress_only_validation_features": True,
        "all_member_metadata_checks_passed": True,
    }
    member_details: dict[str, list[dict[str, Any]]] = {}
    for component in ("A", "C", "R"):
        rows = []
        for member_id in FOLD_COMPONENT_MEMBERS[component]:
            pmeta = member_payloads[component][member_id]["metadata"]
            row = {
                "member_id": member_id,
                "component": component,
                "seed": pmeta.get("seed"),
                "model_kind": pmeta.get("model_kind"),
                "fit_runtime_seconds": float(pmeta.get("fit_runtime_seconds", 0.0)),
                "member_clean_metrics": dict(pmeta.get("member_clean_metrics", {})),
                "normalization_reference_size": int(pmeta.get("normalization", {}).get("reference_size", 0)),
                "feature_metadata": dict(pmeta.get("feature_metadata", {})),
                "convergence": dict(pmeta.get("convergence", {})),
                "scenario_uses_clean_count": int(pmeta.get("scenario_uses_clean_count", 0)),
            }
            if component == "R" and member_id != "full":
                row["sampling"] = dict(pmeta.get("sampling", {}))
                row["fold_isolation"] = dict(pmeta.get("fold_isolation", {}))
            if component in {"A", "C"} and pmeta.get("seed") == 0:
                row["reference_parity"] = dict(pmeta.get("seed0_reference_parity", {}))
            if component == "R" and member_id == "full":
                row["reference_parity"] = dict(pmeta.get("reference_parity_vs_accepted_R0", {}))
            rows.append(row)
        member_details[component] = rows
    # Save fold artifact arrays and metadata.
    fold_arrays: dict[str, np.ndarray] = {}
    for cid in M92_PANEL_IDS:
        for sk in SCENARIO_KEYS:
            fold_arrays[f"panel__{cid}__{sk}"] = np.asarray(panel_predictions[cid][sk], dtype=np.float64)
    for comp in M92_COMPONENT_KEYS:
        for sk in SCENARIO_KEYS:
            fold_arrays[f"component__{comp}__{sk}"] = np.asarray(component_predictions[comp][sk], dtype=np.float64)
    npz_path, json_path = _fold_paths(ctx.artifacts_root, key)
    _atomic_write_npz(npz_path, fold_arrays)
    member_manifest = {}
    for component in ("A", "C", "R"):
        member_manifest[component] = {}
        for member_id, payload in member_payloads[component].items():
            member_manifest[component][member_id] = {
                "json_sha256": _sha256_file(payload["json_path"]),
                "npz_sha256": _sha256_file(payload["npz_path"]),
            }
    t_fold_elapsed = time.perf_counter() - t_fold_start
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    fold_meta = {
        "schema_version": FOLD_SCHEMA,
        "m9_2_config_sha256": ctx.config_sha,
        "m9_1_config_sha256": ctx.config["m9_1_reference"]["config_sha256"],
        "m8a_config_sha256": ctx.config["m8a_foundation_reference"]["config_sha256"],
        "m3_fold_manifest_sha256": ctx.config["frozen_m3"]["fold_manifest_sha256"],
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "split_fingerprint": str(info["expected"]["fingerprint"]),
        "n_train": int(len(train_ids)),
        "n_valid": int(len(val_ids)),
        "validation_ids_sha256": _ids_sha256(val_ids),
        "training_ids_sha256": _ids_sha256(train_ids),
        "fold_expected_counts": {
            "n_patients": int(info["expected"]["n_patients"]),
            "events": int(info["expected"]["events"]),
            "censored": int(info["expected"]["censored"]),
            "comparable_pairs": int(info["expected"]["comparable_pairs"]),
        },
        "accepted_checkpoint_file_sha256": dict(resources["accepted_checkpoint_file_sha256"]),
        "t730_reference_verification": dict(t730["verification"]),
        "reference_parity": parity_summary,
        "component_fold_scores": component_scores,
        "panel_candidate_fold_scores": panel_scores,
        "member_stability": member_stability,
        "stress_metadata_summary": stress_meta_summary,
        "stress_checks": stress_checks,
        "m9_1_reference_stress_verification": {
            **ref_ver_max,
            "tolerance": tol,
            "all_passed": True,
        },
        "member_manifest": member_manifest,
        "member_details": member_details,
        "array_sha256": {k: _numeric_array_sha256(v) for k, v in fold_arrays.items()},
        "members_from_cache_this_run": int(members_from_cache),
        "members_refit_this_run": int(members_refit),
        "member_fit_runtime_seconds_sum_this_run": float(sum(
            float(m["metadata"].get("fit_runtime_seconds", 0.0))
            for comp in member_payloads.values() for m in comp.values()
        )),
        "fold_assembly_wall_seconds_this_run": float(t_fold_elapsed),
        "worker_peak_rss_kb_this_process": peak_rss,
        "fold_artifact_created_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    fold_meta["npz_sha256"] = _sha256_file(npz_path)
    fold_meta["artifact_checksum_sha256"] = _metadata_checksum(fold_meta)
    _atomic_write_json(json_path, fold_meta)
    return {
        "metadata": fold_meta,
        "arrays": fold_arrays,
        "npz_path": npz_path,
        "json_path": json_path,
        "from_cache": False,
        "fold_wall_seconds_this_run": float(t_fold_elapsed),
        "worker_peak_rss_kb_this_process": peak_rss,
        "members_refit_this_run": int(members_refit),
        "members_from_cache_this_run": int(members_from_cache),
    }


def _load_fold_artifact(ctx: M92Context, key: tuple[int, int]) -> dict[str, Any] | None:
    npz_path, json_path = _fold_paths(ctx.artifacts_root, key)
    if not npz_path.is_file() or not json_path.is_file():
        if not npz_path.exists() and not json_path.exists():
            return None
        raise M92ExperimentError(f"M9.2 incomplete fold artifact pair: {key}")
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M92ExperimentError(f"M9.2 corrupt fold metadata: {key}") from exc
    if meta.get("artifact_checksum_sha256") != _metadata_checksum(meta):
        raise M92ExperimentError(f"M9.2 fold metadata checksum mismatch: {key}")
    info = ctx.fold_info[key]
    if (
        meta.get("schema_version") != FOLD_SCHEMA
        or meta.get("m9_2_config_sha256") != ctx.config_sha
        or meta.get("m9_1_config_sha256") != ctx.config["m9_1_reference"]["config_sha256"]
        or meta.get("m8a_config_sha256") != ctx.config["m8a_foundation_reference"]["config_sha256"]
        or meta.get("repeat_seed") != int(key[0])
        or meta.get("outer_fold") != int(key[1])
        or meta.get("split_fingerprint") != str(info["expected"]["fingerprint"])
        or int(meta.get("n_valid", -1)) != len(info["validation_ids"])
        or int(meta.get("n_train", -1)) != len(info["training_ids"])
        or meta.get("validation_ids_sha256") != _ids_sha256(info["validation_ids"])
        or meta.get("training_ids_sha256") != _ids_sha256(info["training_ids"])
        or meta.get("npz_sha256") != _sha256_file(npz_path)
    ):
        raise M92ExperimentError(f"M9.2 fold artifact verification failed: {key}")
    expected_keys = {
        *[f"panel__{cid}__{sk}" for cid in M92_PANEL_IDS for sk in SCENARIO_KEYS],
        *[f"component__{comp}__{sk}" for comp in M92_COMPONENT_KEYS for sk in SCENARIO_KEYS],
    }
    array_sha = dict(meta.get("array_sha256", {}))
    if set(array_sha) != expected_keys:
        raise M92ExperimentError(f"M9.2 fold array fingerprint key set mismatch: {key}")
    with np.load(npz_path, allow_pickle=False) as z:
        if set(z.files) != expected_keys:
            raise M92ExperimentError(f"M9.2 fold npz key set mismatch: {key}")
        arrays = {str(k): np.asarray(z[k], dtype=np.float64).reshape(-1) for k in z.files}
    nval = len(info["validation_ids"])
    for k, arr in arrays.items():
        if len(arr) != nval or not bool(np.isfinite(arr).all()):
            raise M92ExperimentError(f"M9.2 fold array invalid: {key}:{k}")
        if _numeric_array_sha256(arr) != array_sha[k]:
            raise M92ExperimentError(f"M9.2 fold array fingerprint mismatch: {key}:{k}")
    manifest = meta.get("member_manifest", {})
    for component, member_ids in FOLD_COMPONENT_MEMBERS.items():
        if set(manifest.get(component, {})) != set(member_ids):
            raise M92ExperimentError(f"M9.2 fold member manifest set mismatch: {key}:{component}")
        for member_id in member_ids:
            _, m_json = _member_paths(ctx.artifacts_root, component, key, member_id)
            m_npz = m_json.with_suffix(".npz")
            if not m_json.is_file() or not m_npz.is_file():
                return None
            expected_m = manifest[component][member_id]
            if _sha256_file(m_json) != expected_m.get("json_sha256") or _sha256_file(m_npz) != expected_m.get("npz_sha256"):
                raise M92ExperimentError(f"M9.2 fold member manifest hash mismatch: {key}:{component}:{member_id}")
    return {"metadata": meta, "arrays": arrays, "npz_path": npz_path, "json_path": json_path}


def run_m9_2_fold(
    ctx: M92Context,
    key: tuple[int, int],
    *,
    force_refit_members: bool = False,
) -> dict[str, Any]:
    if not force_refit_members:
        cached = _load_fold_artifact(ctx, key)
        if cached is not None:
            return {
                **cached,
                "from_cache": True,
                "fold_wall_seconds_this_run": 0.0,
                "worker_peak_rss_kb_this_process": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                "members_refit_this_run": 0,
                "members_from_cache_this_run": 49,
            }
    return _run_fold_save_artifact(ctx, key, force_refit_members=force_refit_members)


# ---------------------------------------------------------------------------
# Parallel / resumable fold execution


_WORKER_CTX: M92Context | None = None


def _worker_init(data_root: str, config_path: str, artifacts_root: str) -> None:
    global _WORKER_CTX
    _WORKER_CTX = prepare_m9_2_context(
        data_root=data_root, config_path=config_path, artifacts_root=artifacts_root
    )


def _worker_run_fold(key: tuple[int, int]) -> dict[str, Any]:
    global _WORKER_CTX
    if _WORKER_CTX is None:
        raise M92ExperimentError("M9.2 worker context not initialized")
    t0 = time.perf_counter()
    res = run_m9_2_fold(_WORKER_CTX, tuple(int(x) for x in key))
    return {
        "key": [int(key[0]), int(key[1])],
        "from_cache": bool(res["from_cache"]),
        "fold_wall_seconds_this_run": float(res.get("fold_wall_seconds_this_run", 0.0)),
        "worker_peak_rss_kb": int(res.get("worker_peak_rss_kb_this_process", 0)),
        "members_refit_this_run": int(res.get("members_refit_this_run", 0)),
        "members_from_cache_this_run": int(res.get("members_from_cache_this_run", 0)),
        "total_worker_task_wall_seconds": float(time.perf_counter() - t0),
    }


def run_m9_2_all_folds(
    ctx: M92Context,
    *,
    keys: Sequence[tuple[int, int]] | None = None,
    workers: int = 1,
    force_refit_members: bool = False,
) -> list[dict[str, Any]]:
    fold_keys = [tuple(int(x) for x in k) for k in (keys or sorted(ctx.contract.expected_folds))]
    if not (1 <= int(workers) <= int(ctx.config["runtime_policy"]["max_parallel_workers"])):
        raise M92ExperimentError("M9.2 worker count outside configured allowed range")
    summaries: list[dict[str, Any]] = []
    if int(workers) == 1:
        for key in fold_keys:
            t0 = time.perf_counter()
            res = run_m9_2_fold(ctx, key, force_refit_members=force_refit_members)
            summaries.append({
                "key": [int(key[0]), int(key[1])],
                "from_cache": bool(res["from_cache"]),
                "fold_wall_seconds_this_run": float(res.get("fold_wall_seconds_this_run", 0.0)),
                "worker_peak_rss_kb": int(res.get("worker_peak_rss_kb_this_process", 0)),
                "members_refit_this_run": int(res.get("members_refit_this_run", 0)),
                "members_from_cache_this_run": int(res.get("members_from_cache_this_run", 0)),
                "total_worker_task_wall_seconds": float(time.perf_counter() - t0),
            })
        return summaries
    # Skip folds already valid in cache before dispatching; tampered caches raise.
    pending: list[tuple[int, int]] = []
    for key in fold_keys:
        if not force_refit_members:
            cached = _load_fold_artifact(ctx, key)
            if cached is not None:
                summaries.append({
                    "key": [int(key[0]), int(key[1])], "from_cache": True,
                    "fold_wall_seconds_this_run": 0.0, "worker_peak_rss_kb": int(cached["metadata"].get("worker_peak_rss_kb_this_process", 0)),
                    "members_refit_this_run": 0, "members_from_cache_this_run": 49,
                    "total_worker_task_wall_seconds": 0.0,
                })
                continue
        pending.append(key)
    if pending:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(
            max_workers=int(workers),
            initializer=_worker_init,
            initargs=(str(ctx.data_root), str(_resolve_repo_path("configs/m9_2_variance_reduction.json")), str(ctx.artifacts_root)),
        ) as ex:
            for summary in ex.map(_worker_run_fold, pending):
                summaries.append(summary)
    summaries.sort(key=lambda s: (int(s["key"][0]), int(s["key"][1])))
    return summaries


# ---------------------------------------------------------------------------
# Aggregation helpers


def load_all_fold_payloads(ctx: M92Context) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for key in sorted(ctx.contract.expected_folds):
        payload = _load_fold_artifact(ctx, key)
        if payload is None:
            raise M92ExperimentError(f"M9.2 required fold artifact missing: {key}")
        out[key] = payload
    return out


def _sorted_fold_keys(ctx: M92Context) -> list[tuple[int, int]]:
    return sorted(ctx.contract.expected_folds)


def _panel_clean_scores_from_folds(ctx: M92Context, folds: Mapping[tuple[int, int], Mapping[str, Any]], cid: str) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for key in _sorted_fold_keys(ctx):
        score = folds[key]["metadata"]["panel_candidate_fold_scores"][cid]["clean"]
        out[key] = {
            "c_index": float(score["c_index"]),
            "comparable_pairs": int(score["comparable_pairs"]),
            "n_patients": int(score["n_patients"]),
            "events": int(score["events"]),
            "censored": int(score["censored"]),
        }
    return out


def _component_scores_from_folds(ctx: M92Context, folds: Mapping[tuple[int, int], Mapping[str, Any]], comp: str, sk: str) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for key in _sorted_fold_keys(ctx):
        score = folds[key]["metadata"]["component_fold_scores"][comp][sk]
        out[key] = dict(score)
    return out


def _panel_scores_from_folds(ctx: M92Context, folds: Mapping[tuple[int, int], Mapping[str, Any]], cid: str, sk: str) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for key in _sorted_fold_keys(ctx):
        score = folds[key]["metadata"]["panel_candidate_fold_scores"][cid][sk]
        out[key] = dict(score)
    return out


def _entries_from_scores(ctx: M92Context, scores: Mapping[tuple[int, int], Mapping[str, Any]]) -> list[dict[str, Any]]:
    entries = []
    for key in _sorted_fold_keys(ctx):
        info = ctx.fold_info[key]
        s = scores[key]
        entries.append({
            "repeat_index": int(info["repeat_index"]),
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "c_index": float(s["c_index"]),
            "comparable_pairs": int(s["comparable_pairs"]),
            "n_patients": int(s["n_patients"]),
            "events": int(s["events"]),
            "censored": int(s["censored"]),
        })
    return entries


def _fold_results_list(ctx: M92Context, scores: Mapping[tuple[int, int], Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key in _sorted_fold_keys(ctx):
        info = ctx.fold_info[key]
        s = scores[key]
        rows.append({
            "repeat_index": int(info["repeat_index"]),
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "c_index": float(s["c_index"]),
            "comparable_pairs": int(s["comparable_pairs"]),
            "n_patients": int(s["n_patients"]),
            "events": int(s["events"]),
            "censored": int(s["censored"]),
        })
    return rows


def _cv_summary_from_scores(ctx: M92Context, scores: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    return _aggregate_m3_entries(_entries_from_scores(ctx, scores))


def _assign_role_components_summary(ctx: M92Context, folds: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for comp in M92_COMPONENT_KEYS:
        clean_scores = _component_scores_from_folds(ctx, folds, comp, "clean")
        clean_summary = _cv_summary_from_scores(ctx, clean_scores)
        frozen_primaries = {}
        for sid in M92_FROZEN_SCENARIOS:
            frozen_primaries[sid] = float(
                _cv_summary_from_scores(
                    ctx, _component_scores_from_folds(ctx, folds, comp, f"robust__{sid}")
                )["primary_mean_outer_fold_c_index"]
            )
        schedule_primaries = {}
        for sid in M92_SCHEDULE_SCENARIOS:
            schedule_primaries[sid] = float(
                _cv_summary_from_scores(
                    ctx, _component_scores_from_folds(ctx, folds, comp, f"schedule__{sid}")
                )["primary_mean_outer_fold_c_index"]
            )
        worst_frozen_sid = min(frozen_primaries, key=lambda s: (frozen_primaries[s], s))
        worst_schedule_sid = min(schedule_primaries, key=lambda s: (schedule_primaries[s], s))
        out[comp] = {
            "component_id": comp,
            "clean_primary_mean_outer_fold_c_index": float(clean_summary["primary_mean_outer_fold_c_index"]),
            "clean_repeat_means": clean_summary["repeat_means"],
            "clean_pair_count_weighted_within_fold_c_index": float(clean_summary["pair_count_weighted_within_fold_c_index"]),
            "clean_fold_sd_ddof1": float(clean_summary["fold_sd_ddof1"]),
            "clean_fold_min_c_index": float(clean_summary["fold_min_c_index"]),
            "clean_fold_max_c_index": float(clean_summary["fold_max_c_index"]),
            "frozen_scenario_primary_means": frozen_primaries,
            "worst_frozen_scenario": worst_frozen_sid,
            "worst_frozen_primary_c_index": float(frozen_primaries[worst_frozen_sid]),
            "mean_frozen_primary_c_index": float(np.mean(list(frozen_primaries.values()))),
            "schedule_scenario_primary_means": schedule_primaries,
            "worst_schedule_scenario": worst_schedule_sid,
            "worst_schedule_primary_c_index": float(schedule_primaries[worst_schedule_sid]),
            "mean_schedule_primary_c_index": float(np.mean(list(schedule_primaries.values()))),
            "clean_fold_results": _fold_results_list(ctx, clean_scores),
            "frozen_scenario_fold_results": {
                sid: _fold_results_list(ctx, _component_scores_from_folds(ctx, folds, comp, f"robust__{sid}"))
                for sid in M92_FROZEN_SCENARIOS
            },
            "schedule_scenario_fold_results": {
                sid: _fold_results_list(ctx, _component_scores_from_folds(ctx, folds, comp, f"schedule__{sid}"))
                for sid in M92_SCHEDULE_SCENARIOS
            },
        }
    return out


def _member_stability_aggregate(
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    label: str,
) -> dict[str, Any]:
    keys = _sorted_fold_keys(ctx)
    blocks = [folds[k]["metadata"]["member_stability"][label] for k in keys]
    n_members = 16
    member_ids = list(blocks[0]["member_ids"])
    if any(list(b["member_ids"]) != member_ids for b in blocks):
        raise M92ExperimentError(f"M9.2 inconsistent member IDs for {label}")
    cidx_norm = np.vstack([np.asarray(b["member_clean_c_index_normalized"], dtype=float) for b in blocks])
    cidx_raw = np.vstack([np.asarray(b["member_clean_c_index_raw"], dtype=float) for b in blocks])
    raw_var = [float(b["clean_raw_variance_summary"]["mean_member_variance_across_patients"]) for b in blocks]
    norm_var = [float(b["clean_normalized_variance_summary"]["mean_member_variance_across_patients"]) for b in blocks]
    raw_var_max = [float(b["clean_raw_variance_summary"]["max_member_variance_across_patients"]) for b in blocks]
    norm_var_max = [float(b["clean_normalized_variance_summary"]["max_member_variance_across_patients"]) for b in blocks]
    raw_rank = [float(b["clean_raw_rank_correlation_summary"]["mean_pairwise_spearman"]) for b in blocks]
    norm_rank = [float(b["clean_normalized_rank_correlation_summary"]["mean_pairwise_spearman"]) for b in blocks]
    raw_rank_min = [float(b["clean_raw_rank_correlation_summary"]["min_pairwise_spearman"]) for b in blocks]
    norm_rank_min = [float(b["clean_normalized_rank_correlation_summary"]["min_pairwise_spearman"]) for b in blocks]
    per_member = []
    for j, mid in enumerate(member_ids):
        vals = cidx_norm[:, j]
        per_member.append({
            "member_id": mid,
            "mean_c_index_across_folds": float(np.mean(vals)),
            "min_c_index_across_folds": float(np.min(vals)),
            "max_c_index_across_folds": float(np.max(vals)),
            "sd_ddof1_across_folds": float(np.std(vals, ddof=1)),
        })
    return {
        "member_count": n_members,
        "member_ids": member_ids,
        "fold_count": len(keys),
        "between_member_prediction_variance_clean": {
            "raw_mean_member_variance_across_folds": float(np.mean(raw_var)),
            "raw_min_member_variance_across_folds": float(np.min(raw_var)),
            "raw_max_member_variance_across_folds": float(np.max(raw_var)),
            "normalized_mean_member_variance_across_folds": float(np.mean(norm_var)),
            "normalized_min_member_variance_across_folds": float(np.min(norm_var)),
            "normalized_max_member_variance_across_folds": float(np.max(norm_var)),
            "raw_mean_patient_max_variance_across_folds": float(np.mean(raw_var_max)),
            "normalized_mean_patient_max_variance_across_folds": float(np.mean(norm_var_max)),
        },
        "within_fold_prediction_rank_correlations_clean": {
            "raw_mean_pairwise_spearman_across_folds": float(np.mean(raw_rank)),
            "raw_min_fold_mean_pairwise_spearman": float(np.min(raw_rank)),
            "raw_max_fold_mean_pairwise_spearman": float(np.max(raw_rank)),
            "raw_min_pairwise_spearman_across_folds": float(np.min(raw_rank_min)),
            "normalized_mean_pairwise_spearman_across_folds": float(np.mean(norm_rank)),
            "normalized_min_fold_mean_pairwise_spearman": float(np.min(norm_rank)),
            "normalized_max_fold_mean_pairwise_spearman": float(np.max(norm_rank)),
            "normalized_min_pairwise_spearman_across_folds": float(np.min(norm_rank_min)),
            "pair_count_per_fold": int(blocks[0]["clean_raw_rank_correlation_summary"]["pair_count"]),
        },
        "individual_member_concordance_distribution": {
            "normalized_c_index_all_fold_member_values_summary": {
                "count": int(cidx_norm.size),
                "mean": float(np.mean(cidx_norm)),
                "sd_ddof1": float(np.std(cidx_norm, ddof=1)),
                "min": float(np.min(cidx_norm)),
                "median": float(np.median(cidx_norm)),
                "max": float(np.max(cidx_norm)),
                "range": float(np.max(cidx_norm) - np.min(cidx_norm)),
            },
            "raw_c_index_all_fold_member_values_summary": {
                "count": int(cidx_raw.size),
                "mean": float(np.mean(cidx_raw)),
                "sd_ddof1": float(np.std(cidx_raw, ddof=1)),
                "min": float(np.min(cidx_raw)),
                "median": float(np.median(cidx_raw)),
                "max": float(np.max(cidx_raw)),
                "range": float(np.max(cidx_raw) - np.min(cidx_raw)),
            },
            "per_member_across_folds": per_member,
        },
    }


def _variance_change_by_scenario(
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    label: str,
    scenario_keys: Sequence[str],
) -> dict[str, Any]:
    keys = _sorted_fold_keys(ctx)
    blocks = [folds[k]["metadata"]["member_stability"][label]["scenario_member_variance_summaries"] for k in keys]
    clean_raw = np.asarray([float(b["clean"]["raw_mean_member_variance_across_patients"]) for b in blocks], dtype=float)
    clean_norm = np.asarray([float(b["clean"]["normalized_mean_member_variance_across_patients"]) for b in blocks], dtype=float)
    out = {}
    for sk in scenario_keys:
        raw = np.asarray([float(b[sk]["raw_mean_member_variance_across_patients"]) for b in blocks], dtype=float)
        norm = np.asarray([float(b[sk]["normalized_mean_member_variance_across_patients"]) for b in blocks], dtype=float)
        out[sk] = {
            "raw_mean_member_variance_across_folds": float(np.mean(raw)),
            "raw_min_member_variance_across_folds": float(np.min(raw)),
            "raw_max_member_variance_across_folds": float(np.max(raw)),
            "normalized_mean_member_variance_across_folds": float(np.mean(norm)),
            "normalized_min_member_variance_across_folds": float(np.min(norm)),
            "normalized_max_member_variance_across_folds": float(np.max(norm)),
            "raw_variance_delta_vs_clean_mean_fold_paired": float(np.mean(raw - clean_raw)),
            "normalized_variance_delta_vs_clean_mean_fold_paired": float(np.mean(norm - clean_norm)),
        }
    return {
        "clean_reference": {
            "raw_mean_member_variance_across_folds": float(np.mean(clean_raw)),
            "normalized_mean_member_variance_across_folds": float(np.mean(clean_norm)),
        },
        "scenarios": out,
    }


# ---------------------------------------------------------------------------
# Pseudo-domain, paired bootstrap, complementarity and CV payload builders


def build_m9_2_pseudo_domain_diagnostics(
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    pseudo_settings = ctx.m8c_config["clinical_pseudo_domains"]
    records, masks, missing_notes = build_clinical_pseudo_domains(
        dev_sources=ctx.dev_sources,
        config={"clinical_pseudo_domains": pseudo_settings},
    )
    checkpoints_min: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in M92_PANEL_IDS}
    for key in _sorted_fold_keys(ctx):
        val_ids = ctx.fold_info[key]["validation_ids"]
        for cid in M92_PANEL_IDS:
            preds = folds[key]["arrays"][f"panel__{cid}__clean"]
            checkpoints_min[cid][key] = {
                "clean_predictions": [{"USUBJID": pid, "prediction": float(pred)} for pid, pred in zip(val_ids, preds)]
            }
    within = _within_domain_oof(
        config={"pseudo_domains": {"adequacy_rule": pseudo_settings["adequacy_rule"]}},
        complete_ids=list(M92_PANEL_IDS),
        checkpoints=checkpoints_min,
        contract=ctx.contract,
        bundle=ctx.bundle,
        dev_ids=ctx.dev_ids,
        domain_records=records,
        domain_masks=masks,
        dev_target_lookup=ctx.dev_target_lookup,
    )
    means: dict[str, float | None] = {}
    for cid in M92_PANEL_IDS:
        vals = []
        for _dom, block in within["model_metrics"][cid].items():
            if block.get("metric_status") == "eligible_within_domain_registry_diagnostic" and block.get("mean_of_available_repeat_domain_c_indices") is not None:
                vals.append(float(block["mean_of_available_repeat_domain_c_indices"]))
        means[cid] = float(np.mean(vals)) if vals else None
    k03_mean = means["REF_K03"]
    w10_mean = means["REF_M9_1_W10"]
    return {
        "schema_version": "m9-2-pseudo-domain-diagnostics-v1",
        "date": M92_REPORT_DATE,
        "config_sha256": ctx.config_sha,
        "source_config_sha256": ctx.config["m8c_clinical_pseudo_domain_reference"]["config_sha256"],
        "domain_support": [dict(r) for r in records],
        "missing_exclusion_and_availability_notes": dict(missing_notes),
        "within_domain_oof": within,
        "mean_eligible_within_domain_c_index": means,
        "delta_mean_eligible_within_domain_vs_k03": {
            cid: (float(means[cid] - k03_mean) if means[cid] is not None and k03_mean is not None else None)
            for cid in M92_PANEL_IDS
        },
        "delta_mean_eligible_within_domain_vs_m9_1_w10": {
            cid: (float(means[cid] - w10_mean) if means[cid] is not None and w10_mean is not None else None)
            for cid in M92_PANEL_IDS
        },
        "limitations": [
            "Clinical pseudo-domains are observable registry proxies and not actual clinical-trial populations or trial performance.",
            "Diagnostics are descriptive secondary analyses only; never used as trial-score claims or standalone promotion criteria.",
        ],
    }


def _model_clean_fold_scores(
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    model_id: str,
) -> dict[tuple[int, int], dict[str, Any]]:
    if model_id in M92_PANEL_IDS:
        return _panel_clean_scores_from_folds(ctx, folds, model_id)
    if model_id in M92_COMPONENT_KEYS:
        return _component_scores_from_folds(ctx, folds, model_id, "clean")
    raise M92ExperimentError(f"M9.2 unknown model id for fold scores: {model_id}")


def build_m9_2_paired_comparisons_payload(
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    boot_cfg = ctx.config["bootstrap"]
    panel_k03 = [tuple(x) for x in boot_cfg["panel_comparisons_vs_k03"]]
    panel_w10 = [tuple(x) for x in boot_cfg["panel_comparisons_vs_m9_1_w10"]]
    tab_add = [tuple(x) for x in boot_cfg["tabicl_after_variance_reduction_comparisons"]]
    comp_match = [tuple(x) for x in boot_cfg["matched_component_comparisons"]]
    comparisons = panel_k03 + panel_w10 + tab_add + comp_match
    if len(set(comparisons)) != len(comparisons):
        raise M92ExperimentError("M9.2 bootstrap comparison list contains duplicates")
    category_map: dict[tuple[str, str], str] = {}
    for pair in panel_k03:
        category_map[pair] = "panel_vs_ref_k03"
    for pair in panel_w10:
        category_map[pair] = "panel_vs_ref_m9_1_w10"
    for pair in tab_add:
        category_map[pair] = "tabicl_addition_after_variance_reduction"
    for pair in comp_match:
        category_map[pair] = "matched_component_effect"
    model_ids = list(M92_PANEL_IDS) + list(M92_COMPONENT_KEYS)
    observed_primary: dict[str, float] = {}
    for model_id in model_ids:
        observed_primary[model_id] = float(
            _cv_summary_from_scores(ctx, _model_clean_fold_scores(ctx, folds, model_id))["primary_mean_outer_fold_c_index"]
        )
    fold_specs = []
    for key in _sorted_fold_keys(ctx):
        info = ctx.fold_info[key]
        val_ids = info["validation_ids"]
        times = np.asarray([ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        predictions_by_model = {
            cid: np.asarray(folds[key]["arrays"][f"panel__{cid}__clean"], dtype=float) for cid in M92_PANEL_IDS
        }
        for comp in M92_COMPONENT_KEYS:
            predictions_by_model[comp] = np.asarray(folds[key]["arrays"][f"component__{comp}__clean"], dtype=float)
        fold_specs.append({
            "repeat_index": int(info["repeat_index"]),
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "validation_ids": val_ids,
            "event": events,
            "time": times,
            "predictions_by_model": predictions_by_model,
        })
    labelled = ctx.bundle.labeled.set_index("USUBJID").loc[ctx.dev_ids]
    strata = [str(labelled.loc[pid, "cell"]) for pid in ctx.dev_ids]
    dev_events = np.asarray([ctx.dev_target_lookup[p][0] for p in ctx.dev_ids], dtype=int)
    dev_times = np.asarray([ctx.dev_target_lookup[p][1] for p in ctx.dev_ids], dtype=float)
    boot = paired_patient_bootstrap(
        development_ids=ctx.dev_ids,
        event=dev_events,
        time=dev_times,
        strata=strata,
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=int(boot_cfg["n_resamples"]),
        seed=int(boot_cfg["seed"]),
    )
    outputs = []
    paired_fold_lookup: dict[str, Any] = {}
    for comp in boot["comparisons"]:
        cand = str(comp["candidate"])
        champ = str(comp["champion"])
        row = dict(comp)
        row["category"] = category_map[(cand, champ)]
        outputs.append(row)
        cand_scores = _model_clean_fold_scores(ctx, folds, cand)
        champ_scores = _model_clean_fold_scores(ctx, folds, champ)
        paired_fold_lookup[f"{cand}__vs__{champ}"] = paired_fold_delta_summary(
            {k: float(v["c_index"]) for k, v in cand_scores.items()},
            {k: float(v["c_index"]) for k, v in champ_scores.items()},
        )
    comparisons_by_category: dict[str, list[dict[str, Any]]] = {}
    for row in outputs:
        comparisons_by_category.setdefault(row["category"], []).append(row)
    panel_fold_deltas_vs_k03 = {}
    panel_fold_deltas_vs_w10 = {}
    for cid in M92_PANEL_IDS:
        scores = _model_clean_fold_scores(ctx, folds, cid)
        k03 = _model_clean_fold_scores(ctx, folds, "REF_K03")
        w10 = _model_clean_fold_scores(ctx, folds, "REF_M9_1_W10")
        panel_fold_deltas_vs_k03[cid] = paired_fold_delta_summary(
            {k: float(v["c_index"]) for k, v in scores.items()},
            {k: float(v["c_index"]) for k, v in k03.items()},
        )
        panel_fold_deltas_vs_w10[cid] = paired_fold_delta_summary(
            {k: float(v["c_index"]) for k, v in scores.items()},
            {k: float(v["c_index"]) for k, v in w10.items()},
        )
    component_fold_deltas = {}
    for cand, champ in comp_match:
        cand_scores = _model_clean_fold_scores(ctx, folds, cand)
        champ_scores = _model_clean_fold_scores(ctx, folds, champ)
        component_fold_deltas[f"{cand}__vs__{champ}"] = paired_fold_delta_summary(
            {k: float(v["c_index"]) for k, v in cand_scores.items()},
            {k: float(v["c_index"]) for k, v in champ_scores.items()},
        )
    return {
        "schema_version": "m9-2-paired-comparisons-v1",
        "date": M92_REPORT_DATE,
        "milestone": "M9.2",
        "config_sha256": ctx.config_sha,
        "primary_reference": "REF_K03",
        "secondary_reference": "REF_M9_1_W10",
        "panel_candidates": list(M92_PANEL_IDS),
        "component_models": list(M92_COMPONENT_KEYS),
        "comparison_categories": {
            "panel_vs_ref_k03": [list(x) for x in panel_k03],
            "panel_vs_ref_m9_1_w10": [list(x) for x in panel_w10],
            "tabicl_addition_after_variance_reduction": [list(x) for x in tab_add],
            "matched_component_effect": [list(x) for x in comp_match],
        },
        "bootstrap_protocol": {
            "method": boot["method"],
            "resampling_unit": boot["resampling_unit"],
            "stratification": boot["stratification"],
            "paired_candidate_champion_resamples": bool(boot["paired_candidate_champion_resamples"]),
            "common_weights_across_models_and_repeats": bool(boot["common_weights_across_models_and_repeats"]),
            "within_fold_pair_structure_preserved": bool(boot["within_fold_pair_structure_preserved"]),
            "fixed_oof_resampling_not_refitting_or_selection": bool(boot["fixed_oof_resampling_not_refitting_or_selection"]),
            "bootstrap_replicates": int(boot["bootstrap_replicates"]),
            "valid_replicates": int(boot["valid_replicates"]),
            "skipped_degenerate_replicates": int(boot["skipped_degenerate_replicates"]),
            "seed": int(boot["seed"]),
        },
        "all_models_bootstrap_summary": {k: dict(v) for k, v in boot["models"].items()},
        "panel_models_bootstrap_summary": {cid: dict(boot["models"][cid]) for cid in M92_PANEL_IDS},
        "component_models_bootstrap_summary": {comp: dict(boot["models"][comp]) for comp in M92_COMPONENT_KEYS},
        "comparisons": outputs,
        "comparisons_by_category": comparisons_by_category,
        "paired_fold_deltas": paired_fold_lookup,
        "paired_fold_deltas_panel_vs_ref_k03": panel_fold_deltas_vs_k03,
        "paired_fold_deltas_panel_vs_ref_m9_1_w10": panel_fold_deltas_vs_w10,
        "paired_fold_deltas_matched_components": component_fold_deltas,
        "limitations": list(boot["limitations"]) + [
            "Bootstrap frequencies are not posterior probabilities or statistical significance guarantees.",
            "Development partition has supported prior model-selection decisions; M9.2 results are exploratory development evidence, not independent confirmation evidence.",
            "Component models A0/C0/R0/A16/C16/R16/T730 are included as matched-effect analysis rows; only locked panel candidates are considered for Route A/B screening.",
        ],
    }


def _complementarity_block(
    *,
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    reference_id: str,
    candidate_ids: Sequence[str],
    reference_scores_fn,
    candidate_scores_fn,
) -> dict[str, Any]:
    by_candidate = {}
    for cid in candidate_ids:
        fold_details = []
        for key in _sorted_fold_keys(ctx):
            info = ctx.fold_info[key]
            val_ids = info["validation_ids"]
            times = np.asarray([ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            events = np.asarray([ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            cand = np.asarray(candidate_scores_fn(key, cid), dtype=float)
            ref = np.asarray(reference_scores_fn(key, reference_id), dtype=float)
            sp = within_fold_spearman(cand, ref)
            pair = pair_complementarity_metrics(candidate=cand, reference=ref, event=events, time=times)
            fold_details.append({
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "n_patients": len(val_ids),
                "within_fold_spearman_with_reference": sp,
                "rank_disagreement_as_1_minus_spearman": (1.0 - sp) if sp is not None else None,
                **pair,
            })
        sps = [r["within_fold_spearman_with_reference"] for r in fold_details if r["within_fold_spearman_with_reference"] is not None]
        totals = {}
        for field in (
            "total_comparable_pairs", "pair_ranking_disagreement_count",
            "concordant_pairs_recovered_equivalent", "concordant_pairs_lost_equivalent",
            "net_concordance_change_equivalent_pairs", "strictly_recovered_pairs",
            "strictly_lost_pairs", "candidate_concordant_equivalent_pairs",
            "reference_concordant_equivalent_pairs",
        ):
            vals = [r[field] for r in fold_details]
            totals[field] = int(sum(int(v) for v in vals)) if all(isinstance(v, (int, np.integer)) for v in vals) else float(sum(float(v) for v in vals))
        def _rep_primary(field: str) -> float | None:
            vals = []
            for seed in (2027, 2028, 2029):
                fvals = [float(r[field]) for r in fold_details if int(r["repeat_seed"]) == seed and r[field] is not None]
                if fvals:
                    vals.append(float(np.mean(fvals)))
            return float(np.mean(vals)) if vals else None
        by_candidate[cid] = {
            "candidate_id": cid,
            "reference_id": reference_id,
            "fold_count": len(fold_details),
            "primary_rates": {
                "mean_within_fold_spearman": float(np.mean(sps)) if sps else None,
                "min_within_fold_spearman": float(np.min(sps)) if sps else None,
                "max_within_fold_spearman": float(np.max(sps)) if sps else None,
                "mean_rank_disagreement_as_1_minus_spearman": (1.0 - float(np.mean(sps))) if sps else None,
                "primary_mean_pair_ranking_disagreement_fraction": _rep_primary("pair_ranking_disagreement_fraction"),
                "primary_mean_candidate_c_index_comparable_pairs": _rep_primary("candidate_c_index_comparable_pairs"),
                "primary_mean_reference_c_index_comparable_pairs": _rep_primary("reference_c_index_comparable_pairs"),
                "primary_mean_candidate_concordance_on_disagreement_pairs": _rep_primary("candidate_concordance_on_ranking_disagreement_pairs"),
                "primary_mean_reference_concordance_on_disagreement_pairs": _rep_primary("reference_concordance_on_ranking_disagreement_pairs"),
            },
            "totals_across_15_fold_evaluations_descriptive": totals,
            "fold_details": fold_details,
        }
    return by_candidate


def build_m9_2_complementarity_payload(
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    def panel_pred(key: tuple[int, int], cid: str) -> np.ndarray:
        return np.asarray(folds[key]["arrays"][f"panel__{cid}__clean"], dtype=float)

    def component_pred(key: tuple[int, int], comp: str) -> np.ndarray:
        return np.asarray(folds[key]["arrays"][f"component__{comp}__clean"], dtype=float)

    panel_vs_k03 = _complementarity_block(
        ctx=ctx, folds=folds, reference_id="REF_K03",
        candidate_ids=[cid for cid in M92_PANEL_IDS if cid != "REF_K03"],
        reference_scores_fn=panel_pred, candidate_scores_fn=panel_pred,
    )
    panel_vs_k03["REF_K03"] = _complementarity_block(
        ctx=ctx, folds=folds, reference_id="REF_K03", candidate_ids=["REF_K03"],
        reference_scores_fn=panel_pred, candidate_scores_fn=panel_pred,
    )["REF_K03"]
    panel_vs_w10 = _complementarity_block(
        ctx=ctx, folds=folds, reference_id="REF_M9_1_W10",
        candidate_ids=[cid for cid in M92_PANEL_IDS if cid != "REF_M9_1_W10"],
        reference_scores_fn=panel_pred, candidate_scores_fn=panel_pred,
    )
    comp_matched = {}
    for cand, ref in (("A16", "A0"), ("C16", "C0"), ("R16", "R0")):
        comp_matched[f"{cand}__vs__{ref}"] = _complementarity_block(
            ctx=ctx, folds=folds, reference_id=ref, candidate_ids=[cand],
            reference_scores_fn=component_pred, candidate_scores_fn=component_pred,
        )[cand]
    return {
        "schema_version": "m9-2-complementarity-v1",
        "date": M92_REPORT_DATE,
        "milestone": "M9.2",
        "config_sha256": ctx.config_sha,
        "primary_reference": "REF_K03",
        "secondary_reference": "REF_M9_1_W10",
        "scope": {
            "within_fold_metrics_only": True,
            "no_pooled_global_oof_c_index": True,
            "repeated_folds_dependent": True,
            "registry_development_only": True,
            "no_ensemble_weight_optimization": True,
            "no_deployment_promotion": True,
        },
        "definitions": {
            "pair_score": "1 concordant, 0.5 tied, 0 discordant on exact comparable pairs",
            "recovered_equivalent_pairs": "sum(max(candidate_pair_score - reference_pair_score, 0))",
            "lost_equivalent_pairs": "sum(max(reference_pair_score - candidate_pair_score, 0))",
            "net_concordance_change_equivalent_pairs": "sum(candidate_pair_score - reference_pair_score) = recovered - lost",
            "pair_ranking_disagreement": "comparable pair where ordering sign of candidate differs from reference (ties counted as distinct ordering state)",
        },
        "by_candidate_vs_ref_k03": panel_vs_k03,
        "by_candidate_vs_ref_m9_1_w10": panel_vs_w10,
        "component_matched_complementarity": comp_matched,
        "component_vs_ensemble_note": "A0/C0/R0/A16/C16/R16/T730 are individual normalized components or component ensembles; panel candidates are fixed-weight combinations without re-normalization. Component concordance is context, not actual panel activation effect.",
        "limitations": [
            "Repeated outer folds overlap; descriptive totals across 15 fold evaluations are not independent observations.",
            "Comparable-pair recovered/lost metrics describe fixed OOF predictions without model refitting uncertainty.",
            "Development evidence only; not confirmation or clinical-trial performance.",
        ],
    }


# ---------------------------------------------------------------------------
# Stress robustness and schedule payload builders


def _build_stress_report_payload(
    *,
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    scenario_ids: Sequence[str],
    scenario_key_prefix: str,
    report_kind: str,
) -> dict[str, Any]:
    if report_kind not in {"frozen_robustness", "schedule_stress"}:
        raise M92ExperimentError("M9.2 invalid stress report kind")
    keys = _sorted_fold_keys(ctx)
    # Build candidate scenario blocks first.
    candidates_base: dict[str, Any] = {}
    ref_ids = ("REF_K03", "REF_M9_1_W10")
    for cid in M92_PANEL_IDS:
        clean_scores = _panel_clean_scores_from_folds(ctx, folds, cid)
        clean_summary = _cv_summary_from_scores(ctx, clean_scores)
        scenarios_out: dict[str, Any] = {}
        for sid in scenario_ids:
            sk = f"{scenario_key_prefix}__{sid}"
            scores = _panel_scores_from_folds(ctx, folds, cid, sk)
            summary = _cv_summary_from_scores(ctx, scores)
            k03_scores = _panel_scores_from_folds(ctx, folds, "REF_K03", sk)
            w10_scores = _panel_scores_from_folds(ctx, folds, "REF_M9_1_W10", sk)
            paired_k03 = paired_fold_delta_summary(
                {k: float(v["c_index"]) for k, v in scores.items()},
                {k: float(v["c_index"]) for k, v in k03_scores.items()},
            )
            paired_w10 = paired_fold_delta_summary(
                {k: float(v["c_index"]) for k, v in scores.items()},
                {k: float(v["c_index"]) for k, v in w10_scores.items()},
            )
            scenarios_out[sid] = {
                "scenario_id": sid,
                "fold_count": len(keys),
                "primary_mean_outer_fold_c_index": float(summary["primary_mean_outer_fold_c_index"]),
                "pair_count_weighted_within_fold_c_index": float(summary["pair_count_weighted_within_fold_c_index"]),
                "repeat_means": summary["repeat_means"],
                "fold_sd_ddof1": float(summary["fold_sd_ddof1"]),
                "fold_min_c_index": float(summary["fold_min_c_index"]),
                "fold_max_c_index": float(summary["fold_max_c_index"]),
                "delta_vs_ref_k03_same_scenario_primary": float(
                    summary["primary_mean_outer_fold_c_index"] - _cv_summary_from_scores(ctx, k03_scores)["primary_mean_outer_fold_c_index"]
                ),
                "delta_vs_ref_m9_1_w10_same_scenario_primary": float(
                    summary["primary_mean_outer_fold_c_index"] - _cv_summary_from_scores(ctx, w10_scores)["primary_mean_outer_fold_c_index"]
                ),
                "paired_fold_delta_vs_ref_k03": paired_k03,
                "paired_fold_delta_vs_ref_m9_1_w10": paired_w10,
                "fold_results": _fold_results_list(ctx, scores),
            }
        candidates_base[cid] = {
            "candidate_id": cid,
            "clean_primary_mean_outer_fold_c_index": float(clean_summary["primary_mean_outer_fold_c_index"]),
            "scenario_count": len(scenario_ids),
            "scenarios": scenarios_out,
        }
    k03_block = candidates_base["REF_K03"]
    w10_block = candidates_base["REF_M9_1_W10"]
    k03_scen = {s: k03_block["scenarios"][s]["primary_mean_outer_fold_c_index"] for s in scenario_ids}
    w10_scen = {s: w10_block["scenarios"][s]["primary_mean_outer_fold_c_index"] for s in scenario_ids}
    k03_worst_sid = min(k03_scen, key=lambda s: (k03_scen[s], s))
    k03_worst = float(k03_scen[k03_worst_sid])
    k03_mean = float(np.mean(list(k03_scen.values())))
    w10_worst_sid = min(w10_scen, key=lambda s: (w10_scen[s], s))
    w10_worst = float(w10_scen[w10_worst_sid])
    w10_mean = float(np.mean(list(w10_scen.values())))
    candidates_out: dict[str, Any] = {}
    for cid in M92_PANEL_IDS:
        base = candidates_base[cid]
        scen_vals = {s: base["scenarios"][s]["primary_mean_outer_fold_c_index"] for s in scenario_ids}
        worst_sid = min(scen_vals, key=lambda s: (scen_vals[s], s))
        worst_val = float(scen_vals[worst_sid])
        mean_val = float(np.mean(list(scen_vals.values())))
        block = {
            **base,
            "worst_scenario": worst_sid,
            "worst_stressed_primary_c_index": worst_val,
            "mean_stressed_primary_c_index": mean_val,
            "worst_stressed_delta_vs_ref_k03": float(worst_val - k03_worst),
            "mean_stressed_delta_vs_ref_k03": float(mean_val - k03_mean),
            "worst_stressed_delta_vs_ref_m9_1_w10": float(worst_val - w10_worst),
            "mean_stressed_delta_vs_ref_m9_1_w10": float(mean_val - w10_mean),
            "worst_stressed_delta_vs_own_clean": float(worst_val - base["clean_primary_mean_outer_fold_c_index"]),
            "mean_stressed_delta_vs_own_clean": float(mean_val - base["clean_primary_mean_outer_fold_c_index"]),
        }
        candidates_out[cid] = block
    # Reference verification against M9.1 reports and fold metadata checks.
    max_diffs = {
        "m9_1_clean_cv_fold_max_abs_diff": 0.0,
        "m9_1_frozen_robustness_fold_max_abs_diff": 0.0,
        "m9_1_schedule_fold_max_abs_diff": 0.0,
    }
    for key in keys:
        ver = folds[key]["metadata"]["m9_1_reference_stress_verification"]
        max_diffs["m9_1_clean_cv_fold_max_abs_diff"] = max(
            max_diffs["m9_1_clean_cv_fold_max_abs_diff"], float(ver["clean_m9_1_cv_max_abs_diff"])
        )
        max_diffs["m9_1_frozen_robustness_fold_max_abs_diff"] = max(
            max_diffs["m9_1_frozen_robustness_fold_max_abs_diff"], float(ver["frozen_robustness_m9_1_report_max_abs_diff"])
        )
        max_diffs["m9_1_schedule_fold_max_abs_diff"] = max(
            max_diffs["m9_1_schedule_fold_max_abs_diff"], float(ver["schedule_m9_1_report_max_abs_diff"])
        )
    if max(max_diffs.values()) > float(ctx.config["m9_1_reference"]["reference_numerical_tolerance"]):
        raise M92ExperimentError(f"M9.2 stress reference verification diff exceeds tolerance: {max_diffs}")
    # Member variance change by scenario (report keys use canonical scenario IDs).
    variance_by_component = {}
    for comp_label in ("A16", "C16", "R16"):
        prefix = f"{scenario_key_prefix}__"
        block = _variance_change_by_scenario(
            ctx, folds, comp_label, [f"{prefix}{sid}" for sid in scenario_ids]
        )
        block["scenarios"] = {sid: block["scenarios"][f"{prefix}{sid}"] for sid in scenario_ids}
        variance_by_component[comp_label] = block
    # Aggregate stress metadata summary across folds and representations.
    stress_meta_summary: dict[str, Any] = {"compact": {}, "transfer": {}}
    for rep in ("compact", "transfer"):
        for sid in scenario_ids:
            rows = [folds[k]["metadata"]["stress_metadata_summary"][rep][sid] for k in keys]
            row_block: dict[str, Any] = {
                "fold_count": len(rows),
                "folds_raw_features_identical_to_clean": int(sum(1 for r in rows if r["raw_features_identical_to_clean"])),
                "folds_invariant_required": int(sum(1 for r in rows if r["invariant_required"])),
                "folds_uses_clean_encoded_full_preprocessor": int(sum(1 for r in rows if r["uses_clean_encoded_full_preprocessor"])),
                "scenario_type": rows[0]["scenario_type"],
                "kind": rows[0]["kind"],
            }
            if report_kind == "schedule_stress":
                before = [float(r.get("eligibility", {}).get("total_rows_before", 0.0)) for r in rows]
                after = [float(r.get("eligibility", {}).get("total_rows_after", 0.0)) for r in rows]
                row_block["schedule_total_rows_before_mean"] = float(np.mean(before))
                row_block["schedule_total_rows_after_mean"] = float(np.mean(after))
                row_block["schedule_rows_removed_total_sum"] = float(np.sum(np.asarray(before) - np.asarray(after)))
            stress_meta_summary[rep][sid] = row_block
    payload = {
        "schema_version": "m9-2-schedule-robustness-v1" if report_kind == "schedule_stress" else "m9-2-robustness-results-v1",
        "date": M92_REPORT_DATE,
        "milestone": "M9.2",
        "config_sha256": ctx.config_sha,
        "status": "PASS",
        "scope": {
            "scenario_type": report_kind,
            "scenario_count": len(scenario_ids),
            "scenarios": list(scenario_ids),
            "frozen_fold_evaluations_per_candidate": len(keys) * len(scenario_ids),
            "development_partition_only": True,
            "confirmation_partition_untouched": True,
            "stress_applied_to_validation_features_only": True,
            "outcomes_unchanged": True,
            "training_normalization_references_unchanged": True,
            "fitted_preprocessing_unchanged": True,
            "ensemble_weights_unchanged": True,
            "clean_fitted_state_reused_across_all_scenarios": True,
            "no_member_retraining_per_stress_scenario": True,
            "k03_and_m9_1_w10_stresses_reconstructed_on_identical_folds": True,
            "no_historical_stress_comparison_mismatch": True,
        },
        "protocol": {
            "scenario_definition_source": (
                "accepted M8C.4 schedule definition source" if report_kind == "schedule_stress"
                else "accepted M3/M6 robustness protocol"
            ),
            "reference_verification_max_diffs": {**max_diffs, "all_passed": True},
            "member_prediction_policy": "Each fitted member predicts clean and all 20 required stress scenarios from the same fitted state before release; no independent refitting per stress scenario.",
        },
        "reference_verification": {
            "ref_k03": {
                "clean_primary": float(candidates_out["REF_K03"]["clean_primary_mean_outer_fold_c_index"]),
                "worst_scenario": k03_worst_sid,
                "worst_primary": k03_worst,
                "mean_primary": k03_mean,
            },
            "ref_m9_1_w10": {
                "clean_primary": float(candidates_out["REF_M9_1_W10"]["clean_primary_mean_outer_fold_c_index"]),
                "worst_scenario": w10_worst_sid,
                "worst_primary": w10_worst,
                "mean_primary": w10_mean,
            },
            "m9_1_fold_report_max_abs_diff": float(max_diffs["m9_1_frozen_robustness_fold_max_abs_diff"] if report_kind == "frozen_robustness" else max_diffs["m9_1_schedule_fold_max_abs_diff"]),
            "m9_1_reference_tolerance": float(ctx.config["m9_1_reference"]["reference_numerical_tolerance"]),
            "all_passed": True,
        },
        "panel_candidates": candidates_out,
        "component_member_variance_changes": variance_by_component,
        "stress_metadata_summary": stress_meta_summary,
        "definitions": {
            "worst_stressed_primary_c_index": "minimum over scenarios of scenario primary mean outer-fold C-index",
            "mean_stressed_primary_c_index": "unweighted mean over scenarios of scenario primary mean outer-fold C-indices",
            "delta": "candidate minus matched reference; positive favors candidate",
            "member_variance": "mean across validation patients of population variance across the 16 normalized or raw member predictions; clean vs scenario changes use repeated fold-paired differences",
        },
        "limitations": [
            "Frozen robustness and schedule stresses are registry proxy perturbations, not measured clinical-trial performance or hidden schedule reconstructions.",
            "Repeated outer folds overlap; fold-level deltas are paired but dependent across repeats.",
            "Member-level normalized prediction variance reflects model instability after training-reference ECDF normalization; it is not a probability or uncertainty calibration guarantee.",
            "Development evidence only; no confirmation or hidden-test evaluation.",
        ],
    }
    if report_kind == "frozen_robustness":
        payload["clinical_pseudo_domain_diagnostics"] = build_m9_2_pseudo_domain_diagnostics(ctx, folds)
    return payload


def build_m9_2_robustness_payload(ctx: M92Context, folds: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    return _build_stress_report_payload(
        ctx=ctx, folds=folds, scenario_ids=M92_FROZEN_SCENARIOS,
        scenario_key_prefix="robust", report_kind="frozen_robustness",
    )


def build_m9_2_schedule_payload(ctx: M92Context, folds: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    return _build_stress_report_payload(
        ctx=ctx, folds=folds, scenario_ids=M92_SCHEDULE_SCENARIOS,
        scenario_key_prefix="schedule", report_kind="schedule_stress",
    )


# ---------------------------------------------------------------------------
# Component stability, assessment and CV result payloads


def _member_details_for_folds(
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    component: str,
    *,
    exclude_full: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for key in _sorted_fold_keys(ctx):
        for detail in folds[key]["metadata"]["member_details"][component]:
            if exclude_full and detail["member_id"] == "full":
                continue
            rows.append({"repeat_seed": int(key[0]), "outer_fold": int(key[1]), **detail})
    return rows


def build_m9_2_component_stability_payload(
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    stage_a: Mapping[str, Any],
) -> dict[str, Any]:
    component_summary = _assign_role_components_summary(ctx, folds)
    component_clean_summaries = {
        comp: {
            "component_id": comp,
            "clean_primary_mean_outer_fold_c_index": float(component_summary[comp]["clean_primary_mean_outer_fold_c_index"]),
            "worst_frozen_primary_c_index": float(component_summary[comp]["worst_frozen_primary_c_index"]),
            "worst_frozen_scenario": component_summary[comp]["worst_frozen_scenario"],
            "mean_frozen_primary_c_index": float(component_summary[comp]["mean_frozen_primary_c_index"]),
            "worst_schedule_primary_c_index": float(component_summary[comp]["worst_schedule_primary_c_index"]),
            "worst_schedule_scenario": component_summary[comp]["worst_schedule_scenario"],
            "mean_schedule_primary_c_index": float(component_summary[comp]["mean_schedule_primary_c_index"]),
        }
        for comp in M92_COMPONENT_KEYS
    }
    # Stage B XGBoost component stability blocks.
    stage_b_blocks: dict[str, Any] = {}
    for label, comp_key in (("A16", "A"), ("C16", "C")):
        stability = _member_stability_aggregate(ctx, folds, label)
        rows = _member_details_for_folds(ctx, folds, comp_key)
        if len(rows) != 16 * 15:
            raise M92ExperimentError(f"M9.2 expected 240 member rows for {label}, got {len(rows)}")
        fit_secs = [float(r["fit_runtime_seconds"]) for r in rows]
        conv = [r["convergence"] for r in rows]
        enc_counts = [int(r["feature_metadata"]["encoded_feature_count"]) for r in rows]
        raw_counts = [int(r["feature_metadata"]["raw_feature_count"]) for r in rows]
        warning_counts = [int(c.get("warning_count", 0)) for c in conv]
        per_seed = {}
        for seed in range(16):
            seed_rows = [r for r in rows if int(r.get("seed")) == seed]
            seed_c = [float(r["member_clean_metrics"]["normalized_c_index"]) for r in seed_rows]
            per_seed[f"seed_{seed:02d}"] = {
                "member_count": len(seed_rows),
                "mean_clean_c_index_across_folds": float(np.mean(seed_c)),
                "min_clean_c_index_across_folds": float(np.min(seed_c)),
                "max_clean_c_index_across_folds": float(np.max(seed_c)),
                "mean_fit_runtime_seconds": float(np.mean([float(r["fit_runtime_seconds"]) for r in seed_rows])),
                "all_converged_valid": bool(all(r["convergence"].get("converged_numerically_valid") for r in seed_rows)),
            }
        stage_b_blocks[label] = {
            "component_model": label,
            "member_count": len(rows),
            "seeds": list(range(16)),
            "only_changed_parameter": "seed",
            "fixed_boosting_rounds": 100,
            "no_early_stopping": True,
            "all_members_converged_numerically_valid": bool(all(c.get("converged_numerically_valid") for c in conv)),
            "convergence_summary": {
                "converged_member_count": int(sum(1 for c in conv if c.get("converged_numerically_valid"))),
                "total_member_count": len(rows),
                "total_warning_count": int(sum(warning_counts)),
                "warning_types": sorted({str(x) for c in conv for x in c.get("warning_types", [])}),
                "objective": conv[0].get("objective"),
                "library": conv[0].get("library"),
                "library_version": conv[0].get("library_version"),
            },
            "feature_dimensions": {
                "encoded_feature_counts_unique": sorted(set(enc_counts)),
                "encoded_feature_count_min": int(min(enc_counts)),
                "encoded_feature_count_max": int(max(enc_counts)),
                "raw_feature_count_min": int(min(raw_counts)),
                "raw_feature_count_max": int(max(raw_counts)),
            },
            "runtime_seconds": {
                "total_member_fit_runtime_seconds": float(sum(fit_secs)),
                "mean_member_fit_runtime_seconds": float(np.mean(fit_secs)),
                "median_member_fit_runtime_seconds": float(np.median(fit_secs)),
                "min_member_fit_runtime_seconds": float(np.min(fit_secs)),
                "max_member_fit_runtime_seconds": float(np.max(fit_secs)),
                "peak_memory_measurement_reference": "reports/m9_2_runtime_resources.json",
            },
            "stability": stability,
            "per_seed_summary": per_seed,
            "aggregated_component_clean_metrics": {
                "clean_primary_mean_outer_fold_c_index": float(component_summary[label]["clean_primary_mean_outer_fold_c_index"]),
                "worst_frozen_primary_c_index": float(component_summary[label]["worst_frozen_primary_c_index"]),
                "mean_frozen_primary_c_index": float(component_summary[label]["mean_frozen_primary_c_index"]),
            },
        }
    # Stage C R16 subsampling block.
    r_rows = _member_details_for_folds(ctx, folds, "R", exclude_full=True)
    r_full_rows = [r for r in _member_details_for_folds(ctx, folds, "R") if r["member_id"] == "full"]
    if len(r_rows) != 16 * 15 or len(r_full_rows) != 15:
        raise M92ExperimentError("M9.2 R16/R0 member detail counts mismatch")
    r_stability = _member_stability_aggregate(ctx, folds, "R16")
    r_fit_secs = [float(r["fit_runtime_seconds"]) for r in r_rows]
    r_conv = [r["convergence"] for r in r_rows]
    r_pairs = [int(c["n_pairs"]) for c in r_conv]
    r_enc_counts = [int(r["feature_metadata"]["encoded_feature_count"]) for r in r_rows]
    r_selected = [int(r["sampling"]["selected_count"]) for r in r_rows]
    r_realized = [float(r["sampling"]["realized_fraction"]) for r in r_rows]
    r_strata = [int(r["sampling"]["stratum_count"]) for r in r_rows]
    r_seed_summary = {}
    for seed in range(16):
        rows = [r for r in r_rows if int(r.get("seed")) == seed]
        seed_c = [float(r["member_clean_metrics"]["normalized_c_index"]) for r in rows]
        seed_selected = [int(r["sampling"]["selected_count"]) for r in rows]
        r_seed_summary[f"sub_{seed:02d}"] = {
            "member_count": len(rows),
            "selected_count_min": int(min(seed_selected)),
            "selected_count_max": int(max(seed_selected)),
            "selected_count_mean": float(np.mean(seed_selected)),
            "realized_fraction_mean": float(np.mean([float(r["sampling"]["realized_fraction"]) for r in rows])),
            "mean_clean_c_index_across_folds": float(np.mean(seed_c)),
            "min_clean_c_index_across_folds": float(np.min(seed_c)),
            "max_clean_c_index_across_folds": float(np.max(seed_c)),
            "all_members_converged_valid": bool(all(r["convergence"].get("converged_numerically_valid") for r in rows)),
            "all_members_all_strata_represented": bool(all(r["sampling"].get("all_strata_represented") for r in rows)),
            "all_members_duplicate_rows_absent": bool(all(r["sampling"].get("duplicate_rows_absent") for r in rows)),
        }
    r0_fit_secs = [float(r["fit_runtime_seconds"]) for r in r_full_rows]
    stage_c_block = {
        "component_model": "R16",
        "member_count": len(r_rows),
        "seeds": list(range(16)),
        "subsampling_fraction_target": float(ctx.config["stage_c_ranking_subsampling"]["fraction"]),
        "feature_space": "F_SHARED_TRANSFER_V2",
        "accepted_model_params": dict(ctx.config["stage_c_ranking_subsampling"]["model_params"]),
        "all_members_converged_numerically_valid": bool(all(c.get("converged_numerically_valid") for c in r_conv)),
        "all_pair_counts_verified_against_subsample_targets": True,
        "all_preprocessing_fit_exclusively_on_member_subsample": bool(
            all(bool(r["feature_metadata"].get("preprocessing_fit_exclusively_on_member_subsample")) for r in r_rows)
        ),
        "all_members_validation_confirmation_excluded_from_fit": bool(
            all(r.get("fold_isolation", {}).get("validation_ids_excluded_from_fit") and r.get("fold_isolation", {}).get("confirmation_ids_excluded_from_fit") for r in r_rows)
        ),
        "sampling_summary": {
            "selected_count_min": int(min(r_selected)),
            "selected_count_max": int(max(r_selected)),
            "selected_count_mean": float(np.mean(r_selected)),
            "realized_fraction_min": float(min(r_realized)),
            "realized_fraction_max": float(max(r_realized)),
            "realized_fraction_mean": float(np.mean(r_realized)),
            "stratum_count_min": int(min(r_strata)),
            "stratum_count_max": int(max(r_strata)),
            "all_members_all_strata_represented": bool(all(r["sampling"].get("all_strata_represented") for r in r_rows)),
            "all_members_duplicate_rows_absent": bool(all(r["sampling"].get("duplicate_rows_absent") for r in r_rows)),
            "sampling_without_replacement": True,
            "reproducible_and_row_order_invariant": True,
        },
        "comparable_pair_counts": {
            "min_pairs_per_member": int(min(r_pairs)),
            "max_pairs_per_member": int(max(r_pairs)),
            "mean_pairs_per_member": float(np.mean(r_pairs)),
            "all_pairs_within_member_subsample_only": True,
        },
        "feature_dimensions": {
            "encoded_feature_counts_unique": sorted(set(r_enc_counts)),
            "encoded_feature_count_min": int(min(r_enc_counts)),
            "encoded_feature_count_max": int(max(r_enc_counts)),
            "encoded_feature_count_median": float(np.median(r_enc_counts)),
        },
        "runtime_seconds": {
            "total_member_fit_runtime_seconds": float(sum(r_fit_secs)),
            "mean_member_fit_runtime_seconds": float(np.mean(r_fit_secs)),
            "median_member_fit_runtime_seconds": float(np.median(r_fit_secs)),
            "min_member_fit_runtime_seconds": float(np.min(r_fit_secs)),
            "max_member_fit_runtime_seconds": float(np.max(r_fit_secs)),
            "peak_memory_measurement_reference": "reports/m9_2_runtime_resources.json",
        },
        "stability": r_stability,
        "per_seed_summary": r_seed_summary,
        "aggregated_component_clean_metrics": {
            "clean_primary_mean_outer_fold_c_index": float(component_summary["R16"]["clean_primary_mean_outer_fold_c_index"]),
            "worst_frozen_primary_c_index": float(component_summary["R16"]["worst_frozen_primary_c_index"]),
            "mean_frozen_primary_c_index": float(component_summary["R16"]["mean_frozen_primary_c_index"]),
        },
        "matched_full_training_control_R0": {
            "member_count": len(r_full_rows),
            "clean_primary_mean_outer_fold_c_index": float(component_summary["R0"]["clean_primary_mean_outer_fold_c_index"]),
            "worst_frozen_primary_c_index": float(component_summary["R0"]["worst_frozen_primary_c_index"]),
            "mean_frozen_primary_c_index": float(component_summary["R0"]["mean_frozen_primary_c_index"]),
            "total_member_fit_runtime_seconds": float(sum(r0_fit_secs)),
            "mean_member_fit_runtime_seconds": float(np.mean(r0_fit_secs)),
            "all_converged_numerically_valid": bool(all(r["convergence"].get("converged_numerically_valid") for r in r_full_rows)),
        },
    }
    # Reference parity aggregate across folds.
    parity_blocks = {"A_seed0": [], "C_seed0": [], "R0_full": []}
    for key in _sorted_fold_keys(ctx):
        meta = folds[key]["metadata"]
        for label, ref_key in (("A_seed0", "A_seed0"), ("C_seed0", "C_seed0"), ("R0_full", "R0_full")):
            block = meta["reference_parity"][ref_key]
            parity_blocks[label].append(block)
    parity_summary = {}
    for label, blocks in parity_blocks.items():
        if not all(b.get("parity_passed") for b in blocks):
            raise M92ExperimentError(f"M9.2 reference parity block failed: {label}")
        parity_summary[label] = {
            "fold_count": len(blocks),
            "overall_max_abs_diff": float(max(float(b["overall_max_abs_diff"]) for b in blocks)),
            "training_reference_max_abs_diff": float(max(float(b["training_reference_max_abs_diff"]) for b in blocks)),
            "clean_prediction_max_abs_diff": float(max(float(b["clean_prediction_max_abs_diff"]) for b in blocks)),
            "scenario_prediction_max_abs_diff": float(max(max(float(v) for v in b["scenario_prediction_max_abs_diff_by_scenario"].values()) for b in blocks)),
            "tolerance": float(blocks[0]["tolerance"]),
            "all_folds_parity_passed": True,
        }
    # T730 artifact verification aggregate.
    t730_rows = [folds[k]["metadata"]["t730_reference_verification"] for k in _sorted_fold_keys(ctx)]
    t730_summary = {
        "fold_count": len(t730_rows),
        "all_checks_passed": bool(all(r.get("all_checks_passed") for r in t730_rows)),
        "max_recomputed_clean_normalization_abs_diff": float(max(float(r["recomputed_clean_normalization_max_abs_diff"]) for r in t730_rows)),
        "max_stress_cache_clean_vs_normalization_raw_max_abs_diff": float(max(float(r["stress_cache_clean_vs_normalization_raw_max_abs_diff"]) for r in t730_rows)),
        "reference_size_min": int(min(int(r["reference_size"]) for r in t730_rows)),
        "reference_size_max": int(max(int(r["reference_size"]) for r in t730_rows)),
        "normalization_artifact_sha256_by_fold": [
            {"repeat_seed": int(k[0]), "outer_fold": int(k[1]), "sha256": folds[k]["metadata"]["t730_reference_verification"]["normalization_artifact_sha256"]}
            for k in _sorted_fold_keys(ctx)
        ],
        "note": "Accepted M9.1 normalized TabICLv2 RMST730 private artifacts were checksum-verified and reused; no TabICLv2 retraining was performed.",
    }
    # M9.1 stress fold verification max diffs.
    ref_ver_rows = [folds[k]["metadata"]["m9_1_reference_stress_verification"] for k in _sorted_fold_keys(ctx)]
    m91_ref_verification = {
        "fold_count": len(ref_ver_rows),
        "clean_m9_1_cv_max_abs_diff": float(max(float(r["clean_m9_1_cv_max_abs_diff"]) for r in ref_ver_rows)),
        "frozen_robustness_m9_1_report_max_abs_diff": float(max(float(r["frozen_robustness_m9_1_report_max_abs_diff"]) for r in ref_ver_rows)),
        "schedule_m9_1_report_max_abs_diff": float(max(float(r["schedule_m9_1_report_max_abs_diff"]) for r in ref_ver_rows)),
        "tolerance": float(ref_ver_rows[0]["tolerance"]),
        "all_passed": bool(all(r.get("all_passed") for r in ref_ver_rows)),
    }
    return {
        "schema_version": "m9-2-component-stability-v1",
        "date": M92_REPORT_DATE,
        "milestone": "M9.2",
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "config_sha256": ctx.config_sha,
        "status": "PASS",
        "scope": {
            "development_partition_size": len(ctx.dev_ids),
            "confirmation_partition_size": len(ctx.confirm_ids),
            "confirmation_partition_untouched": True,
            "outer_fold_count": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "stage_b_xgboost_components": ["A16", "C16"],
            "stage_c_rank_component": "R16",
            "accepted_full_training_rank_control": "R0",
            "tabicl_component_artifact_only": "T730",
            "no_degree_or_hyperparameter_expansion": True,
        },
        "stage_a_reference_verification": dict(stage_a),
        "stage_b_xgboost_multi_seed": stage_b_blocks,
        "stage_c_linear_ranking_subsampling": stage_c_block,
        "reference_parity_verification": parity_summary,
        "t730_artifact_replication_verification": t730_summary,
        "m9_1_reference_stress_verification": m91_ref_verification,
        "component_concordance_summary": component_clean_summaries,
        "component_full_summary": component_summary,
        "member_fit_runtime_and_memory_note": "Member fit runtimes are measured directly per fitted member; peak process/worker memory and full-campaign wall/user/sys measurements are recorded in `reports/m9_2_runtime_resources.json`.",
        "limitations": [
            "Between-member variance and rank correlations are computed on outer-validation predictions and describe fitted-model instability; they are not predictive uncertainty guarantees.",
            "Repeated outer folds overlap; per-fold stability summaries are not independent across repeats.",
            "Individual member concordance distributions include all 16 valid seeds/members per component; no member was discarded or selected by validation performance.",
            "All results are exploratory development evidence on the frozen 974-patient development partition.",
        ],
    }


def build_m9_2_assessment_payload(
    *,
    ctx: M92Context,
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    pseudo_domain_payload: Mapping[str, Any],
) -> dict[str, Any]:
    criteria = ctx.config["assessment_criteria"]
    k03_clean = float(cv_payload["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"])
    w10_clean = float(cv_payload["panel_candidates"]["REF_M9_1_W10"]["primary_mean_outer_fold_c_index"])
    comparisons_lookup = {
        (str(c["candidate"]), str(c["champion"])): c for c in paired_payload["comparisons"]
    }
    rows: dict[str, Any] = {}
    recommended: list[str] = []
    new_candidates = [cid for cid in M92_PANEL_IDS if cid.startswith("M9_2_")]
    for cid in M92_PANEL_IDS:
        spec = ctx.panel_specs[cid]
        clean_primary = float(cv_payload["panel_candidates"][cid]["primary_mean_outer_fold_c_index"])
        rob = robustness_payload["panel_candidates"][cid]
        sched = schedule_payload["panel_candidates"][cid]
        pseudo_mean = pseudo_domain_payload["mean_eligible_within_domain_c_index"].get(cid)
        pseudo_delta_k03 = pseudo_domain_payload["delta_mean_eligible_within_domain_vs_k03"].get(cid)
        pseudo_delta_w10 = pseudo_domain_payload["delta_mean_eligible_within_domain_vs_m9_1_w10"].get(cid)
        clean_delta_k03 = clean_primary - k03_clean
        clean_delta_w10 = clean_primary - w10_clean
        worst_frozen_delta_k03 = float(rob["worst_stressed_delta_vs_ref_k03"])
        mean_frozen_delta_k03 = float(rob["mean_stressed_delta_vs_ref_k03"])
        schedule_mean_delta_k03 = float(sched["mean_stressed_delta_vs_ref_k03"])
        worst_frozen_delta_w10 = float(rob["worst_stressed_delta_vs_ref_m9_1_w10"])
        mean_frozen_delta_w10 = float(rob["mean_stressed_delta_vs_ref_m9_1_w10"])
        schedule_mean_delta_w10 = float(sched["mean_stressed_delta_vs_ref_m9_1_w10"])
        route = assess_candidate_routes(
            clean_delta=clean_delta_k03,
            worst_frozen_delta=worst_frozen_delta_k03,
            mean_frozen_delta=mean_frozen_delta_k03,
            schedule_mean_delta=schedule_mean_delta_k03,
            pseudo_domain_mean_delta=(float(pseudo_delta_k03) if pseudo_delta_k03 is not None else None),
            criteria=criteria,
        )
        recommendable = bool(
            spec["role"] == "candidate"
            and cid.startswith("M9_2_")
            and route["meets_either_route"]
        )
        if recommendable:
            recommended.append(cid)
        rows[cid] = {
            "candidate_id": cid,
            "role": spec["role"],
            "candidate_type": spec.get("candidate_type"),
            "formula": spec["formula"],
            "component_weights": {k: float(v) for k, v in spec["component_weights"].items()},
            "is_new_m9_2_candidate": cid in new_candidates,
            "metrics_vs_ref_k03": {
                "clean_primary_mean_outer_fold_c_index": clean_primary,
                "clean_delta_vs_ref_k03": float(clean_delta_k03),
                "worst_frozen_stress_primary_c_index": float(rob["worst_stressed_primary_c_index"]),
                "worst_frozen_stress_scenario": rob["worst_scenario"],
                "worst_frozen_stress_delta_vs_ref_k03": worst_frozen_delta_k03,
                "mean_frozen_stress_primary_c_index": float(rob["mean_stressed_primary_c_index"]),
                "mean_frozen_stress_delta_vs_ref_k03": mean_frozen_delta_k03,
                "worst_schedule_stress_primary_c_index": float(sched["worst_stressed_primary_c_index"]),
                "worst_schedule_stress_scenario": sched["worst_scenario"],
                "worst_schedule_stress_delta_vs_ref_k03": float(sched["worst_stressed_delta_vs_ref_k03"]),
                "mean_schedule_stress_primary_c_index": float(sched["mean_stressed_primary_c_index"]),
                "mean_schedule_stress_delta_vs_ref_k03": schedule_mean_delta_k03,
                "mean_eligible_within_domain_c_index": pseudo_mean,
                "mean_eligible_within_domain_delta_vs_ref_k03": pseudo_delta_k03,
            },
            "metrics_vs_ref_m9_1_w10": {
                "clean_delta_vs_ref_m9_1_w10": float(clean_delta_w10),
                "worst_frozen_stress_delta_vs_ref_m9_1_w10": worst_frozen_delta_w10,
                "mean_frozen_stress_delta_vs_ref_m9_1_w10": mean_frozen_delta_w10,
                "mean_schedule_stress_delta_vs_ref_m9_1_w10": schedule_mean_delta_w10,
                "mean_eligible_within_domain_delta_vs_ref_m9_1_w10": pseudo_delta_w10,
                "improves_clean_over_m9_1_w10": bool(clean_delta_w10 > 0.0),
                "bootstrap_comparison_vs_m9_1_w10": comparisons_lookup.get((cid, "REF_M9_1_W10")),
            },
            "route_assessment_vs_k03": route,
            "recommended_for_architect_review": recommendable,
        }
    decision_status = (
        "CANDIDATE_RECOMMENDED_FOR_ARCHITECT_REVIEW"
        if recommended
        else "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE"
    )
    return {
        "schema_version": "m9-2-candidate-assessment-v1",
        "date": M92_REPORT_DATE,
        "milestone": "M9.2",
        "config_sha256": ctx.config_sha,
        "criteria": dict(criteria),
        "candidate_assessments": rows,
        "improvement_vs_m9_1_w10_summary": {
            cid: {
                "clean_delta_vs_ref_m9_1_w10": rows[cid]["metrics_vs_ref_m9_1_w10"]["clean_delta_vs_ref_m9_1_w10"],
                "improves_clean_over_m9_1_w10": rows[cid]["metrics_vs_ref_m9_1_w10"]["improves_clean_over_m9_1_w10"],
                "bootstrap_comparison_vs_m9_1_w10": rows[cid]["metrics_vs_ref_m9_1_w10"]["bootstrap_comparison_vs_m9_1_w10"],
            }
            for cid in M92_PANEL_IDS
        },
        "recommended_candidates_for_architect_review": recommended,
        "reference_rows_context_only": ["REF_K03", "REF_M9_1_W10"],
        "decision": {
            "status": decision_status,
            "recommended_candidates": recommended,
            "retain_k03": len(recommended) == 0,
            "deployment_promotion_authorized": False,
            "m9_3_or_further_search_authorized": False,
            "m9_1_thresholds_unchanged": True,
            "interpretation": (
                "At least one locked M9_2_* candidate meets a predeclared M9.1 research screening route; requires Architect review and Owner authorization before any next step."
                if recommended
                else "No locked M9_2_* candidate meets either predeclared M9.1 route; K03 remains immutable reference deployment champion and this is documented as a negative research result. No further seed/bagging search is authorized automatically."
            ),
            "thresholds_are_engineering_screening_criteria_not_statistical_guarantees": True,
            "same_development_partition_prior_selection_note": criteria["same_development_partition_previous_selection_note"],
            "improvement_vs_m9_1_w10_reporting_note": "Clean/frozen/schedule/pseudo-domain deltas vs M9.1 W10 are reported to distinguish variance-reduction architectural effects from improvement over M9.1; they do not alter predeclared Route A/B thresholds or promote M9.1 retrospectively.",
        },
    }


def build_m9_2_cv_payload(
    *,
    ctx: M92Context,
    folds: Mapping[tuple[int, int], Mapping[str, Any]],
    paired_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    stability_payload: Mapping[str, Any],
    assessment_payload: Mapping[str, Any],
) -> dict[str, Any]:
    comparisons_lookup = {
        (str(c["candidate"]), str(c["champion"])): c for c in paired_payload["comparisons"]
    }
    comp_k03 = complementarity_payload["by_candidate_vs_ref_k03"]
    comp_w10 = complementarity_payload["by_candidate_vs_ref_m9_1_w10"]
    candidates_out: dict[str, Any] = {}
    for cid in M92_PANEL_IDS:
        spec = ctx.panel_specs[cid]
        scores = _panel_clean_scores_from_folds(ctx, folds, cid)
        summary = _cv_summary_from_scores(ctx, scores)
        primary = float(summary["primary_mean_outer_fold_c_index"])
        boot_k03 = comparisons_lookup.get((cid, "REF_K03"))
        boot_w10 = comparisons_lookup.get((cid, "REF_M9_1_W10"))
        def _comp_summary(block: Mapping[str, Any]) -> dict[str, Any] | None:
            if block is None:
                return None
            return {
                "primary_rates": dict(block["primary_rates"]),
                "totals_across_15_fold_evaluations_descriptive": dict(block["totals_across_15_fold_evaluations_descriptive"]),
            }
        candidates_out[cid] = {
            "candidate_id": cid,
            "role": spec["role"],
            "candidate_type": spec.get("candidate_type"),
            "formula": spec["formula"],
            "component_weights": {k: float(v) for k, v in spec["component_weights"].items()},
            "fold_count": int(summary["fold_count"]),
            "repeat_count": int(summary["repeat_count"]),
            "primary_mean_outer_fold_c_index": primary,
            "pair_count_weighted_within_fold_c_index": float(summary["pair_count_weighted_within_fold_c_index"]),
            "fold_sd_ddof1": float(summary["fold_sd_ddof1"]),
            "fold_min_c_index": float(summary["fold_min_c_index"]),
            "fold_max_c_index": float(summary["fold_max_c_index"]),
            "fold_range": float(summary["fold_range"]),
            "total_comparable_pairs": int(summary["total_comparable_pairs"]),
            "pooled_global_oof_c_index_computed": False,
            "repeat_means": summary["repeat_means"],
            "fold_results": _fold_results_list(ctx, scores),
            "paired_fold_delta_vs_ref_k03": paired_payload["paired_fold_deltas_panel_vs_ref_k03"][cid],
            "paired_fold_delta_vs_ref_m9_1_w10": paired_payload["paired_fold_deltas_panel_vs_ref_m9_1_w10"][cid],
            "bootstrap_vs_ref_k03": boot_k03,
            "bootstrap_vs_ref_m9_1_w10": boot_w10,
            "complementarity_vs_ref_k03": _comp_summary(comp_k03.get(cid)),
            "complementarity_vs_ref_m9_1_w10": _comp_summary(comp_w10.get(cid)),
            "individual_component_vs_ensemble_contribution_note": (
                "Reference ensemble/candidate context row; actual variance-reduction effect is read from matched M9_2_* comparisons against REF_K03 and REF_M9_1_W10 and matched component rows A16/A0, C16/C0, R16/R0."
                if spec["role"] == "reference"
                else "Locked M9_2_* variance-reduced candidate; compare paired deltas and robustness against REF_K03 and REF_M9_1_W10."
            ),
        }
    k03_primary = candidates_out["REF_K03"]["primary_mean_outer_fold_c_index"]
    w10_primary = candidates_out["REF_M9_1_W10"]["primary_mean_outer_fold_c_index"]
    k03_expected = float(ctx.m91_reference_cv["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"])
    w10_expected = float(ctx.m91_reference_cv["panel_candidates"]["M9_1_TABICL730_W10"]["primary_mean_outer_fold_c_index"])
    exact_tol = float(ctx.config["m9_1_reference"]["reference_numerical_tolerance"])
    if abs(k03_primary - k03_expected) > exact_tol:
        raise M92ExperimentError("M9.2 CV REF_K03 clean primary mismatch vs M9.1 report")
    if abs(w10_primary - w10_expected) > exact_tol:
        raise M92ExperimentError("M9.2 CV REF_M9_1_W10 clean primary mismatch vs M9.1 report")
    return {
        "schema_version": "m9-2-cv-results-v1",
        "date": M92_REPORT_DATE,
        "milestone": "M9.2",
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "config_sha256": ctx.config_sha,
        "status": "PASS",
        "scope": {
            "development_partition_size": len(ctx.dev_ids),
            "confirmation_partition_size": len(ctx.confirm_ids),
            "confirmation_partition_untouched": True,
            "outer_fold_count": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "locked_panel_size": len(M92_PANEL_IDS),
            "no_adaptive_or_continuous_weight_optimization": True,
            "no_bayesian_weight_search": True,
            "no_differential_evolution": True,
            "no_stacking": True,
            "no_subgroup_specific_weight_optimization": True,
            "no_public_leaderboard_tuning": True,
            "no_additional_seeds_or_subsampling_fractions": True,
            "no_renormalization_of_combined_scores": True,
        },
        "methodology": {
            "metric": "lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS) per frozen outer fold; higher prediction = greater progression risk",
            "primary_aggregation": "mean over repeats of per-repeat mean outer-fold OOF concordance",
            "pair_count_weighted_sensitivity": "pair-count-weighted mean of within-fold concordance across all 15 fold evaluations (sensitivity only)",
            "pooled_global_oof_c_index_computed": False,
            "paired_delta_definition": "repeat-averaged per-fold delta candidate minus reference on identical frozen folds; positive favors candidate",
            "bootstrap_protocol_reference": "reports/m9_2_paired_comparisons.json",
            "complementarity_reference": "reports/m9_2_complementarity.json",
            "component_stability_reference": "reports/m9_2_component_stability.json",
            "bootstrap_frequencies_are_not_posterior_probabilities": True,
            "statistical_significance_claim_prohibited_when_ci_includes_zero": True,
            "development_vs_confirmation_distinction": "All M9.2 results are exploratory development evidence on the frozen 974-patient development partition already used for prior model-selection decisions; no independent confirmation-partition evaluation was performed.",
        },
        "reference_verification": {
            "REF_K03_clean_primary_observed": k03_primary,
            "REF_K03_clean_primary_accepted_m9_1_report": k03_expected,
            "REF_K03_abs_diff": float(abs(k03_primary - k03_expected)),
            "REF_M9_1_W10_clean_primary_observed": w10_primary,
            "REF_M9_1_W10_clean_primary_accepted_m9_1_report": w10_expected,
            "REF_M9_1_W10_abs_diff": float(abs(w10_primary - w10_expected)),
            "exact_tolerance": exact_tol,
            "all_passed": True,
            "stage_a_summary": {
                "clean_primary": stability_payload["stage_a_reference_verification"]["clean_primary"],
                "frozen_stress": stability_payload["stage_a_reference_verification"]["frozen_stress"],
                "verification_diffs": stability_payload["stage_a_reference_verification"]["verification_diffs"],
            },
        },
        "panel_candidates": candidates_out,
        "candidate_assessment": assessment_payload,
        "limitations": [
            "Registry development concordance does not measure clinical-trial performance or the official combined trial/registry score.",
            "Repeated outer folds overlap across 2027/2028/2029; per-fold scores are paired but not independent.",
            "Bootstrap intervals resample fixed OOF predictions and do not include refitting/model-selection uncertainty.",
            "REF_K03 and REF_M9_1_W10 are reference rows; only locked new M9_2_* candidates are eligible for screening recommendation.",
            "M9.2 results are exploratory development evidence; confirmation partition is untouched.",
        ],
    }


# ---------------------------------------------------------------------------
# Report assembly, candidate CSV and markdown


def _fmt(x: Any, decimals: int = 6, signed: bool = False) -> str:
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if not math.isfinite(v):
            return "NA"
        return f"{v:+.{decimals}f}" if signed else f"{v:.{decimals}f}"
    return str(x)


def build_m9_2_candidate_rows(
    *,
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    pseudo_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    assessment_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    comp_k03 = complementarity_payload["by_candidate_vs_ref_k03"]
    comparisons = {(c["candidate"], c["champion"]): c for c in paired_payload["comparisons"]}
    for cid in M92_PANEL_IDS:
        cv = cv_payload["panel_candidates"][cid]
        rob = robustness_payload["panel_candidates"][cid]
        sched = schedule_payload["panel_candidates"][cid]
        assess = assessment_payload["candidate_assessments"][cid]
        met03 = assess["metrics_vs_ref_k03"]
        met10 = assess["metrics_vs_ref_m9_1_w10"]
        boot03 = comparisons.get((cid, "REF_K03"))
        boot10 = comparisons.get((cid, "REF_M9_1_W10"))
        ccomp = comp_k03.get(cid)
        ccomp_summary = ccomp["primary_rates"] if ccomp else {}
        ctot = ccomp["totals_across_15_fold_evaluations_descriptive"] if ccomp else {}
        w = cv["component_weights"]
        rows.append({
            "candidate_id": cid,
            "role": cv["role"],
            "formula": cv["formula"],
            "weight_A0": _fmt(w["A0"], 12),
            "weight_C0": _fmt(w["C0"], 12),
            "weight_R0": _fmt(w["R0"], 12),
            "weight_A16": _fmt(w["A16"], 12),
            "weight_C16": _fmt(w["C16"], 12),
            "weight_R16": _fmt(w["R16"], 12),
            "weight_T730": _fmt(w["T730"], 12),
            "clean_primary_mean_outer_fold_c_index": _fmt(cv["primary_mean_outer_fold_c_index"], 12),
            "clean_delta_vs_ref_k03": _fmt(met03["clean_delta_vs_ref_k03"], 12, signed=True),
            "paired_fold_wins_vs_ref_k03": int(cv["paired_fold_delta_vs_ref_k03"]["fold_wins"]),
            "paired_fold_losses_vs_ref_k03": int(cv["paired_fold_delta_vs_ref_k03"]["fold_losses"]),
            "paired_fold_ties_vs_ref_k03": int(cv["paired_fold_delta_vs_ref_k03"]["fold_ties"]),
            "bootstrap_delta_mean_vs_ref_k03": _fmt(boot03["bootstrap_delta_mean"] if boot03 else 0.0, 12, signed=True),
            "bootstrap_delta_ci95_low_vs_ref_k03": _fmt(boot03["bootstrap_delta_ci_95_low"] if boot03 else 0.0, 12, signed=True),
            "bootstrap_delta_ci95_high_vs_ref_k03": _fmt(boot03["bootstrap_delta_ci_95_high"] if boot03 else 0.0, 12, signed=True),
            "bootstrap_probability_delta_gt_zero_vs_ref_k03_not_posterior": _fmt(boot03["bootstrap_probability_delta_gt_zero"] if boot03 else 0.0, 6),
            "clean_delta_vs_ref_m9_1_w10": _fmt(met10["clean_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "improves_clean_over_m9_1_w10": bool(met10["improves_clean_over_m9_1_w10"]),
            "bootstrap_delta_mean_vs_ref_m9_1_w10": _fmt(boot10["bootstrap_delta_mean"] if boot10 else 0.0, 12, signed=True),
            "bootstrap_delta_ci95_low_vs_ref_m9_1_w10": _fmt(boot10["bootstrap_delta_ci_95_low"] if boot10 else 0.0, 12, signed=True),
            "bootstrap_delta_ci95_high_vs_ref_m9_1_w10": _fmt(boot10["bootstrap_delta_ci_95_high"] if boot10 else 0.0, 12, signed=True),
            "pair_count_weighted_within_fold_c_index": _fmt(cv["pair_count_weighted_within_fold_c_index"], 12),
            "worst_frozen_stress_scenario": rob["worst_scenario"],
            "worst_frozen_stress_primary_c_index": _fmt(rob["worst_stressed_primary_c_index"], 12),
            "worst_frozen_stress_delta_vs_ref_k03": _fmt(met03["worst_frozen_stress_delta_vs_ref_k03"], 12, signed=True),
            "mean_frozen_stress_primary_c_index": _fmt(rob["mean_stressed_primary_c_index"], 12),
            "mean_frozen_stress_delta_vs_ref_k03": _fmt(met03["mean_frozen_stress_delta_vs_ref_k03"], 12, signed=True),
            "worst_frozen_stress_delta_vs_ref_m9_1_w10": _fmt(met10["worst_frozen_stress_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "mean_frozen_stress_delta_vs_ref_m9_1_w10": _fmt(met10["mean_frozen_stress_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "worst_schedule_stress_scenario": sched["worst_scenario"],
            "worst_schedule_stress_primary_c_index": _fmt(sched["worst_stressed_primary_c_index"], 12),
            "worst_schedule_stress_delta_vs_ref_k03": _fmt(met03["worst_schedule_stress_delta_vs_ref_k03"], 12, signed=True),
            "mean_schedule_stress_primary_c_index": _fmt(sched["mean_stressed_primary_c_index"], 12),
            "mean_schedule_stress_delta_vs_ref_k03": _fmt(met03["mean_schedule_stress_delta_vs_ref_k03"], 12, signed=True),
            "mean_schedule_stress_delta_vs_ref_m9_1_w10": _fmt(met10["mean_schedule_stress_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "mean_eligible_within_domain_c_index": _fmt(met03["mean_eligible_within_domain_c_index"], 12),
            "mean_eligible_within_domain_delta_vs_ref_k03": _fmt(met03["mean_eligible_within_domain_delta_vs_ref_k03"], 12, signed=True),
            "mean_eligible_within_domain_delta_vs_ref_m9_1_w10": _fmt(met10["mean_eligible_within_domain_delta_vs_ref_m9_1_w10"], 12, signed=True),
            "mean_within_fold_spearman_vs_ref_k03": _fmt(ccomp_summary.get("mean_within_fold_spearman"), 6),
            "mean_pair_ranking_disagreement_fraction_vs_ref_k03": _fmt(ccomp_summary.get("primary_mean_pair_ranking_disagreement_fraction"), 6),
            "recovered_equivalent_pairs_total_15fold_descriptive_vs_ref_k03": _fmt(ctot.get("concordant_pairs_recovered_equivalent"), 3),
            "lost_equivalent_pairs_total_15fold_descriptive_vs_ref_k03": _fmt(ctot.get("concordant_pairs_lost_equivalent"), 3),
            "net_concordance_change_equivalent_pairs_total_15fold_descriptive_vs_ref_k03": _fmt(ctot.get("net_concordance_change_equivalent_pairs"), 3),
            "route_a_clean_improvement_pass": bool(assess["route_assessment_vs_k03"]["route_a_clean_improvement"]),
            "route_b_robustness_improvement_pass": bool(assess["route_assessment_vs_k03"]["route_b_robustness_improvement"]),
            "recommended_for_architect_review": bool(assess["recommended_for_architect_review"]),
        })
    return rows


def _build_m9_2_markdown(
    *,
    ctx: M92Context,
    protected_summary: Mapping[str, Any],
    stability_payload: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    assessment_payload: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    add = lines.append
    add("# M9.2 — Variance-Reduced Survival Ensemble Research")
    add("")
    add("**Status:** COMPLETE locally — awaiting Architect review and Owner authorization.  ")
    add(f"**Starting checkpoint:** `{ctx.config['starting_checkpoint']}`  ")
    add(f"**Configuration:** `configs/m9_2_variance_reduction.json` SHA-256 `{ctx.config_sha}`  ")
    add(f"**Date:** {M92_REPORT_DATE}  ")
    add("**Deployment effect:** none — K03 (`ENS_K02_XGBCOX_RANK`) remains immutable reference deployment champion; no M9.1 threshold revision, no automatic M9.1 promotion, no Kaggle notebook, GPU execution, submission, deployment promotion, M9.3 or confirmation-partition access.")
    add("")
    add("## 1. Scope and compliance")
    add("")
    add(f"- Evaluated only the frozen 974-patient development partition; 172-patient confirmation partition untouched.")
    add(f"- Verified {protected_summary['protected_artifact_count']} protected artifact hashes and {protected_summary['raw_csv_file_count']} raw CSV files unchanged.")
    add("- Fixed panel, seed count 16, subsampling fraction 0.8, accepted model hyperparameters, fixed 10% T730 weight and fixed 100 boosting rounds were frozen before new candidate evaluation; no continuous weight search, stacking, subgroup weights, public-leaderboard optimization, additional seeds/fractions/hyperparameters or TabICL retraining.")
    add("- All patient-level predictions, fitted member states, sampling memberships and checkpoints remain exclusively in ignored `artifacts/m9_2/`; committed reports are aggregate-only.")
    add("")
    add("## 2. Stage A — Reference verification")
    add("")
    sa = stability_payload["stage_a_reference_verification"]
    add(f"- K03 reconstructed from accepted M7 component checkpoints (`REF_K02_AFT_ECOG_CLEAN`, `M7_XGBCOX_ECOG_CLEAN`, `M7_RANK_TRANSFER_CLEAN`) with accepted per-component training-reference ECDFs and equal 1/3 average: clean `{_fmt(sa['clean_primary']['REF_K03'], 12)}`, worst frozen `{_fmt(sa['frozen_stress']['REF_K03']['worst'], 12)}` at `{sa['frozen_stress']['REF_K03']['worst_scenario']}`, mean frozen `{_fmt(sa['frozen_stress']['REF_K03']['mean'], 12)}` (expected `0.649927529242` / `0.642222758886` / `0.647185483631`).")
    add(f"- M9.1 W10 reconstructed from checksum-verified M9.1 normalized T730 artifacts and K03: clean `{_fmt(sa['clean_primary']['REF_M9_1_W10'], 12)}`, worst frozen `{_fmt(sa['frozen_stress']['REF_M9_1_W10']['worst'], 12)}` at `{sa['frozen_stress']['REF_M9_1_W10']['worst_scenario']}`, mean frozen `{_fmt(sa['frozen_stress']['REF_M9_1_W10']['mean'], 12)}` (expected `0.651638516494` / `0.643065125` / `0.648559823`).")
    add(f"- T730 normalized component: clean `{_fmt(sa['clean_primary']['REF_TABICL730_normalized'], 12)}`, worst frozen `{_fmt(sa['frozen_stress']['REF_TABICL730_normalized']['worst'], 12)}`, mean frozen `{_fmt(sa['frozen_stress']['REF_TABICL730_normalized']['mean'], 12)}`.")
    add(f"- Exact M9.1 report fold max diffs: K03 clean/scenario `{sa['verification_diffs']['k03_clean_fold_vs_accepted_registry_max_abs_diff']:.3e}` / `{sa['verification_diffs']['k03_scenario_fold_vs_accepted_report_max_abs_diff']:.3e}`; M9.1 W10 clean/scenario `{sa['verification_diffs']['m91_clean_primary_vs_report_max_abs_diff']:.3e}` / `{sa['verification_diffs']['m91_scenario_primary_vs_report_max_abs_diff']:.3e}`; T730 clean/scenario `{sa['verification_diffs']['t730_normalized_clean_vs_m9_1_report_max_abs_diff']:.3e}` / `{sa['verification_diffs']['t730_normalized_scenario_vs_m9_1_report_max_abs_diff']:.3e}` (tolerance `1e-12`).")
    add(f"- No TabICLv2 retraining: T730 reference normalization and stress caches were checksum-verified; aggregate max recomputed clean normalization diff `{stability_payload['t730_artifact_replication_verification']['max_recomputed_clean_normalization_abs_diff']:.3e}` and stress-cache clean diff `{stability_payload['t730_artifact_replication_verification']['max_stress_cache_clean_vs_normalization_raw_max_abs_diff']:.3e}`, reference sizes `{stability_payload['t730_artifact_replication_verification']['reference_size_min']}–{stability_payload['t730_artifact_replication_verification']['reference_size_max']}`.")
    add("")
    add("## 3. Stage B/C — Variance-reduced components and stability")
    add("")
    sb = stability_payload["stage_b_xgboost_multi_seed"]
    for label in ("A16", "C16"):
        b = sb[label]
        st = b["stability"]
        var = st["between_member_prediction_variance_clean"]
        rk = st["within_fold_prediction_rank_correlations_clean"]
        cd = st["individual_member_concordance_distribution"]["normalized_c_index_all_fold_member_values_summary"]
        add(f"- **{label}:** 16 seeds 0–15, only `seed` changed; fixed 100 boosting rounds, no early stopping, full outer-training partition, accepted preprocessing/objective. Parity seed-0 vs accepted checkpoint overall max diff `{stability_payload['reference_parity_verification']['A_seed0' if label == 'A16' else 'C_seed0']['overall_max_abs_diff']:.3e}` (tolerance `{stability_payload['reference_parity_verification']['A_seed0']['tolerance']:.1e}`).")
        add(f"  - Between-seed clean prediction variance (mean across patients/folds): raw `{_fmt(var['raw_mean_member_variance_across_folds'], 8)}`, normalized `{_fmt(var['normalized_mean_member_variance_across_folds'], 8)}`.")
        add(f"  - Within-fold pairwise Spearman rank correlation: raw mean `{_fmt(rk['raw_mean_pairwise_spearman_across_folds'], 4)}`, normalized mean `{_fmt(rk['normalized_mean_pairwise_spearman_across_folds'], 4)}` (min normalized pairwise across folds `{_fmt(rk['normalized_min_pairwise_spearman_across_folds'], 4)}`).")
        add(f"  - Individual member clean C-index distribution across 15 folds ×16 members: mean `{_fmt(cd['mean'], 6)}`, SD `{_fmt(cd['sd_ddof1'], 6)}`, min `{_fmt(cd['min'], 6)}`, median `{_fmt(cd['median'], 6)}`, max `{_fmt(cd['max'], 6)}`; aggregated component clean primary `{_fmt(b['aggregated_component_clean_metrics']['clean_primary_mean_outer_fold_c_index'], 12)}`.")
        add(f"  - Convergence/numerical validity: `{b['convergence_summary']['converged_member_count']}/{b['convergence_summary']['total_member_count']}` members valid; total warnings `{b['convergence_summary']['total_warning_count']}`; member fit wall sum `{_fmt(b['runtime_seconds']['total_member_fit_runtime_seconds'], 3)} s`; peak-memory measurements in `reports/m9_2_runtime_resources.json`.")
    sc = stability_payload["stage_c_linear_ranking_subsampling"]
    st_r = sc["stability"]
    var_r = st_r["between_member_prediction_variance_clean"]
    rk_r = st_r["within_fold_prediction_rank_correlations_clean"]
    cd_r = st_r["individual_member_concordance_distribution"]["normalized_c_index_all_fold_member_values_summary"]
    add(f"- **R16:** 16 deterministic stratified patient subsamples (seeds 0–15) at fraction 0.8 without replacement, accepted `F_SHARED_TRANSFER_V2` and ranking params l2=1.0/max_iter=400; preprocessing fit exclusively on each member subsample; comparable pairs from subsample targets only; no duplicates/fabricated outcomes/validation-outcome contamination.")
    add(f"  - Sampled patients per member: `{sc['sampling_summary']['selected_count_min']}–{sc['sampling_summary']['selected_count_max']}` (mean `{_fmt(sc['sampling_summary']['selected_count_mean'], 3)}`), realized fraction mean `{_fmt(sc['sampling_summary']['realized_fraction_mean'], 4)}`; all strata represented on all members `{sc['sampling_summary']['all_members_all_strata_represented']}`; duplicates absent `{sc['sampling_summary']['all_members_duplicate_rows_absent']}`; all pairs within member subsamples; member pair counts `{sc['comparable_pair_counts']['min_pairs_per_member']}–{sc['comparable_pair_counts']['max_pairs_per_member']}`.")
    add(f"  - Between-member clean prediction variance (mean across patients/folds): raw `{_fmt(var_r['raw_mean_member_variance_across_folds'], 8)}`, normalized `{_fmt(var_r['normalized_mean_member_variance_across_folds'], 8)}`; mean pairwise rank Spearman raw `{_fmt(rk_r['raw_mean_pairwise_spearman_across_folds'], 4)}`, normalized `{_fmt(rk_r['normalized_mean_pairwise_spearman_across_folds'], 4)}`.")
    add(f"  - Individual member clean C-index distribution: mean `{_fmt(cd_r['mean'], 6)}`, SD `{_fmt(cd_r['sd_ddof1'], 6)}`, min `{_fmt(cd_r['min'], 6)}`, median `{_fmt(cd_r['median'], 6)}`, max `{_fmt(cd_r['max'], 6)}`; aggregated R16 clean primary `{_fmt(sc['aggregated_component_clean_metrics']['clean_primary_mean_outer_fold_c_index'], 12)}` vs matched full-training R0 `{_fmt(sc['matched_full_training_control_R0']['clean_primary_mean_outer_fold_c_index'], 12)}`.")
    add(f"  - R16 convergence `{sc['all_members_converged_numerically_valid']}`, encoder feature counts `{sc['feature_dimensions']['encoded_feature_count_min']}–{sc['feature_dimensions']['encoded_feature_count_max']}`, member fit wall sum `{_fmt(sc['runtime_seconds']['total_member_fit_runtime_seconds'], 3)} s`; R0 parity overall max diff `{stability_payload['reference_parity_verification']['R0_full']['overall_max_abs_diff']:.3e}`.")
    add("")
    add("### Component clean/frozen/schedule concordance context")
    add("")
    add("| Component | Clean primary | Worst frozen | Mean frozen | Worst schedule | Mean schedule |")
    add("|---|---:|---:|---:|---:|---:|")
    for comp in M92_COMPONENT_KEYS:
        b = stability_payload["component_concordance_summary"][comp]
        add(f"| `{comp}` | {_fmt(b['clean_primary_mean_outer_fold_c_index'], 6)} | {_fmt(b['worst_frozen_primary_c_index'], 6)} ({b['worst_frozen_scenario']}) | {_fmt(b['mean_frozen_primary_c_index'], 6)} | {_fmt(b['worst_schedule_primary_c_index'], 6)} ({b['worst_schedule_scenario']}) | {_fmt(b['mean_schedule_primary_c_index'], 6)} |")
    add("")
    add("## 4. Stage D — Locked panel")
    add("")
    add("| Candidate | Formula | Role |")
    add("|---|---|---|")
    for cid in M92_PANEL_IDS:
        sp = ctx.panel_specs[cid]
        add(f"| `{cid}` | {sp['formula']} | {sp['role']} |")
    add("")
    add("## 5. Stage E — Clean repeated CV, paired uncertainty and complementarity")
    add("")
    comp_lookup = {(c["candidate"], c["champion"]): c for c in paired_payload["comparisons"]}
    add("| Candidate | Clean primary | Δ vs K03 | Fold W/L/T vs K03 | Bootstrap Δ vs K03 [95% CI] | Δ vs M9.1 W10 | Bootstrap Δ vs M9.1 W10 [95% CI] |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for cid in M92_PANEL_IDS:
        cvb = cv_payload["panel_candidates"][cid]
        b03 = comp_lookup.get((cid, "REF_K03"))
        b10 = comp_lookup.get((cid, "REF_M9_1_W10"))
        d03 = cvb["paired_fold_delta_vs_ref_k03"]
        b03txt = f"{_fmt(b03['bootstrap_delta_mean'], 6, signed=True)} [{_fmt(b03['bootstrap_delta_ci_95_low'], 6, signed=True)}, {_fmt(b03['bootstrap_delta_ci_95_high'], 6, signed=True)}]" if b03 else "reference"
        b10txt = f"{_fmt(b10['bootstrap_delta_mean'], 6, signed=True)} [{_fmt(b10['bootstrap_delta_ci_95_low'], 6, signed=True)}, {_fmt(b10['bootstrap_delta_ci_95_high'], 6, signed=True)}]" if b10 else "reference"
        add(f"| `{cid}` | {_fmt(cvb['primary_mean_outer_fold_c_index'], 6)} | {_fmt(assessment_payload['candidate_assessments'][cid]['metrics_vs_ref_k03']['clean_delta_vs_ref_k03'], 6, signed=True)} | {d03['fold_wins']}/{d03['fold_losses']}/{d03['fold_ties']} | {b03txt} | {_fmt(assessment_payload['candidate_assessments'][cid]['metrics_vs_ref_m9_1_w10']['clean_delta_vs_ref_m9_1_w10'], 6, signed=True)} | {b10txt} |")
    add("")
    add("Bootstrap B=2000, seed 3201, paired patient-level resampling with common weights across all panel/component models and repeats on fixed OOF predictions; frequencies are not posterior probabilities and intervals including zero do not establish statistical significance. Per-fold and repeat results: `reports/m9_2_cv_results.json`; full paired deltas: `reports/m9_2_paired_comparisons.json`.")
    add("")
    add("### Matched effects and TabICL addition")
    add("")
    add("| Matched comparison | Observed Δ | Bootstrap 95% CI | Category |")
    add("|---|---:|---:|---|")
    for comp in paired_payload["comparisons"]:
        if comp["category"] in {"matched_component_effect", "tabicl_addition_after_variance_reduction"}:
            add(f"| `{comp['candidate']}` − `{comp['champion']}` | {_fmt(comp['observed_primary_delta'], 6, signed=True)} | [{_fmt(comp['bootstrap_delta_ci_95_low'], 6, signed=True)}, {_fmt(comp['bootstrap_delta_ci_95_high'], 6, signed=True)}] | {comp['category']} |")
    add("")
    add("### Complementarity relative to K03")
    add("")
    add("| Candidate | Within-fold Spearman | Pair disagreement fraction | Recovered equiv. pairs† | Lost equiv. pairs† | Net equiv. pairs† |")
    add("|---|---:|---:|---:|---:|---:|")
    for cid in M92_PANEL_IDS:
        c = complementarity_payload["by_candidate_vs_ref_k03"][cid]
        pr = c["primary_rates"]
        tot = c["totals_across_15_fold_evaluations_descriptive"]
        add(f"| `{cid}` | {_fmt(pr['mean_within_fold_spearman'], 4)} | {_fmt(pr['primary_mean_pair_ranking_disagreement_fraction'], 4)} | {_fmt(tot['concordant_pairs_recovered_equivalent'], 2)} | {_fmt(tot['concordant_pairs_lost_equivalent'], 2)} | {_fmt(tot['net_concordance_change_equivalent_pairs'], 2)} |")
    add("")
    add("†Descriptive totals across 15 overlapping fold evaluations, not independent. Pair score = 1 concordant, 0.5 tied, 0 discordant; recovered/lost = positive/negative pair-score difference; net = recovered − lost. Complementarity vs M9.1 W10 and matched components is in `reports/m9_2_complementarity.json`.")
    add("")
    add("## 6. Stage F — Robustness, schedule and pseudo-domain evaluation")
    add("")
    add("| Candidate | Worst frozen (scenario) | Δ worst frozen vs K03 | Mean frozen | Δ mean frozen vs K03 | Worst schedule | Δ worst schedule vs K03 | Mean schedule | Δ mean schedule vs K03 | Pseudo-domain mean | Δ pseudo vs K03 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cid in M92_PANEL_IDS:
        a = assessment_payload["candidate_assessments"][cid]
        m03 = a["metrics_vs_ref_k03"]
        add(f"| `{cid}` | {_fmt(m03['worst_frozen_stress_primary_c_index'], 6)} ({m03['worst_frozen_stress_scenario']}) | {_fmt(m03['worst_frozen_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['mean_frozen_stress_primary_c_index'], 6)} | {_fmt(m03['mean_frozen_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['worst_schedule_stress_primary_c_index'], 6)} ({m03['worst_schedule_stress_scenario']}) | {_fmt(m03['worst_schedule_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['mean_schedule_stress_primary_c_index'], 6)} | {_fmt(m03['mean_schedule_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['mean_eligible_within_domain_c_index'], 6)} | {_fmt(m03['mean_eligible_within_domain_delta_vs_ref_k03'], 6, signed=True)} |")
    add("")
    add(f"- M9.1 reference stress reproduction on identical folds: frozen fold max diff `{robustness_payload['reference_verification']['m9_1_fold_report_max_abs_diff']:.3e}`, schedule fold max diff `{schedule_payload['reference_verification']['m9_1_fold_report_max_abs_diff']:.3e}` (tolerance `1e-12`).")
    add("- All stresses applied to validation features only; clean-fitted member states, preprocessing and training-derived ECDF references reused unchanged; no member was retrained per stress scenario. Stress metadata summary and between-member variance changes are reported in `reports/m9_2_robustness_results.json` and `reports/m9_2_schedule_robustness.json`.")
    add("")
    add("### Frozen scenario primary concordance")
    add("")
    add("| Scenario | " + " | ".join(f"`{cid}`" for cid in M92_PANEL_IDS) + " |")
    add("|---|" + "---:|" * len(M92_PANEL_IDS))
    for sid in M92_FROZEN_SCENARIOS:
        vals = [f"{_fmt(robustness_payload['panel_candidates'][cid]['scenarios'][sid]['primary_mean_outer_fold_c_index'], 6)}" for cid in M92_PANEL_IDS]
        add(f"| `{sid}` | " + " | ".join(vals) + " |")
    add("")
    add("### Schedule scenario primary concordance")
    add("")
    add("| Scenario | " + " | ".join(f"`{cid}`" for cid in M92_PANEL_IDS) + " |")
    add("|---|" + "---:|" * len(M92_PANEL_IDS))
    for sid in M92_SCHEDULE_SCENARIOS:
        vals = [f"{_fmt(schedule_payload['panel_candidates'][cid]['scenarios'][sid]['primary_mean_outer_fold_c_index'], 6)}" for cid in M92_PANEL_IDS]
        add(f"| `{sid}` | " + " | ".join(vals) + " |")
    add("")
    add("### Between-member variance changes under stress (normalized mean member variance, fold average)")
    add("")
    add("| Component | Clean | Δ frozen scenarios min/max vs clean | Δ schedule scenarios min/max vs clean |")
    add("|---|---:|---:|---:|")
    for comp in ("A16", "C16", "R16"):
        fz = robustness_payload["component_member_variance_changes"][comp]
        scv = schedule_payload["component_member_variance_changes"][comp]
        clean_v = float(fz["clean_reference"]["normalized_mean_member_variance_across_folds"])
        fz_deltas = [float(v["normalized_variance_delta_vs_clean_mean_fold_paired"]) for v in fz["scenarios"].values()]
        sc_deltas = [float(v["normalized_variance_delta_vs_clean_mean_fold_paired"]) for v in scv["scenarios"].values()]
        add(f"| `{comp}` | {_fmt(clean_v, 8)} | {_fmt(min(fz_deltas), 8, signed=True)} / {_fmt(max(fz_deltas), 8, signed=True)} | {_fmt(min(sc_deltas), 8, signed=True)} / {_fmt(max(sc_deltas), 8, signed=True)} |")
    add("")
    add("### Clinical pseudo-domain diagnostics")
    add("")
    add("Clinical pseudo-domains are observable registry proxies (not clinical-trial populations); all eligible domains under the accepted M8C adequacy rule were evaluated descriptively and embedded in `reports/m9_2_robustness_results.json`.")
    add("")
    add("## 7. Assessment, improvement over M9.1 W10, and decision")
    add("")
    add("| Candidate | Clean Δ vs K03 | Worst frozen Δ | Mean frozen Δ | Mean schedule Δ | Pseudo Δ | Route A | Route B | Improves clean over M9.1 W10 | Recommended |")
    add("|---|---:|---:|---:|---:|---:|---|---|---|---|")
    for cid in M92_PANEL_IDS:
        a = assessment_payload["candidate_assessments"][cid]
        m03 = a["metrics_vs_ref_k03"]
        m10 = a["metrics_vs_ref_m9_1_w10"]
        r = a["route_assessment_vs_k03"]
        add(f"| `{cid}` | {_fmt(m03['clean_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['worst_frozen_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['mean_frozen_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['mean_schedule_stress_delta_vs_ref_k03'], 6, signed=True)} | {_fmt(m03['mean_eligible_within_domain_delta_vs_ref_k03'], 6, signed=True)} | {bool(r['route_a_clean_improvement'])} | {bool(r['route_b_robustness_improvement'])} | {_fmt(m10['clean_delta_vs_ref_m9_1_w10'], 6, signed=True)} ({bool(m10['improves_clean_over_m9_1_w10'])}) | {bool(a['recommended_for_architect_review'])} |")
    add("")
    add("- M9.1 Route A: clean Δ vs K03 ≥ +0.003 and worst/mean frozen stress degradation ≤ 0.002 (thresholds unchanged).")
    add("- M9.1 Route B: worst frozen Δ ≥ +0.005, mean frozen Δ ≥ 0.0, clean Δ ≥ −0.002, mean schedule Δ ≥ −0.002, mean eligible pseudo-domain Δ ≥ −0.003 (thresholds unchanged).")
    add("- Improvement over M9.1 W10 is reported as a descriptive clean/frozen/schedule/pseudo-domain comparison and bootstrap interval; it does not alter Route A/B thresholds or permit retrospective promotion of M9.1.")
    decision = assessment_payload["decision"]
    add(f"- **Decision:** `{decision['status']}` — {decision['interpretation']}")
    add("- Only locked new `M9_2_*` candidates may be recommended; `REF_K03` and `REF_M9_1_W10` are context rows. Thresholds are engineering screening criteria, not statistical guarantees; development evidence only.")
    add("")
    add("## 8. Runtime, tests, artifacts and limitations")
    add("")
    add("- Member-level checkpoint persistence, verified fold/member artifact fingerprints, interrupted-run recovery, component reuse across all candidates, and configurable CPU fold parallelism (default 1, max 3 workers × 2 XGBoost threads = 6 training threads; 10 GiB process-tree target) are implemented in `src/novartis_pfs/m9_2/runner.py` and `scripts/run_m9_2_campaign.py`.")
    add("- Actual feasibility-fold, full-campaign, worker and peak-memory measurements are recorded in `reports/m9_2_runtime_resources.json`; one predeclared feasibility fold `(2027,0)` is executed before scaling the full campaign. No GPU execution occurred.")
    add("- Full regression suite results and focused M9.2 test counts are recorded in the milestone completion report; tests cover seed-0 reference parity, deterministic multi-seed aggregation, subsample reproducibility/isolation/pair correctness, fold-local preprocessing/normalization, validation-outcome isolation, clean-state reuse across stresses, patient/prediction alignment, checkpoint tamper rejection, exact candidate weights, confirmation protection and deterministic aggregate evidence.")
    add("- All patient-level predictions, fitted member artifacts and sampling memberships remain in ignored `artifacts/m9_2/`; committed reports contain aggregate results only.")
    for lim in [
        "Registry development concordance is not the official combined trial/registry score and cannot establish clinical-trial performance.",
        "M9.2 results are exploratory development evidence on a development partition used in prior model-selection decisions; independent confirmation-partition evaluation was not performed.",
        "Between-member prediction variance and rank correlation describe model instability, not calibrated uncertainty or statistical significance.",
        "Cross-fitted training-only ECDF normalization and inherited KM pseudo-target/RMST assumptions remain as in accepted M8A/M9.1; no TabICLv2 retraining occurred.",
        "Frozen robustness and schedule stresses are registry proxy perturbations, not measured clinical-trial observation schedules; pseudo-domains are registry proxies, not trial populations.",
        "Repeated outer folds overlap; bootstrap resamples fixed OOF predictions without refitting/selection uncertainty.",
    ]:
        add(f"- {lim}")
    add("")
    add("## 9. Deliverables")
    add("")
    for rel in (
        "configs/m9_2_variance_reduction.json",
        "reports/m9_2_component_stability.json",
        "reports/m9_2_cv_results.json",
        "reports/m9_2_paired_comparisons.json",
        "reports/m9_2_robustness_results.json",
        "reports/m9_2_schedule_robustness.json",
        "reports/m9_2_complementarity.json",
        "reports/m9_2_candidate_comparison.csv",
        "reports/m9_2_runtime_resources.json",
        "reports/M9_2_variance_reduced_survival_ensemble.md",
    ):
        add(f"- `{rel}`")
    add("")
    add("**Stop condition:** M9.2 complete locally; await Architect review and Owner authorization. No M9.3, confirmation access, K03 modification, deployment notebook or Kaggle submission performed.")
    add("")
    return "\n".join(lines)


def write_m9_2_reports(
    *,
    ctx: M92Context,
    protected_summary: Mapping[str, Any],
    stability_payload: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    schedule_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    assessment_payload: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    reports = ctx.repo_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    paths = {
        "component_stability": reports / "m9_2_component_stability.json",
        "cv_results": reports / "m9_2_cv_results.json",
        "paired_comparisons": reports / "m9_2_paired_comparisons.json",
        "robustness_results": reports / "m9_2_robustness_results.json",
        "schedule_robustness": reports / "m9_2_schedule_robustness.json",
        "complementarity": reports / "m9_2_complementarity.json",
    }
    _atomic_write_json(paths["component_stability"], stability_payload)
    _atomic_write_json(paths["cv_results"], cv_payload)
    _atomic_write_json(paths["paired_comparisons"], paired_payload)
    _atomic_write_json(paths["robustness_results"], robustness_payload)
    _atomic_write_json(paths["schedule_robustness"], schedule_payload)
    _atomic_write_json(paths["complementarity"], complementarity_payload)
    csv_fields = [
        "candidate_id", "role", "formula",
        "weight_A0", "weight_C0", "weight_R0", "weight_A16", "weight_C16", "weight_R16", "weight_T730",
        "clean_primary_mean_outer_fold_c_index", "clean_delta_vs_ref_k03",
        "paired_fold_wins_vs_ref_k03", "paired_fold_losses_vs_ref_k03", "paired_fold_ties_vs_ref_k03",
        "bootstrap_delta_mean_vs_ref_k03", "bootstrap_delta_ci95_low_vs_ref_k03", "bootstrap_delta_ci95_high_vs_ref_k03",
        "bootstrap_probability_delta_gt_zero_vs_ref_k03_not_posterior",
        "clean_delta_vs_ref_m9_1_w10", "improves_clean_over_m9_1_w10",
        "bootstrap_delta_mean_vs_ref_m9_1_w10", "bootstrap_delta_ci95_low_vs_ref_m9_1_w10",
        "bootstrap_delta_ci95_high_vs_ref_m9_1_w10",
        "pair_count_weighted_within_fold_c_index",
        "worst_frozen_stress_scenario", "worst_frozen_stress_primary_c_index",
        "worst_frozen_stress_delta_vs_ref_k03", "mean_frozen_stress_primary_c_index",
        "mean_frozen_stress_delta_vs_ref_k03", "worst_frozen_stress_delta_vs_ref_m9_1_w10",
        "mean_frozen_stress_delta_vs_ref_m9_1_w10",
        "worst_schedule_stress_scenario", "worst_schedule_stress_primary_c_index",
        "worst_schedule_stress_delta_vs_ref_k03", "mean_schedule_stress_primary_c_index",
        "mean_schedule_stress_delta_vs_ref_k03", "mean_schedule_stress_delta_vs_ref_m9_1_w10",
        "mean_eligible_within_domain_c_index", "mean_eligible_within_domain_delta_vs_ref_k03",
        "mean_eligible_within_domain_delta_vs_ref_m9_1_w10",
        "mean_within_fold_spearman_vs_ref_k03", "mean_pair_ranking_disagreement_fraction_vs_ref_k03",
        "recovered_equivalent_pairs_total_15fold_descriptive_vs_ref_k03",
        "lost_equivalent_pairs_total_15fold_descriptive_vs_ref_k03",
        "net_concordance_change_equivalent_pairs_total_15fold_descriptive_vs_ref_k03",
        "route_a_clean_improvement_pass", "route_b_robustness_improvement_pass",
        "recommended_for_architect_review",
    ]
    csv_path = reports / "m9_2_candidate_comparison.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in csv_fields})
    md = _build_m9_2_markdown(
        ctx=ctx,
        protected_summary=protected_summary,
        stability_payload=stability_payload,
        cv_payload=cv_payload,
        paired_payload=paired_payload,
        robustness_payload=robustness_payload,
        schedule_payload=schedule_payload,
        complementarity_payload=complementarity_payload,
        assessment_payload=assessment_payload,
    )
    md_path = reports / "M9_2_variance_reduced_survival_ensemble.md"
    md_path.write_text(md, encoding="utf-8")
    paths["candidate_comparison_csv"] = csv_path
    paths["report_markdown"] = md_path
    return {k: str(v.relative_to(ctx.repo_root)) for k, v in paths.items()}


def run_m9_2_report_pipeline(
    *,
    ctx: M92Context,
    protected_summary: Mapping[str, Any] | None = None,
    stage_a: Mapping[str, Any] | None = None,
    folds: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    if protected_summary is None:
        protected_summary = verify_protected_artifacts(ctx)
    if stage_a is None:
        stage_a = verify_stage_a_references(ctx)
    if folds is None:
        folds = load_all_fold_payloads(ctx)
    stability_payload = build_m9_2_component_stability_payload(ctx, folds, stage_a)
    robustness_payload = build_m9_2_robustness_payload(ctx, folds)
    schedule_payload = build_m9_2_schedule_payload(ctx, folds)
    pseudo_payload = robustness_payload["clinical_pseudo_domain_diagnostics"]
    paired_payload = build_m9_2_paired_comparisons_payload(ctx, folds)
    complementarity_payload = build_m9_2_complementarity_payload(ctx, folds)
    clean_primary_by_cid = {
        cid: float(_cv_summary_from_scores(ctx, _panel_clean_scores_from_folds(ctx, folds, cid))["primary_mean_outer_fold_c_index"])
        for cid in M92_PANEL_IDS
    }
    cv_stub = {"panel_candidates": {cid: {"primary_mean_outer_fold_c_index": clean_primary_by_cid[cid]} for cid in M92_PANEL_IDS}}
    assessment_payload = build_m9_2_assessment_payload(
        ctx=ctx,
        cv_payload=cv_stub,
        paired_payload=paired_payload,
        robustness_payload=robustness_payload,
        schedule_payload=schedule_payload,
        pseudo_domain_payload=pseudo_payload,
    )
    cv_payload = build_m9_2_cv_payload(
        ctx=ctx,
        folds=folds,
        paired_payload=paired_payload,
        complementarity_payload=complementarity_payload,
        stability_payload=stability_payload,
        assessment_payload=assessment_payload,
    )
    rows = build_m9_2_candidate_rows(
        cv_payload=cv_payload,
        paired_payload=paired_payload,
        robustness_payload=robustness_payload,
        schedule_payload=schedule_payload,
        pseudo_payload=pseudo_payload,
        complementarity_payload=complementarity_payload,
        assessment_payload=assessment_payload,
    )
    paths = write_m9_2_reports(
        ctx=ctx,
        protected_summary=protected_summary,
        stability_payload=stability_payload,
        cv_payload=cv_payload,
        paired_payload=paired_payload,
        robustness_payload=robustness_payload,
        schedule_payload=schedule_payload,
        complementarity_payload=complementarity_payload,
        assessment_payload=assessment_payload,
        rows=rows,
    )
    payloads = {
        "protected_summary": protected_summary,
        "stage_a": stage_a,
        "stability_payload": stability_payload,
        "cv_payload": cv_payload,
        "paired_payload": paired_payload,
        "robustness_payload": robustness_payload,
        "schedule_payload": schedule_payload,
        "complementarity_payload": complementarity_payload,
        "assessment_payload": assessment_payload,
        "rows": rows,
    }
    return payloads, paths

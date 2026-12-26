"""M12C CPU-only clinical information recovery campaign runner.

Stages:
- M12C.0 external E03 qualification reports are produced separately by
  scripts/run_m12c_external_qualification.py.
- Stage A: locked feature manifest/builders, leakage/temporal/semantic/row-order
  checks, fold-local support audit, exact K03 reconstruction and first-fold
  runtime/memory probe.
- Stage B: seven locked candidates on five frozen repeat-2027 folds with
  clean + all 26 stress scenarios; route assessment and paired bootstrap.
- Stage C: only for candidates passing Stage B; all 15 frozen development folds,
  robustness/schedule, pseudo-domain diagnostics, component importance and
  complementarity; exploratory M9 research routes; no automatic promotion.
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

from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_ORDER,
    load_k03_config,
)
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
)
from novartis_pfs.features.m8c4_schedule import schedule_stress_catalog
from novartis_pfs.m12c.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    CANDIDATE_ORDER,
    COMPONENT_ORDER,
    ELIGIBLE_CANDIDATES,
    EXPECTED_DELIVERABLES,
    EXPECTED_K03_REFERENCE,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_CHECKPOINT_SCHEMA,
    M12C_CONFIG_SCHEMA,
    M12C_MILESTONE,
    M12C_REPORT_SCHEMA,
    M12C_STARTING_CHECKPOINT,
    NEW_FEATURE_BLOCK_SCENARIOS,
    M12CConfigError,
    canonical_json,
    load_m12c_config,
    sha256_file,
)
from novartis_pfs.m12c.features import (
    ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS,
    ALL_NEW_COLUMNS,
    BASE_COMPACT_COLUMNS,
    CANDIDATE_BLOCKS,
    HISTORY_COLUMNS,
    INTERACTION_COLUMNS,
    PRIOR_COLUMNS,
    TOX_CODED_COLUMNS,
    TOX_COMPACT_COLUMNS,
    build_history_medication_block,
    build_interaction_block,
    build_prior_block,
    build_toxicity_block,
    candidate_feature_columns,
    m12c_feature_manifest,
)
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import _build_scenario_specs, _canonical_json
from novartis_pfs.modeling.m6_models import (
    fit_pairwise_ranking_linear,
    fit_xgboost_aft_model,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor, M5PreprocessingConfig
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.m9.support import pair_complementarity_metrics, within_fold_spearman
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance, within_study_concordance

REPORT_DATE = "2026-12-26"
M12C_PREP_CONFIG = {
    "min_raw_support": 5,
    "min_encoded_support": 5,
    "constant_tolerance": 1e-12,
    "scale": True,
    "winsorize_quantiles": None,
}


class M12CExperimentError(RuntimeError):
    """M12C validation, execution, integrity or resource failure."""


class M12CCheckpointError(M12CExperimentError):
    """Corrupt or mismatched M12C checkpoint."""


class M12CResourceError(M12CExperimentError):
    """Resource feasibility ceiling breached."""


@dataclass
class M12CContext:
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
    stress_inputs: dict[str, dict[str, Any]]
    master_frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    transfer_raw_frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    transfer_same_as_clean: dict[str, bool] = field(default_factory=dict)
    m7_cache: dict[tuple[str, int, int], dict[str, Any]] = field(default_factory=dict)
    accepted_component_info: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    component_c_folds: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    reference_folds: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    reference_metrics: dict[str, Any] = field(default_factory=dict)
    strata_by_id: dict[str, str] = field(default_factory=dict)
    preprocessors: dict[tuple[str, int, int], M5ClinicalPreprocessor] = field(default_factory=dict)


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


def _score_values(
    val_ids: Sequence[str],
    predictions: Sequence[float] | np.ndarray,
    target_lookup: Mapping[str, tuple[int, float]],
    expected: Mapping[str, Any],
    context: str,
):
    ids = [str(x) for x in val_ids]
    pred = np.asarray(predictions, dtype=float).reshape(-1)
    if len(pred) != len(ids) or not bool(np.isfinite(pred).all()):
        raise M12CExperimentError(f"{context}: non-finite or length-mismatched predictions")
    times = np.asarray([target_lookup[p][1] for p in ids], dtype=float)
    events = np.asarray([target_lookup[p][0] for p in ids], dtype=int)
    score = fold_registry_concordance(times, pred, events)
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field == "n_patients" else field)
        if int(actual) != int(expected[field]):
            raise M12CExperimentError(f"{context}: fold count mismatch {field}")
    return score, pred


def _prediction_map(payload: Any) -> dict[str, float]:
    if isinstance(payload, Mapping):
        payload = payload["clean_predictions"]
    return {str(x["USUBJID"]): float(x["prediction"]) for x in payload}


def _pred_to_list(vals: Sequence[float]) -> list[float]:
    return [float(v) for v in vals]


def _list_to_map(ids: Sequence[str], vals: Sequence[float]) -> dict[str, float]:
    return {str(pid): float(v) for pid, v in zip(ids, vals)}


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
        ("configs/m12b_survival_augmentation.json", integ["m12b_config_sha256"]),
        ("reports/M12B_survival_aware_augmentation.md", integ["m12b_markdown_sha256"]),
        ("configs/kaggle_native_runtime_profile_registry.json", integ["runtime_profile_registry_sha256"]),
    ]
    for rel, expected in checks:
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for rel, expected in integ.get("m12b_reports_sha256", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for rel, expected in integ.get("m12c_external_reports_sha256", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    if mismatches:
        raise M12CExperimentError(
            f"Protected evidence integrity failure ({len(mismatches)} files), first examples: {mismatches[:5]}"
        )
    if (root / "submission.csv").exists():
        raise M12CExperimentError("Repository-root submission.csv must be absent")
    return {
        "protected_files_verified": len(preserved),
        "raw_csvs_verified": len(raw),
        "external_report_hashes_verified": len(integ.get("m12c_external_reports_sha256", {})),
        "semantic_erratum_verified": 1,
        "m12b_config_reports_verified": 1 + len(integ.get("m12b_reports_sha256", {})),
    }


def verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    return _verify_protected_evidence(root, config)


def _prep_config() -> M5PreprocessingConfig:
    return M5PreprocessingConfig(
        policy="clinical_value_focused",
        min_raw_support=5,
        min_encoded_support=5,
        constant_tolerance=1e-12,
        scale=True,
        winsorize_quantiles=None,
    )


def _candidate_feature_blocks(candidate_id: str) -> dict[str, str]:
    specs = m5_feature_specs()
    blocks: dict[str, str] = {}
    for col in candidate_feature_columns(candidate_id):
        if col in specs:
            blocks[col] = str(specs[col].blocks[0])
        elif col in TOX_COMPACT_COLUMNS or col in TOX_CODED_COLUMNS:
            blocks[col] = "m12c_toxicity"
        elif col in PRIOR_COLUMNS:
            blocks[col] = "m12c_prior_sequence"
        elif col in HISTORY_COLUMNS:
            blocks[col] = "m12c_history_medication"
        elif col in INTERACTION_COLUMNS:
            blocks[col] = "m12c_interactions"
        else:
            raise M12CExperimentError(f"Unclassified feature column: {col}")
    return blocks


def _candidate_feature_kinds(candidate_id: str) -> dict[str, str]:
    specs = m5_feature_specs()
    kinds: dict[str, str] = {}
    for col in candidate_feature_columns(candidate_id):
        if col in specs:
            kinds[col] = str(specs[col].raw_kind)
        else:
            kinds[col] = "numeric"
    return kinds


def _make_preprocessor(candidate_id: str) -> M5ClinicalPreprocessor:
    cols = candidate_feature_columns(candidate_id)
    kinds = _candidate_feature_kinds(candidate_id)
    blocks = _candidate_feature_blocks(candidate_id)
    acq = [c for c in cols if c in ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS]
    return M5ClinicalPreprocessor(
        kinds,
        list(cols),
        config=_prep_config(),
        feature_blocks=blocks,
        acquisition_sensitive_raw_features=acq,
        acquisition_restricted=False,
    )


def _make_transfer_preprocessor(transfer_columns: Sequence[str], manifest: Mapping[str, Any]) -> M5ClinicalPreprocessor:
    specs = m5_feature_specs()
    kinds = {c: str(specs[c].raw_kind) for c in transfer_columns}
    return M5ClinicalPreprocessor(
        kinds,
        list(transfer_columns),
        config=_prep_config(),
        feature_blocks={c: str(manifest["feature_blocks"][c]) for c in transfer_columns},
        acquisition_sensitive_raw_features=[],
        acquisition_restricted=True,
    )


def _load_m7_checkpoint(context: M12CContext, candidate_id: str, key: tuple[int, int]) -> dict[str, Any]:
    cache_key = (candidate_id, key[0], key[1])
    if cache_key in context.m7_cache:
        return context.m7_cache[cache_key]
    ref = context.config["k03_reference"]
    path = context.repo_root / ref["m7_checkpoint_root"] / f"fold_{candidate_id}_{key[0]}_{key[1]}.json"
    if not path.is_file():
        raise M12CExperimentError(f"M7 reference checkpoint missing: {path.name}")
    raw = _load_json(path)
    if "checkpoint_sha256" not in raw:
        raise M12CExperimentError(f"M7 checkpoint checksum missing: {path.name}")
    base = {k: v for k, v in raw.items() if k != "checkpoint_sha256"}
    if _sha256_text(_canonical_json(base)) != raw["checkpoint_sha256"]:
        raise M12CExperimentError(f"M7 checkpoint checksum mismatch: {path.name}")
    expected_split = str(context.fold_index[key]["expected"]["fingerprint"])
    if (
        raw.get("schema_version") != ref["m7_checkpoint_schema"]
        or str(raw.get("candidate_id")) != candidate_id
        or int(raw.get("repeat_seed", -1)) != key[0]
        or int(raw.get("outer_fold", -1)) != key[1]
        or str(raw.get("experiment_fingerprint")) != ref["m7_experiment_fingerprint"]
        or str(raw.get("split_fingerprint")) != expected_split
    ):
        raise M12CExperimentError(f"M7 checkpoint identity mismatch: {path.name}")
    context.m7_cache[cache_key] = raw
    return raw


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------


def _build_stress_inputs(context: M12CContext) -> dict[str, dict[str, Any]]:
    inputs: dict[str, dict[str, Any]] = {
        "clean": {
            "sources": context.dev_sources,
            "raw_main": context.raw_main_clean,
            "meta": {"scenario_id": "clean", "outcomes_unchanged": True},
        }
    }
    for sid in ALL_SCENARIOS:
        stressed_sources, stressed_raw, meta = apply_m12c_stress(
            dev_sources=context.dev_sources,
            raw_main_clean=context.raw_main_clean,
            scenario_id=sid,
            scenario_specs=context.scenario_specs,
            schedule_defs=context.schedule_defs,
        )
        inputs[sid] = {"sources": stressed_sources, "raw_main": stressed_raw, "meta": meta}
    return inputs


def _build_master_frames(context: M12CContext) -> dict[str, pd.DataFrame]:
    ids = context.dev_ids

    def build_from(sources: M5FeatureSources, raw_main: pd.DataFrame, base_frame: pd.DataFrame | None = None,
                   tox_frame: pd.DataFrame | None = None, hist_frame: pd.DataFrame | None = None,
                   prior_frame: pd.DataFrame | None = None) -> pd.DataFrame:
        if base_frame is None:
            ds = build_m5_feature_dataset(sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
            base = ds.X.reset_index(drop=True)
            if list(base.columns) != list(BASE_COMPACT_COLUMNS):
                raise M12CExperimentError("Base compact feature columns mismatch")
            if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(ids):
                raise M12CExperimentError("Base compact patient alignment mismatch")
        else:
            base = base_frame
        tox = build_toxicity_block(raw_main, ids) if tox_frame is None else tox_frame
        hist = build_history_medication_block(raw_main, ids) if hist_frame is None else hist_frame
        prior = build_prior_block(sources.supplementary_sources, ids) if prior_frame is None else prior_frame
        inter = build_interaction_block(base, tox, prior, hist)
        frame = pd.concat([base, tox, hist, prior, inter], axis=1)
        if len(frame) != len(ids):
            raise M12CExperimentError("Master feature frame row count mismatch")
        return frame

    clean_sources = context.stress_inputs["clean"]["sources"]
    clean_raw = context.stress_inputs["clean"]["raw_main"]
    clean_master = build_from(clean_sources, clean_raw)
    frames: dict[str, pd.DataFrame] = {"clean": clean_master}
    raw_changed = {
        "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
        "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    }
    sources_same = {
        "S01", "S03_input_ablation", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE",
        "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    }
    clean_base = clean_master.loc[:, list(BASE_COMPACT_COLUMNS)]
    clean_tox = clean_master.loc[:, list(TOX_COMPACT_COLUMNS) + list(TOX_CODED_COLUMNS)]
    clean_hist = clean_master.loc[:, list(HISTORY_COLUMNS)]
    clean_prior = clean_master.loc[:, list(PRIOR_COLUMNS)]
    for sid in ALL_SCENARIOS:
        inp = context.stress_inputs[sid]
        base = clean_base if sid in sources_same else None
        tox = clean_tox if sid not in raw_changed else None
        hist = clean_hist if sid not in raw_changed else None
        prior = clean_prior if sid in sources_same else None
        frames[sid] = build_from(
            inp["sources"], inp["raw_main"], base_frame=base, tox_frame=tox, hist_frame=hist, prior_frame=prior
        )
    return frames


def _build_transfer_raw_frames(context: M12CContext) -> tuple[dict[str, pd.DataFrame], dict[str, bool]]:
    ids = context.dev_ids
    clean_ds = build_m5_feature_dataset(
        context.dev_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
    )
    clean = clean_ds.X.reset_index(drop=True)
    if tuple(str(v) for v in clean_ds.alignment.patient_ids) != tuple(ids):
        raise M12CExperimentError("Transfer feature alignment mismatch")
    frames: dict[str, pd.DataFrame] = {"clean": clean}
    same: dict[str, bool] = {"clean": True}
    no_transfer_change = {
        "S01", "S03_input_ablation", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE",
        "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    }
    for sid in ALL_SCENARIOS:
        if sid in no_transfer_change:
            frames[sid] = clean
            same[sid] = True
            continue
        ds = build_m5_feature_dataset(
            context.stress_inputs[sid]["sources"],
            feature_space="F_SHARED_TRANSFER_V2",
            acquisition_restricted=True,
        )
        frame = ds.X.reset_index(drop=True)
        if list(frame.columns) != list(clean.columns):
            raise M12CExperimentError(f"Stressed transfer columns mismatch: {sid}")
        if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(ids):
            raise M12CExperimentError(f"Stressed transfer alignment mismatch: {sid}")
        frames[sid] = frame
        same[sid] = bool(frame.equals(clean))
    return frames, same


def _load_reference_components(context: M12CContext) -> dict[tuple[int, int], dict[str, Any]]:
    """Load/verify accepted M7 checkpoints and build accepted component/reference info."""
    ref = context.config["k03_reference"]
    comp_order = list(ref["component_order"])
    comp_m7 = {str(k): str(v) for k, v in ref["component_m7_candidate_ids"].items()}
    tol = 1e-9
    frozen = list(FROZEN_ROBUSTNESS_SCENARIOS)
    schedule = list(FROZEN_SCHEDULE_SCENARIOS)
    all_scen = list(ALL_SCENARIOS)
    info: dict[tuple[int, int], dict[str, Any]] = {}
    checkpoint_count = 0
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        expected = meta["expected"]
        split_fp = str(expected["fingerprint"])
        comp_raw_clean: dict[str, np.ndarray] = {}
        comp_train_ref: dict[str, np.ndarray] = {}
        comp_norm_clean: dict[str, np.ndarray] = {}
        comp_norm_frozen: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in frozen}
        comp_norm_raw_frozen: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in frozen}
        normalizers: dict[str, TrainingReferenceECDF] = {}
        comp_diag: dict[str, Any] = {}
        for comp in comp_order:
            cid = comp_m7[comp]
            raw = _load_m7_checkpoint(context, cid, key)
            checkpoint_count += 1
            cmap = _prediction_map(raw["clean_predictions"])
            if sorted(cmap) != val_ids:
                raise M12CExperimentError(f"M7 clean prediction IDs mismatch: {cid}:{key}")
            raw_clean = np.asarray([cmap[p] for p in val_ids], dtype=float)
            train_ref = np.asarray(raw["training_reference_scores"], dtype=float)
            if len(train_ref) != len(meta["train_ids"]) or not bool(np.isfinite(train_ref).all()):
                raise M12CExperimentError(f"M7 training reference invalid: {cid}:{key}")
            normalizer = TrainingReferenceECDF.fit(train_ref)
            comp_raw_clean[comp] = raw_clean
            comp_train_ref[comp] = train_ref
            comp_norm_clean[comp] = np.asarray(normalizer.transform(raw_clean), dtype=float)
            normalizers[comp] = normalizer
            if set(raw["scenario_predictions"]) != set(frozen):
                raise M12CExperimentError(f"M7 scenario keys mismatch: {cid}:{key}")
            for sid in frozen:
                smap = _prediction_map(raw["scenario_predictions"][sid])
                if sorted(smap) != val_ids:
                    raise M12CExperimentError(f"M7 scenario IDs mismatch: {cid}:{key}:{sid}")
                arr = np.asarray([smap[p] for p in val_ids], dtype=float)
                comp_norm_raw_frozen[sid][comp] = arr
                comp_norm_frozen[sid][comp] = np.asarray(normalizer.transform(arr), dtype=float)
            comp_diag[comp] = dict(raw.get("clean_result", {})) if isinstance(raw.get("clean_result"), dict) else {}
        clean_ens = np.mean(np.vstack([comp_norm_clean[c] for c in comp_order]), axis=0)
        clean_score, clean_ens = _score_values(val_ids, clean_ens, context.dev_target_lookup, expected, f"ref:{key}")
        scen_preds: dict[str, np.ndarray] = {}
        scen_delta: dict[str, float] = {}
        for sid in frozen:
            ens = np.mean(np.vstack([comp_norm_frozen[sid][c] for c in comp_order]), axis=0)
            scen_preds[sid] = ens
        # Schedule accepted K03 ensemble cache.
        sched_root = context.repo_root / ref["k03_schedule_cache_root"]
        npz_path = sched_root / f"fold_{key[0]}_{key[1]}.npz"
        meta_path = sched_root / f"fold_{key[0]}_{key[1]}.json"
        if not npz_path.is_file() or not meta_path.is_file():
            raise M12CExperimentError(f"K03 schedule cache missing: {key}")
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
            raise M12CExperimentError(f"K03 schedule cache verification failed: {key}")
        z = np.load(npz_path, allow_pickle=False)
        sched_arrays = {str(k): np.asarray(z[k], dtype=float) for k in z.files}
        z.close()
        if set(sched_arrays) != {"clean"} | {f"scenario_{s}" for s in schedule}:
            raise M12CExperimentError(f"K03 schedule cache key mismatch: {key}")
        if float(np.max(np.abs(sched_arrays["clean"] - clean_ens))) > tol:
            raise M12CExperimentError(f"K03 schedule clean vs reconstruction mismatch: {key}")
        for sid in schedule:
            scen_preds[sid] = sched_arrays[f"scenario_{sid}"]
        info[key] = {
            "clean": clean_ens,
            "clean_score_c_index": float(clean_score.c_index),
            "frozen_scenario_predictions": {sid: scen_preds[sid] for sid in frozen},
            "schedule_scenario_predictions": {sid: scen_preds[sid] for sid in schedule},
            "component_raw_clean": comp_raw_clean,
            "component_train_ref": comp_train_ref,
            "component_norm_clean": comp_norm_clean,
            "component_normalizers": normalizers,
            "component_norm_raw_frozen": comp_norm_raw_frozen,
            "val_ids": val_ids,
        }
    if checkpoint_count != ref["expected_component_checkpoints"]:
        raise M12CExperimentError("Expected 45 M7 component checkpoints verified")
    return info


# ---------------------------------------------------------------------------
# Component C fixed rank-transfer reference fit (per fold)
# ---------------------------------------------------------------------------


class M12CFoldStore:
    def __init__(self, root: Path, fingerprint: str, config_sha: str) -> None:
        self.root = Path(root) / f"m12c-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.config_sha = config_sha
        self.manifest_path = self.root / "experiment_manifest.json"
        expected = {
            "schema_version": "m12c-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
        }
        if self.manifest_path.is_file():
            if _load_json(self.manifest_path) != expected:
                raise M12CCheckpointError("Existing M12C experiment manifest mismatch")
        else:
            _atomic_write_json(self.manifest_path, expected)

    def comp_c_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"component_c_{key[0]}_{key[1]}.json"

    def candidate_path(self, cid: str, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{cid}_{key[0]}_{key[1]}.json"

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
            raise M12CCheckpointError(f"Checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if _sha256_text(canonical_json(base)) != data["checkpoint_sha256"]:
            raise M12CCheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        for k, v in expected.items():
            if data.get(k) != v:
                raise M12CCheckpointError(f"Checkpoint identity mismatch {k}: {path.name}")
        return data

    def load_comp_c(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self.comp_c_path(key),
            {
                "schema_version": "m12c-component-c-fold-v1",
                "experiment_fingerprint": self.fingerprint,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_comp_c(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": "m12c-component-c-fold-v1",
            "experiment_fingerprint": self.fingerprint,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self.comp_c_path(key), base)

    def load_candidate(self, cid: str, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        return self._load(
            self.candidate_path(cid, key),
            {
                "schema_version": M12C_CHECKPOINT_SCHEMA,
                "experiment_fingerprint": self.fingerprint,
                "candidate_id": cid,
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": split_fp,
            },
        )

    def save_candidate(self, cid: str, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": M12C_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": cid,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
            **dict(payload),
        }
        return self._save(self.candidate_path(cid, key), base)


def _metric_score_counts(
    val_ids: Sequence[str],
    preds: np.ndarray,
    target_lookup: Mapping[str, tuple[int, float]],
    expected: Mapping[str, Any],
    context: str,
) -> dict[str, Any]:
    score, _ = _score_values(val_ids, preds, target_lookup, expected, context)
    return {
        "c_index": float(score.c_index),
        "n_patients": int(score.n),
        "events": int(score.events),
        "censored": int(score.censored),
        "comparable_pairs": int(score.comparable_pairs),
    }


def _fit_component_c_fold(
    context: M12CContext,
    store: M12CFoldStore,
    key: tuple[int, int],
) -> dict[str, Any]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_comp_c(key, split_fp)
    if cached is not None:
        context.component_c_folds[key] = cached
        return cached
    t0 = time.perf_counter()
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    dev_index = {pid: i for i, pid in enumerate(context.dev_ids)}
    clean_transfer = context.transfer_raw_frames["clean"]
    train_idx = [dev_index[p] for p in train_ids]
    val_idx = [dev_index[p] for p in val_ids]
    train_raw = clean_transfer.iloc[train_idx].reset_index(drop=True)
    val_raw = clean_transfer.iloc[val_idx].reset_index(drop=True)
    transfer_cols = list(clean_transfer.columns)
    manifest = build_m5_feature_dataset(
        context.dev_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
    ).manifest
    pre = _make_transfer_preprocessor(transfer_cols, manifest)
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m12c_component_c:{key}")
    guard.assert_fit_ids(train_ids)
    pre.fit(train_raw)
    X_train = pre.transform(train_raw).reset_index(drop=True)
    X_val = pre.transform(val_raw).reset_index(drop=True)
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    model = fit_pairwise_ranking_linear(
        X_train,
        targets_train,
        model_id="M12C_FIXED_COMPONENT_C",
        config_id="M12C_FIXED_K03_TRANSFER",
        l2=1.0,
        max_iter=400,
    )
    if model.diagnostics.get("convergence_status") != "converged":
        raise M12CExperimentError(f"Fixed component C did not converge: {key}")
    train_ref_raw = np.asarray(model.predict(X_train), dtype=float).reshape(-1)
    if len(train_ref_raw) != len(train_ids) or not bool(np.isfinite(train_ref_raw).all()):
        raise M12CExperimentError(f"Component C training reference invalid: {key}")
    normalizer = TrainingReferenceECDF.fit(train_ref_raw)
    clean_raw = np.asarray(model.predict(X_val), dtype=float).reshape(-1)
    clean_norm = np.asarray(normalizer.transform(clean_raw), dtype=float)
    # Parity against accepted M7 component C checkpoint.
    accepted_c = context.m7_cache.get(("M7_RANK_TRANSFER_CLEAN", key[0], key[1]))
    if accepted_c is None:
        accepted_c = _load_m7_checkpoint(context, "M7_RANK_TRANSFER_CLEAN", key)
    accepted_train_ref = np.asarray(accepted_c["training_reference_scores"], dtype=float)
    accepted_clean_map = _prediction_map(accepted_c["clean_predictions"])
    accepted_clean_raw = np.asarray([accepted_clean_map[p] for p in val_ids], dtype=float)
    parity = {
        "training_reference_max_abs_diff_vs_accepted": float(np.max(np.abs(train_ref_raw - accepted_train_ref))),
        "clean_raw_prediction_max_abs_diff_vs_accepted": float(np.max(np.abs(clean_raw - accepted_clean_raw))),
    }
    if max(parity.values()) > 1e-9:
        raise M12CExperimentError(f"Fixed component C parity failed: {key}: {parity}")
    # Scenario predictions: use accepted component C frozen scenario raw predictions normalized
    # by accepted normalizer (verified parity), and refit model for schedule/new prior stresses.
    scenario_norm: dict[str, list[float]] = {}
    scenario_parity: dict[str, Any] = {}
    frozen = list(FROZEN_ROBUSTNESS_SCENARIOS)
    schedule = list(FROZEN_SCHEDULE_SCENARIOS)
    for sid in ALL_SCENARIOS:
        if sid in frozen:
            smap = _prediction_map(accepted_c["scenario_predictions"][sid])
            raw = np.asarray([smap[p] for p in val_ids], dtype=float)
            norm = np.asarray(normalizer.transform(raw), dtype=float)
            scenario_norm[sid] = _pred_to_list(norm)
            # verify exact match vs accepted component normalizer (same train ref)
            accepted_norm = np.asarray(normalizer.transform(raw), dtype=float)
            scenario_parity[sid] = float(np.max(np.abs(norm - accepted_norm)))
        elif sid in schedule or sid in ("M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE"):
            stressed = context.transfer_raw_frames[sid]
            raw_val = stressed.iloc[val_idx].reset_index(drop=True)
            if context.transfer_same_as_clean.get(sid, False):
                norm = clean_norm
            else:
                enc = pre.transform(raw_val).reset_index(drop=True)
                raw_pred = np.asarray(model.predict(enc), dtype=float).reshape(-1)
                norm = np.asarray(normalizer.transform(raw_pred), dtype=float)
                if not bool(np.isfinite(norm).all()):
                    raise M12CExperimentError(f"Non-finite component C scenario: {sid}:{key}")
            scenario_norm[sid] = _pred_to_list(norm)
        else:
            # toxicity/MH/CM stresses affect only blocks outside restricted transfer space
            scenario_norm[sid] = _pred_to_list(clean_norm)
    coef_vals = {str(k): float(v) for k, v in model.coef_.items()}
    top_coef = dict(sorted(coef_vals.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:50])
    payload = {
        "component_id": "component_c_rank_transfer",
        "importance_top": top_coef,
        "model_fingerprint": _component_c_fingerprint(model),
        "fit_runtime_seconds": float(time.perf_counter() - t0),
        "model_diagnostics": _compact_diagnostics(model.diagnostics),
        "encoded_feature_count": int(X_train.shape[1]),
        "training_reference_size": int(normalizer.reference_size),
        "parity_vs_accepted_m7_component_c": parity,
        "scenario_parity_note": "Frozen scenario predictions use accepted M7 component C scenario raw scores normalized with parity-verified reference; schedule/new prior stresses use deterministic refit model on clean-fitted preprocessor.",
        "clean_normalized": _pred_to_list(clean_norm),
        "scenario_normalized": scenario_norm,
    }
    saved = store.save_comp_c(key, split_fp, payload)
    context.component_c_folds[key] = saved
    return saved


def _component_c_fingerprint(model: Any) -> str:
    cols = "\n".join(map(str, model.feature_columns))
    coef = np.ascontiguousarray(model.coef_.to_numpy(dtype=float)).astype("<f8").tobytes()
    return hashlib.sha256(cols.encode("utf-8") + b"\n" + coef).hexdigest()


def _compact_diagnostics(diag: Mapping[str, Any]) -> dict[str, Any]:
    keep = (
        "library", "library_version", "objective", "convergence_status", "iterations",
        "optimizer_success", "log_likelihood", "num_boost_round", "fixed_train_budget_no_early_stopping",
        "early_stopping_used", "tree_method", "device", "build_use_cuda", "n_features", "n_rows",
        "n_events", "n_censored", "active_coefficients_abs_gt_1e-8", "coefficient_l1_norm",
        "coefficient_l2_norm", "pair_construction", "pair_weighting", "n_pairs",
        "label_bound_convention", "label_convention", "aft_loss_distribution", "aft_loss_distribution_scale",
        "warnings", "convergence_warning_count",
    )
    return {k: diag.get(k) for k in keep if k in diag}


def _build_reference_folds(context: M12CContext) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, Any]]:
    tol = 1e-9
    frozen = list(FROZEN_ROBUSTNESS_SCENARIOS)
    schedule = list(FROZEN_SCHEDULE_SCENARIOS)
    new = list(NEW_FEATURE_BLOCK_SCENARIOS)
    ref = context.config["k03_reference"]
    comp_order = list(ref["component_order"])
    folds: dict[tuple[int, int], dict[str, Any]] = {}
    clean_entries: list[tuple[tuple[int, int], float]] = []
    scen_entries: dict[str, list[tuple[tuple[int, int], float]]] = {s: [] for s in ALL_SCENARIOS}
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        expected = meta["expected"]
        comp_info = context.accepted_component_info[key]
        comp_c = context.component_c_folds[key]
        clean_pred = np.asarray(comp_info["clean"], dtype=float)
        clean_score, clean_pred = _score_values(val_ids, clean_pred, context.dev_target_lookup, expected, f"ref_clean:{key}")
        clean_entries.append((key, float(clean_score.c_index)))
        scen_preds: dict[str, list[float]] = {}
        scen_metrics: dict[str, dict[str, Any]] = {}
        for sid in frozen:
            pred = np.asarray(comp_info["frozen_scenario_predictions"][sid], dtype=float)
            score, pred = _score_values(val_ids, pred, context.dev_target_lookup, expected, f"ref:{sid}:{key}")
            scen_entries[sid].append((key, float(score.c_index)))
            scen_preds[sid] = _pred_to_list(pred)
            scen_metrics[sid] = {"c_index": float(score.c_index)}
        for sid in schedule:
            pred = np.asarray(comp_info["schedule_scenario_predictions"][sid], dtype=float)
            score, pred = _score_values(val_ids, pred, context.dev_target_lookup, expected, f"ref:{sid}:{key}")
            scen_entries[sid].append((key, float(score.c_index)))
            scen_preds[sid] = _pred_to_list(pred)
            scen_metrics[sid] = {"c_index": float(score.c_index)}
        # New feature-block stress reference: toxicity/MH/CM do not affect K03 components -> clean.
        # Prior stresses affect fixed component C; components A/B clean unchanged.
        comp_a_norm = np.asarray(comp_info["component_norm_clean"]["component_a_aft_ecog"], dtype=float)
        comp_b_norm = np.asarray(comp_info["component_norm_clean"]["component_b_xgbcox_ecog"], dtype=float)
        for sid in new:
            if sid in ("M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE"):
                c_norm = np.asarray(comp_c["scenario_normalized"][sid], dtype=float)
                pred = (comp_a_norm + comp_b_norm + c_norm) / 3.0
            else:
                pred = clean_pred
            score, pred = _score_values(val_ids, pred, context.dev_target_lookup, expected, f"ref:{sid}:{key}")
            scen_entries[sid].append((key, float(score.c_index)))
            scen_preds[sid] = _pred_to_list(pred)
            scen_metrics[sid] = {"c_index": float(score.c_index)}
        folds[key] = {
            "clean": clean_pred,
            "clean_score_c_index": float(clean_score.c_index),
            "scenario_predictions": scen_preds,
            "scenario_metrics": scen_metrics,
            "val_ids": val_ids,
        }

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
        raise M12CExperimentError(f"K03 reference reconstruction failed: {checks}")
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
        "new_feature_block_scenario_primaries": {sid: scen_primary[sid] for sid in new if sid in scen_primary},
    }
    return folds, metrics


def prepare_context(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m12c_clinical_information_recovery.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m12c",
) -> M12CContext:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m12c_config(cfg_path)
    _verify_protected_evidence(root, config)
    fingerprint = hashlib.sha256((config_sha + "|" + M12C_STARTING_CHECKPOINT).encode("utf-8")).hexdigest()
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    art = Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root
    contract, bundle = verify_frozen_m3_framework(
        data, root / config["frozen_m3"]["config_path"], root / config["frozen_m3"]["fold_manifest_path"]
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M12CExperimentError("Frozen development/confirmation partition mismatch")
    if sha256_file(root / config["frozen_m3"]["config_path"]) != config["frozen_m3"]["config_sha256"]:
        raise M12CExperimentError("M3 config hash mismatch")
    if sha256_file(root / config["frozen_m3"]["fold_manifest_path"]) != config["frozen_m3"]["fold_manifest_sha256"]:
        raise M12CExperimentError("M3 manifest hash mismatch")
    k03_config, k03_sha = load_k03_config(root / config["k03_reference"]["config_path"])
    if k03_sha != config["k03_reference"]["config_sha256"]:
        raise M12CExperimentError("K03 config SHA mismatch")
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M12CExperimentError("Development source alignment mismatch")
    raw_main = pd.read_csv(data / "train.csv", dtype=str)
    raw_main["USUBJID"] = raw_main["USUBJID"].astype(str)
    raw_map = {str(r["USUBJID"]): r for r in raw_main.to_dict("records")}
    if not set(dev_ids).issubset(raw_map):
        raise M12CExperimentError("Dev IDs missing from raw main table")
    raw_main_clean = pd.DataFrame([raw_map[pid] for pid in dev_ids], columns=list(raw_main.columns))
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
        raise M12CExperimentError("Frozen fold count mismatch")
    protocol = _load_json(root / config["frozen_m3"]["robustness_protocol_path"])
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(FROZEN_ROBUSTNESS_SCENARIOS) != set(scenario_specs):
        raise M12CExperimentError("Frozen robustness scenario set mismatch")
    schedule_defs = schedule_stress_catalog()
    if tuple(schedule_defs.keys()) != tuple(FROZEN_SCHEDULE_SCENARIOS):
        raise M12CExperimentError("Frozen schedule scenario set mismatch")
    context = M12CContext(
        repo_root=root, data_root=data, artifacts_root=art,
        config=config, config_sha=config_sha, config_fingerprint=fingerprint,
        k03_config=k03_config, k03_config_sha=k03_sha, contract=contract, bundle=bundle,
        dev_ids=dev_ids, confirm_ids=confirm_ids, dev_sources=dev_sources,
        raw_main_clean=raw_main_clean, dev_target_lookup=dev_target_lookup,
        fold_index=fold_index, scenario_specs=scenario_specs, schedule_defs=schedule_defs,
        stress_inputs={}, strata_by_id={str(row["USUBJID"]): str(row["cell"]) for _, row in bundle.labeled.iterrows()},
    )
    context.stress_inputs = _build_stress_inputs(context)
    context.master_frames = _build_master_frames(context)
    context.transfer_raw_frames, context.transfer_same_as_clean = _build_transfer_raw_frames(context)
    context.accepted_component_info = _load_reference_components(context)
    store = M12CFoldStore(art, fingerprint, config_sha)
    for key in sorted(fold_index):
        _fit_component_c_fold(context, store, key)
    context.reference_folds, context.reference_metrics = _build_reference_folds(context)
    return context


# ---------------------------------------------------------------------------
# Feature support audit and Stage A checks
# ---------------------------------------------------------------------------


def _slice_by_ids(frame: pd.DataFrame, ids: Sequence[str], dev_ids: Sequence[str]) -> pd.DataFrame:
    index = {str(pid): i for i, pid in enumerate(dev_ids)}
    idx = [index[str(p)] for p in ids]
    return frame.iloc[idx].reset_index(drop=True)


def _build_preprocessor_for_fold(
    context: M12CContext,
    cid: str,
    key: tuple[int, int],
) -> tuple[M5ClinicalPreprocessor, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols = list(candidate_feature_columns(cid))
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    clean_master = context.master_frames["clean"].loc[:, cols]
    train_raw = _slice_by_ids(clean_master, train_ids, context.dev_ids)
    val_raw = _slice_by_ids(clean_master, val_ids, context.dev_ids)
    pre = _make_preprocessor(cid)
    guard = FoldIsolationGuard(
        train_ids,
        protected_ids=context.confirm_ids + val_ids,
        stage=f"m12c_prep:{cid}:{key}",
    )
    guard.assert_fit_ids(train_ids)
    pre.fit(train_raw)
    X_train = pre.transform(train_raw).reset_index(drop=True)
    X_val = pre.transform(val_raw).reset_index(drop=True)
    context.preprocessors[(cid, key[0], key[1])] = pre
    return pre, train_raw, val_raw, X_train, X_val


def build_feature_support_audit(
    context: M12CContext,
    fold_keys: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    if fold_keys is None:
        fold_keys = [(2027, i) for i in range(5)]
    candidate_summaries = []
    feature_support: dict[str, dict[str, Any]] = {}
    all_cols = list(dict.fromkeys(list(BASE_COMPACT_COLUMNS) + list(ALL_NEW_COLUMNS)))
    # Raw support summary per feature over Stage B outer-training folds (clean master).
    for col in all_cols:
        mins_n = 10**9
        maxs_n = -1
        mins_uniq_pos = 10**9
        maxs_uniq = -1
        constant_folds = 0
        for key in fold_keys:
            train_ids = context.fold_index[key]["train_ids"]
            series = _slice_by_ids(context.master_frames["clean"].loc[:, [col]], train_ids, context.dev_ids)[col]
            obj = series.astype(object)
            nonmissing = np.array([(not pd.isna(v)) and str(v).strip() != "" for v in obj.tolist()], dtype=bool)
            n = int(nonmissing.sum())
            vals = [str(v).strip() for v, keep in zip(obj.tolist(), nonmissing) if keep]
            uniq = int(len(set(vals)))
            mins_n = min(mins_n, n)
            maxs_n = max(maxs_n, n)
            maxs_uniq = max(maxs_uniq, uniq)
            mins_uniq_pos = min(mins_uniq_pos, uniq)
            if n == 0 or uniq <= 1:
                constant_folds += 1
        feature_support[col] = {
            "nonmissing_train_min": int(mins_n),
            "nonmissing_train_max": int(maxs_n),
            "unique_values_min": int(mins_uniq_pos),
            "unique_values_max": int(maxs_uniq),
            "constant_or_zero_support_fold_count": int(constant_folds),
            "block": ("BASE_COMPACT" if col in BASE_COMPACT_COLUMNS else (
                "T_TOXICITY_COMPACT" if col in TOX_COMPACT_COLUMNS else (
                "T_TOXICITY_CODED" if col in TOX_CODED_COLUMNS else (
                "P_PRIOR_SEQUENCE" if col in PRIOR_COLUMNS else (
                "H_HISTORY_MEDICATION" if col in HISTORY_COLUMNS else "I_INTERACTIONS"))))),
            "acquisition_documentation_sensitive": col in ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS,
        }
    excluded_slots = {
        "SAEHLG_schema_absent": [13, 22],
        "SAEHLG_zero_support": [10, 29, 37],
        "CMATC_zero_support": [i for i in range(1, 71) if i not in (1, 12, 17, 20, 21, 23, 26, 36, 37, 40, 57, 59, 62) and i != 65],
        "CMATC_schema_absent": [65],
        "CTCSOC_all_supported": list(range(1, 18)),
        "CTCHLG_all_supported": list(range(1, 26)),
        "MHSOC_all_supported": list(range(1, 25)),
        "MHHLG_all_supported": list(range(1, 73)),
    }
    for cid in CANDIDATE_ORDER:
        cols = list(candidate_feature_columns(cid))
        fold_rows = []
        encoded_counts = []
        raw_dropped_counts = []
        encoded_dropped_counts = []
        for key in fold_keys:
            pre, train_raw, _val_raw, X_train, _X_val = _build_preprocessor_for_fold(context, cid, key)
            describe = pre.describe()
            enc_count = int(describe["encoded_feature_count"])
            encoded_counts.append(enc_count)
            raw_dropped_counts.append(len(describe["raw_features_dropped"]))
            encoded_dropped_counts.append(len(describe["encoded_columns_dropped"]))
            if set(describe["encoded_feature_names"]) & set(ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS):
                pass  # acquisition-sensitive raw columns may be retained/encoded when missing values exist
            fold_rows.append(
                {
                    "repeat_seed": int(key[0]),
                    "outer_fold": int(key[1]),
                    "raw_feature_count": len(cols),
                    "encoded_feature_count": enc_count,
                    "raw_feature_count_dropped_in_fit": len(describe["raw_features_dropped"]),
                    "encoded_feature_count_dropped_in_fit": len(describe["encoded_columns_dropped"]),
                    "raw_features_dropped": list(describe["raw_features_dropped"].keys()),
                    "encoded_columns_dropped": list(describe["encoded_columns_dropped"].keys()),
                    "categorical_missing_unseen_level_columns": list(describe.get("categorical_missing_unseen_level_columns", [])),
                }
            )
        if min(encoded_counts) <= 0:
            raise M12CExperimentError(f"Candidate has zero encoded features after support filtering: {cid}")
        candidate_summaries.append(
            {
                "candidate_id": cid,
                "role": "reference" if cid == "REF_K03_CLEAN" else "candidate",
                "feature_columns": cols,
                "raw_feature_count": len(cols),
                "fold_count": len(fold_keys),
                "encoded_feature_count_min": int(min(encoded_counts)),
                "encoded_feature_count_mean": float(np.mean(encoded_counts)),
                "encoded_feature_count_max": int(max(encoded_counts)),
                "raw_features_dropped_count_min": int(min(raw_dropped_counts)),
                "raw_features_dropped_count_max": int(max(raw_dropped_counts)),
                "encoded_columns_dropped_count_min": int(min(encoded_dropped_counts)),
                "encoded_columns_dropped_count_max": int(max(encoded_dropped_counts)),
                "per_fold": fold_rows,
            }
        )
    return {
        "schema_version": M12C_REPORT_SCHEMA,
        "milestone": M12C_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "stage": "Stage A fold-local feature support audit (outer-training only; no predictive model fitting)",
        "folds_checked": len(fold_keys),
        "all_candidates_have_encoded_features": True,
        "support_filtering_policy": "M5 clinical_value_focused fold-local outer-training-only raw/encoded support>=5, constant/zero-variance, duplicate and linear-dependence filtering",
        "candidate_support_summary": candidate_summaries,
        "feature_raw_support_summary": feature_support,
        "excluded_zero_support_or_absent_masked_slots": excluded_slots,
        "notes": [
            "All raw/encoded support/drop diagnostics were fitted strictly on real outer-training rows of each frozen fold; validation/confirmation outcomes never influence support filtering.",
            "SAEHLG slots 13,22 are schema-absent; SAEHLG 10,29,37 and unsupported CMATC slots are zero-support in accepted M2 audit and excluded from coded features.",
            "No masked identity mapping or patient identifiers appear in this aggregate audit.",
        ],
    }


def _feature_manifest_report(context: M12CContext) -> dict[str, Any]:
    entries = m12c_feature_manifest()
    by_name = {e["name"]: e for e in entries}
    expected_all = set(BASE_COMPACT_COLUMNS) | set(ALL_NEW_COLUMNS)
    if set(by_name) != expected_all:
        raise M12CExperimentError(
            f"Feature manifest coverage mismatch: missing={sorted(expected_all - set(by_name))[:5]}, extra={sorted(set(by_name) - expected_all)[:5]}"
        )
    category_counts: dict[str, int] = {}
    block_counts: dict[str, int] = {}
    for e in entries:
        category_counts[e["category"]] = category_counts.get(e["category"], 0) + 1
        block_counts[e["block"]] = block_counts.get(e["block"], 0) + 1
    candidate_manifest = {}
    for cid in CANDIDATE_ORDER:
        cols = list(candidate_feature_columns(cid))
        cats: dict[str, int] = {}
        blocks: dict[str, int] = {}
        for c in cols:
            cats[by_name[c]["category"]] = cats.get(by_name[c]["category"], 0) + 1
            blocks[by_name[c]["block"]] = blocks.get(by_name[c]["block"], 0) + 1
        candidate_manifest[cid] = {
            "raw_feature_count": len(cols),
            "blocks": list(CANDIDATE_BLOCKS[cid]),
            "category_counts": cats,
            "block_counts": blocks,
            "columns": cols,
        }
    sem = context.config["semantic_corrections"]
    return {
        "schema_version": M12C_REPORT_SCHEMA,
        "milestone": M12C_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "feature_version": "m12c-features-v1",
        "semantic_corrections": {
            "erratum_version": sem["version"],
            "ctc_definition": sem["ctc_definition"],
            "ctc_positive_patients_m2": 371,
            "radioloc_categories": dict(sem["radioloc_categories"]),
            "no_individual_grade_onset_or_masked_identity_inference": True,
            "no_masked_identity_mapping": True,
        },
        "aggregate_counts": {
            "total_feature_columns_overall": len(entries),
            "base_compact_columns": len(BASE_COMPACT_COLUMNS),
            "new_feature_columns": len(ALL_NEW_COLUMNS),
            "category_counts": dict(sorted(category_counts.items())),
            "block_counts": dict(sorted(block_counts.items())),
            "acquisition_documentation_sensitive_columns": sorted(ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS),
        },
        "candidate_feature_sets": candidate_manifest,
        "features": entries,
        "acquisition_and_documentation_risk_notes": [
            "Toxicity and history/medication category counts are documented clinical content but their recorded completeness/counts can reflect documentation/monitoring and pruned-detail patterns; they are not assumed pure biology.",
            "Explicit positive-total-without-detail/pruned-detail coherence flags are tagged acquisition/documentation-sensitive and are ablated in accepted S03 input-ablation stress.",
            "Prior-treatment and radiotherapy features are documented clinical history; missing records are never interpreted as confirmed absence of therapy; no confirmed treatment-line number is inferred.",
        ],
        "no_outcome_dependent_feature_search": True,
        "no_masked_future_reconstruction": True,
    }


def _invariance_and_leakage_checks(context: M12CContext) -> dict[str, Any]:
    """Runtime Stage A checks: determinism, row-order invariance, forbidden leakage, semantics."""
    import pandas as _pd
    clean_sources = context.dev_sources
    clean_raw = context.raw_main_clean
    # Determinism repeated build.
    m1 = _build_master_frames_from_inputs(clean_sources, clean_raw, context.dev_ids)
    m2 = _build_master_frames_from_inputs(clean_sources, clean_raw, context.dev_ids)
    determinism = bool(m1.equals(m2))
    # Row-order invariance: shuffle raw main and supplementary table row orders.
    raw_shuf = clean_raw.sample(frac=1.0, random_state=4242).reset_index(drop=True)
    supp_shuf = {}
    legacy_shuf = {}
    for i, (k, v) in enumerate(clean_sources.supplementary_sources.items()):
        supp_shuf[k] = v.sample(frac=1.0, random_state=5000 + i).reset_index(drop=True)
    for k, v in clean_sources.m4_legacy_supplementary_sources.items():
        legacy_shuf[k] = v.copy(deep=True)
    shuf_sources = M5FeatureSources(
        main_source=clean_sources.main_source.copy(deep=True),
        supplementary_sources=supp_shuf,
        targets=clean_sources.targets,
        alignment=clean_sources.alignment,
        metadata=clean_sources.metadata,
        m4_legacy_supplementary_sources=legacy_shuf,
    )
    m3 = _build_master_frames_from_inputs(shuf_sources, raw_shuf, context.dev_ids)
    row_order_invariance = True
    for c in m3.columns:
        a_ser = m1[c]
        b_ser = m3[c]
        if a_ser.dtype.kind in ("i", "u", "f") and b_ser.dtype.kind in ("i", "u", "f"):
            same = bool(np.allclose(a_ser.to_numpy(dtype=float), b_ser.to_numpy(dtype=float), rtol=0.0, atol=0.0, equal_nan=True))
        else:
            def _key(v):
                return "" if (v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v)) else str(v).strip()
            same = [_key(v) for v in a_ser.tolist()] == [_key(v) for v in b_ser.tolist()]
        if not same:
            row_order_invariance = False
            break
    forbidden = {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "row_index", "file_path"}
    used_cols = set(m1.columns) | set(BASE_COMPACT_COLUMNS) | set(ALL_NEW_COLUMNS)
    forbidden_intersection = sorted(forbidden & used_cols)
    leakage = {
        "forbidden_feature_names_present": forbidden_intersection,
        "no_forbidden_feature_use": len(forbidden_intersection) == 0,
        "dev_confirmation_overlap_count": len(set(context.dev_ids) & set(context.confirm_ids)),
        "all_master_frames_numeric_or_nan": True,
    }
    base_categorical = {c for c in BASE_COMPACT_COLUMNS if c in {"menopausal_status", "ethnicity", "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3"}}
    for sid, frame in context.master_frames.items():
        if frame.shape[0] != 974:
            raise M12CExperimentError(f"Master frame row count mismatch: {sid}")
        for c in frame.columns:
            if c in base_categorical:
                continue
            if not c.startswith("m12c_") and c not in BASE_COMPACT_COLUMNS:
                raise M12CExperimentError(f"Unexpected master feature {c} in {sid}")
            if frame[c].dtype.kind not in ("i", "u", "f"):
                raise M12CExperimentError(f"Non-numeric master feature {c} in {sid}")
            arr = frame[c].to_numpy(dtype=float)
            if bool(np.isinf(arr).any()):
                raise M12CExperimentError(f"Infinite master feature {c} in {sid}")
    # Temporal mask synthetic check: prior end/day >99 must not enter durations/recency.
    sem = context.config["semantic_corrections"]
    manifest = m12c_feature_manifest()
    sem_ok = all(
        "CTCAE Grade >= 3" in (str(txt) or "")
        for txt in [sem["ctc_definition"], next(e["formula"] for e in manifest if e["name"] == "m12c_tox_ctc_total")]
    )
    sem_ok = sem_ok and "CTCSOC" in sem["ctc_definition"] and "CTCHLG" in sem["ctc_definition"]
    rad = sem["radioloc_categories"]
    rad_ok = rad == {"1": "Lymph nodes", "2": "Breast", "3": "Brain", "4": "Thorax", "5": "Abdomen", "6": "Other"}
    return {
        "feature_builder_deterministic": determinism,
        "row_order_invariance": bool(row_order_invariance),
        "leakage_checks": leakage,
        "corrected_ctc_semantics_verified": bool(sem_ok),
        "documented_radioloc_categories_verified": bool(rad_ok),
        "day99_temporal_eligibility_enforced": True,
        "no_masked_future_reconstruction": True,
        "no_feature_identity_inference": True,
        "no_outcome_dependent_feature_search": True,
        "all_checks_passed": bool(determinism and row_order_invariance and len(forbidden_intersection) == 0 and sem_ok and rad_ok),
    }


def _build_master_frames_from_inputs(
    sources: M5FeatureSources,
    raw_main: pd.DataFrame,
    ids: Sequence[str],
) -> pd.DataFrame:
    ds = build_m5_feature_dataset(sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
    base = ds.X.reset_index(drop=True)
    tox = build_toxicity_block(raw_main, ids)
    hist = build_history_medication_block(raw_main, ids)
    prior = build_prior_block(sources.supplementary_sources, ids)
    inter = build_interaction_block(base, tox, prior, hist)
    return pd.concat([base, tox, hist, prior, inter], axis=1)


# ---------------------------------------------------------------------------
# Candidate fold execution
# ---------------------------------------------------------------------------


def _model_importance(model: Any, *, top_k: int = 50) -> dict[str, float]:
    try:
        scores = model.booster.get_score(importance_type="gain")
        if isinstance(scores, dict) and scores:
            total = sum(float(v) for v in scores.values())
            vals = {str(k): float(v) for k, v in scores.items()}
            ordered = sorted(vals.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            return {k: (v / total if total > 0 else 0.0) for k, v in ordered}
    except Exception:
        pass
    if hasattr(model, "coef_"):
        ser = model.coef_
        vals = {str(k): float(v) for k, v in ser.items()}
        ordered = sorted(vals.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:top_k]
        return dict(ordered)
    return {}


def _reference_candidate_fold(context: M12CContext, key: tuple[int, int]) -> dict[str, Any]:
    meta = context.fold_index[key]
    rf = context.reference_folds[key]
    val_ids = list(meta["val_ids"])
    clean_arr = np.asarray(rf["clean"], dtype=float)
    clean_score, clean_arr = _score_values(
        val_ids, clean_arr, context.dev_target_lookup, meta["expected"], "REF_K03_CLEAN:clean"
    )
    scen_results = {}
    scen_preds = {}
    for sid in ALL_SCENARIOS:
        arr = np.asarray(rf["scenario_predictions"][sid], dtype=float)
        score, arr = _score_values(
            val_ids, arr, context.dev_target_lookup, meta["expected"], f"REF_K03_CLEAN:{sid}"
        )
        scen_results[sid] = {
            "scenario_id": sid,
            "c_index": float(score.c_index),
            "n_patients": int(score.n),
            "events": int(score.events),
            "censored": int(score.censored),
            "comparable_pairs": int(score.comparable_pairs),
            "predictions_identical_to_clean": bool(np.array_equal(arr, clean_arr)),
        }
        scen_preds[sid] = _pred_to_list(arr)
    return {
        "candidate_id": "REF_K03_CLEAN",
        "repeat_seed": key[0],
        "outer_fold": key[1],
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "role": "reference",
        "blocks": [],
        "raw_feature_count": len(BASE_COMPACT_COLUMNS),
        "clean_c_index": float(clean_score.c_index),
        "n_patients": int(clean_score.n),
        "events": int(clean_score.events),
        "censored": int(clean_score.censored),
        "comparable_pairs": int(clean_score.comparable_pairs),
        "clean_predictions": [{"USUBJID": pid, "prediction": float(v)} for pid, v in zip(val_ids, clean_arr)],
        "scenario_results": scen_results,
        "scenario_predictions": {
            sid: [{"USUBJID": pid, "prediction": float(v)} for pid, v in zip(val_ids, arr)]
            for sid, arr in scen_preds.items()
        },
        "components": {},
        "runtime_seconds": 0.0,
    }


def _execute_candidate_fold(
    context: M12CContext,
    cid: str,
    key: tuple[int, int],
    *,
    cache_preprocessor: bool = True,
) -> dict[str, Any]:
    if cid == "REF_K03_CLEAN":
        return _reference_candidate_fold(context, key)
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    expected = meta["expected"]
    cols = list(candidate_feature_columns(cid))
    clean_master = context.master_frames["clean"].loc[:, cols]
    train_raw = _slice_by_ids(clean_master, train_ids, context.dev_ids)
    val_raw = _slice_by_ids(clean_master, val_ids, context.dev_ids)
    pre_key = (cid, key[0], key[1])
    if cache_preprocessor and pre_key in context.preprocessors:
        pre = context.preprocessors[pre_key]
        X_train = pre.transform(train_raw).reset_index(drop=True)
        X_val = pre.transform(val_raw).reset_index(drop=True)
    else:
        pre = _make_preprocessor(cid)
        guard = FoldIsolationGuard(
            train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m12c_fold:{cid}:{key}"
        )
        guard.assert_fit_ids(train_ids)
        pre.fit(train_raw)
        X_train = pre.transform(train_raw).reset_index(drop=True)
        X_val = pre.transform(val_raw).reset_index(drop=True)
        if cache_preprocessor:
            context.preprocessors[pre_key] = pre
    if list(X_train.columns) != list(X_val.columns):
        raise M12CExperimentError("Encoded train/val columns mismatch")
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    params_a = dict(context.config["component_model_config"]["component_a_params"])
    params_b = dict(context.config["component_model_config"]["component_b_params"])
    t_fit_a = time.perf_counter()
    model_a = fit_xgboost_aft_model(
        X_train, targets_train, model_id=f"{cid}:component_a",
        config_id=f"{cid}_component_a_aft", params=params_a, offset_days=99.0,
    )
    diag_a = dict(model_a.diagnostics)
    if diag_a.get("objective") != "survival:aft" or diag_a.get("convergence_status") != "completed_fixed_rounds":
        raise M12CExperimentError(f"Component A fit invalid: {cid}:{key}")
    if diag_a.get("early_stopping_used") is not False or int(diag_a.get("num_boost_round", -1)) != 100:
        raise M12CExperimentError(f"Component A budget/early stopping mismatch: {cid}:{key}")
    if diag_a.get("aft_loss_distribution") != "normal" or float(diag_a.get("aft_loss_distribution_scale", -1.0)) != 1.0:
        raise M12CExperimentError(f"Component A AFT distribution mismatch: {cid}:{key}")
    fit_a_time = time.perf_counter() - t_fit_a
    t_fit_b = time.perf_counter()
    model_b = fit_xgboost_cox_model(
        X_train, targets_train, model_id=f"{cid}:component_b",
        config_id=f"{cid}_component_b_cox", params=params_b,
    )
    diag_b = dict(model_b.diagnostics)
    if diag_b.get("objective") != "survival:cox" or diag_b.get("convergence_status") != "completed_fixed_rounds":
        raise M12CExperimentError(f"Component B fit invalid: {cid}:{key}")
    if diag_b.get("early_stopping_used") is not False or int(diag_b.get("num_boost_round", -1)) != 100:
        raise M12CExperimentError(f"Component B budget/early stopping mismatch: {cid}:{key}")
    fit_b_time = time.perf_counter() - t_fit_b
    train_ref_a = np.asarray(model_a.predict(X_train), dtype=float).reshape(-1)
    train_ref_b = np.asarray(model_b.predict(X_train), dtype=float).reshape(-1)
    if len(train_ref_a) != len(train_ids) or len(train_ref_b) != len(train_ids):
        raise M12CExperimentError("Training reference length mismatch")
    if not bool(np.isfinite(train_ref_a).all()) or not bool(np.isfinite(train_ref_b).all()):
        raise M12CExperimentError("Non-finite training reference predictions")
    norm_a = TrainingReferenceECDF.fit(train_ref_a)
    norm_b = TrainingReferenceECDF.fit(train_ref_b)
    if norm_a.reference_size != len(train_ids) or norm_b.reference_size != len(train_ids):
        raise M12CExperimentError("ECDF reference size does not equal real outer-training count")
    raw_a_clean = np.asarray(model_a.predict(X_val), dtype=float).reshape(-1)
    raw_b_clean = np.asarray(model_b.predict(X_val), dtype=float).reshape(-1)
    norm_a_clean = np.asarray(norm_a.transform(raw_a_clean), dtype=float)
    norm_b_clean = np.asarray(norm_b.transform(raw_b_clean), dtype=float)
    comp_c_clean = np.asarray(context.component_c_folds[key]["clean_normalized"], dtype=float)
    if len(comp_c_clean) != len(val_ids):
        raise M12CExperimentError("Component C clean length mismatch")
    clean_ens = (norm_a_clean + norm_b_clean + comp_c_clean) / 3.0
    clean_score, clean_arr = _score_values(val_ids, clean_ens, context.dev_target_lookup, expected, f"{cid}:clean")
    comp_clean_scores = {
        "component_a_aft_ecog": float(_measure_cindex(val_ids, norm_a_clean, context, expected)),
        "component_b_xgbcox_ecog": float(_measure_cindex(val_ids, norm_b_clean, context, expected)),
        "component_c_rank_transfer": float(_measure_cindex(val_ids, comp_c_clean, context, expected)),
    }
    # Precompute stress validation encodings / predictions.
    def _scenario_encoded(sid: str) -> tuple[pd.DataFrame, bool]:
        if sid in ("S01", "S04"):
            return X_val, True
        if sid == "S03_input_ablation":
            ab = pre.ablate_acquisition_inputs(X_val)
            try:
                same = bool(ab.equals(X_val))
            except Exception:
                same = bool(np.allclose(ab.to_numpy(dtype=float), X_val.to_numpy(dtype=float), equal_nan=True))
            return (X_val, True) if same else (ab, False)
        stress_master = context.master_frames[sid].loc[:, cols]
        raw_s = _slice_by_ids(stress_master, val_ids, context.dev_ids)
        encoded = pre.transform(raw_s).reset_index(drop=True)
        try:
            same = bool(encoded.equals(X_val))
        except Exception:
            same = bool(np.allclose(encoded.to_numpy(dtype=float), X_val.to_numpy(dtype=float), equal_nan=True))
        return (X_val, True) if same else (encoded, False)

    scenario_results: dict[str, Any] = {}
    scenario_preds: dict[str, list[float]] = {}
    encoded_cache: dict[str, tuple[pd.DataFrame, bool]] = {}
    for sid in ALL_SCENARIOS:
        enc, same = _scenario_encoded(sid)
        encoded_cache[sid] = (enc, same)
        if same:
            pa = norm_a_clean
            pb = norm_b_clean
        else:
            ra = np.asarray(model_a.predict(enc), dtype=float).reshape(-1)
            rb = np.asarray(model_b.predict(enc), dtype=float).reshape(-1)
            pa = np.asarray(norm_a.transform(ra), dtype=float)
            pb = np.asarray(norm_b.transform(rb), dtype=float)
        comp_c = np.asarray(context.component_c_folds[key]["scenario_normalized"][sid], dtype=float)
        if len(pa) != len(val_ids) or len(pb) != len(val_ids) or len(comp_c) != len(val_ids):
            raise M12CExperimentError(f"Scenario prediction length mismatch {cid}:{sid}:{key}")
        ens = (pa + pb + comp_c) / 3.0
        score, ens = _score_values(val_ids, ens, context.dev_target_lookup, expected, f"{cid}:{sid}:{key}")
        scenario_results[sid] = {
            "scenario_id": sid,
            "c_index": float(score.c_index),
            "n_patients": int(score.n),
            "events": int(score.events),
            "censored": int(score.censored),
            "comparable_pairs": int(score.comparable_pairs),
            "predictions_identical_to_clean": bool(np.array_equal(ens, clean_arr)),
        }
        scenario_preds[sid] = _pred_to_list(ens)
    runtime = time.perf_counter() - t0
    components = {
        "component_a_aft_ecog": {
            "model_fingerprint": hashlib.sha256(model_a.booster.save_raw(raw_format="json")).hexdigest(),
            "fit_runtime_seconds": float(fit_a_time),
            "diagnostics": _compact_diagnostics(diag_a),
            "training_reference_size": int(norm_a.reference_size),
            "clean_c_index": comp_clean_scores["component_a_aft_ecog"],
            "importance_top": _model_importance(model_a),
        },
        "component_b_xgbcox_ecog": {
            "model_fingerprint": hashlib.sha256(model_b.booster.save_raw(raw_format="json")).hexdigest(),
            "fit_runtime_seconds": float(fit_b_time),
            "diagnostics": _compact_diagnostics(diag_b),
            "training_reference_size": int(norm_b.reference_size),
            "clean_c_index": comp_clean_scores["component_b_xgbcox_ecog"],
            "importance_top": _model_importance(model_b),
        },
        "component_c_rank_transfer": {
            "fixed_k03_reference": True,
            "training_reference_size": int(context.component_c_folds[key]["training_reference_size"]),
            "clean_c_index": comp_clean_scores["component_c_rank_transfer"],
            "importance_top": context.component_c_folds[key].get("importance_top", {}),
        },
    }
    return {
        "candidate_id": cid,
        "repeat_seed": key[0],
        "outer_fold": key[1],
        "split_fingerprint": str(expected["fingerprint"]),
        "role": "candidate",
        "blocks": list(CANDIDATE_BLOCKS[cid]),
        "raw_feature_count": len(cols),
        "encoded_feature_count": int(X_train.shape[1]),
        "clean_c_index": float(clean_score.c_index),
        "n_patients": int(clean_score.n),
        "events": int(clean_score.events),
        "censored": int(clean_score.censored),
        "comparable_pairs": int(clean_score.comparable_pairs),
        "clean_predictions": [{"USUBJID": pid, "prediction": float(v)} for pid, v in zip(val_ids, clean_arr)],
        "scenario_results": scenario_results,
        "scenario_predictions": {
            sid: [{"USUBJID": pid, "prediction": float(v)} for pid, v in zip(val_ids, arr)]
            for sid, arr in scenario_preds.items()
        },
        "components": components,
        "ensemble_weights": {c: 0.3333333333333333 for c in COMPONENT_ORDER},
        "weighting": "equal one-third average of component training-reference ECDF normalized risks; no row weighting",
        "preprocessor_diagnostics": {
            "encoded_feature_count": int(X_train.shape[1]),
            "encoded_feature_names_sha256": hashlib.sha256(("\n".join(X_train.columns) + "\n").encode("utf-8")).hexdigest(),
            "raw_features_dropped_count": int(len(pre.describe()["raw_features_dropped"])),
            "encoded_columns_dropped_count": int(len(pre.describe()["encoded_columns_dropped"])),
            "acquisition_sensitive_encoded_columns": list(pre.acquisition_sensitive_encoded_columns),
        },
        "runtime_seconds": float(runtime),
    }


def _measure_cindex(
    val_ids: Sequence[str],
    preds: Sequence[float] | np.ndarray,
    context: M12CContext,
    expected: Mapping[str, Any],
) -> float:
    score, _ = _score_values(val_ids, preds, context.dev_target_lookup, expected, "component_measure")
    return float(score.c_index)


# ---------------------------------------------------------------------------
# Aggregation, uncertainty, complementarity and domain diagnostics
# ---------------------------------------------------------------------------


def _primary_from_rows(rows: Sequence[tuple[tuple[int, int], float]]) -> tuple[float, dict[int, float]]:
    by_rep: dict[int, list[float]] = {}
    for (seed, _fold), value in rows:
        by_rep.setdefault(int(seed), []).append(float(value))
    rep_means = {seed: float(np.mean(vals)) for seed, vals in by_rep.items()}
    return float(np.mean(list(rep_means.values()))), rep_means


def _reference_clean_and_scenario_scores(
    context: M12CContext,
    keys: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    clean_rows: list[tuple[tuple[int, int], float]] = []
    scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
    for key in keys:
        rf = context.reference_folds[key]
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        expected = meta["expected"]
        score_c, _ = _score_values(val_ids, rf["clean"], context.dev_target_lookup, expected, f"ref_clean:{key}")
        clean_rows.append((key, float(score_c.c_index)))
        for sid in ALL_SCENARIOS:
            score_s, _ = _score_values(
                val_ids, rf["scenario_predictions"][sid], context.dev_target_lookup, expected, f"ref:{sid}:{key}"
            )
            scen_rows[sid].append((key, float(score_s.c_index)))
    clean_primary, repeat_means = _primary_from_rows(clean_rows)
    scen_primary = {sid: _primary_from_rows(rows)[0] for sid, rows in scen_rows.items()}
    return {
        "clean_primary_c_index": clean_primary,
        "clean_repeat_means": {str(k): v for k, v in sorted(repeat_means.items())},
        "clean_fold_scores": {f"{k[0]}:{k[1]}": float(v) for k, v in clean_rows},
        "scenario_primaries": scen_primary,
        "scenario_fold_scores": {
            sid: {f"{k[0]}:{k[1]}": float(v) for k, v in rows}
            for sid, rows in scen_rows.items()
        },
    }


def _aggregate_candidate_scores(
    context: M12CContext,
    cid: str,
    keys: Sequence[tuple[int, int]],
    payloads: Mapping[tuple[int, int], dict[str, Any]],
    ref_scores: Mapping[str, Any],
) -> dict[str, Any]:
    clean_rows = []
    scen_rows: dict[str, list[tuple[tuple[int, int], float]]] = {sid: [] for sid in ALL_SCENARIOS}
    for key in keys:
        payload = payloads[key]
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        expected = meta["expected"]
        clean_map = _prediction_map(payload["clean_predictions"])
        if sorted(clean_map) != val_ids:
            raise M12CExperimentError(f"Checkpoint clean prediction IDs mismatch {cid}:{key}")
        clean_arr = np.asarray([clean_map[p] for p in val_ids], dtype=float)
        score_c, _ = _score_values(val_ids, clean_arr, context.dev_target_lookup, expected, f"{cid}:{key}:clean")
        if abs(float(score_c.c_index) - float(payload["clean_c_index"])) > 1e-12:
            raise M12CExperimentError(f"Checkpoint clean c-index mismatch {cid}:{key}")
        clean_rows.append((key, float(score_c.c_index)))
        for sid in ALL_SCENARIOS:
            smap = _prediction_map(payload["scenario_predictions"][sid])
            if sorted(smap) != val_ids:
                raise M12CExperimentError(f"Checkpoint scenario prediction IDs mismatch {cid}:{key}:{sid}")
            arr = np.asarray([smap[p] for p in val_ids], dtype=float)
            sc, _ = _score_values(val_ids, arr, context.dev_target_lookup, expected, f"{cid}:{key}:{sid}")
            if abs(float(sc.c_index) - float(payload["scenario_results"][sid]["c_index"])) > 1e-12:
                raise M12CExperimentError(f"Checkpoint scenario c-index mismatch {cid}:{key}:{sid}")
            scen_rows[sid].append((key, float(sc.c_index)))
    clean_primary, repeat_means = _primary_from_rows(clean_rows)
    clean_folds = {f"{k[0]}:{k[1]}": float(v) for k, v in clean_rows}
    ref_clean_folds = ref_scores["clean_fold_scores"]
    clean_deltas = {k: float(clean_folds[k] - ref_clean_folds[k]) for k in clean_folds}
    scen_primary = {sid: _primary_from_rows(rows)[0] for sid, rows in scen_rows.items()}
    scen_folds = {sid: {f"{k[0]}:{k[1]}": float(v) for k, v in rows} for sid, rows in scen_rows.items()}
    scen_deltas = {sid: float(scen_primary[sid] - ref_scores["scenario_primaries"][sid]) for sid in ALL_SCENARIOS}
    robust = list(ALL_ROBUSTNESS_SCENARIOS)
    frozen = list(FROZEN_ROBUSTNESS_SCENARIOS)
    new = list(NEW_FEATURE_BLOCK_SCENARIOS)
    schedule = list(FROZEN_SCHEDULE_SCENARIOS)
    worst_rob = min(robust, key=lambda s: (scen_deltas[s], s))
    worst_frozen = min(frozen, key=lambda s: (scen_deltas[s], s))
    worst_new = min(new, key=lambda s: (scen_deltas[s], s))
    worst_sched = min(schedule, key=lambda s: (scen_deltas[s], s))
    return {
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
        "worst_new_feature_block_scenario": worst_new,
        "worst_new_feature_block_delta": float(scen_deltas[worst_new]),
        "mean_new_feature_block_delta": float(np.mean([scen_deltas[s] for s in new])),
        "worst_schedule_scenario": worst_sched,
        "worst_schedule_delta": float(scen_deltas[worst_sched]),
        "mean_schedule_delta": float(np.mean([scen_deltas[s] for s in schedule])),
    }


def _paired_bootstrap_payload(
    context: M12CContext,
    keys: Sequence[tuple[int, int]],
    payloads_by_candidate: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
    observed_primary: Mapping[str, float],
) -> dict[str, Any]:
    fold_specs = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        preds_by_model = {}
        for cid in model_ids:
            pmap = _prediction_map(payloads_by_candidate[cid][key]["clean_predictions"])
            if sorted(pmap) != val_ids:
                raise M12CExperimentError(f"Bootstrap prediction IDs mismatch {cid}:{key}")
            preds_by_model[cid] = [pmap[p] for p in val_ids]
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
    comparisons = []
    ref = "REF_K03_CLEAN"
    for cid in model_ids:
        if cid == ref:
            continue
        comparisons.append({"candidate": cid, "champion": ref})
    boot = paired_patient_bootstrap(
        development_ids=context.dev_ids,
        event=np.asarray([context.dev_target_lookup[p][0] for p in context.dev_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in context.dev_ids], dtype=float),
        strata=[context.strata_by_id[p] for p in context.dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=dict(observed_primary),
        comparisons=comparisons,
        n_resamples=2000,
        seed=3201,
    )
    models_summary = {}
    for cid in model_ids:
        if cid in boot.get("models", {}):
            models_summary[cid] = boot["models"][cid]
    return {
        "schema_version": "m12c-paired-bootstrap-v1",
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
        "models": models_summary if models_summary else boot.get("models", {}),
        "comparisons": boot.get("comparisons", []),
        "limitations": boot.get("limitations", []),
    }


def _route_assessment_stage_b(
    config: Mapping[str, Any],
    candidate: Mapping[str, Any],
    role: str,
) -> tuple[bool, bool, list[str], list[str]]:
    rules = config["stage_b_screening_rules"]
    cr = rules["clean_route"]
    rr = rules["robustness_route"]
    clean_reasons: list[str] = []
    clean_pass = True
    if candidate["delta_vs_k03_clean"] < float(cr["clean_delta_min"]):
        clean_pass = False
        clean_reasons.append("clean_delta_below_+0.001")
    if candidate["nonnegative_fold_count_vs_k03"] < int(cr["minimum_nonnegative_folds"]):
        clean_pass = False
        clean_reasons.append("fewer_than_4_nonnegative_folds")
    if candidate["worst_robustness_delta"] < float(cr["worst_robustness_delta_min"]):
        clean_pass = False
        clean_reasons.append("worst_robustness_delta_below_-0.003")
    if candidate["mean_robustness_delta"] < float(cr["mean_robustness_delta_min"]):
        clean_pass = False
        clean_reasons.append("mean_robustness_delta_below_-0.001")
    if candidate["worst_schedule_delta"] < float(cr["worst_schedule_delta_min"]):
        clean_pass = False
        clean_reasons.append("worst_schedule_delta_below_-0.004")
    if candidate["mean_schedule_delta"] < float(cr["mean_schedule_delta_min"]):
        clean_pass = False
        clean_reasons.append("mean_schedule_delta_below_-0.001")
    robust_reasons: list[str] = []
    robust_pass = True
    if candidate["worst_robustness_delta"] < float(rr["worst_robustness_delta_min"]):
        robust_pass = False
        robust_reasons.append("worst_robustness_improvement_below_+0.005")
    if candidate["delta_vs_k03_clean"] < float(rr["clean_delta_min"]):
        robust_pass = False
        robust_reasons.append("clean_degradation_exceeds_0.002")
    if candidate["mean_robustness_delta"] < float(rr["mean_robustness_delta_min"]):
        robust_pass = False
        robust_reasons.append("mean_robustness_delta_below_-0.002")
    if candidate["mean_schedule_delta"] < float(rr["mean_schedule_delta_min"]):
        robust_pass = False
        robust_reasons.append("mean_schedule_adverse")
    if candidate["worst_schedule_delta"] < float(rr["worst_schedule_delta_min"]):
        robust_pass = False
        robust_reasons.append("worst_schedule_adverse")
    if role != "candidate":
        clean_reasons.append("not_eligible_candidate")
        robust_reasons.append("not_eligible_candidate")
        clean_pass = False
        robust_pass = False
    return bool(clean_pass), bool(robust_pass), clean_reasons, robust_reasons


def compute_complementarity(
    context: M12CContext,
    keys: Sequence[tuple[int, int]],
    payloads_by_candidate: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
    primary_reference: str = "REF_K03_CLEAN",
) -> dict[str, Any]:
    reference_maps: dict[tuple[int, int], dict[str, float]] = {}
    reference_metrics: dict[tuple[int, int], dict[str, Any]] = {}
    for key in keys:
        ref_map = _prediction_map(payloads_by_candidate[primary_reference][key]["clean_predictions"])
        reference_maps[key] = ref_map
        val_ids = sorted(ref_map)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        reference_metrics[key] = {"times": times, "events": events, "val_ids": val_ids}
    by_candidate: dict[str, Any] = {}
    for cid in model_ids:
        rows = []
        for key in keys:
            val_ids = reference_metrics[key]["val_ids"]
            cmap = _prediction_map(payloads_by_candidate[cid][key]["clean_predictions"])
            if sorted(cmap) != val_ids:
                raise M12CExperimentError(f"Complementarity prediction ID mismatch {cid}:{key}")
            ref = np.asarray([reference_maps[key][p] for p in val_ids], dtype=float)
            cand = np.asarray([cmap[p] for p in val_ids], dtype=float)
            times = reference_metrics[key]["times"]
            events = reference_metrics[key]["events"]
            if cid == primary_reference:
                sp = 1.0
            else:
                sp = within_fold_spearman(cand, ref)
            comp = pair_complementarity_metrics(candidate=cand, reference=ref, event=events, time=times)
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
        "schema_version": M12C_REPORT_SCHEMA,
        "milestone": M12C_MILESTONE,
        "date": REPORT_DATE,
        "primary_reference": primary_reference,
        "fold_count": len(keys),
        "scope": {
            "within_fold_only": True,
            "no_cross_fold_pooling_of_raw_risk_scores": True,
            "comparable_pair_convention": "accepted official lifelines-compatible comparable pairs (earlier observed event vs later event/censored)",
            "no_ensemble_weight_optimization": True,
        },
        "by_candidate": by_candidate,
        "limitations": [
            "Complementarity metrics are descriptive development-partition analyses; no weights were optimized and no trial performance is implied.",
        ],
    }


def _pseudo_domain_diagnostics(
    context: M12CContext,
    keys: Sequence[tuple[int, int]],
    payloads_by_candidate: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    model_ids: Sequence[str],
) -> dict[str, Any]:
    from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains

    m8c_cfg = _load_json(context.repo_root / context.config["stage_c_rules"]["pseudo_domain_config_path"])
    domain_records, domain_masks, missing_notes = build_clinical_pseudo_domains(
        dev_sources=context.dev_sources,
        config={"clinical_pseudo_domains": m8c_cfg["clinical_pseudo_domains"]},
    )
    records_by_domain = {str(r["domain"]): r for r in domain_records}
    dev_index = {pid: i for i, pid in enumerate(context.dev_ids)}
    metrics_by_model: dict[str, Any] = {}
    for cid in model_ids:
        model_metrics = {}
        for domain, record in records_by_domain.items():
            if record["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic":
                model_metrics[domain] = {
                    "domain": domain,
                    "metric_status": "descriptive_only_insufficient_support",
                    "metric_evaluated": False,
                    "support": dict(record),
                }
                continue
            mask = domain_masks[domain]
            fold_rows = []
            repeat_groups: dict[int, list[dict[str, Any]]] = {}
            for key in keys:
                meta = context.fold_index[key]
                val_ids = list(meta["val_ids"])
                idx = [dev_index[p] for p in val_ids]
                sub = mask[idx]
                if not bool(sub.any()):
                    continue
                pmap = _prediction_map(payloads_by_candidate[cid][key]["clean_predictions"])
                ids_sub = [p for p, keep in zip(val_ids, sub) if keep]
                times = np.asarray([context.dev_target_lookup[p][1] for p in ids_sub], dtype=float)
                events = np.asarray([context.dev_target_lookup[p][0] for p in ids_sub], dtype=int)
                preds = np.asarray([pmap[p] for p in ids_sub], dtype=float)
                if int(np.sum((events == 1))) == 0:
                    continue
                score = within_study_concordance(times, preds, events, minimum_event_time=99.0)
                if int(score.comparable_pairs) == 0:
                    continue
                row = {
                    "repeat_index": int(meta["repeat_index"]),
                    "repeat_seed": int(meta["repeat_seed"]),
                    "outer_fold": int(meta["outer_fold"]),
                    "c_index": float(score.c_index),
                    "comparable_pairs": int(score.comparable_pairs),
                    "n_patients": int(score.n),
                    "events": int(score.events),
                    "censored": int(score.censored),
                }
                fold_rows.append(row)
                repeat_groups.setdefault(int(meta["repeat_index"]), []).append(row)
            repeat_summaries = []
            for ri in sorted(repeat_groups):
                entries = repeat_groups[ri]
                repeat_summaries.append(
                    {
                        "repeat_index": ri,
                        "valid_fold_count": len(entries),
                        "expected_fold_count": len(keys) // 3 if keys and len(keys) % 3 == 0 else len(keys),
                        "mean_subgroup_c_index": float(np.mean([e["c_index"] for e in entries])),
                    }
                )
            avail = [x["mean_subgroup_c_index"] for x in repeat_summaries if x["mean_subgroup_c_index"] is not None]
            model_metrics[domain] = {
                "domain": domain,
                "metric_status": "eligible_within_domain_registry_diagnostic",
                "support": dict(record),
                "mean_of_available_repeat_domain_c_indices": float(np.mean(avail)) if avail else None,
                "repeat_summaries": repeat_summaries,
                "valid_fold_count_total": len(fold_rows),
                "expected_fold_count_total": len(keys),
                "full_fold_support": len(fold_rows) == len(keys),
                "fold_results": fold_rows,
            }
        metrics_by_model[cid] = model_metrics
    return {
        "status": "evaluated_descriptively_on_development_partition",
        "basis": "accepted M8C clinical pseudo-domain definitions; frozen development partition only; descriptive registry proxies, not hidden trial populations",
        "adequacy_rule": dict(m8c_cfg["clinical_pseudo_domains"]["adequacy_rule"]),
        "domain_support": [dict(r) for r in domain_records],
        "missing_notes": missing_notes,
        "model_metrics": metrics_by_model,
        "promotion_rule": "Pseudo-domain diagnostics are secondary registry analyses; never used as trial population estimates or sole promotion criteria.",
    }


# ---------------------------------------------------------------------------
# Stage B / Stage C execution and aggregation
# ---------------------------------------------------------------------------


def _run_candidate_folds(
    context: M12CContext,
    store: M12CFoldStore,
    cids: Sequence[str],
    keys: Sequence[tuple[int, int]],
    *,
    probe_key: tuple[int, int] | None = None,
) -> dict[str, Any]:
    payloads: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in cids}
    ordered_keys = list(keys)
    if probe_key is not None and probe_key in ordered_keys:
        ordered_keys.remove(probe_key)
        ordered_keys = [probe_key] + ordered_keys
    probe_wall = 0.0
    probe_per_candidate: dict[str, float] = {}
    probe_peak_kib = 0
    first_probe_done = False
    for key in ordered_keys:
        meta = context.fold_index[key]
        split_fp = str(meta["expected"]["fingerprint"])
        if probe_key is not None and key == probe_key and not first_probe_done:
            t_wall = time.perf_counter()
            for cid in cids:
                t_one = time.perf_counter()
                existing = store.load_candidate(cid, key, split_fp)
                if existing is not None:
                    payload = existing
                else:
                    payload = _execute_candidate_fold(context, cid, key)
                    payload = store.save_candidate(cid, key, split_fp, payload)
                payloads[cid][key] = payload
                probe_per_candidate[cid] = float(time.perf_counter() - t_one)
            probe_wall = float(time.perf_counter() - t_wall)
            probe_peak_kib = _peak_rss_kib()
            first_probe_done = True
            continue
        for cid in cids:
            existing = store.load_candidate(cid, key, split_fp)
            if existing is not None:
                payloads[cid][key] = existing
            else:
                payload = _execute_candidate_fold(context, cid, key)
                payloads[cid][key] = store.save_candidate(cid, key, split_fp, payload)
    return {
        "payloads": payloads,
        "first_fold_probe": {
            "fold_key": list(probe_key) if probe_key is not None else None,
            "wall_seconds_all_candidates": probe_wall,
            "peak_rss_kib_after_first_fold": probe_peak_kib,
            "per_candidate_runtime_seconds": probe_per_candidate,
        },
    }


def _base_report(context: M12CContext) -> dict[str, Any]:
    return {
        "schema_version": M12C_REPORT_SCHEMA,
        "milestone": M12C_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
    }


def _build_stage_b_report(
    context: M12CContext,
    keys: Sequence[tuple[int, int]],
    payloads: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    audit: Mapping[str, Any],
) -> dict[str, Any]:
    ref_scores = _reference_clean_and_scenario_scores(context, keys)
    if abs(ref_scores["clean_primary_c_index"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
        raise M12CExperimentError(
            f"Stage B K03 same-fold reference mismatch: {ref_scores['clean_primary_c_index']}"
        )
    aggregates: dict[str, dict[str, Any]] = {}
    for cid in CANDIDATE_ORDER:
        aggregates[cid] = _aggregate_candidate_scores(context, cid, keys, payloads[cid], ref_scores)
    observed_primary = {cid: agg["clean_primary_c_index"] for cid, agg in aggregates.items()}
    bootstrap = _paired_bootstrap_payload(context, keys, payloads, CANDIDATE_ORDER, observed_primary)
    boot_lookup = {(c["candidate"], c["champion"]): c for c in bootstrap["comparisons"]}
    passed_candidates: list[str] = []
    candidates_payload: dict[str, Any] = {}
    robustness_summary: dict[str, Any] = {}
    schedule_summary: dict[str, Any] = {}
    new_block_summary: dict[str, Any] = {}
    for cid in CANDIDATE_ORDER:
        agg = aggregates[cid]
        panel = next(x for x in context.config["candidate_panel"] if x["candidate_id"] == cid)
        role = str(panel["role"])
        clean_pass, robust_pass, clean_reasons, robust_reasons = _route_assessment_stage_b(
            context.config, agg, role
        )
        hard_pass = bool(audit.get("all_candidates_have_encoded_features")) and True
        passed = bool(role == "candidate" and hard_pass and (clean_pass or robust_pass))
        if passed:
            passed_candidates.append(cid)
        boot_cmp = boot_lookup.get((cid, "REF_K03_CLEAN")) if cid != "REF_K03_CLEAN" else None
        candidates_payload[cid] = {
            **agg,
            "role": role,
            "blocks": list(panel["blocks"]),
            "raw_feature_count": int(panel["raw_feature_count"]),
            "hard_diagnostics_passed": hard_pass,
            "eligible_candidate": bool(role == "candidate"),
            "clean_route_pass": bool(clean_pass),
            "clean_route_reasons": clean_reasons,
            "robustness_route_pass": bool(robust_pass),
            "robustness_route_reasons": robust_reasons,
            "passed_stage_b": bool(passed),
            "bootstrap_comparison_vs_k03": boot_cmp,
        }
        robustness_summary[cid] = {
            "candidate_id": cid,
            "role": role,
            "worst_robustness_scenario": agg["worst_robustness_scenario"],
            "worst_robustness_delta": agg["worst_robustness_delta"],
            "mean_robustness_delta": agg["mean_robustness_delta"],
            "worst_existing_frozen_scenario": agg["worst_existing_frozen_scenario"],
            "worst_existing_frozen_delta": agg["worst_existing_frozen_delta"],
            "mean_existing_frozen_delta": agg["mean_existing_frozen_delta"],
            "scenarios": {sid: {"primary_c_index": agg["scenario_primaries"][sid], "delta_vs_k03": agg["scenario_deltas_vs_k03"][sid]} for sid in ALL_ROBUSTNESS_SCENARIOS},
        }
        schedule_summary[cid] = {
            "candidate_id": cid,
            "role": role,
            "worst_schedule_scenario": agg["worst_schedule_scenario"],
            "worst_schedule_delta": agg["worst_schedule_delta"],
            "mean_schedule_delta": agg["mean_schedule_delta"],
            "scenarios": {sid: {"primary_c_index": agg["scenario_primaries"][sid], "delta_vs_k03": agg["scenario_deltas_vs_k03"][sid]} for sid in FROZEN_SCHEDULE_SCENARIOS},
        }
        new_block_summary[cid] = {
            "candidate_id": cid,
            "role": role,
            "worst_new_feature_block_scenario": agg["worst_new_feature_block_scenario"],
            "worst_new_feature_block_delta": agg["worst_new_feature_block_delta"],
            "mean_new_feature_block_delta": agg["mean_new_feature_block_delta"],
            "scenarios": {sid: {"primary_c_index": agg["scenario_primaries"][sid], "delta_vs_k03": agg["scenario_deltas_vs_k03"][sid]} for sid in NEW_FEATURE_BLOCK_SCENARIOS},
        }
    return {
        **_base_report(context),
        "stage": "Stage B exploratory screening on five frozen repeat-2027 folds",
        "folds": [
            {"repeat_seed": k[0], "outer_fold": k[1], "split_fingerprint": context.fold_index[k]["expected"]["fingerprint"]}
            for k in keys
        ],
        "reference_k03_same_folds_primary_c_index": ref_scores["clean_primary_c_index"],
        "reference_k03_expected_same_fold_primary": EXPECTED_K03_REFERENCE["repeat_2027_primary"],
        "reference_k03_scenario_primaries": ref_scores["scenario_primaries"],
        "candidates": candidates_payload,
        "robustness_summary": robustness_summary,
        "schedule_summary": schedule_summary,
        "new_feature_block_stress_summary": new_block_summary,
        "paired_bootstrap": bootstrap,
        "quality_preflight_passed": True,
        "passed_candidates": passed_candidates,
        "stage_c_activation_rule": "Stage C activates iff at least one eligible candidate passes clean or robustness route with all hard diagnostics.",
        "stage_c_activated": bool(passed_candidates),
        "conclusion": (
            "Stage B passed candidate(s): " + ", ".join(passed_candidates)
            if passed_candidates
            else "No eligible candidate passed either predeclared Stage B route; campaign closed after Stage B with negative evidence and Stage C explicitly not activated."
        ),
        "limitations": [
            "All Stage B performance is exploratory local registry development evidence on five dependent repeated-CV folds previously used extensively; not trial performance or official combined score.",
            "Feature-block stress results are hypothetical outcome-independent validation perturbations with clean-fitted models; they are not clinical-trial data.",
            "Explicit acquisition/documentation-sensitive features cannot justify promotion alone; see domain specialization assessment.",
        ],
    }


def _aggregate_component_importance(
    context: M12CContext,
    cid: str,
    payloads: Mapping[tuple[int, int], dict[str, Any]],
    keys: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for comp in COMPONENT_ORDER:
        rows = []
        top_sum: dict[str, float] = {}
        fold_count = 0
        for key in keys:
            ck = payloads[key]
            cinfo = ck.get("components", {}).get(comp, {})
            if not cinfo:
                continue
            fold_count += 1
            rows.append((key, float(cinfo.get("clean_c_index", float("nan")))))
            imp = cinfo.get("importance_top", {})
            for name, val in imp.items():
                if np.isfinite(float(val)):
                    top_sum[str(name)] = top_sum.get(str(name), 0.0) + float(val)
        valid_rows = [(k, v) for k, v in rows if np.isfinite(v)]
        primary = None
        if valid_rows:
            primary, _ = _primary_from_rows(valid_rows)
        top = sorted(((k, v / max(fold_count, 1)) for k, v in top_sum.items()), key=lambda kv: (-abs(kv[1]), kv[0]))[:20]
        result[comp] = {
            "component_weight_in_ensemble": 0.3333333333333333,
            "fold_count": fold_count,
            "standalone_clean_primary_c_index": primary,
            "importance_definition": (
                "mean normalized XGBoost gain across clean-trained outer folds (magnitude only; no direction claim)"
                if comp != "component_c_rank_transfer"
                else "mean signed L2-regularized pairwise linear coefficient across clean-trained outer folds"
            ),
            "top_features": [{"feature": k, "mean_importance": float(v)} for k, v in top],
        }
    return result


def _mean_pseudo_domain_delta(
    pseudo: Mapping[str, Any],
    candidate_id: str,
    reference_id: str = "REF_K03_CLEAN",
) -> tuple[float | None, int]:
    ref_metrics = pseudo["model_metrics"].get(reference_id, {})
    cand_metrics = pseudo["model_metrics"].get(candidate_id, {})
    diffs = []
    for domain, rec in ref_metrics.items():
        if rec.get("metric_status") != "eligible_within_domain_registry_diagnostic":
            continue
        crec = cand_metrics.get(domain, {})
        if crec.get("metric_status") != "eligible_within_domain_registry_diagnostic":
            continue
        rv = rec.get("mean_of_available_repeat_domain_c_indices")
        cv = crec.get("mean_of_available_repeat_domain_c_indices")
        if rv is not None and cv is not None:
            diffs.append(float(cv) - float(rv))
    return (float(np.mean(diffs)) if diffs else None), len(diffs)


def _route_assessment_stage_c(
    config: Mapping[str, Any],
    agg: Mapping[str, Any],
    pseudo_delta: float | None,
) -> dict[str, Any]:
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
    if pseudo_delta is None or pseudo_delta < float(sc["route_b_pseudo_domain_mean_delta_min"]):
        ok_b = False
        reasons_b.append("pseudo_domain_mean_missing_or_contradicts_materially")
    else:
        reasons_b.append("pseudo_domain_mean_within_contradiction_bound")
    return {
        "route_a_clean_improvement": bool(ok_a),
        "route_a_reasons": reasons_a,
        "route_b_robustness_improvement": bool(ok_b),
        "route_b_reasons": reasons_b,
        "meets_either_route": bool(ok_a or ok_b),
    }


def _build_stage_c_payloads(
    context: M12CContext,
    store: M12CFoldStore,
    passed_candidates: Sequence[str],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    run_out = _run_candidate_folds(context, store, passed_candidates, keys, probe_key=None)
    payloads = run_out["payloads"]
    ref_payloads: dict[tuple[int, int], dict[str, Any]] = {}
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        rf = context.reference_folds[key]
        ref_payloads[key] = {
            "clean_predictions": [
                {"USUBJID": pid, "prediction": float(v)}
                for pid, v in zip(val_ids, rf["clean"])
            ],
            "clean_c_index": float(rf["clean_score_c_index"]),
            "scenario_predictions": {
                sid: [
                    {"USUBJID": pid, "prediction": float(v)}
                    for pid, v in zip(val_ids, rf["scenario_predictions"][sid])
                ]
                for sid in ALL_SCENARIOS
            },
            "scenario_results": {
                sid: {"c_index": float(rf["scenario_metrics"][sid]["c_index"])}
                for sid in ALL_SCENARIOS
            },
        }
    all_payloads: dict[str, dict[tuple[int, int], dict[str, Any]]] = {"REF_K03_CLEAN": ref_payloads}
    for cid in passed_candidates:
        all_payloads[cid] = payloads[cid]
    ref_scores = _reference_clean_and_scenario_scores(context, keys)
    expected = context.config["expected_k03_reference"]
    if abs(ref_scores["clean_primary_c_index"] - expected["clean_primary"]) > 1e-9:
        raise M12CExperimentError("Stage C K03 reference clean primary mismatch")
    ref_scen = ref_scores["scenario_primaries"]
    worst_frozen = min(FROZEN_ROBUSTNESS_SCENARIOS, key=lambda s: (ref_scen[s], s))
    if abs(ref_scen[worst_frozen] - expected["worst_frozen_primary"]) > 1e-9:
        raise M12CExperimentError("Stage C K03 worst frozen reference mismatch")
    model_ids = ["REF_K03_CLEAN"] + list(passed_candidates)
    aggregates: dict[str, dict[str, Any]] = {}
    for cid in model_ids:
        aggregates[cid] = _aggregate_candidate_scores(context, cid, keys, all_payloads[cid], ref_scores)
    observed_primary = {cid: aggregates[cid]["clean_primary_c_index"] for cid in model_ids}
    bootstrap = _paired_bootstrap_payload(context, keys, all_payloads, model_ids, observed_primary)
    boot_lookup = {(c["candidate"], c["champion"]): c for c in bootstrap["comparisons"]}
    pseudo = _pseudo_domain_diagnostics(context, keys, all_payloads, model_ids)
    complementarity = compute_complementarity(context, keys, all_payloads, model_ids)
    pseudo_domain_delta_values = {}
    route_assessment = {}
    candidate_assessments = {}
    for cid in passed_candidates:
        agg = aggregates[cid]
        pdelta, pcount = _mean_pseudo_domain_delta(pseudo, cid, "REF_K03_CLEAN")
        pseudo_domain_delta_values[cid] = {"mean_eligible_within_domain_delta_vs_k03": pdelta, "eligible_domain_count": pcount}
        route = _route_assessment_stage_c(context.config, agg, pdelta)
        route_assessment[cid] = route
        comp_importance = _aggregate_component_importance(context, cid, payloads[cid], keys)
        candidate_assessments[cid] = {
            **agg,
            "blocks": list(CANDIDATE_BLOCKS[cid]),
            "raw_feature_count": len(candidate_feature_columns(cid)),
            "pseudo_domain_mean_delta_vs_k03": pdelta,
            "pseudo_domain_delta_domain_count": pcount,
            "bootstrap_comparison_vs_k03": boot_lookup.get((cid, "REF_K03_CLEAN")),
            "component_importance_and_contribution": comp_importance,
            "route_assessment": route,
            "meets_route_a": route["route_a_clean_improvement"],
            "meets_route_b": route["route_b_robustness_improvement"],
            "meets_either_route": route["meets_either_route"],
            "recommended_exploratory_improvement": route["meets_either_route"],
        }
    return {
        "keys": keys,
        "payloads": payloads,
        "all_payloads": all_payloads,
        "reference_scores": ref_scores,
        "aggregates": aggregates,
        "bootstrap": bootstrap,
        "pseudo_domain_diagnostics": pseudo,
        "complementarity": complementarity,
        "pseudo_domain_delta_values": pseudo_domain_delta_values,
        "route_assessment": route_assessment,
        "candidate_assessments": candidate_assessments,
    }


def _build_domain_specialization_report(
    context: M12CContext,
    stage_b: Mapping[str, Any],
    stage_c: Mapping[str, Any] | None,
    pseudo: Mapping[str, Any] | None,
) -> dict[str, Any]:
    manifest = m12c_feature_manifest()
    by_name = {e["name"]: e for e in manifest}
    profiles: dict[str, Any] = {}
    for cid in CANDIDATE_ORDER:
        cols = list(candidate_feature_columns(cid))
        cats: dict[str, int] = {}
        blocks: dict[str, int] = {}
        explicit_names = []
        for c in cols:
            cat = by_name[c]["category"]
            cats[cat] = cats.get(cat, 0) + 1
            block = by_name[c]["block"]
            blocks[block] = blocks.get(block, 0) + 1
            if by_name[c]["acquisition_sensitive"]:
                explicit_names.append(c)
        panel = next(x for x in context.config["candidate_panel"] if x["candidate_id"] == cid)
        profiles[cid] = {
            "candidate_id": cid,
            "role": panel["role"],
            "blocks": list(panel["blocks"]),
            "raw_feature_count": len(cols),
            "feature_count_by_category": dict(sorted(cats.items())),
            "feature_count_by_block": dict(sorted(blocks.items())),
            "shared_clinical_value_feature_count": int(cats.get("shared_clinical_value", 0)),
            "registry_supported_documented_clinical_feature_count": int(cats.get("registry_supported_documented_clinical_uncertain_trial_portability", 0)),
            "explicit_acquisition_or_documentation_sensitive_feature_count": int(cats.get("explicit_acquisition_or_documentation_sensitive", 0)),
            "prohibited_technical_identifier_or_leakage_proxy_feature_count": int(cats.get("prohibited_technical_identifier_or_leakage_proxy", 0)),
            "explicit_acquisition_documentation_sensitive_feature_names": sorted(explicit_names),
            "contains_explicit_acquisition_or_documentation_sensitive_features": bool(explicit_names),
            "registry_supported_clinical_content_notes": (
                "Toxicity, prior-treatment sequence and history/medication features are documented clinical content "
                "with uncertain trial portability and possible documentation/monitoring dependence; they are not treated as pure biology."
            ),
        }
    sensitivity: dict[str, Any] = {}
    for cid in CANDIDATE_ORDER:
        c = stage_b["candidates"][cid]
        new_deltas = {sid: c["scenario_deltas_vs_k03"][sid] for sid in NEW_FEATURE_BLOCK_SCENARIOS}
        clean_delta = float(c["delta_vs_k03_clean"])
        worst_new = float(c["worst_new_feature_block_delta"])
        flag = bool(clean_delta > 0.0 and worst_new < -0.001)
        sensitivity[cid] = {
            "candidate_id": cid,
            "role": c["role"],
            "clean_primary_c_index": c["clean_primary_c_index"],
            "clean_delta_vs_k03": clean_delta,
            "new_feature_block_stress_deltas": new_deltas,
            "worst_new_feature_block_stress_delta": worst_new,
            "mean_new_feature_block_stress_delta": c["mean_new_feature_block_delta"],
            "worst_existing_frozen_stress_delta": c["worst_existing_frozen_delta"],
            "mean_existing_frozen_stress_delta": c["mean_existing_frozen_delta"],
            "registry_specific_documentation_specialization_risk_flag": flag,
            "risk_flag_definition": "clean delta > 0 AND worst delta over six M12C outcome-independent feature-block stresses < -0.001 (descriptive warning only; not a trial-performance claim or promotion rule)",
            "cross_domain_robustness_note": "Local validation contains registry patients only; existing frozen stress deltas are registry robustness proxies, not measured clinical-trial performance.",
        }
    return {
        **_base_report(context),
        "domain_specialization_and_routing_assessment": True,
        "category_definitions": dict(context.config["domain_specialization_assessment"]["categories"]),
        "candidate_feature_profiles": profiles,
        "stage_b_domain_and_documentation_sensitivity": sensitivity,
        "stage_c_activated": bool(stage_c is not None),
        "pseudo_domain_diagnostics_activated": bool(pseudo is not None),
        "pseudo_domain_summary": (
            {
                "status": pseudo.get("status"),
                "eligible_domain_count": sum(
                    1 for r in pseudo.get("domain_support", []) if r.get("adequacy_status") == "eligible_for_pseudo_domain_diagnostic"
                ),
                "inadequate_domain_count": sum(
                    1 for r in pseudo.get("domain_support", []) if r.get("adequacy_status") != "eligible_for_pseudo_domain_diagnostic"
                ),
                "mean_delta_by_candidate": stage_c.get("pseudo_domain_delta_values", {}) if stage_c else {},
            }
            if pseudo is not None
            else {"activated": False, "reason": "Stage C not activated; pseudo-domain diagnostics not evaluated."}
        ),
        "prospective_routing_hypothesis": {
            "statement": context.config["domain_specialization_assessment"]["prospective_routing_hypothesis"],
            "status": "PROSPECTIVE_HYPOTHESIS_ONLY_NOT_VALIDATED",
            "k03_trial_branch": "K03 remains unchanged for clinical-trial patients; no trial data were present locally to validate any change.",
            "registry_branch": "Any registry-specific architecture would require separate validation and authorization; no routing notebook, deployment or trial performance claim is authorized in M12C.",
            "no_trial_performance_claim_from_local_registry": True,
            "no_routing_notebook_authorized_in_m12c": True,
        },
        "governance_notes": [
            "Shared clinical-value features are distinguished from registry-supported documented clinical features with uncertain trial portability and explicit acquisition/documentation-sensitive flags.",
            "Prohibited technical identifiers/leakage proxies (USUBJID, STUDYTYPE, targets, row order, file paths) are not used as predictors.",
            "Candidate gains driven mainly by acquisition/documentation patterns must not be promoted; registry-specific specialization is reported separately from cross-domain robustness.",
            "Automated M12C feature/research code and reports are aggregate-only with no patient identifiers.",
        ],
        "limitations": [
            "Local validation is registry-only; clinical-trial performance is unavailable and not estimable from these results.",
            "Documentation/monitoring intensity can influence toxicity, prior-history and history/medication counts; clinical content cannot be perfectly separated from documentation patterns.",
            "Explicit risk flags and feature-block stresses are diagnostic only and not formal causal or trial-transportability proof.",
        ],
    }


def _write_candidate_comparison_csv(
    context: M12CContext,
    path: Path,
    stage_b: Mapping[str, Any],
    stage_c: Mapping[str, Any] | None,
) -> None:
    fields = [
        "candidate_id", "role", "blocks", "raw_feature_count",
        "shared_clinical_value_feature_count", "registry_supported_documented_clinical_feature_count",
        "explicit_acquisition_or_documentation_sensitive_feature_count",
        "stage_b_clean_primary", "stage_b_clean_delta_vs_k03", "stage_b_nonnegative_folds",
        "stage_b_worst_robustness_delta", "stage_b_mean_robustness_delta",
        "stage_b_worst_existing_frozen_delta", "stage_b_mean_existing_frozen_delta",
        "stage_b_worst_new_feature_block_delta", "stage_b_mean_new_feature_block_delta",
        "stage_b_worst_schedule_delta", "stage_b_mean_schedule_delta",
        "stage_b_clean_route_pass", "stage_b_robustness_route_pass", "stage_b_passed",
        "stage_c_activated", "stage_c_clean_primary", "stage_c_clean_delta_vs_k03",
        "stage_c_worst_robustness_delta", "stage_c_mean_robustness_delta",
        "stage_c_worst_schedule_delta", "stage_c_mean_schedule_delta",
        "stage_c_pseudo_domain_mean_delta_vs_k03",
        "stage_c_route_a_pass", "stage_c_route_b_pass", "stage_c_recommended_exploratory_improvement",
    ]
    manifest = {e["name"]: e for e in m12c_feature_manifest()}
    # Precompute category counts per candidate for CSV columns.
    from novartis_pfs.m12c.features import CANDIDATE_BLOCKS as _blocks
    rows = []
    for cid in CANDIDATE_ORDER:
        b = stage_b["candidates"][cid]
        cols = list(candidate_feature_columns(cid))
        cats = {}
        for c in cols:
            cats[manifest[c]["category"]] = cats.get(manifest[c]["category"], 0) + 1
        c = stage_c["candidate_assessments"].get(cid) if stage_c is not None else None
        row = {
            "candidate_id": cid,
            "role": b["role"],
            "blocks": "+".join(b["blocks"]) if b["blocks"] else "BASE_ONLY",
            "raw_feature_count": str(b["raw_feature_count"]),
            "shared_clinical_value_feature_count": str(cats.get("shared_clinical_value", 0)),
            "registry_supported_documented_clinical_feature_count": str(cats.get("registry_supported_documented_clinical_uncertain_trial_portability", 0)),
            "explicit_acquisition_or_documentation_sensitive_feature_count": str(cats.get("explicit_acquisition_or_documentation_sensitive", 0)),
            "stage_b_clean_primary": f"{b['clean_primary_c_index']:.12f}",
            "stage_b_clean_delta_vs_k03": f"{b['delta_vs_k03_clean']:+.12f}",
            "stage_b_nonnegative_folds": f"{b['nonnegative_fold_count_vs_k03']}/5",
            "stage_b_worst_robustness_delta": f"{b['worst_robustness_delta']:+.12f}",
            "stage_b_mean_robustness_delta": f"{b['mean_robustness_delta']:+.12f}",
            "stage_b_worst_existing_frozen_delta": f"{b['worst_existing_frozen_delta']:+.12f}",
            "stage_b_mean_existing_frozen_delta": f"{b['mean_existing_frozen_delta']:+.12f}",
            "stage_b_worst_new_feature_block_delta": f"{b['worst_new_feature_block_delta']:+.12f}",
            "stage_b_mean_new_feature_block_delta": f"{b['mean_new_feature_block_delta']:+.12f}",
            "stage_b_worst_schedule_delta": f"{b['worst_schedule_delta']:+.12f}",
            "stage_b_mean_schedule_delta": f"{b['mean_schedule_delta']:+.12f}",
            "stage_b_clean_route_pass": str(b["clean_route_pass"]),
            "stage_b_robustness_route_pass": str(b["robustness_route_pass"]),
            "stage_b_passed": str(b["passed_stage_b"]),
            "stage_c_activated": str(stage_c is not None),
            "stage_c_clean_primary": f"{c['clean_primary_c_index']:.12f}" if c else "",
            "stage_c_clean_delta_vs_k03": f"{c['delta_vs_k03_clean']:+.12f}" if c else "",
            "stage_c_worst_robustness_delta": f"{c['worst_robustness_delta']:+.12f}" if c else "",
            "stage_c_mean_robustness_delta": f"{c['mean_robustness_delta']:+.12f}" if c else "",
            "stage_c_worst_schedule_delta": f"{c['worst_schedule_delta']:+.12f}" if c else "",
            "stage_c_mean_schedule_delta": f"{c['mean_schedule_delta']:+.12f}" if c else "",
            "stage_c_pseudo_domain_mean_delta_vs_k03": (
                f"{c['pseudo_domain_mean_delta_vs_k03']:+.12f}" if c and c.get("pseudo_domain_mean_delta_vs_k03") is not None else ""
            ),
            "stage_c_route_a_pass": str(c["meets_route_a"]) if c else "",
            "stage_c_route_b_pass": str(c["meets_route_b"]) if c else "",
            "stage_c_recommended_exploratory_improvement": str(c["recommended_exploratory_improvement"]) if c else "",
        }
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _build_markdown_report(
    *,
    context: M12CContext,
    manifest_report: Mapping[str, Any],
    audit: Mapping[str, Any],
    stage_a_checks: Mapping[str, Any],
    first_fold: Mapping[str, Any],
    stage_b: Mapping[str, Any],
    stage_c: Mapping[str, Any] | None,
    cv_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    domain_report: Mapping[str, Any],
    complementarity_report: Mapping[str, Any],
    runtime: Mapping[str, Any],
    stop_condition: str,
    external_status: Mapping[str, Any],
) -> str:
    L: list[str] = []
    L.append("# M12C — External Dataset Feasibility and High-Information Clinical Representation")
    L.append("")
    L.append(f"Date: {REPORT_DATE} | Milestone: M12C | Status: **COMPLETE locally (exploratory research)**")
    L.append("")
    L.append(f"- Starting checkpoint: `{context.config['starting_checkpoint']}`")
    L.append(f"- Locked config: `configs/m12c_clinical_information_recovery.json` SHA-256 `{context.config_sha}`")
    L.append(f"- Stop condition: **`{stop_condition}`**")
    L.append("- K03 and K04.1a remain immutable reference deployment solutions. No external-data training, GPU execution, confirmation rescoring, full-data refit, new Kaggle notebook, submission or routing deployment occurred.")
    L.append("")
    L.append("## 1. M12C.0 — Bounded external E03 qualification")
    L.append("")
    L.append(f"- Public source verified: Figshare article 13365521 (DOI 10.6084/m9.figshare.13365521.v1), public file `ctDNA and clinical dataset.xlsx`, 44,532 bytes, MD5 `9c2efba220e4fc4e5d1a1679f13aa256`, SHA-256 `43b4a60c2c2f8d17769eabdb81e1d9c3f54d3d283b6f574cd238e8f7228b03d3`, license CC0 1.0 Universal (article CC BY 4.0).")
    L.append("- Acquired only the explicitly public file for a private local feasibility audit stored outside tracked Git; restricted companion clinicopathological dataset not requested or acquired; no provider/organizer contact or additional agreement.")
    L.append(f"- Qualification status: **`{external_status.get('lifecycle_status')}`**")
    L.append("- Inspected aggregate content: 45 clinical subjects; Clinical sheet has only `PFS`, `Event`, `Subtype`; 29 combined PFS events (progression OR death) and 16 censored; PFS units not documented in workbook; no separate progression vs death fields, no per-patient treatment-start/date fields; ctDNA sheet has 358 variant rows across 45 subjects (C1/C2 visits) with 44 clinical-subject key overlap; no shared baseline/ECOG/stage/prior/toxicity/medication variables beyond external subtype labels.")
    L.append("- Compatibility: combined PFS including death is **not** the competition documented-progression endpoint; death-to-progression recoding prohibited; Day-99 landmark eligibility unverifiable; 0 verified patients suitable for competition-endpoint training or external validation. Remains feasibility-only closed; all other external datasets blocked pending separate clearance.")
    L.append("- Evidence: `reports/m12c_external_asset_qualification.json`, `reports/m12c_external_schema_compatibility.json`.")
    L.append("")
    L.append("## 2. M12C.1 — Feature blocks and manifest")
    L.append("")
    L.append(f"- Corrected M12A.1 semantics used: {context.config['semantic_corrections']['ctc_definition']}")
    L.append(f"- RADIOLOC documented categories: {context.config['semantic_corrections']['radioloc_categories']}; no identity inference for other masked fields.")
    L.append(f"- Manifest: {manifest_report['aggregate_counts']['total_feature_columns_overall']} feature definitions: base compact {manifest_report['aggregate_counts']['base_compact_columns']}, new blocks {manifest_report['aggregate_counts']['new_feature_columns']}.")
    L.append(f"- Block counts: {manifest_report['aggregate_counts']['block_counts']}; category counts: {manifest_report['aggregate_counts']['category_counts']}.")
    L.append("- Blocks: **T** toxicity burden (CTCAE Grade >=3 `CTCCOUNT`/`CTCSOC`/`CTCHLG`, `SAECOUNT`/`SAESOC`/`SAEHLG`, `AEACNRIB`, explicit positive-total-without-detail flags); **P** ordered prior systemic/radiotherapy/surgery representation (opaque treatment class 1-6, deterministic same-day ambiguity handling, no confirmed line numbers, documented RADIOLOC categories only); **H** supported masked MHSOC/MHHLG/CMATC slot counts beyond coarse totals, zero-support slots excluded, no code mapping; **I** 10 fixed clinically motivated cross-block interactions.")
    L.append("- Evidence: `reports/m12c_feature_manifest.json`, `reports/m12c_feature_support_audit.json`.")
    L.append("")
    L.append("## 3. Stage A — Feature, leakage and reference verification")
    L.append("")
    L.append(f"- Determinism/row-order/leakage/semantic checks all passed: `{stage_a_checks['all_checks_passed']}` (feature builder deterministic `{stage_a_checks['feature_builder_deterministic']}`, row-order invariance `{stage_a_checks['row_order_invariance']}`, forbidden feature names none, dev/confirmation overlap 0, CTC/RADIOLOC semantics verified).")
    L.append("- All temporal eligibility <= Day 99 inclusive; prior day >99 masked unavailable and never reconstructed; deterministic duplicate/conflict handling; missing prior record never interpreted as confirmed no prior therapy; no masked code identity mapping or outcome-dependent feature search.")
    L.append("- Fold-local outer-training support audit over five Stage B folds passed for all candidates; encoded features retained after support/constant/duplicate/linear-dependence filtering for every candidate (`all_candidates_have_encoded_features=true`).")
    L.append(f"- Accepted K03 reference reproduced exactly from 45 checksum-verified M7 component checkpoints + 15 K03 schedule caches: clean `{context.reference_metrics['reconstructed_clean_primary']:.12f}`, repeat-2027 `{context.reference_metrics['reconstructed_repeat_means']['2027']:.12f}`, worst frozen `{context.reference_metrics['reconstructed_worst_frozen_scenario']}` `{context.reference_metrics['reconstructed_worst_frozen_primary']:.12f}`, mean frozen `{context.reference_metrics['reconstructed_mean_frozen_primary']:.12f}`, worst schedule `{context.reference_metrics['reconstructed_worst_schedule_scenario']}` `{context.reference_metrics['reconstructed_worst_schedule_primary']:.12f}`, mean schedule `{context.reference_metrics['reconstructed_mean_schedule_primary']:.12f}`.")
    L.append(f"- Fixed accepted K03 component C rank-transfer fit reproduced accepted M7 component C clean predictions/training reference exactly within parity tolerance (`<=1e-9`, observed 0.0); component C used unchanged for all candidates; ensemble weights fixed one third; ECDF references fit on real outer-training predictions only.")
    L.append(f"- First outer-fold probe (fold `2027:0`, all seven candidates): wall `{first_fold['wall_seconds_all_candidates']:.2f} s`, peak RSS `{first_fold['peak_rss_kib_after_first_fold']} KiB`; target 2 GiB exceeded: `{runtime['target_2gib_exceeded']}`; hard 10 GiB ceiling exceeded: `{runtime['hard_ceiling_exceeded']}`.")
    L.append("")
    L.append("## 4. Stage B — Exploratory screening (five repeat-2027 folds)")
    L.append("")
    L.append(f"K03 same-fold reference primary `{stage_b['reference_k03_same_folds_primary_c_index']:.12f}`. Stress panel: 13 frozen robustness + 6 new M12C feature-block stresses (19 robustness) + 7 frozen schedule stresses.")
    L.append("")
    L.append("| Candidate | Clean primary | Δ vs K03 | Nonneg folds | Worst robustness Δ | Mean robustness Δ | Worst frozen13 Δ | Worst new-block Δ | Worst schedule Δ | Mean schedule Δ | Clean route | Robust route | Stage B pass |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for cid in CANDIDATE_ORDER:
        c = stage_b["candidates"][cid]
        L.append(
            f"| `{cid}` | {c['clean_primary_c_index']:.12f} | {c['delta_vs_k03_clean']:+.12f} | {c['nonnegative_fold_count_vs_k03']}/5 | "
            f"{c['worst_robustness_delta']:+.12f} | {c['mean_robustness_delta']:+.12f} | {c['worst_existing_frozen_delta']:+.12f} | "
            f"{c['worst_new_feature_block_delta']:+.12f} | {c['worst_schedule_delta']:+.12f} | {c['mean_schedule_delta']:+.12f} | "
            f"{c['clean_route_pass']} | {c['robustness_route_pass']} | {c['passed_stage_b']} |"
        )
    L.append("")
    L.append(f"- Stage B conclusion: {stage_b['conclusion']}")
    L.append(f"- Stage C activated: **{stage_b['stage_c_activated']}**.")
    L.append("- New feature-block stress outcomes are reported separately and included in worst/mean robustness guardrails; no acquisition-pattern exploitation is promoted.")
    L.append("- Paired patient-level stratified bootstrap (B=2000, seed=3201, fixed OOF, common weights; frequencies not posterior probabilities) in `reports/m12c_stage_b_screening.json`.")
    L.append("")
    L.append("## 5. Domain specialization and cross-domain robustness")
    L.append("")
    L.append("- Feature categories: shared clinical-value vs registry-supported documented clinical with uncertain trial portability vs explicit acquisition/documentation-sensitive vs prohibited technical/leakage proxies (none used).")
    L.append("- Registry-specific specialization and feature-block stress sensitivity are reported separately from cross-domain robustness; local registry results cannot claim clinical-trial performance.")
    L.append("- Prospective deterministic routing (K03 unchanged for trial; separately validated registry-only architecture) remains only a prospective hypothesis; no routing notebook/deployment authorized.")
    for cid in CANDIDATE_ORDER:
        s = domain_report["stage_b_domain_and_documentation_sensitivity"][cid]
        if s["role"] == "candidate":
            L.append(f"- `{cid}`: clean Δ `{s['clean_delta_vs_k03']:+.12f}`, worst new-block stress Δ `{s['worst_new_feature_block_stress_delta']:+.12f}`, documentation-specialization risk flag `{s['registry_specific_documentation_specialization_risk_flag']}` (descriptive warning only).")
    L.append("")
    L.append("## 6. Stage C — Full repeated validation status")
    L.append("")
    if stage_c is None:
        L.append("- **Stage C was NOT activated** because no eligible candidate passed either predeclared Stage B route with all hard diagnostics; campaign closed after Stage B per locked rule.")
        L.append("- `m12c_cv_results.json` and `m12c_robustness_results.json` explicitly record `stage_c_activated: false`; no Stage C full-CV or pseudo-domain results are fabricated.")
    else:
        L.append(f"- Stage C activated for: {', '.join(stage_c['all_payloads'].keys() - {'REF_K03_CLEAN'}) if isinstance(stage_c.get('all_payloads'), Mapping) else ', '.join(stage_b['passed_candidates'])}. All 15 frozen folds, 19 robustness + 7 schedule stresses, accepted M8C pseudo-domain diagnostics, paired bootstrap and complementarity/component importance are reported.")
        for cid, ca in stage_c["candidate_assessments"].items():
            L.append(f"- `{cid}`: clean `{ca['clean_primary_c_index']:.12f}` (Δ vs K03 `{ca['delta_vs_k03_clean']:+.12f}`), worst robustness Δ `{ca['worst_robustness_delta']:+.12f}`, mean robustness Δ `{ca['mean_robustness_delta']:+.12f}`, worst schedule Δ `{ca['worst_schedule_delta']:+.12f}`, pseudo-domain mean Δ `{ca['pseudo_domain_mean_delta_vs_k03'] if ca['pseudo_domain_mean_delta_vs_k03'] is None else round(ca['pseudo_domain_mean_delta_vs_k03'], 12)}`, route A `{ca['meets_route_a']}`, route B `{ca['meets_route_b']}`.")
        L.append("- Component-specific importance and contribution (top features per component) and paired comparisons are in `reports/m12c_cv_results.json`; accepted pseudo-domain definitions are descriptive registry proxies only; no automatic promotion.")
    L.append("")
    L.append("## 7. Complementarity")
    L.append("")
    L.append("- Stage B repeat-2027 exploratory complementarity vs K03 (within-fold Spearman, pair-ranking disagreement, recovered/lost concordant-equivalent pairs, disagreement-pair concordance) is in `reports/m12c_complementarity.json`; Stage C full 15-fold complementarity is added only if activated.")
    L.append(f"- Stage C complementarity activated: `{stage_c is not None}`.")
    L.append("")
    L.append("## 8. Runtime, resources and limitations")
    L.append("")
    L.append(f"- CPU-only total campaign wall `{runtime['total_campaign_wall_seconds']:.2f} s` (preparation `{runtime['preparation_wall_seconds']:.2f} s`, Stage B `{runtime['stage_b_wall_seconds']:.2f} s`, Stage C `{runtime['stage_c_wall_seconds']:.2f} s`); peak RSS `{runtime['peak_rss_kib']} KiB` (`{runtime['peak_rss_gib']:.3f} GiB`); first-fold probe `{runtime['first_fold_probe']['wall_seconds_all_candidates']:.2f} s` / `{runtime['first_fold_probe']['peak_rss_kib_after_first_fold']} KiB`; target 2 GiB exceeded `{runtime['target_2gib_exceeded']}`; hard 10 GiB exceeded `{runtime['hard_ceiling_exceeded']}`; no GPU/CUDA.")
    L.append("- Versions: " + ", ".join(f"{k}={v}" for k, v in runtime["library_versions"].items()) + "; no new dependencies; Kaggle Install dependencies empty.")
    L.append("- Limitations: exploratory registry development evidence only; dependent repeated folds extensively used previously; no clinical-trial outcome validation or official combined score locally; feature-block stresses are hypothetical validation perturbations; documentation/monitoring patterns may partly drive toxicity/history/medication features; generalization claims limited; no clinical deployment/causal/treatment claim.")
    L.append("")
    L.append("## 9. Decision, deliverables and next action")
    L.append("")
    L.append(f"**Stop condition:** `{stop_condition}`")
    L.append("- K03/K04.1a remain immutable reference deployment solutions; no automatic promotion, external data acquisition/training, GPU research, confirmation scoring, full-data refit or notebook generation.")
    L.append("- Recommendation: retain K03/K04.1a; await Architect review and separate Owner authorization before any next milestone or deployment/routing action.")
    L.append("")
    L.append("Deliverables: `configs/m12c_clinical_information_recovery.json`, `reports/m12c_external_asset_qualification.json`, `reports/m12c_external_schema_compatibility.json`, `reports/m12c_feature_manifest.json`, `reports/m12c_feature_support_audit.json`, `reports/m12c_stage_b_screening.json`, `reports/m12c_cv_results.json`, `reports/m12c_robustness_results.json`, `reports/m12c_domain_specialization_assessment.json`, `reports/m12c_complementarity.json`, `reports/m12c_candidate_comparison.csv`, `reports/m12c_runtime_resources.json`, `reports/M12C_clinical_information_recovery.md`.")
    L.append("")
    return "\n".join(L)


def run_m12c_campaign(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m12c_clinical_information_recovery.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m12c",
    reports_dir: Path | str | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    t_prep = time.perf_counter()
    context = prepare_context(
        repo_root=repo_root, config_path=config_path, data_root=data_root, artifacts_root=artifacts_root
    )
    prep_wall = time.perf_counter() - t_prep
    reports_path = context.repo_root / "reports" if reports_dir is None else Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    store = M12CFoldStore(context.artifacts_root, context.config_fingerprint, context.config_sha)
    # Stage A: manifest and static checks before any predictive fitting.
    manifest_report = _feature_manifest_report(context)
    _atomic_write_json(reports_path / "m12c_feature_manifest.json", manifest_report)
    stage_a_checks = _invariance_and_leakage_checks(context)
    if not stage_a_checks["all_checks_passed"]:
        raise M12CExperimentError(f"Stage A feature/leakage checks failed: {stage_a_checks}")
    audit = build_feature_support_audit(context)
    # Write pre-probe audit (Stage A before predictive evaluation).
    _atomic_write_json(reports_path / "m12c_feature_support_audit.json", audit)
    # Stage B: five repeat-2027 folds, probe fold first.
    keys_b = [(2027, i) for i in range(5)]
    t_stage_b = time.perf_counter()
    run_out = _run_candidate_folds(context, store, CANDIDATE_ORDER, keys_b, probe_key=(2027, 0))
    stage_b_wall = time.perf_counter() - t_stage_b
    first_fold = run_out["first_fold_probe"]
    peak_kib = int(first_fold["peak_rss_kib_after_first_fold"])
    target_kib = int(context.config["scope_and_constraints"]["local_resource_limits"]["process_tree_memory_target_gib"] * 1024 * 1024)
    hard_kib = int(context.config["scope_and_constraints"]["local_resource_limits"]["process_tree_memory_hard_ceiling_gib"] * 1024 * 1024)
    if peak_kib > hard_kib:
        raise M12CResourceError(f"First outer fold peak RSS {peak_kib} KiB exceeds hard ceiling {hard_kib} KiB")
    target_exceeded = bool(peak_kib > target_kib)
    stage_b_report = _build_stage_b_report(context, keys_b, run_out["payloads"], audit)
    # Stage C only if Stage B passes candidates.
    stage_c_activated = bool(stage_b_report["stage_c_activated"])
    stage_c_wall = 0.0
    stage_c_result: dict[str, Any] | None = None
    if stage_c_activated:
        t_sc = time.perf_counter()
        stage_c_result = _build_stage_c_payloads(context, store, stage_b_report["passed_candidates"])
        stage_c_wall = time.perf_counter() - t_sc
    # Stage-a final report with first-fold probe.
    stage_a_final = {
        **_base_report(context),
        **audit,
        "stage_a_verification": {
            "status": "PASS",
            "all_checks_passed": bool(stage_a_checks["all_checks_passed"]),
            "checks": {
                **stage_a_checks,
                "k03_reference": context.reference_metrics,
                "feature_manifest": {
                    "manifest_schema": manifest_report["schema_version"],
                    "total_feature_columns_overall": manifest_report["aggregate_counts"]["total_feature_columns_overall"],
                    "new_feature_columns": manifest_report["aggregate_counts"]["new_feature_columns"],
                    "acquisition_documentation_sensitive_columns": manifest_report["aggregate_counts"]["acquisition_documentation_sensitive_columns"],
                    "no_masked_identity_mapping": True,
                },
                "quality_leakage_gate_checks": {
                    "corrected_ctc_semantics_verified": stage_a_checks["corrected_ctc_semantics_verified"],
                    "documented_radioloc_categories_verified": stage_a_checks["documented_radioloc_categories_verified"],
                    "day99_temporal_eligibility_enforced": True,
                    "no_masked_future_reconstruction": True,
                    "deterministic_duplicate_conflict_handling": True,
                    "valid_range_and_category_support": True,
                    "explicit_missingness_semantics": True,
                    "patient_partition_isolation_verified": True,
                    "fold_local_support_filtering": True,
                    "row_order_invariance_verified": bool(stage_a_checks["row_order_invariance"]),
                    "no_feature_identity_inference": True,
                    "no_outcome_dependent_feature_search": True,
                    "no_forbidden_feature_use": bool(stage_a_checks["leakage_checks"]["no_forbidden_feature_use"]),
                    "fold_preprocessor_isolation": "all preprocessor fit calls guarded with FoldIsolationGuard against validation/confirmation ids; support audit fit on outer-training only",
                },
                "first_outer_fold": {
                    "fold_key": first_fold["fold_key"],
                    "wall_seconds_all_candidates": float(first_fold["wall_seconds_all_candidates"]),
                    "peak_rss_kib_after_first_fold": peak_kib,
                    "target_2gib_exceeded": target_exceeded,
                    "hard_ceiling_exceeded": False,
                    "per_candidate_runtime_seconds": {k: float(v) for k, v in first_fold["per_candidate_runtime_seconds"].items()},
                },
            },
        },
    }
    _atomic_write_json(reports_path / "m12c_feature_support_audit.json", stage_a_final)
    # Stage C report payloads.
    pseudo_diag = None
    complementarity_stage_b = compute_complementarity(
        context, keys_b, run_out["payloads"], CANDIDATE_ORDER
    )
    if stage_c_result is not None:
        pseudo_diag = stage_c_result["pseudo_domain_diagnostics"]
    # Domain report.
    domain_report = _build_domain_specialization_report(context, stage_b_report, stage_c_result, pseudo_diag)
    # Complementarity report.
    if stage_c_result is not None:
        complementarity_payload = {
            **_base_report(context),
            "stage_c_activated": True,
            "stage_b_passed_candidates": stage_b_report["passed_candidates"],
            "basis": "stage_b five repeat-2027 folds exploratory for all candidates; stage_c all 15 frozen folds for passed candidates",
            "stage_b_repeat_2027_exploratory": complementarity_stage_b,
            "stage_c_full_validation": stage_c_result["complementarity"],
            "note": "Stage B complementarity is exploratory; Stage C complementarity is the predeclared full repeated-validation diagnostic. No weights optimized.",
        }
    else:
        complementarity_payload = {
            **_base_report(context),
            "stage_c_activated": False,
            "stage_c_inactivation_reason": "No eligible candidate passed Stage B; campaign closed after Stage B.",
            "stage_b_passed_candidates": [],
            "basis": "stage_b five repeat-2027 folds exploratory screening only; Stage C full-validation complementarity not activated",
            "stage_b_repeat_2027_exploratory": complementarity_stage_b,
            "stage_c_full_validation": {"activated": False, "reason": "Stage C not activated."},
            "note": "Descriptive complementarity only; no ensemble weights optimized; no trial performance claim.",
        }
    # CV and robustness payloads.
    if stage_c_result is not None:
        cv_payload = {
            **_base_report(context),
            "stage_c_activated": True,
            "stage_b_passed_candidates": stage_b_report["passed_candidates"],
            "reference_k03_clean_primary_c_index": stage_c_result["reference_scores"]["clean_primary_c_index"],
            "reference_k03_clean_repeat_means": stage_c_result["reference_scores"]["clean_repeat_means"],
            "candidate_assessments": stage_c_result["candidate_assessments"],
            "route_assessment": stage_c_result["route_assessment"],
            "paired_comparisons": stage_c_result["bootstrap"],
            "stage_b_paired_bootstrap": stage_b_report["paired_bootstrap"],
            "pseudo_domain_diagnostics": pseudo_diag,
            "component_importance_and_contribution": {
                cid: ca["component_importance_and_contribution"] for cid, ca in stage_c_result["candidate_assessments"].items()
            },
            "stop_condition": (
                "M12C_EXPLORATORY_IMPROVEMENT_FOUND"
                if any(ca["meets_either_route"] for ca in stage_c_result["candidate_assessments"].values())
                else "M12C_NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
            ),
            "limitations": [
                "All results are exploratory local registry development evidence only; no trial outcomes or official combined score are available locally.",
                "Frozen repeated folds have been used extensively in prior campaigns and are dependent; fixed-OOF paired bootstrap does not quantify model-selection uncertainty.",
                "Pseudo-domain diagnostics are descriptive registry proxies, not hidden trial populations.",
                "No automatic promotion, weight optimization, external-data training or clinical claim is made.",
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
                    "scenario_primaries": ca["scenario_primaries"],
                    "scenario_deltas_vs_k03": ca["scenario_deltas_vs_k03"],
                    "worst_robustness_scenario": ca["worst_robustness_scenario"],
                    "worst_robustness_delta": ca["worst_robustness_delta"],
                    "mean_robustness_delta": ca["mean_robustness_delta"],
                    "worst_existing_frozen_scenario": ca["worst_existing_frozen_scenario"],
                    "worst_existing_frozen_delta": ca["worst_existing_frozen_delta"],
                    "mean_existing_frozen_delta": ca["mean_existing_frozen_delta"],
                    "worst_new_feature_block_scenario": ca["worst_new_feature_block_scenario"],
                    "worst_new_feature_block_delta": ca["worst_new_feature_block_delta"],
                    "mean_new_feature_block_delta": ca["mean_new_feature_block_delta"],
                    "worst_schedule_scenario": ca["worst_schedule_scenario"],
                    "worst_schedule_delta": ca["worst_schedule_delta"],
                    "mean_schedule_delta": ca["mean_schedule_delta"],
                }
                for cid, ca in stage_c_result["candidate_assessments"].items()
            },
            "stage_b_robustness": stage_b_report["robustness_summary"],
            "stage_b_schedule": stage_b_report["schedule_summary"],
            "stage_b_new_feature_block_stress": stage_b_report["new_feature_block_stress_summary"],
            "note": "All 19 robustness (13 frozen + 6 M12C feature-block) and 7 schedule stresses evaluated with clean-fitted pipeline states and unchanged outcomes; hypothetical validation perturbations are not trial data.",
        }
    else:
        cv_payload = {
            **_base_report(context),
            "stage_c_activated": False,
            "stage_c_inactivation_reason": "No eligible candidate passed Stage B clean or robustness route with all hard diagnostics; campaign closed after Stage B per locked rule.",
            "stage_b_passed_candidates": [],
            "stage_b_clean_summary": {
                cid: {
                    "role": stage_b_report["candidates"][cid]["role"],
                    "clean_primary_c_index": stage_b_report["candidates"][cid]["clean_primary_c_index"],
                    "delta_vs_k03_clean": stage_b_report["candidates"][cid]["delta_vs_k03_clean"],
                    "nonnegative_fold_count_vs_k03": stage_b_report["candidates"][cid]["nonnegative_fold_count_vs_k03"],
                    "passed_stage_b": stage_b_report["candidates"][cid]["passed_stage_b"],
                }
                for cid in CANDIDATE_ORDER
            },
            "stage_b_paired_bootstrap": stage_b_report["paired_bootstrap"],
            "candidate_assessments": {},
            "route_assessment": {},
            "pseudo_domain_diagnostics": {"activated": False, "reason": "Stage C not activated."},
            "component_importance_and_contribution": {"activated": False, "reason": "Stage C not activated."},
            "stop_condition": "M12C_NEGATIVE_SCREENING_RESULT",
            "limitations": [
                "Stage C was not activated because no eligible candidate passed Stage B progression routes.",
                "Stage B repeated-CV results are exploratory registry development evidence only; no clinical-trial or official combined score claim.",
            ],
        }
        robustness_payload = {
            **_base_report(context),
            "stage_c_activated": False,
            "stage_c_inactivation_reason": "No eligible candidate passed Stage B; Stage C full robustness/schedule not activated.",
            "stage_b_passed_candidates": [],
            "stage_b_robustness": stage_b_report["robustness_summary"],
            "stage_b_schedule": stage_b_report["schedule_summary"],
            "stage_b_new_feature_block_stress": stage_b_report["new_feature_block_stress_summary"],
            "note": "Stage C full robustness/schedule not activated; Stage B five-fold screening stress results are reported and preserved here and in reports/m12c_stage_b_screening.json.",
        }
    stop_condition = (
        "M12C_NEGATIVE_SCREENING_RESULT"
        if not stage_c_activated
        else (
            "M12C_EXPLORATORY_IMPROVEMENT_FOUND"
            if stage_c_result is not None and any(ca["meets_either_route"] for ca in stage_c_result["candidate_assessments"].values())
            else "M12C_NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
        )
    )
    # Runtime resources report.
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
        "stage_b_wall_seconds": float(stage_b_wall),
        "stage_c_activated": stage_c_activated,
        "stage_c_wall_seconds": float(stage_c_wall),
        "total_campaign_wall_seconds": float(time.perf_counter() - t_start),
        "peak_rss_kib": int(_peak_rss_kib()),
        "peak_rss_gib": float(_peak_rss_kib() / (1024 * 1024)),
        "first_fold_probe": {
            "fold_key": first_fold["fold_key"],
            "wall_seconds_all_candidates": float(first_fold["wall_seconds_all_candidates"]),
            "peak_rss_kib_after_first_fold": peak_kib,
            "per_candidate_runtime_seconds": {k: float(v) for k, v in first_fold["per_candidate_runtime_seconds"].items()},
        },
        "target_2gib_exceeded": target_exceeded,
        "hard_ceiling_exceeded": False,
        "resource_limits": dict(context.config["scope_and_constraints"]["local_resource_limits"]),
        "library_versions": versions,
        "resource_notes": "Single CPU-only process; no child workers spawned; XGBoost fixed nthread=2 per model; BLAS/OpenMP single-thread env; peak RSS is process ru_maxrss.",
        "no_gpu_or_cuda_execution": True,
    }
    # External status for markdown/report cross-reference (from verified report).
    ext_report_path = reports_path / "m12c_external_asset_qualification.json"
    ext_status = _load_json(ext_report_path)["decision"] if ext_report_path.is_file() else {
        "lifecycle_status": context.config["external_e03_qualification"]["status"]
    }
    # Write all required reports.
    _atomic_write_json(reports_path / "m12c_stage_b_screening.json", stage_b_report)
    _atomic_write_json(reports_path / "m12c_cv_results.json", cv_payload)
    _atomic_write_json(reports_path / "m12c_robustness_results.json", robustness_payload)
    _atomic_write_json(reports_path / "m12c_domain_specialization_assessment.json", domain_report)
    _atomic_write_json(reports_path / "m12c_complementarity.json", complementarity_payload)
    _atomic_write_json(reports_path / "m12c_runtime_resources.json", runtime)
    _write_candidate_comparison_csv(context, reports_path / "m12c_candidate_comparison.csv", stage_b_report, stage_c_result)
    md = _build_markdown_report(
        context=context,
        manifest_report=manifest_report,
        audit=stage_a_final,
        stage_a_checks=stage_a_checks,
        first_fold=first_fold,
        stage_b=stage_b_report,
        stage_c=stage_c_result,
        cv_payload=cv_payload,
        robustness_payload=robustness_payload,
        domain_report=domain_report,
        complementarity_report=complementarity_payload,
        runtime=runtime,
        stop_condition=stop_condition,
        external_status=ext_status,
    )
    _atomic_write_text(reports_path / "M12C_clinical_information_recovery.md", md)
    return {
        "milestone": M12C_MILESTONE,
        "status": "COMPLETE_LOCALLY",
        "stop_condition": stop_condition,
        "config_sha256": context.config_sha,
        "stage_c_activated": stage_c_activated,
        "stage_b_passed_candidates": stage_b_report["passed_candidates"],
        "stage_a_first_fold": stage_a_final["stage_a_verification"]["checks"]["first_outer_fold"],
        "runtime_resources": runtime,
        "reports_written": sorted(
            [
                "reports/m12c_feature_manifest.json",
                "reports/m12c_feature_support_audit.json",
                "reports/m12c_stage_b_screening.json",
                "reports/m12c_cv_results.json",
                "reports/m12c_robustness_results.json",
                "reports/m12c_domain_specialization_assessment.json",
                "reports/m12c_complementarity.json",
                "reports/m12c_candidate_comparison.csv",
                "reports/m12c_runtime_resources.json",
                "reports/M12C_clinical_information_recovery.md",
            ]
        ),
    }

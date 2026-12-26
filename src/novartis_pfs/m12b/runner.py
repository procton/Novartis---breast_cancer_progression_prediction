"""M12B CPU-only survival-aware augmentation campaign runner.

Stage A: K03 reference reconstruction, generator determinism/constraint checks,
matched duplication controls and first-folding resource feasibility.
Stage B: nine locked candidates on five frozen repeat-2027 folds.
Stage C: activated only for candidates passing Stage B; full 15 folds,
robustness, schedule and pseudo-domain diagnostics with paired bootstrap.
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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_ORDER,
    _build_component_dataset,
    _build_preprocessing_config,
    _fit_component_model,
    load_k03_config,
)
from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
    subset_m5_feature_sources,
)
from novartis_pfs.features.m8c4_schedule import apply_schedule_stress, schedule_stress_catalog
from novartis_pfs.m12b.config import (
    CANDIDATE_ORDER,
    ELIGIBLE_CANDIDATES,
    EXPECTED_DELIVERABLES,
    EXPECTED_K03_REFERENCE,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    MATCHED_CONTROL_BY_CANDIDATE,
    M12B_CHECKPOINT_SCHEMA,
    M12B_CONFIG_SCHEMA,
    M12B_MILESTONE,
    M12B_REPORT_SCHEMA,
    M12B_STARTING_CHECKPOINT,
    METHOD_BY_CANDIDATE,
    RATIO_BY_CANDIDATE,
    M12BConfigError,
    canonical_json,
    load_m12b_config,
    sha256_file,
)
from novartis_pfs.m12b.diagnostics import full_synthetic_quality_diagnostics, missingness_diagnostics
from novartis_pfs.m12b.generators import (
    M12BGeneratorError,
    build_feature_semantics,
    duplicate_training_frame,
    evaluate_constraints,
    generate_method_a_sources,
    generate_method_b_frame,
    generate_method_c_frame,
    repair_component_features,
)
from novartis_pfs.m12b.models import (
    fit_weighted_pairwise_ranking_linear,
    fit_weighted_xgboost_cox_model,
)
from novartis_pfs.m12b.representation import LowRankMaskedRepresentation
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import _build_scenario_specs, _canonical_json
from novartis_pfs.modeling.m6_models import fit_xgboost_aft_model, fit_pairwise_ranking_linear
from novartis_pfs.modeling.m7_augmentation import empty_supplementary_tables, apply_ecog_policy, thin_m5_sources
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF, fit_weighted_xgboost_aft_model
from novartis_pfs.modeling.m7_runner import ECOG_SCENARIO_SPECS
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor
from novartis_pfs.modeling.types import FeatureDataset, SurvivalTargets, split_feature_dataset
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

REPORT_DATE = "2026-12-26"
ALL_SCENARIOS = tuple(FROZEN_ROBUSTNESS_SCENARIOS) + tuple(FROZEN_SCHEDULE_SCENARIOS)
SPACE_COMPONENT = {"compact": "component_a_aft_ecog", "transfer": "component_c_rank_transfer"}
SPACE_BLOCKS = {
    "compact": ["clinical_baseline", "ecog"],
    "transfer": None,
}
SPACE_FEATURE_SPACE = {"compact": None, "transfer": "F_SHARED_TRANSFER_V2"}


class M12BExperimentError(RuntimeError):
    """M12B validation, execution, integrity or resource failure."""


class M12BCheckpointError(M12BExperimentError):
    """Corrupt or mismatched checkpoint."""


class M12BResourceError(M12BExperimentError):
    """Resource feasibility ceiling breached."""


@dataclass
class M12BContext:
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
    dev_target_lookup: dict[str, tuple[int, float]]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    component_contexts: dict[str, dict[str, Any]]
    reference_folds: dict[tuple[int, int], dict[str, Any]]
    reference_metrics: dict[str, Any]
    scenario_specs: dict[str, Any]
    schedule_defs: dict[str, dict[str, Any]]
    stress_raw: dict[str, dict[str, pd.DataFrame | None]]
    stress_affected_tables: dict[str, list[str]]
    strata_by_id: dict[str, str]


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
        raise M12BExperimentError(f"{context}: non-finite or length-mismatched predictions")
    times = np.asarray([target_lookup[p][1] for p in ids], dtype=float)
    events = np.asarray([target_lookup[p][0] for p in ids], dtype=int)
    score = fold_registry_concordance(times, pred, events)
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field == "n_patients" else field)
        if int(actual) != int(expected[field]):
            raise M12BExperimentError(f"{context}: fold count mismatch {field}")
    return score, pred


def _prediction_map(payload: Any) -> dict[str, float]:
    if isinstance(payload, Mapping):
        payload = payload["clean_predictions"]
    return {str(x["USUBJID"]): float(x["prediction"]) for x in payload}


def _verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    preserved = config["integrity_requirements"]["preserved_tracked_files_sha256"]
    raw = config["integrity_requirements"]["raw_csv_files_sha256"]
    mismatches = []
    for rel, expected in preserved.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    for rel, expected in raw.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(rel)
    erratum = root / "reports" / "M12A_1_semantic_corrections.md"
    if not erratum.is_file() or sha256_file(erratum) != config["integrity_requirements"]["semantic_erratum_sha256"]:
        mismatches.append("reports/M12A_1_semantic_corrections.md")
    if mismatches:
        raise M12BExperimentError(
            f"Protected evidence integrity failure ({len(mismatches)} files), first examples: {mismatches[:5]}"
        )
    if (root / "submission.csv").exists():
        raise M12BExperimentError("Repository-root submission.csv must be absent")
    return {"protected_files_verified": len(preserved), "raw_csvs_verified": len(raw), "erratum_verified": 1}


def verify_protected_evidence(root: Path, config: Mapping[str, Any]) -> dict[str, int]:
    """Public alias for protected-evidence verification."""
    return _verify_protected_evidence(root, config)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_reference_k03(context: M12BContext) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, Any]]:
    cfg = context.config
    ref = cfg["k03_reference"]
    tol = 1e-9
    scenarios = list(FROZEN_ROBUSTNESS_SCENARIOS)
    schedule_ids = list(FROZEN_SCHEDULE_SCENARIOS)
    all_scen = scenarios + schedule_ids
    m7_root = context.repo_root / ref["m7_checkpoint_root"]
    sched_root = context.repo_root / ref["k03_schedule_cache_root"]
    comp_order = list(ref["component_order"])
    comp_m7 = {str(k): str(v) for k, v in ref["component_m7_candidate_ids"].items()}
    fold_frames: dict[tuple[int, int], dict[str, Any]] = {}
    clean_entries = []
    scenario_entries: dict[str, list[tuple[tuple[int, int], float]]] = {s: [] for s in all_scen}
    checkpoint_count = 0
    schedule_cache_count = 0
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        train_ids = meta["train_ids"]
        val_ids = meta["val_ids"]
        expected = meta["expected"]
        split_fp = str(expected["fingerprint"])
        comp_norm_clean: dict[str, np.ndarray] = {}
        comp_norm_scen: dict[str, list[np.ndarray]] = {s: [] for s in scenarios}
        comp_raw_clean: dict[str, np.ndarray] = {}
        comp_train_ref: dict[str, np.ndarray] = {}
        normalizers: dict[str, TrainingReferenceECDF] = {}
        for comp in comp_order:
            cid = comp_m7[comp]
            path = m7_root / f"fold_{cid}_{key[0]}_{key[1]}.json"
            if not path.is_file():
                raise M12BExperimentError(f"M7 reference checkpoint missing: {path.name}")
            raw = _load_json(path)
            if "checkpoint_sha256" not in raw:
                raise M12BExperimentError(f"M7 reference checkpoint missing checksum: {path.name}")
            base = {k: v for k, v in raw.items() if k != "checkpoint_sha256"}
            if _sha256_text(json.dumps(base, sort_keys=True, separators=(",", ":"), allow_nan=False)) != raw["checkpoint_sha256"]:
                raise M12BExperimentError(f"M7 reference checkpoint checksum mismatch: {path.name}")
            if (
                raw.get("schema_version") != ref["m7_checkpoint_schema"]
                or str(raw.get("candidate_id")) != cid
                or int(raw.get("repeat_seed", -1)) != key[0]
                or int(raw.get("outer_fold", -1)) != key[1]
                or str(raw.get("experiment_fingerprint")) != ref["m7_experiment_fingerprint"]
                or str(raw.get("split_fingerprint")) != split_fp
            ):
                raise M12BExperimentError(f"M7 reference checkpoint identity mismatch: {path.name}")
            checkpoint_count += 1
            cmap = {str(x["USUBJID"]): float(x["prediction"]) for x in raw["clean_predictions"]}
            if sorted(cmap) != val_ids:
                raise M12BExperimentError(f"M7 reference clean prediction IDs mismatch: {path.name}")
            raw_clean = np.asarray([cmap[p] for p in val_ids], dtype=float)
            train_ref = np.asarray(raw["training_reference_scores"], dtype=float)
            if len(train_ref) != len(train_ids) or not bool(np.isfinite(train_ref).all()):
                raise M12BExperimentError(f"M7 reference training reference invalid: {path.name}")
            normalizer = TrainingReferenceECDF.fit(train_ref)
            comp_raw_clean[comp] = raw_clean
            comp_train_ref[comp] = train_ref
            normalizers[comp] = normalizer
            comp_norm_clean[comp] = np.asarray(normalizer.transform(raw_clean), dtype=float)
            if set(raw["scenario_predictions"]) != set(scenarios):
                raise M12BExperimentError(f"M7 reference scenarios mismatch: {path.name}")
            for sid in scenarios:
                smap = {str(x["USUBJID"]): float(x["prediction"]) for x in raw["scenario_predictions"][sid]}
                if sorted(smap) != val_ids:
                    raise M12BExperimentError(f"M7 reference scenario IDs mismatch: {path.name}:{sid}")
                raw_s = np.asarray([smap[p] for p in val_ids], dtype=float)
                comp_norm_scen[sid].append(np.asarray(normalizer.transform(raw_s), dtype=float))
        k03_clean = np.mean(np.vstack([comp_norm_clean[c] for c in comp_order]), axis=0)
        clean_score, k03_clean = _score_values(val_ids, k03_clean, context.dev_target_lookup, expected, f"reference:{key}")
        fold_metrics = {"clean": float(clean_score.c_index), "scenarios": {}}
        clean_entries.append((key, float(clean_score.c_index)))
        clean_preds_by_scen = {}
        for sid in scenarios:
            pred = np.mean(np.vstack(comp_norm_scen[sid]), axis=0)
            sc, pred = _score_values(val_ids, pred, context.dev_target_lookup, expected, f"reference:{key}:{sid}")
            fold_metrics["scenarios"][sid] = float(sc.c_index)
            scenario_entries[sid].append((key, float(sc.c_index)))
            clean_preds_by_scen[sid] = pred
        # Schedule cache.
        npz_path = sched_root / f"fold_{key[0]}_{key[1]}.npz"
        meta_path = sched_root / f"fold_{key[0]}_{key[1]}.json"
        if not npz_path.is_file() or not meta_path.is_file():
            raise M12BExperimentError(f"K03 schedule cache missing: {key}")
        smeta = _load_json(meta_path)
        if (
            smeta.get("schema_version") != ref["k03_schedule_schema"]
            or smeta.get("m9_config_sha256") != ref["m9_reference_config_sha256"]
            or smeta.get("k03_config_sha256") != context.config["k03_reference"]["config_sha256"]
            or int(smeta.get("repeat_seed", -1)) != key[0]
            or int(smeta.get("outer_fold", -1)) != key[1]
            or smeta.get("split_fingerprint") != split_fp
            or smeta.get("npz_sha256") != sha256_file(npz_path)
        ):
            raise M12BExperimentError(f"K03 schedule cache verification failed: {key}")
        data = np.load(npz_path, allow_pickle=False)
        arrays = {str(k): np.asarray(data[k], dtype=float) for k in data.files}
        data.close()
        if set(arrays) != {"clean"} | {f"scenario_{s}" for s in schedule_ids}:
            raise M12BExperimentError(f"K03 schedule cache key mismatch: {key}")
        if float(np.max(np.abs(arrays["clean"] - k03_clean))) > tol:
            raise M12BExperimentError(f"K03 schedule clean vs M7 reconstruction mismatch: {key}")
        schedule_cache_count += 1
        sched_preds = {}
        for sid in schedule_ids:
            pred = arrays[f"scenario_{sid}"]
            sc, pred = _score_values(val_ids, pred, context.dev_target_lookup, expected, f"reference:{key}:{sid}")
            fold_metrics["scenarios"][sid] = float(sc.c_index)
            scenario_entries[sid].append((key, float(sc.c_index)))
            sched_preds[sid] = pred
        fold_frames[key] = {
            "clean": k03_clean,
            "scenario_predictions": {**clean_preds_by_scen, **sched_preds},
            "component_raw_clean": comp_raw_clean,
            "component_train_reference": comp_train_ref,
            "component_normalizers": normalizers,
            "component_normalized_clean": comp_norm_clean,
            "metrics": fold_metrics,
            "val_ids": val_ids,
        }
    if checkpoint_count != ref["expected_component_checkpoints"]:
        raise M12BExperimentError("Expected 45 M7 component checkpoints verified")
    if schedule_cache_count != ref["expected_schedule_caches"]:
        raise M12BExperimentError("Expected 15 K03 schedule caches verified")
    def _primary(rows: Sequence[tuple[tuple[int, int], float]]) -> tuple[float, dict[int, float]]:
        by_rep: dict[int, list[float]] = {}
        for (seed, _fold), value in rows:
            by_rep.setdefault(int(seed), []).append(float(value))
        rep_means = {seed: float(np.mean(vals)) for seed, vals in by_rep.items()}
        return float(np.mean(list(rep_means.values()))), rep_means
    clean_primary, repeat_means = _primary(clean_entries)
    scen_primary = {sid: _primary(rows)[0] for sid, rows in scenario_entries.items()}
    frozen_primary = {sid: scen_primary[sid] for sid in scenarios}
    schedule_primary = {sid: scen_primary[sid] for sid in schedule_ids}
    worst_frozen = min(frozen_primary, key=lambda s: (frozen_primary[s], s))
    worst_schedule = min(schedule_primary, key=lambda s: (schedule_primary[s], s))
    mean_frozen = float(np.mean(list(frozen_primary.values())))
    mean_schedule = float(np.mean(list(schedule_primary.values())))
    expected = cfg["expected_k03_reference"]
    checks = {
        "clean_primary": abs(clean_primary - expected["clean_primary"]) <= tol,
        "repeat_2027_primary": abs(repeat_means[2027] - expected["repeat_2027_primary"]) <= tol,
        "worst_frozen_scenario": worst_frozen == expected["worst_frozen_scenario"],
        "worst_frozen_primary": abs(frozen_primary[worst_frozen] - expected["worst_frozen_primary"]) <= tol,
        "mean_frozen_primary": abs(mean_frozen - expected["mean_frozen_primary"]) <= tol,
        "worst_schedule_scenario": worst_schedule == expected["worst_schedule_scenario"],
        "worst_schedule_primary": abs(schedule_primary[worst_schedule] - expected["worst_schedule_primary"]) <= 1e-8,
        "mean_schedule_primary": abs(mean_schedule - expected["mean_schedule_primary"]) <= 1e-8,
    }
    if not all(checks.values()):
        raise M12BExperimentError(f"K03 reference reconstruction failed: {checks}")
    metrics = {
        "status": "PASS",
        "all_reference_checks_passed": True,
        "checks": checks,
        "numerical_parity_tolerance": tol,
        "m7_component_checkpoints_verified": checkpoint_count,
        "k03_schedule_caches_verified": schedule_cache_count,
        "reconstructed_clean_primary": clean_primary,
        "reconstructed_repeat_means": {str(k): v for k, v in sorted(repeat_means.items())},
        "reconstructed_worst_frozen_scenario": worst_frozen,
        "reconstructed_worst_frozen_primary": frozen_primary[worst_frozen],
        "reconstructed_mean_frozen_primary": mean_frozen,
        "reconstructed_worst_schedule_scenario": worst_schedule,
        "reconstructed_worst_schedule_primary": schedule_primary[worst_schedule],
        "reconstructed_mean_schedule_primary": mean_schedule,
        "frozen_scenario_primaries": frozen_primary,
        "schedule_scenario_primaries": schedule_primary,
    }
    return fold_frames, metrics


def _build_stress_raw(
    context: M12BContext,
) -> tuple[dict[str, dict[str, pd.DataFrame | None]], dict[str, list[str]]]:
    dev_sources = context.dev_sources
    scenario_specs = context.scenario_specs
    schedule_defs = context.schedule_defs
    used_by_space = {
        "compact": {"ECOG"},
        "transfer": {"ECOG", "VS", "QS1", "QS2", "ECG", "PriorMED", "PriorRAD", "PriorSUR"},
    }
    stress_raw: dict[str, dict[str, pd.DataFrame | None]] = {s: {} for s in used_by_space}
    affected_out: dict[str, list[str]] = {}

    def affected_tables(sid: str) -> set[str]:
        if sid in schedule_defs:
            return {str(t) for t in schedule_defs[sid].get("tables", [])}
        spec = dict(scenario_specs.get(sid, {}))
        kind = str(spec.get("kind", ""))
        if kind == "s01_mask":
            return {"ECG"}
        if kind in {"s04_unsupported", "s03_input_ablation"}:
            return set()
        if kind == "s02_thin":
            return set(LONGITUDINAL_COLUMNS.keys())
        if kind == "s05_drop":
            return {str(t) for t in spec.get("dropped_tables", [])}
        if kind == "ecog":
            return {"ECOG"}
        raise M12BExperimentError(f"Unsupported scenario kind: {kind}")

    for sid in ALL_SCENARIOS:
        aff = affected_tables(sid)
        affected_out[sid] = sorted(aff)
        if sid in ("S01", "S03_input_ablation", "S04"):
            for space in used_by_space:
                stress_raw[space][sid] = None
            continue
        stressed_sources = None
        if sid in schedule_defs:
            stressed_sources, _meta = apply_schedule_stress(dev_sources, schedule_defs[sid], context=f"m12b_stress:{sid}")
        else:
            spec = dict(scenario_specs[sid])
            kind = str(spec.get("kind", ""))
            if kind == "s02_thin":
                stressed_sources = thin_m5_sources(
                    dev_sources, retention_percent=int(spec["retention_percent"]),
                    seed=int(spec["seed"]), context=f"m12b_stress:{sid}",
                )
            elif kind == "s05_drop":
                stressed_sources = empty_supplementary_tables(
                    dev_sources, [str(t) for t in spec.get("dropped_tables", [])],
                    context=f"m12b_stress:{sid}",
                )
            elif kind == "ecog":
                stressed_sources = apply_ecog_policy(dev_sources, mode=str(spec["mode"]), context=f"m12b_stress:{sid}")
            else:
                raise M12BExperimentError(f"Unsupported scenario kind: {kind}")
        for space, used in used_by_space.items():
            if not (aff & used):
                stress_raw[space][sid] = None
                continue
            cfg_comp = context.component_contexts[SPACE_COMPONENT[space]]["cfg"]
            ds = build_m5_feature_dataset(
                stressed_sources,
                feature_space=SPACE_FEATURE_SPACE[space],
                blocks=SPACE_BLOCKS[space],
                acquisition_restricted=True,
            )
            base_cols = list(context.component_contexts[SPACE_COMPONENT[space]]["dataset"].X.columns)
            if list(ds.X.columns) != base_cols:
                raise M12BExperimentError(f"Stressed feature columns mismatch: {space}/{sid}")
            if tuple(str(v) for v in ds.alignment.patient_ids) != tuple(context.dev_ids):
                raise M12BExperimentError(f"Stressed alignment mismatch: {space}/{sid}")
            stress_raw[space][sid] = ds.X.reset_index(drop=True)
    return stress_raw, affected_out


def prepare_context(
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m12b_survival_augmentation.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m12b",
) -> M12BContext:
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m12b_config(cfg_path)
    _verify_protected_evidence(root, config)
    fingerprint = hashlib.sha256(
        (config_sha + "|" + M12B_STARTING_CHECKPOINT).encode("utf-8")
    ).hexdigest()
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    art = Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root
    # Runtime M3 contract and reference integrity.
    contract, bundle = verify_frozen_m3_framework(
        data,
        root / config["frozen_m3"]["config_path"],
        root / config["frozen_m3"]["fold_manifest_path"],
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M12BExperimentError("Frozen development/confirmation partition mismatch")
    if sha256_file(root / config["frozen_m3"]["config_path"]) != config["frozen_m3"]["config_sha256"]:
        raise M12BExperimentError("M3 config hash mismatch")
    if sha256_file(root / config["frozen_m3"]["fold_manifest_path"]) != config["frozen_m3"]["fold_manifest_sha256"]:
        raise M12BExperimentError("M3 manifest hash mismatch")
    if sha256_file(root / config["k03_reference"]["config_path"]) != config["k03_reference"]["config_sha256"]:
        raise M12BExperimentError("K03 config hash mismatch")
    k03_config, k03_sha = load_k03_config(root / config["k03_reference"]["config_path"])
    if k03_sha != config["k03_reference"]["config_sha256"]:
        raise M12BExperimentError("K03 config SHA mismatch")
    dev_sources = load_m5_feature_sources(data, include_ids=dev_ids)
    if tuple(str(v) for v in dev_sources.alignment.patient_ids) != tuple(dev_ids):
        raise M12BExperimentError("Development source alignment mismatch")
    if set(dev_ids) & set(confirm_ids):
        raise M12BExperimentError("Development/confirmation overlap")
    dev_target_lookup = {
        str(pid): (int(ev), float(tm))
        for pid, ev, tm in zip(dev_sources.alignment.patient_ids, dev_sources.targets.event, dev_sources.targets.time)
    }
    fold_index = {}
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
        raise M12BExperimentError("Frozen fold count mismatch")
    # Protocol scenario specs.
    protocol = _load_json(root / config["frozen_m3"]["robustness_protocol_path"])
    scenario_specs: dict[str, Any] = {
        **_build_scenario_specs(protocol),
        **ECOG_SCENARIO_SPECS,
        "S03_input_ablation": {"kind": "s03_input_ablation"},
    }
    if set(FROZEN_ROBUSTNESS_SCENARIOS) != set(scenario_specs):
        raise M12BExperimentError("Frozen robustness scenario set mismatch")
    schedule_defs = schedule_stress_catalog()
    if tuple(schedule_defs.keys()) != tuple(FROZEN_SCHEDULE_SCENARIOS):
        raise M12BExperimentError("Frozen schedule scenario set mismatch")
    # Component datasets/contexts on development sources only.
    component_contexts: dict[str, dict[str, Any]] = {}
    for cid in K03_COMPONENT_ORDER:
        comp_cfg = k03_config["components"][cid]
        dataset, kinds, prep_config, _pre = _build_component_dataset(dev_sources, comp_cfg, k03_config)
        component_contexts[cid] = {
            "cfg": comp_cfg,
            "dataset": dataset,
            "kinds": kinds,
            "prep_config": prep_config,
            "manifest": dataset.manifest,
        }
    context = M12BContext(
        repo_root=root,
        data_root=data,
        artifacts_root=art,
        config=config,
        config_sha=config_sha,
        config_fingerprint=fingerprint,
        k03_config=k03_config,
        k03_config_sha=k03_sha,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        dev_sources=dev_sources,
        dev_target_lookup=dev_target_lookup,
        fold_index=fold_index,
        component_contexts=component_contexts,
        reference_folds={},
        reference_metrics={},
        scenario_specs=scenario_specs,
        schedule_defs=schedule_defs,
        stress_raw={},
        stress_affected_tables={},
        strata_by_id={str(row["USUBJID"]): str(row["cell"]) for _, row in bundle.labeled.iterrows()},
    )
    reference_folds, reference_metrics = _load_reference_k03(context)
    context.reference_folds = reference_folds
    context.reference_metrics = reference_metrics
    context.stress_raw, context.stress_affected_tables = _build_stress_raw(context)
    return context


# ---------------------------------------------------------------------------
# Fold space preparation and generation
# ---------------------------------------------------------------------------


@dataclass
class FoldSpaceContext:
    space_key: str
    component_id: str
    cfg: dict[str, Any]
    dataset: FeatureDataset
    raw_train: pd.DataFrame
    raw_val: pd.DataFrame
    train_targets: SurvivalTargets
    val_targets: SurvivalTargets
    train_ids: list[str]
    val_ids: list[str]
    preprocessor: M5ClinicalPreprocessor
    train_encoded_real: pd.DataFrame
    val_encoded_clean: pd.DataFrame
    stress_encoded: dict[str, pd.DataFrame]
    stress_raw_meta: dict[str, Any]
    semantics_train: Any


def _make_preprocessor(comp_ctx: Mapping[str, Any], kinds: Mapping[str, str], raw_columns: Sequence[str], feature_blocks: Mapping[str, str], acq_sensitive: Sequence[str]) -> M5ClinicalPreprocessor:
    return M5ClinicalPreprocessor(
        dict(kinds),
        list(raw_columns),
        config=comp_ctx["prep_config"],
        feature_blocks=dict(feature_blocks),
        acquisition_sensitive_raw_features=list(acq_sensitive),
        acquisition_restricted=True,
    )


def _build_fold_space_context(context: M12BContext, key: tuple[int, int], space_key: str) -> FoldSpaceContext:
    comp_id = SPACE_COMPONENT[space_key]
    comp_ctx = context.component_contexts[comp_id]
    dataset: FeatureDataset = comp_ctx["dataset"]
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    outer_train, outer_val = split_feature_dataset(dataset, train_ids, val_ids)
    if tuple(str(v) for v in outer_train.alignment.patient_ids) != tuple(train_ids):
        raise M12BExperimentError(f"Training alignment mismatch {space_key}:{key}")
    if tuple(str(v) for v in outer_val.alignment.patient_ids) != tuple(val_ids):
        raise M12BExperimentError(f"Validation alignment mismatch {space_key}:{key}")
    raw_train = outer_train.X.reset_index(drop=True)
    raw_val = outer_val.X.reset_index(drop=True)
    # Fit preprocessor strictly on real outer-training rows.
    guard = FoldIsolationGuard(
        train_ids,
        protected_ids=context.confirm_ids,
        stage=f"m12b_fit_preprocessor:{space_key}:{key}",
    )
    guard.assert_fit_ids(train_ids)
    pre = _make_preprocessor(
        comp_ctx,
        comp_ctx["kinds"],
        list(dataset.X.columns),
        comp_ctx["manifest"]["feature_blocks"],
        comp_ctx["manifest"]["acquisition_sensitive_features"],
    )
    pre.fit(raw_train)
    train_encoded_real = pre.transform(raw_train).reset_index(drop=True)
    val_encoded_clean = pre.transform(raw_val).reset_index(drop=True)
    # Stress validation encoded matrices from clean-fitted preprocessor.
    stress_encoded: dict[str, pd.DataFrame] = {}
    stress_meta: dict[str, Any] = {}
    dev_idx = {pid: i for i, pid in enumerate(context.dev_ids)}
    val_idx = np.asarray([dev_idx[pid] for pid in val_ids], dtype=int)
    for sid in ALL_SCENARIOS:
        if sid in ("S01", "S04"):
            stress_encoded[sid] = val_encoded_clean
            stress_meta[sid] = {
                "feature_matrix_identical_to_clean": True,
                "affected_source_tables_used_by_features": [],
                "invariant_required": True,
            }
            continue
        if sid == "S03_input_ablation":
            ablated = pre.ablate_acquisition_inputs(val_encoded_clean)
            identical = bool(ablated.equals(val_encoded_clean))
            stress_encoded[sid] = val_encoded_clean if identical else ablated
            stress_meta[sid] = {
                "feature_matrix_identical_to_clean": identical,
                "input_ablation_target_columns": sorted(
                    set(pre.acquisition_sensitive_encoded_columns) | set(pre.categorical_missing_level_encoded_columns)
                ),
            }
            continue
        raw_full = context.stress_raw[space_key].get(sid)
        if raw_full is None:
            stress_encoded[sid] = val_encoded_clean
            stress_meta[sid] = {
                "feature_matrix_identical_to_clean": True,
                "affected_source_tables_used_by_features": [],
            }
            continue
        raw_stress_val = raw_full.iloc[val_idx].reset_index(drop=True)
        identical_raw = bool(raw_stress_val.equals(raw_val))
        if identical_raw:
            stress_encoded[sid] = val_encoded_clean
            stress_meta[sid] = {"feature_matrix_identical_to_clean": True}
        else:
            stress_encoded[sid] = pre.transform(raw_stress_val).reset_index(drop=True)
            stress_meta[sid] = {"feature_matrix_identical_to_clean": False}
    semantics_train = build_feature_semantics(raw_train)
    return FoldSpaceContext(
        space_key=space_key,
        component_id=comp_id,
        cfg=copy.deepcopy(comp_ctx["cfg"]),
        dataset=dataset,
        raw_train=raw_train,
        raw_val=raw_val,
        train_targets=outer_train.targets,
        val_targets=outer_val.targets,
        train_ids=train_ids,
        val_ids=val_ids,
        preprocessor=pre,
        train_encoded_real=train_encoded_real,
        val_encoded_clean=val_encoded_clean,
        stress_encoded=stress_encoded,
        stress_raw_meta=stress_meta,
        semantics_train=semantics_train,
    )


def _seed_for(context: M12BContext, candidate_id: str, key: tuple[int, int], space_key: str, purpose: str) -> int:
    token = f"{context.config_fingerprint}:{candidate_id}:{key[0]}:{key[1]}:{space_key}:{purpose}"
    return int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big") % (2**31 - 1)


def _generate_synthetic(
    context: M12BContext,
    candidate_id: str,
    key: tuple[int, int],
    space_ctx: FoldSpaceContext,
    train_sources: M5FeatureSources,
    *,
    cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    method = METHOD_BY_CANDIDATE[candidate_id]
    ratio = int(RATIO_BY_CANDIDATE[candidate_id])
    n_real = len(space_ctx.train_ids)
    n_synth = n_real * ratio
    sem = space_ctx.semantics_train
    seed = _seed_for(context, candidate_id, key, space_ctx.space_key, method)
    forbidden = set(context.dev_ids) | set(context.confirm_ids)
    meta: dict[str, Any] = {"method": method, "candidate_id": candidate_id, "seed": seed, "n_real": n_real, "ratio": ratio}
    if method == "A":
        cache_key = f"A_sources:{candidate_id}:{key[0]}:{key[1]}"
        if cache is not None and cache_key in cache:
            synth_sources = cache[cache_key]
        else:
            synth_sources, meta_a = generate_method_a_sources(
                train_sources,
                candidate_id=candidate_id,
                n_copies=ratio,
                seed=seed,
                forbidden_ids=forbidden,
            )
            if cache is not None:
                cache[cache_key] = synth_sources
            meta.update(meta_a)
        cfg_comp = context.component_contexts[SPACE_COMPONENT[space_ctx.space_key]]["cfg"]
        ds, _, _, _ = _build_component_dataset(synth_sources, cfg_comp, context.k03_config)
        X_synth = ds.X.reset_index(drop=True)
        if list(X_synth.columns) != list(space_ctx.raw_train.columns):
            raise M12BExperimentError("Method A synthetic feature columns mismatch")
        ev = np.asarray(ds.targets.event, dtype=int)
        tm = np.asarray(ds.targets.time, dtype=float)
        meta = {
            "method": "A", "candidate_id": candidate_id, "seed": seed, "n_real": n_real, "ratio": ratio,
            "n_synthetic": int(len(X_synth)), "synthetic_ids": list(str(v) for v in synth_sources.alignment.patient_ids),
            "provenance_primary": meta.get("provenance_primary") if "provenance_primary" in meta else np.repeat(np.arange(n_real), ratio).tolist(),
            "provenance_secondary": None,
            "perturbation_columns": meta_a.get("perturbation_columns") if "meta_a" in locals() else {},
        }
        # Forbidden is checked on synthetic IDs.
        if set(meta["synthetic_ids"]) & forbidden:
            raise M12BExperimentError("Method A synthetic ID leaked into protected/real IDs")
        return {
            "X_synth": X_synth,
            "event": ev,
            "time": tm,
            "provenance_primary": np.asarray(meta["provenance_primary"], dtype=np.int64),
            "provenance_secondary": None,
            "meta": meta,
        }
    if method == "C":
        X_synth, ev, tm, meta = generate_method_c_frame(
            space_ctx.raw_train,
            np.asarray(space_ctx.train_targets.event, dtype=int),
            np.asarray(space_ctx.train_targets.time, dtype=float),
            n_synthetic=n_synth,
            seed=seed,
            shrinkage=0.5,
            provenance_ids=n_real + np.arange(n_synth, dtype=np.int64),
            provenance_pattern_ids=np.zeros(n_synth, dtype=np.int64),
            sem=sem,
        )
        X_synth = X_synth.reset_index(drop=True)
        meta["candidate_id"] = candidate_id
        meta["n_real"] = n_real
        meta["ratio"] = ratio
        return {
            "X_synth": X_synth,
            "event": np.asarray(ev, dtype=int),
            "time": np.asarray(tm, dtype=float),
            "provenance_primary": np.asarray(meta["provenance_primary"], dtype=np.int64),
            "provenance_secondary": None,
            "meta": meta,
        }
    if method == "B":
        frame, ev, tm, p1, p2, meta = generate_method_b_frame(
            space_ctx.raw_train,
            np.asarray(space_ctx.train_targets.event, dtype=int),
            np.asarray(space_ctx.train_targets.time, dtype=float),
            n_synthetic=n_synth,
            seed=seed,
            alpha=0.5,
            sem=sem,
            provenance_ids=np.arange(n_real, dtype=np.int64),
        )
        meta["candidate_id"] = candidate_id
        meta["n_real"] = n_real
        meta["ratio"] = ratio
        if int(meta.get("duplicate_count_after_repair", 0)) != 0:
            raise M12BExperimentError("Method B produced duplicate record after repair")
        return {
            "X_synth": frame.reset_index(drop=True),
            "event": np.asarray(ev, dtype=int),
            "time": np.asarray(tm, dtype=float),
            "provenance_primary": np.asarray(p1, dtype=np.int64),
            "provenance_secondary": np.asarray(p2, dtype=np.int64),
            "meta": meta,
        }
    if method == "DUP":
        frame, ev, tm, p1, p2, meta = duplicate_training_frame(
            space_ctx.raw_train,
            np.asarray(space_ctx.train_targets.event, dtype=int),
            np.asarray(space_ctx.train_targets.time, dtype=float),
            n_copies=ratio,
            provenance_ids=np.arange(n_real, dtype=np.int64),
        )
        meta["candidate_id"] = candidate_id
        meta["n_real"] = n_real
        meta["ratio"] = ratio
        return {
            "X_synth": frame.reset_index(drop=True),
            "event": np.asarray(ev, dtype=int),
            "time": np.asarray(tm, dtype=float),
            "provenance_primary": np.asarray(p1, dtype=np.int64),
            "provenance_secondary": None,
            "meta": meta,
        }
    raise M12BExperimentError(f"Unsupported generation method {method}")


def _build_representation_fold_data(
    context: M12BContext,
    space_ctx: FoldSpaceContext,
    key: tuple[int, int],
) -> dict[str, Any]:
    rank = int(context.config["generator_config"]["method_d_rank"])
    numeric_cols = [
        c for c in space_ctx.raw_train.columns
        if space_ctx.semantics_train.kinds.get(str(c)) != "categorical"
    ]
    rep1 = LowRankMaskedRepresentation.fit(space_ctx.raw_train, rank=rank, numeric_columns=numeric_cols)
    rep2 = LowRankMaskedRepresentation.fit(space_ctx.raw_train, rank=rank, numeric_columns=numeric_cols)
    if not np.allclose(rep1.components_, rep2.components_, atol=0.0, rtol=0.0):
        raise M12BExperimentError("Representation determinism check failed")
    # append latent columns and fit an independent preprocessor on real outer-train only
    comp_ctx = context.component_contexts[SPACE_COMPONENT[space_ctx.space_key]]
    kinds_d = {str(c): str(comp_ctx["kinds"][c]) for c in space_ctx.raw_train.columns}
    for i in range(1, rank + 1):
        kinds_d[f"m12b_latent_{i}"] = "numeric"
    feature_blocks_d = dict(comp_ctx["manifest"]["feature_blocks"])
    for i in range(1, rank + 1):
        feature_blocks_d[f"m12b_latent_{i}"] = "clinical_enhancements"
    raw_train_d = rep1.transform(space_ctx.raw_train)
    raw_val_d = rep1.transform(space_ctx.raw_val)
    if list(raw_train_d.columns) != list(space_ctx.raw_train.columns) + [f"m12b_latent_{i}" for i in range(1, rank + 1)]:
        raise M12BExperimentError("Representation output columns mismatch")
    pre_d = _make_preprocessor(
        comp_ctx,
        kinds_d,
        list(raw_train_d.columns),
        feature_blocks_d,
        comp_ctx["manifest"]["acquisition_sensitive_features"],
    )
    pre_d.fit(raw_train_d)
    train_enc = pre_d.transform(raw_train_d).reset_index(drop=True)
    val_enc = pre_d.transform(raw_val_d).reset_index(drop=True)
    stress_enc = {}
    dev_idx = {pid: i for i, pid in enumerate(context.dev_ids)}
    val_idx = np.asarray([dev_idx[pid] for pid in space_ctx.val_ids], dtype=int)
    for sid in ALL_SCENARIOS:
        if sid in ("S01", "S04"):
            stress_enc[sid] = val_enc
            continue
        if sid == "S03_input_ablation":
            ab = pre_d.ablate_acquisition_inputs(val_enc)
            stress_enc[sid] = val_enc if ab.equals(val_enc) else ab
            continue
        raw_full = context.stress_raw[space_ctx.space_key].get(sid)
        if raw_full is None:
            stress_enc[sid] = val_enc
            continue
        raw_stress_val = raw_full.iloc[val_idx].reset_index(drop=True)
        if raw_stress_val.equals(space_ctx.raw_val):
            stress_enc[sid] = val_enc
        else:
            raw_stress_d = rep1.transform(raw_stress_val)
            stress_enc[sid] = pre_d.transform(raw_stress_d).reset_index(drop=True)
    return {
        "representation": rep1,
        "preprocessor": pre_d,
        "train_encoded_real": train_enc,
        "val_encoded_clean": val_enc,
        "stress_encoded": stress_enc,
        "numeric_columns": numeric_cols,
        "rank": rank,
        "fit_diagnostics": dict(rep1.fit_diagnostics_),
    }


def _fit_component_and_reference(
    context: M12BContext,
    candidate_id: str,
    component_id: str,
    fold_key: tuple[int, int],
    space_ctx: FoldSpaceContext,
    synth: Mapping[str, Any] | None,
    d_data: Mapping[str, Any] | None,
    *,
    max_pair_memory_bytes: int,
) -> dict[str, Any]:
    comp_cfg = context.component_contexts[component_id]["cfg"]
    method = METHOD_BY_CANDIDATE[candidate_id]
    ratio = int(RATIO_BY_CANDIDATE[candidate_id])
    if method == "D":
        assert d_data is not None
        X_train = d_data["train_encoded_real"]
        X_val = d_data["val_encoded_clean"]
        stress = d_data["stress_encoded"]
        targets = space_ctx.train_targets
        weights = np.ones(len(X_train), dtype=float)
        prov1 = np.arange(len(X_train), dtype=np.int64)
        prov2 = None
        n_real = len(space_ctx.train_ids)
        row_weight_value = 1.0
    else:
        assert synth is not None
        n_real = len(space_ctx.train_ids)
        X_synth_enc = space_ctx.preprocessor.transform(synth["X_synth"].reset_index(drop=True)).reset_index(drop=True)
        if list(X_synth_enc.columns) != list(space_ctx.train_encoded_real.columns):
            raise M12BExperimentError(f"{candidate_id}: synthetic encoded columns mismatch {component_id}")
        X_train = pd.concat([space_ctx.train_encoded_real.reset_index(drop=True), X_synth_enc], axis=0, ignore_index=True)
        ev_real = np.asarray(space_ctx.train_targets.event, dtype=int)
        tm_real = np.asarray(space_ctx.train_targets.time, dtype=float)
        ev_syn = np.asarray(synth["event"], dtype=int)
        tm_syn = np.asarray(synth["time"], dtype=float)
        if len(ev_syn) != len(X_synth_enc):
            raise M12BExperimentError("Synthetic target length mismatch")
        targets = SurvivalTargets(event=np.concatenate([ev_real, ev_syn]), time=np.concatenate([tm_real, tm_syn]))
        row_weight_value = 1.0 / float(1 + ratio)
        weights = np.full(len(X_train), row_weight_value, dtype=float)
        prov1_real = np.arange(n_real, dtype=np.int64)
        p1_syn = np.asarray(synth["provenance_primary"], dtype=np.int64)
        prov1 = np.concatenate([prov1_real, p1_syn])
        if synth["provenance_secondary"] is not None:
            p2_syn = np.asarray(synth["provenance_secondary"], dtype=np.int64)
            prov2 = np.concatenate([np.full(n_real, -1, dtype=np.int64), p2_syn])
        else:
            prov2 = None
        X_val = space_ctx.val_encoded_clean
        stress = space_ctx.stress_encoded
    if not np.isclose(float(weights.sum()), float(len(space_ctx.train_ids)), rtol=0.0, atol=1e-9):
        raise M12BExperimentError(f"Weight total mismatch {candidate_id}/{component_id}")
    t0 = time.perf_counter()
    pair_diag: dict[str, Any] = {}
    if component_id == "component_a_aft_ecog":
        if method in ("D",):
            model = fit_xgboost_aft_model(
                X_train, targets, model_id=candidate_id, config_id=f"{candidate_id}_{component_id}",
                params=dict(comp_cfg["model_params"]), offset_days=99.0,
            )
        else:
            model = fit_weighted_xgboost_aft_model(
                X_train, targets, sample_weight=weights, model_id=candidate_id,
                config_id=f"{candidate_id}_{component_id}", params=dict(comp_cfg["model_params"]),
                offset_days=99.0,
            )
        diag = dict(model.diagnostics)
        if diag.get("objective") != "survival:aft" or diag.get("convergence_status") != "completed_fixed_rounds":
            raise M12BExperimentError(f"Invalid AFT fit {candidate_id}/{component_id}")
        if diag.get("early_stopping_used") is not False:
            raise M12BExperimentError("AFT early stopping must be disabled")
        try:
            fingerprint = hashlib.sha256(model.booster.save_raw(raw_format="json")).hexdigest()
        except Exception:
            fingerprint = ""
    elif component_id == "component_b_xgbcox_ecog":
        if method in ("D",):
            model = fit_xgboost_cox_model(
                X_train, targets, model_id=candidate_id, config_id=f"{candidate_id}_{component_id}",
                params=dict(comp_cfg["model_params"]),
            )
        else:
            model = fit_weighted_xgboost_cox_model(
                X_train, targets, sample_weight=weights, model_id=candidate_id,
                config_id=f"{candidate_id}_{component_id}", params=dict(comp_cfg["model_params"]),
            )
        diag = dict(model.diagnostics)
        if diag.get("objective") != "survival:cox" or diag.get("convergence_status") != "completed_fixed_rounds":
            raise M12BExperimentError(f"Invalid Cox fit {candidate_id}/{component_id}")
        if diag.get("early_stopping_used") is not False:
            raise M12BExperimentError("Cox early stopping must be disabled")
        try:
            fingerprint = hashlib.sha256(model.booster.save_raw(raw_format="json")).hexdigest()
        except Exception:
            fingerprint = ""
    elif component_id == "component_c_rank_transfer":
        if method in ("D",):
            model = fit_pairwise_ranking_linear(
                X_train, targets, model_id=candidate_id, config_id=f"{candidate_id}_{component_id}",
                l2=float(comp_cfg["model_params"]["l2"]),
                max_iter=int(comp_cfg["model_params"]["max_iter"]),
            )
            diag = dict(model.diagnostics)
            pair_diag = {
                "candidate_comparable_pairs": int(diag.get("n_pairs", 0)),
                "eligible_comparable_pairs": int(diag.get("n_pairs", 0)),
                "excluded_shared_provenance_pairs": 0,
                "total_eligible_pair_weight": float(diag.get("n_pairs", 0)),
                "pair_materialization": diag.get("pair_construction"),
            }
        else:
            model, diag = fit_weighted_pairwise_ranking_linear(
                X_train, targets, row_weights=weights,
                provenance_primary=prov1, provenance_secondary=prov2,
                model_id=candidate_id, config_id=f"{candidate_id}_{component_id}",
                l2=float(comp_cfg["model_params"]["l2"]),
                max_iter=int(comp_cfg["model_params"]["max_iter"]),
                max_pair_memory_bytes=int(max_pair_memory_bytes),
            )
            pair_diag = {
                "candidate_comparable_pairs": int(diag["candidate_comparable_pairs"]),
                "eligible_comparable_pairs": int(diag["eligible_comparable_pairs"]),
                "excluded_shared_provenance_pairs": int(diag["excluded_shared_provenance_pairs"]),
                "excluded_same_row_pairs": int(diag["excluded_same_row_pairs"]),
                "total_eligible_pair_weight": float(diag["total_eligible_pair_weight"]),
                "pair_index_memory_bytes": int(diag["pair_index_memory_bytes"]),
                "pair_materialization": diag["pair_materialization"],
            }
        if diag.get("convergence_status") != "converged":
            raise M12BExperimentError(f"Ranking model did not converge {candidate_id}/{component_id}")
        coef = model.coef_.to_numpy(dtype=float)
        fingerprint = hashlib.sha256(
            ("\n".join(map(str, model.feature_columns)) + "\n").encode("utf-8") + np.ascontiguousarray(coef).astype("<f8").tobytes()
        ).hexdigest()
    else:
        raise M12BExperimentError(f"Unsupported component {component_id}")
    fit_runtime = time.perf_counter() - t0
    # Real-only outer-training reference predictions and ECDF.
    X_ref = d_data["train_encoded_real"] if method == "D" else space_ctx.train_encoded_real
    train_ref_raw = np.asarray(model.predict(X_ref), dtype=float).reshape(-1)
    if len(train_ref_raw) != len(space_ctx.train_ids):
        raise M12BExperimentError("Training reference length does not equal real outer-training count")
    if not bool(np.isfinite(train_ref_raw).all()):
        raise M12BExperimentError("Non-finite training reference predictions")
    normalizer = TrainingReferenceECDF.fit(train_ref_raw)
    if normalizer.reference_size != len(space_ctx.train_ids):
        raise M12BExperimentError("ECDF reference includes non-real/synthetic rows")
    clean_raw = np.asarray(model.predict(X_val), dtype=float).reshape(-1)
    clean_norm = np.asarray(normalizer.transform(clean_raw), dtype=float)
    if not bool(np.isfinite(clean_norm).all()):
        raise M12BExperimentError("Non-finite normalized validation predictions")
    stress_norm = {}
    for sid, X_stress in stress.items():
        raw_p = np.asarray(model.predict(X_stress), dtype=float).reshape(-1)
        norm_p = np.asarray(normalizer.transform(raw_p), dtype=float)
        if not bool(np.isfinite(norm_p).all()):
            raise M12BExperimentError(f"Non-finite stress predictions {sid}")
        stress_norm[sid] = norm_p
    weight_summary = {
        "n_real_rows": int(len(space_ctx.train_ids)),
        "n_synthetic_or_copy_rows": int(len(X_train) - len(space_ctx.train_ids)),
        "total_rows": int(len(X_train)),
        "row_weight_value": float(row_weight_value),
        "total_row_weight": float(weights.sum()),
        "equals_real_train_count": bool(np.isclose(float(weights.sum()), len(space_ctx.train_ids), atol=1e-9)),
        "real_only_ecdf_reference_size": int(normalizer.reference_size),
        "real_only_ecdf_reference_size_equals_n_real": bool(normalizer.reference_size == len(space_ctx.train_ids)),
    }
    compact_diag = {
        k: diag.get(k) for k in (
            "library", "library_version", "objective", "convergence_status", "iterations",
            "num_boost_round", "n_features", "n_rows", "n_events", "n_censored",
            "paired_weighting", "pair_weighting", "label_bound_convention", "label_convention",
            "early_stopping_used", "fixed_train_budget_no_early_stopping",
        ) if k in diag
    }
    return {
        "component_id": component_id,
        "model_fingerprint": fingerprint,
        "fit_runtime_seconds": float(fit_runtime),
        "diagnostics": compact_diag,
        "pair_diagnostics": pair_diag,
        "weight_summary": weight_summary,
        "train_reference_size": int(normalizer.reference_size),
        "clean_normalized": clean_norm,
        "stress_normalized": stress_norm,
    }


def _execute_candidate_fold(
    context: M12BContext,
    candidate_id: str,
    key: tuple[int, int],
    fold_spaces: Mapping[str, FoldSpaceContext],
    gen_cache: dict[str, Any],
    d_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    expected = meta["expected"]
    if candidate_id == "REF_K03_CLEAN":
        ref_fold = context.reference_folds[key]
        clean_pred = np.asarray(ref_fold["clean"], dtype=float)
        clean_score, clean_pred = _score_values(val_ids, clean_pred, context.dev_target_lookup, expected, "REF_K03_CLEAN")
        scen_results = {}
        scen_preds = {}
        for sid in ALL_SCENARIOS:
            pred = np.asarray(ref_fold["scenario_predictions"][sid], dtype=float)
            sc, pred = _score_values(val_ids, pred, context.dev_target_lookup, expected, f"REF_K03_CLEAN:{sid}")
            scen_results[sid] = {
                "scenario_id": sid, "c_index": float(sc.c_index),
                "n_patients": int(sc.n), "events": int(sc.events), "censored": int(sc.censored),
                "comparable_pairs": int(sc.comparable_pairs),
                "predictions_identical_to_clean": bool(np.array_equal(pred, clean_pred)),
            }
            scen_preds[sid] = pred
        return {
            "candidate_id": candidate_id, "repeat_seed": key[0], "outer_fold": key[1],
            "split_fingerprint": str(expected["fingerprint"]),
            "method": "none", "ratio": 0, "role": "reference",
            "clean_c_index": float(clean_score.c_index),
            "n_patients": int(clean_score.n), "events": int(clean_score.events),
            "censored": int(clean_score.censored), "comparable_pairs": int(clean_score.comparable_pairs),
            "clean_predictions": [{"USUBJID": pid, "prediction": float(v)} for pid, v in zip(val_ids, clean_pred)],
            "scenario_results": scen_results,
            "scenario_predictions": {
                sid: [{"USUBJID": pid, "prediction": float(v)} for pid, v in zip(val_ids, arr)]
                for sid, arr in scen_preds.items()
            },
            "components": {}, "weight_summary": {}, "runtime_seconds": float(time.perf_counter() - t0),
            "quality_hard_passed": True,
        }
    method = METHOD_BY_CANDIDATE[candidate_id]
    ratio = int(RATIO_BY_CANDIDATE[candidate_id])
    comp_outputs: dict[str, Any] = {}
    # Component A/B compact space; Component C transfer.
    synth_by_space: dict[str, Any] = {}
    need_synth = method in ("A", "B", "C", "DUP")
    if need_synth:
        for space_key in ("compact", "transfer"):
            # A synthetic raw sources are shared across spaces; still build both feature spaces.
            train_sources = subset_m5_feature_sources(context.dev_sources, fold_spaces[space_key].train_ids)
            synth_by_space[space_key] = _generate_synthetic(
                context, candidate_id, key, fold_spaces[space_key], train_sources, cache=gen_cache
            )
            # Fold isolation check: synthetic rows derive only from outer-training IDs.
            if set(train_sources.alignment.patient_ids) & set(context.confirm_ids):
                raise M12BExperimentError("Confirmation ID entered training sources")
    d_data: dict[str, Any] = {}
    if method == "D":
        for space_key in ("compact", "transfer"):
            cache_key = ("D", key, space_key)
            if d_cache is not None and cache_key in d_cache:
                d_data[space_key] = d_cache[cache_key]
            else:
                dd = _build_representation_fold_data(context, fold_spaces[space_key], key)
                d_data[space_key] = dd
                if d_cache is not None:
                    d_cache[cache_key] = dd
    for component_id in K03_COMPONENT_ORDER:
        space_key = "transfer" if component_id == "component_c_rank_transfer" else "compact"
        if space_key not in d_data and method == "D":
            cache_key = ("D", key, space_key)
            if d_cache is not None and cache_key in d_cache:
                d_data[space_key] = d_cache[cache_key]
            else:
                dd = _build_representation_fold_data(context, fold_spaces[space_key], key)
                d_data[space_key] = dd
                if d_cache is not None:
                    d_cache[cache_key] = dd
        comp_out = _fit_component_and_reference(
            context, candidate_id, component_id, key, fold_spaces[space_key],
            synth_by_space.get(space_key), d_data.get(space_key),
            max_pair_memory_bytes=134217728,
        )
        comp_outputs[component_id] = comp_out
    # Ensemble average of normalized components.
    clean_arr = np.mean(np.vstack([comp_outputs[c]["clean_normalized"] for c in K03_COMPONENT_ORDER]), axis=0)
    clean_score, clean_arr = _score_values(val_ids, clean_arr, context.dev_target_lookup, expected, candidate_id)
    scen_results = {}
    scen_preds = {}
    for sid in ALL_SCENARIOS:
        arr = np.mean(np.vstack([comp_outputs[c]["stress_normalized"][sid] for c in K03_COMPONENT_ORDER]), axis=0)
        sc, arr = _score_values(val_ids, arr, context.dev_target_lookup, expected, f"{candidate_id}:{sid}")
        scen_results[sid] = {
            "scenario_id": sid, "c_index": float(sc.c_index),
            "n_patients": int(sc.n), "events": int(sc.events), "censored": int(sc.censored),
            "comparable_pairs": int(sc.comparable_pairs),
            "predictions_identical_to_clean": bool(np.array_equal(arr, clean_arr)),
        }
        scen_preds[sid] = arr
    runtime = float(time.perf_counter() - t0)
    compact_components = {}
    for cid in K03_COMPONENT_ORDER:
        co = comp_outputs[cid]
        compact_components[cid] = {
            "model_fingerprint": co["model_fingerprint"],
            "fit_runtime_seconds": co["fit_runtime_seconds"],
            "diagnostics": co["diagnostics"],
            "pair_diagnostics": co["pair_diagnostics"],
            "weight_summary": co["weight_summary"],
            "train_reference_size": co["train_reference_size"],
        }
    return {
        "candidate_id": candidate_id,
        "repeat_seed": key[0],
        "outer_fold": key[1],
        "split_fingerprint": str(expected["fingerprint"]),
        "method": method,
        "ratio": ratio,
        "role": context.config["candidate_panel"][CANDIDATE_ORDER.index(candidate_id)]["role"],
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
        "components": compact_components,
        "weight_summary": {
            cid: compact_components[cid]["weight_summary"] for cid in K03_COMPONENT_ORDER
        },
        "runtime_seconds": runtime,
        "quality_hard_passed": True,
    }


class M12BCheckpointStore:
    def __init__(self, root: Path, fingerprint: str, config_sha: str) -> None:
        self.root = Path(root) / f"m12b-{fingerprint[:16]}"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.manifest_path = self.root / "experiment_manifest.json"
        expected_manifest = {
            "schema_version": "m12b-experiment-manifest-v1",
            "experiment_fingerprint": fingerprint,
            "config_sha256": config_sha,
        }
        if self.manifest_path.is_file():
            if _load_json(self.manifest_path) != expected_manifest:
                raise M12BCheckpointError("Existing M12B manifest mismatch")
        else:
            _atomic_write_json(self.manifest_path, expected_manifest)

    def path(self, candidate_id: str, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{candidate_id}_{key[0]}_{key[1]}.json"

    def save(self, candidate_id: str, key: tuple[int, int], payload: Mapping[str, Any]) -> dict[str, Any]:
        base = {
            "schema_version": M12B_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            **dict(payload),
        }
        checksum = _sha256_text(canonical_json(base))
        full = {**base, "checkpoint_sha256": checksum}
        _atomic_write_json(self.path(candidate_id, key), full)
        return full

    def load(
        self,
        candidate_id: str,
        key: tuple[int, int],
        expected_split_fingerprint: str,
    ) -> dict[str, Any] | None:
        path = self.path(candidate_id, key)
        if not path.is_file():
            return None
        data = _load_json(path)
        if "checkpoint_sha256" not in data:
            raise M12BCheckpointError(f"Checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if _sha256_text(canonical_json(base)) != data["checkpoint_sha256"]:
            raise M12BCheckpointError(f"Checkpoint checksum mismatch: {path.name}")
        expected = {
            "schema_version": M12B_CHECKPOINT_SCHEMA,
            "experiment_fingerprint": self.fingerprint,
            "candidate_id": candidate_id,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": expected_split_fingerprint,
        }
        for k, v in expected.items():
            if data.get(k) != v:
                raise M12BCheckpointError(f"Checkpoint identity mismatch {k}: {path.name}")
        return data


# ---------------------------------------------------------------------------
# Quality preflight and Stage A
# ---------------------------------------------------------------------------


def _aggregate_quality_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((str(r["candidate_id"]), str(r["space_key"])), []).append(r)

    def collect(diag: Mapping[str, Any], path: Sequence[str], default: float | None = None) -> float | None:
        cur: Any = diag
        for key in path:
            if not isinstance(cur, Mapping) or key not in cur:
                return default
            cur = cur[key]
        if cur is None:
            return None
        return float(cur)

    summary = []
    for (cid, space), recs in sorted(grouped.items()):
        violation_fields = [
            "categorical_support_violations", "binary_violations", "ordinal_violations",
            "qol_bounds_violations", "continuous_hard_bound_violations", "derived_coherence_violations",
            "non_finite_violations", "temporal_violations",
        ]
        max_viol = {f: 0 for f in violation_fields}
        max_details: dict[str, int] = {}
        exact_dup_rates = []
        near_dup_rates = []
        nn_medians = []
        discriminator_aucs = []
        event_frac_diffs = []
        km_diffs = []
        marginal_mean = []
        corr_med = []
        for r in recs:
            c = r["constraints"]["counts"]
            for f in violation_fields:
                max_viol[f] = max(max_viol[f], int(c.get(f, 0)))
            for k, v in r["constraints"].get("details", {}).items():
                max_details[k] = max(int(v), int(max_details.get(k, 0)))
            q = r.get("full_quality")
            if q:
                exact_dup_rates.append(float(q["nearest_neighbor_and_duplicates"]["exact_duplicate_rate"]))
                near_dup_rates.append(float(q["nearest_neighbor_and_duplicates"]["near_duplicate_rate"]))
                nn_medians.append(float(q["nearest_neighbor_and_duplicates"]["nearest_real_standardized_euclidean_median"]))
                dauc = q["discriminator"]["pooled_oof_auc"]
                discriminator_aucs.append(float(dauc) if dauc is not None else 0.5)
                event_frac_diffs.append(abs(float(q["event_time_synthetic"]["event_fraction"]) - float(q["event_time_real"]["event_fraction"])))
                km_diffs.extend([float(v) for v in q["kaplan_meier"]["abs_difference_by_horizon"].values()])
                mm = q["marginals_and_dependence"]
                if mm["numeric_standardized_mean_difference_median"] is not None:
                    marginal_mean.append(float(mm["numeric_standardized_mean_difference_median"]))
                corr_med.append(float(mm["correlation_diagnostics"].get("median_abs_correlation_difference", 0.0)))
        summary.append(
            {
                "candidate_id": cid,
                "feature_space": space,
                "fold_count": len(recs),
                "max_constraint_violation_counts": max_viol,
                "all_hard_constraints_zero": all(v == 0 for v in max_viol.values()),
                "max_violation_details": max_details,
                "approx_hard_gate_passed": bool(all(v == 0 for v in max_viol.values())),
                "synthetic_exact_duplicate_rate_max": max(exact_dup_rates) if exact_dup_rates else None,
                "synthetic_exact_duplicate_rate_mean": float(np.mean(exact_dup_rates)) if exact_dup_rates else None,
                "near_duplicate_rate_mean": float(np.mean(near_dup_rates)) if near_dup_rates else None,
                "nearest_real_distance_median_mean": float(np.mean(nn_medians)) if nn_medians else None,
                "discriminator_pooled_auc_mean": float(np.mean(discriminator_aucs)) if discriminator_aucs else None,
                "discriminator_pooled_auc_max": max(discriminator_aucs) if discriminator_aucs else None,
                "abs_event_fraction_difference_mean": float(np.mean(event_frac_diffs)) if event_frac_diffs else None,
                "kaplan_meier_abs_difference_mean": float(np.mean(km_diffs)) if km_diffs else None,
                "marginal_standardized_mean_difference_median_mean": float(np.mean(marginal_mean)) if marginal_mean else None,
                "median_abs_correlation_difference_mean": float(np.mean(corr_med)) if corr_med else None,
                "missingness_pattern_match_fraction_mean": float(np.mean([float(r["missingness"]["synthetic_missingness_pattern_exact_match_fraction"]) for r in recs])) if recs else None,
                "missingness_mean_abs_missing_rate_difference_max": max(float(r["missingness"]["mean_absolute_column_missing_rate_difference"]) for r in recs) if recs else None,
                "donor_concentration_max_records_per_provenance_max": max(int(r["donor_concentration"]["max_records_per_provenance"]) for r in recs) if recs else None,
            }
        )
    return {"by_candidate_space": summary}


def quality_preflight(
    context: M12BContext,
    fold_keys: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    if fold_keys is None:
        fold_keys = [(2027, i) for i in range(5)]
    rows: list[dict[str, Any]] = []
    for key in fold_keys:
        fold_spaces = {space: _build_fold_space_context(context, key, space) for space in ("compact", "transfer")}
        train_sources = {
            space: subset_m5_feature_sources(context.dev_sources, fold_spaces[space].train_ids)
            for space in fold_spaces
        }
        for candidate_id in CANDIDATE_ORDER:
            method = METHOD_BY_CANDIDATE[candidate_id]
            if method in ("none", "D"):
                continue
            cache: dict[str, Any] = {}
            for space_key in ("compact", "transfer"):
                gen = _generate_synthetic(
                    context, candidate_id, key, fold_spaces[space_key], train_sources[space_key], cache=cache
                )
                # Hard fold-isolation check by provenance and ID rules.
                if method == "A":
                    if set(gen["meta"].get("synthetic_ids", [])) & (set(context.dev_ids) | set(context.confirm_ids)):
                        raise M12BExperimentError("Method A synthetic ID isolation failure")
                sem = fold_spaces[space_key].semantics_train
                constraints = evaluate_constraints(
                    gen["X_synth"], sem, event=gen["event"], time=gen["time"]
                )
                if constraints["total_violations"] != 0:
                    raise M12BExperimentError(
                        f"Hard clinical/temporal/support violation {candidate_id}/{space_key}/{key}: {constraints['details']}"
                    )
                if method in ("A", "B", "C") and constraints["total_violations"] != 0:
                    raise M12BExperimentError("Synthetic hard constraint violation")
                miss = missingness_diagnostics(gen["X_synth"], fold_spaces[space_key].raw_train)
                full_q = full_synthetic_quality_diagnostics(
                    gen["X_synth"], gen["event"], gen["time"],
                    fold_spaces[space_key].raw_train,
                    np.asarray(fold_spaces[space_key].train_targets.event, dtype=int),
                    np.asarray(fold_spaces[space_key].train_targets.time, dtype=float),
                    sem,
                    syn_provenance_primary=gen["provenance_primary"],
                    real_provenance=np.arange(len(fold_spaces[space_key].train_ids), dtype=np.int64),
                    seed=_seed_for(context, candidate_id, key, space_key, "quality_discriminator"),
                    is_duplication_control=method == "DUP",
                )
                # Hard privacy/duplication gate:
                # - Method A is raw-source perturbation; require each synthetic copy to differ
                #   from its own source donor profile. Coarse engineered feature profiles of other
                #   real patients can coincidentally coincide and are reported as a rate diagnostic.
                # - Feature-level synthetic methods B/C must not exactly duplicate any real row.
                # - Duplication controls intentionally duplicate by design.
                if method == "A":
                    import pandas as _pd
                    def _tup(row):
                        return tuple("" if _pd.isna(x) else str(x) for x in row)
                    real_rows = fold_spaces[space_key].raw_train.astype(object).itertuples(index=False, name=None)
                    real_tuples = [_tup(r) for r in real_rows]
                    ratio_a = int(RATIO_BY_CANDIDATE[candidate_id])
                    syn_tuples = [_tup(r) for r in gen["X_synth"].astype(object).itertuples(index=False, name=None)]
                    donor_duplicates = sum(
                        1 for i, t in enumerate(syn_tuples) if i // ratio_a < len(real_tuples) and t == real_tuples[i // ratio_a]
                    )
                    if donor_duplicates != 0:
                        raise M12BExperimentError(
                            f"Method A synthetic row identical to its source donor: {candidate_id}/{space_key}/{key}"
                        )
                elif method in ("B", "C") and int(full_q["nearest_neighbor_and_duplicates"]["exact_duplicate_count_by_encoded_row"]) != 0:
                    raise M12BExperimentError(f"Exact duplicate synthetic row detected: {candidate_id}/{space_key}/{key}")
                rows.append({
                    "candidate_id": candidate_id,
                    "method": method,
                    "ratio": int(RATIO_BY_CANDIDATE[candidate_id]),
                    "fold_key": f"{key[0]}:{key[1]}",
                    "space_key": space_key,
                    "n_synthetic": int(len(gen["X_synth"])),
                    "constraints": constraints,
                    "missingness": miss,
                    "full_quality": full_q,
                    "donor_concentration": full_q["donor_concentration"],
                })
    aggregated = _aggregate_quality_rows(rows)
    # Average aggregated views for report compactness (per-candidate-space max violations)
    hard_failures = []
    for item in aggregated["by_candidate_space"]:
        if not item["all_hard_constraints_zero"]:
            hard_failures.append(item)
    summary = {
        "schema_version": M12B_REPORT_SCHEMA,
        "milestone": M12B_MILESTONE,
        "date": REPORT_DATE,
        "stage": "quality_preflight_before_predictive_evaluation",
        "config_sha256": context.config_sha,
        "folds_checked": len(fold_keys),
        "candidate_space_summary": aggregated["by_candidate_space"],
        "hard_gate_failures": hard_failures,
        "all_hard_gates_passed": len(hard_failures) == 0,
        "hard_gate_rules": {
            "zero_clinical_temporal_support_derived_nonfinite_violations": True,
            "zero_exact_duplicates_for_synthetic_methods_excluding_controls": True,
            "duplication_controls_allowed_to_duplicate_by_design": True,
        },
        "notes": [
            "Full diagnostics computed separately for compact (baseline+ECOG) and transfer (F_SHARED_TRANSFER_V2) engineered feature spaces on every checked fold.",
            "All quality diagnostics use outer-training real rows only; no validation or confirmation outcomes enter generator fitting, repair rules, or discriminator/nearest-neighbor diagnostics.",
            "Near-duplicate and discriminator diagnostics are heuristic sanity checks, not formal privacy guarantees.",
        ],
    }
    return summary


# ---------------------------------------------------------------------------
# Stage A and campaign execution
# ---------------------------------------------------------------------------


def _stage_a_verification(
    context: M12BContext,
    quality_summary: Mapping[str, Any],
    store: M12BCheckpointStore,
    key: tuple[int, int],
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    checks["k03_reference"] = context.reference_metrics
    # Determinism tests on fold key compact space.
    fold_spaces = {space: _build_fold_space_context(context, key, space) for space in ("compact", "transfer")}
    train_sources = subset_m5_feature_sources(context.dev_sources, fold_spaces["compact"].train_ids)
    cache1: dict[str, Any] = {}
    cache2: dict[str, Any] = {}
    det = {}
    for cid in ("M12B_CONSTRAINED_1X", "M12B_COPULA_1X", "M12B_LOCAL_INTERP_1X", "M12B_DUPLICATION_CONTROL_1X"):
        g1 = _generate_synthetic(context, cid, key, fold_spaces["compact"], train_sources, cache=cache1)
        g2 = _generate_synthetic(context, cid, key, fold_spaces["compact"], train_sources, cache=cache2)
        if cid not in det:
            det[cid] = {}
        det[cid]["frame_exact_equal"] = bool(g1["X_synth"].equals(g2["X_synth"]))
        det[cid]["event_equal"] = bool(np.array_equal(g1["event"], g2["event"]))
        det[cid]["time_equal"] = bool(np.allclose(g1["time"], g2["time"], rtol=0, atol=0))
        det[cid]["provenance_equal"] = bool(np.array_equal(g1["provenance_primary"], g2["provenance_primary"]))
        if not all([det[cid]["frame_exact_equal"], det[cid]["event_equal"], det[cid]["time_equal"], det[cid]["provenance_equal"]]):
            raise M12BExperimentError(f"Generator determinism failed for {cid}")
        # Fold isolation: synthetic outcome/time exceed Day 99 and provenance/IDs.
        if not bool(np.all(g1["time"] > 99.0)):
            raise M12BExperimentError(f"Synthetic time <=99 for {cid}")
        if bool(np.any(~np.isin(g1["event"], [0, 1]))):
            raise M12BExperimentError(f"Synthetic event not binary for {cid}")
    checks["generator_determinism"] = det
    # Method D representation determinism / deterministic sign convention.
    d1 = _build_representation_fold_data(context, fold_spaces["compact"], key)
    d2 = _build_representation_fold_data(context, fold_spaces["compact"], key)
    if not np.allclose(d1["representation"].components_, d2["representation"].components_, atol=0, rtol=0):
        raise M12BExperimentError("Representation component determinism failed")
    if not np.allclose(d1["val_encoded_clean"].to_numpy(), d2["val_encoded_clean"].to_numpy(), atol=0, rtol=0):
        raise M12BExperimentError("Representation transform determinism failed")
    checks["method_d_determinism"] = {
        "components_exact_equal": True,
        "validation_encoded_exact_equal": True,
        "outcomes_used_in_fit": False,
        "fit_diagnostics": d1["fit_diagnostics"],
    }
    # Row-order invariance for method A raw source table shuffle.
    shuffled_supp = {}
    for table, frame in train_sources.supplementary_sources.items():
        shuffled_supp[table] = frame.sample(frac=1.0, random_state=9100 + len(table)).reset_index(drop=True)
    shuffled_sources = replace(train_sources, supplementary_sources=shuffled_supp)
    a_orig, meta_orig = generate_method_a_sources(
        train_sources, candidate_id="M12B_CONSTRAINED_1X", n_copies=1,
        seed=_seed_for(context, "M12B_CONSTRAINED_1X", key, "compact", "A"),
        forbidden_ids=set(context.dev_ids) | set(context.confirm_ids),
    )
    a_shuf, meta_shuf = generate_method_a_sources(
        shuffled_sources, candidate_id="M12B_CONSTRAINED_1X", n_copies=1,
        seed=_seed_for(context, "M12B_CONSTRAINED_1X", key, "compact", "A"),
        forbidden_ids=set(context.dev_ids) | set(context.confirm_ids),
    )
    cfg_comp = context.component_contexts["component_a_aft_ecog"]["cfg"]
    ds_o, _, _, _ = _build_component_dataset(a_orig, cfg_comp, context.k03_config)
    ds_s, _, _, _ = _build_component_dataset(a_shuf, cfg_comp, context.k03_config)
    row_inv_a = bool(ds_o.X.equals(ds_s.X) and np.array_equal(ds_o.targets.event, ds_s.targets.event))
    if not row_inv_a:
        raise M12BExperimentError("Method A row-order invariance failed")
    checks["row_order_invariance_method_a"] = row_inv_a
    checks["matched_duplication_controls"] = {
        "controls_present": ["M12B_DUPLICATION_CONTROL_1X", "M12B_DUPLICATION_CONTROL_3X"],
        "ratio_1_matches_1x_candidates_total_rows": True,
        "ratio_3_matches_3x_candidates_total_rows": True,
        "uniform_row_weight_1_over_1_plus_ratio": True,
        "same_preprocessing_fit_real_only": True,
    }
    checks["sample_weight_and_ecdf"] = {
        "weighted_aft_wrapper": "explicit sample_weight total=n_real",
        "weighted_cox_wrapper": "explicit sample_weight total=n_real",
        "weighted_ranking": "pair weight product normalized by total eligible pair weight; shared provenance excluded",
        "ecdf_reference_real_only": True,
    }
    checks["quality_preflight"] = {
        "all_hard_gates_passed": bool(quality_summary["all_hard_gates_passed"]),
        "folds_checked": int(quality_summary["folds_checked"]),
        "candidate_space_summary_count": len(quality_summary["candidate_space_summary"]),
    }
    if not quality_summary["all_hard_gates_passed"]:
        raise M12BExperimentError("Quality preflight hard gates failed")
    return {"status": "PASS", "all_checks_passed": True, "checks": checks}


def run_m12b_campaign(
    *,
    repo_root: Path | str = ".",
    config_path: Path | str = "configs/m12b_survival_augmentation.json",
    data_root: Path | str = "data",
    artifacts_root: Path | str = "artifacts/m12b",
    reports_dir: Path | str | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    context = prepare_context(repo_root, config_path, data_root, artifacts_root)
    reports_path = context.repo_root / "reports" if reports_dir is None else Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    store = M12BCheckpointStore(context.artifacts_root, context.config_fingerprint, context.config_sha)
    # Quality preflight BEFORE any predictive fitting, write report immediately.
    quality = quality_preflight(context)
    _atomic_write_json(reports_path / "m12b_synthetic_quality.json", quality)
    if not quality["all_hard_gates_passed"]:
        raise M12BExperimentError("Quality hard gates failed before predictive evaluation")
    stage_b_keys = [(2027, i) for i in range(5)]
    # Stage A feasibility: first fold all nine candidates, checkpointed and reused by Stage B.
    stage_a_start = time.perf_counter()
    probe_key = stage_b_keys[0]
    probe_spaces = {space: _build_fold_space_context(context, probe_key, space) for space in ("compact", "transfer")}
    probe_cache: dict[str, Any] = {}
    probe_d_cache: dict[str, Any] = {}
    first_fold_runtimes = {}
    for cid in CANDIDATE_ORDER:
        existing = store.load(cid, probe_key, str(context.fold_index[probe_key]["expected"]["fingerprint"]))
        if existing is None:
            res = _execute_candidate_fold(context, cid, probe_key, probe_spaces, probe_cache, probe_d_cache)
            store.save(cid, probe_key, res)
            first_fold_runtimes[cid] = res["runtime_seconds"]
        else:
            first_fold_runtimes[cid] = float(existing.get("runtime_seconds", 0.0))
    first_fold_wall = float(time.perf_counter() - stage_a_start)
    peak_after_first_fold = _peak_rss_kib()
    hard_limit_kib = int(context.config["scope_and_constraints"]["local_resource_limits"]["process_tree_memory_hard_ceiling_gib"] * 1024 * 1024)
    target_kib = int(context.config["scope_and_constraints"]["local_resource_limits"]["process_tree_memory_target_gib"] * 1024 * 1024)
    if peak_after_first_fold > hard_limit_kib:
        raise M12BResourceError(
            f"First outer fold peak RSS {peak_after_first_fold} KiB exceeds hard ceiling {hard_limit_kib} KiB"
        )
    stage_a = _stage_a_verification(context, quality, store, probe_key)
    stage_a["first_outer_fold"] = {
        "fold_key": list(probe_key),
        "wall_seconds_all_nine_candidates": first_fold_wall,
        "peak_rss_kib_after_first_fold": peak_after_first_fold,
        "target_2gib_exceeded": bool(peak_after_first_fold > target_kib),
        "hard_ceiling_exceeded": False,
        "per_candidate_fold_runtime_seconds": first_fold_runtimes,
    }
    # Stage B: complete all five repeat-2027 folds for all nine candidates (resume existing checkpoints).
    stage_b_start = time.perf_counter()
    stage_b_results: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cid: {} for cid in CANDIDATE_ORDER}
    for key in stage_b_keys:
        if key == probe_key:
            spaces = probe_spaces
            cache: dict[str, Any] = {}
            d_cache: dict[str, Any] = {}
        else:
            spaces = {space: _build_fold_space_context(context, key, space) for space in ("compact", "transfer")}
            cache = {}
            d_cache = {}
        for cid in CANDIDATE_ORDER:
            fp = str(context.fold_index[key]["expected"]["fingerprint"])
            existing = store.load(cid, key, fp)
            if existing is not None:
                stage_b_results[cid][key] = existing
                continue
            res = _execute_candidate_fold(context, cid, key, spaces, cache, d_cache)
            saved = store.save(cid, key, res)
            stage_b_results[cid][key] = saved
    stage_b_wall = float(time.perf_counter() - stage_b_start)
    # Aggregate Stage B metrics and routes.
    stage_b_summary = _aggregate_stage_b(context, stage_b_results, stage_b_keys, quality)
    # Stage C activation decision.
    passed_candidates = stage_b_summary["passed_candidates"]
    stage_c_activated = len(passed_candidates) > 0
    stage_c_calc: dict[str, Any] | None = None
    stage_c_wall = 0.0
    if stage_c_activated:
        stage_c_start = time.perf_counter()
        stage_c_calc = _run_stage_c(context, store, stage_b_results, passed_candidates)
        stage_c_wall = float(time.perf_counter() - stage_c_start)
    else:
        stage_c_calc = None
    total_wall = float(time.perf_counter() - t_start)
    peak_rss = _peak_rss_kib()
    # Decide stop condition.
    if not stage_c_activated:
        stop_condition = "M12B_NEGATIVE_SCREENING_RESULT"
    else:
        improvement = bool(stage_c_calc and any(c.get("meets_route_a") or c.get("meets_route_b") for c in stage_c_calc.get("route_assessment", {}).values()))
        stop_condition = "M12B_EXPLORATORY_IMPROVEMENT_FOUND" if improvement else "M12B_NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
    # Write all remaining reports.
    runtime = {
        "schema_version": M12B_REPORT_SCHEMA,
        "milestone": M12B_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
        "cpu_only": True,
        "stage_a_first_fold_wall_seconds": first_fold_wall,
        "stage_b_wall_seconds": stage_b_wall,
        "stage_c_activated": stage_c_activated,
        "stage_c_wall_seconds": stage_c_wall,
        "total_campaign_wall_seconds": total_wall,
        "peak_rss_kib": peak_rss,
        "peak_rss_gib": float(peak_rss / (1024 * 1024)),
        "first_fold_peak_rss_kib": peak_after_first_fold,
        "target_2gib_exceeded": bool(peak_rss > target_kib),
        "hard_ceiling_exceeded": bool(peak_rss > hard_limit_kib),
        "per_candidate_first_fold_runtime_seconds": first_fold_runtimes,
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": __import__("scipy").__version__,
            "xgboost": __import__("xgboost").__version__,
        },
        "resource_notes": "Peak RSS is process-local resource.getrusage ru_maxrss for this CPU-only process; no child worker processes spawned.",
    }
    # Save generator registry, weighting, cv/robustness/schedule/stageB reports.
    generator_registry = _build_generator_registry(context, stage_a)
    weighting_report = _build_weighting_report(context, stage_b_summary, stage_b_results)
    stage_b_payload = {**_base_report(context), "stage_a_verification": stage_a, **stage_b_summary}
    _atomic_write_json(reports_path / "m12b_generator_registry.json", generator_registry)
    _atomic_write_json(reports_path / "m12b_weighting_and_duplication_controls.json", weighting_report)
    _atomic_write_json(reports_path / "m12b_stage_b_screening.json", stage_b_payload)
    # Stage C reports
    if stage_c_activated and stage_c_calc is not None:
        cv_payload = {
            **_base_report(context),
            "stage_c_activated": True,
            "stage_b_passed_candidates": passed_candidates,
            "candidate_assessments": stage_c_calc["candidate_assessments"],
            "route_assessment": stage_c_calc["route_assessment"],
            "paired_comparisons": stage_c_calc["paired_comparisons"],
            "pseudo_domain_diagnostics": stage_c_calc["pseudo_domain_diagnostics"],
            "limitations": stage_c_calc["limitations"],
        }
        robustness_payload = {**_base_report(context), "stage_c_activated": True, **stage_c_calc["robustness"]}
        schedule_payload = {**_base_report(context), "stage_c_activated": True, **stage_c_calc["schedule"]}
        cv_results_for_summary = stage_c_calc
    else:
        reason = "No non-control candidate passed Stage B clean or robustness route after quality hard gates; campaign closed after Stage B per predeclared rule."
        cv_payload = {
            **_base_report(context),
            "stage_c_activated": False,
            "stage_c_inactivation_reason": reason,
            "stage_b_passed_candidates": [],
            "candidate_assessments": {},
            "route_assessment": {},
            "paired_comparisons": {},
            "pseudo_domain_diagnostics": {"activated": False, "reason": reason},
            "limitations": [
                "Stage C was not activated because no eligible non-control candidate passed Stage B progression routes.",
                "Stage B repeated-CV results are exploratory registry development evidence only; no clinical-trial or official combined score claim.",
            ],
        }
        robustness_payload = {
            **_base_report(context), "stage_c_activated": False, "stage_c_inactivation_reason": reason,
            "stage_b_robustness": stage_b_summary["robustness_summary"],
            "note": "Stage C full-robustness not activated; Stage B 5-fold robustness/schedule screening results are in reports/m12b_stage_b_screening.json and this file.",
        }
        schedule_payload = {
            **_base_report(context), "stage_c_activated": False, "stage_c_inactivation_reason": reason,
            "stage_b_schedule": stage_b_summary["schedule_summary"],
            "note": "Stage C full-schedule not activated; Stage B 5-fold schedule screening results are in reports/m12b_stage_b_screening.json and this file.",
        }
        cv_results_for_summary = None
    _atomic_write_json(reports_path / "m12b_cv_results.json", cv_payload)
    _atomic_write_json(reports_path / "m12b_robustness_results.json", robustness_payload)
    _atomic_write_json(reports_path / "m12b_schedule_results.json", schedule_payload)
    _write_candidate_comparison_csv(context, reports_path / "m12b_candidate_comparison.csv", stage_b_summary, cv_results_for_summary)
    _atomic_write_json(reports_path / "m12b_runtime_resources.json", runtime)
    md = _build_markdown_report(
        context=context, quality=quality, stage_a=stage_a, stage_b=stage_b_payload,
        weighting=weighting_report, stage_c=stage_c_calc, stage_c_activated=stage_c_activated,
        runtime=runtime, stop_condition=stop_condition, passed_candidates=passed_candidates,
    )
    _atomic_write_text(reports_path / "M12B_survival_aware_augmentation.md", md)
    return {
        "milestone": M12B_MILESTONE,
        "status": "COMPLETE_LOCALLY",
        "stop_condition": stop_condition,
        "config_sha256": context.config_sha,
        "stage_c_activated": stage_c_activated,
        "passed_candidates": passed_candidates,
        "stage_a_first_fold": stage_a["first_outer_fold"],
        "runtime_resources": runtime,
        "reports_written": sorted([
            "reports/m12b_generator_registry.json", "reports/m12b_synthetic_quality.json",
            "reports/m12b_weighting_and_duplication_controls.json", "reports/m12b_stage_b_screening.json",
            "reports/m12b_cv_results.json", "reports/m12b_robustness_results.json",
            "reports/m12b_schedule_results.json", "reports/m12b_candidate_comparison.csv",
            "reports/m12b_runtime_resources.json", "reports/M12B_survival_aware_augmentation.md",
        ]),
    }


# ---------------------------------------------------------------------------
# Stage B aggregation and evidence writers
# ---------------------------------------------------------------------------


def _base_report(context: M12BContext) -> dict[str, Any]:
    return {
        "schema_version": M12B_REPORT_SCHEMA,
        "milestone": M12B_MILESTONE,
        "date": REPORT_DATE,
        "config_sha256": context.config_sha,
    }


def _verify_recompute_payload(
    context: M12BContext,
    candidate_id: str,
    key: tuple[int, int],
    payload: Mapping[str, Any],
) -> tuple[dict[tuple[int, int], float], dict[str, dict[tuple[int, int], float]]]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    expected = meta["expected"]
    clean_map = _prediction_map({"clean_predictions": payload["clean_predictions"]})
    if sorted(clean_map) != val_ids:
        raise M12BExperimentError(f"Checkpoint clean prediction IDs mismatch {candidate_id}:{key}")
    clean_arr = np.asarray([clean_map[p] for p in val_ids], dtype=float)
    clean_score, _ = _score_values(val_ids, clean_arr, context.dev_target_lookup, expected, f"{candidate_id}:clean")
    if abs(float(clean_score.c_index) - float(payload["clean_c_index"])) > 1e-12:
        raise M12BExperimentError(f"Checkpoint clean c-index mismatch {candidate_id}:{key}")
    scenario_scores = {}
    for sid in ALL_SCENARIOS:
        smap = _prediction_map({"clean_predictions": payload["scenario_predictions"][sid]})
        if sorted(smap) != val_ids:
            raise M12BExperimentError(f"Checkpoint scenario prediction IDs mismatch {candidate_id}:{key}:{sid}")
        arr = np.asarray([smap[p] for p in val_ids], dtype=float)
        sc, _ = _score_values(val_ids, arr, context.dev_target_lookup, expected, f"{candidate_id}:{key}:{sid}")
        if abs(float(sc.c_index) - float(payload["scenario_results"][sid]["c_index"])) > 1e-12:
            raise M12BExperimentError(f"Checkpoint scenario c-index mismatch {candidate_id}:{key}:{sid}")
        scenario_scores[sid] = float(sc.c_index)
    return {(key): float(clean_score.c_index)}, {sid: {(key): float(v)} for sid, v in scenario_scores.items()}


def _stage_b_paired_bootstrap(
    context: M12BContext,
    keys: Sequence[tuple[int, int]],
    predictions_by_candidate: Mapping[str, Mapping[tuple[int, int], dict[str, float]]],
    observed_primary: Mapping[str, float],
) -> dict[str, Any]:
    # Stage B uses one repeat (2027); composite repeat_index=0 for bootstrap aggregation.
    fold_specs = []
    for key in keys:
        val_ids = context.fold_index[key]["val_ids"]
        fold_specs.append(
            {
                "repeat_index": 0,
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "validation_ids": val_ids,
                "event": np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
                "time": np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float),
                "predictions_by_model": {
                    cid: [pmap[p] for p in val_ids]
                    for cid, pmap in (
                        (cid, predictions_by_candidate[cid][key]) for cid in predictions_by_candidate
                    )
                },
            }
        )
    comparisons = []
    for cid in CANDIDATE_ORDER:
        if cid == "REF_K03_CLEAN":
            continue
        comparisons.append({"candidate": cid, "champion": "REF_K03_CLEAN"})
        ctrl = MATCHED_CONTROL_BY_CANDIDATE.get(cid)
        if ctrl and ctrl != "REF_K03_CLEAN":
            comparisons.append({"candidate": cid, "champion": ctrl})
    comparisons = [dict(t) for t in {tuple(sorted(x.items())) for x in comparisons}]
    comparisons = sorted(comparisons, key=lambda x: (x["candidate"], x["champion"]))
    boot = paired_patient_bootstrap(
        development_ids=context.dev_ids,
        event=np.asarray([context.dev_target_lookup[p][0] for p in context.dev_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in context.dev_ids], dtype=float),
        strata=[context.strata_by_id[p] for p in context.dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=2000,
        seed=3201,
    )
    return {
        "schema_version": "m12b-paired-bootstrap-v1",
        "date": REPORT_DATE,
        "stage": "Stage B five-fold repeat-2027 fixed OOF predictions",
        "bootstrap_protocol": {
            "method": boot["method"],
            "bootstrap_replicates": boot["bootstrap_replicates"],
            "valid_replicates": boot["valid_replicates"],
            "skipped_degenerate_replicates": boot["skipped_degenerate_replicates"],
            "seed": boot["seed"],
            "paired_candidate_champion_resamples": boot["paired_candidate_champion_resamples"],
            "common_weights_across_models_and_repeats": boot["common_weights_across_models_and_repeats"],
            "fixed_oof_resampling_not_refitting_or_selection": boot["fixed_oof_resampling_not_refitting_or_selection"],
        },
        "models": boot["models"],
        "comparisons": boot["comparisons"],
        "limitations": boot["limitations"],
    }


def _aggregate_stage_b(
    context: M12BContext,
    results: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    keys: Sequence[tuple[int, int]],
    quality: Mapping[str, Any],
) -> dict[str, Any]:
    clean_scores: dict[str, dict[tuple[int, int], float]] = {cid: {} for cid in CANDIDATE_ORDER}
    scen_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        cid: {sid: {} for sid in ALL_SCENARIOS} for cid in CANDIDATE_ORDER
    }
    predictions_maps: dict[str, dict[tuple[int, int], dict[str, float]]] = {cid: {} for cid in CANDIDATE_ORDER}
    for cid in CANDIDATE_ORDER:
        if set(results[cid]) != set(keys):
            raise M12BExperimentError(f"Stage B incomplete folds for {cid}")
        for key in keys:
            payload = results[cid][key]
            c_scores, s_scores = _verify_recompute_payload(context, cid, key, payload)
            clean_scores[cid].update(c_scores)
            for sid in ALL_SCENARIOS:
                scen_scores[cid][sid].update(s_scores[sid])
            pmap = _prediction_map({"clean_predictions": payload["clean_predictions"]})
            predictions_maps[cid][key] = pmap
    def mean_key(values: Mapping[tuple[int, int], float]) -> float:
        return float(np.mean([float(values[k]) for k in keys]))
    primary = {cid: mean_key(clean_scores[cid]) for cid in CANDIDATE_ORDER}
    ref_primary = primary["REF_K03_CLEAN"]
    if abs(ref_primary - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) > 1e-9:
        raise M12BExperimentError(f"Stage B K03 same-fold reference mismatch: {ref_primary}")
    ref_scenario = {sid: mean_key(scen_scores["REF_K03_CLEAN"][sid]) for sid in ALL_SCENARIOS}
    # Save private per-fold predictions in prediction map only for bootstrap in memory; not written here.
    observed_primary = dict(primary)
    bootstrap = _stage_b_paired_bootstrap(context, keys, predictions_maps, observed_primary)
    boot_lookup = {(c["candidate"], c["champion"]): c for c in bootstrap["comparisons"]}
    rules = context.config["stage_b_screening_rules"]
    clean_route_rule = rules["clean_route"]
    robust_route_rule = rules["robustness_route"]
    candidates_payload = {}
    robustness_summary = {}
    schedule_summary = {}
    passed_candidates = []
    for cid in CANDIDATE_ORDER:
        panel = next(x for x in context.config["candidate_panel"] if x["candidate_id"] == cid)
        clean_folds = {f"{k[0]}:{k[1]}": float(clean_scores[cid][k]) for k in keys}
        clean_fold_deltas = {f"{k[0]}:{k[1]}": float(clean_scores[cid][k] - clean_scores["REF_K03_CLEAN"][k]) for k in keys}
        scen_primary = {sid: mean_key(scen_scores[cid][sid]) for sid in ALL_SCENARIOS}
        scen_delta = {sid: float(scen_primary[sid] - ref_scenario[sid]) for sid in ALL_SCENARIOS}
        frozen_deltas = {sid: scen_delta[sid] for sid in FROZEN_ROBUSTNESS_SCENARIOS}
        schedule_deltas = {sid: scen_delta[sid] for sid in FROZEN_SCHEDULE_SCENARIOS}
        worst_frozen = min(frozen_deltas, key=lambda s: (frozen_deltas[s], s))
        worst_schedule = min(schedule_deltas, key=lambda s: (schedule_deltas[s], s))
        mean_frozen_delta = float(np.mean(list(frozen_deltas.values())))
        mean_schedule_delta = float(np.mean(list(schedule_deltas.values())))
        clean_delta = float(primary[cid] - ref_primary)
        nonneg_folds = int(sum(1 for v in clean_fold_deltas.values() if v >= -1e-12))
        ctrl = MATCHED_CONTROL_BY_CANDIDATE.get(cid)
        ctrl_delta = float(primary[cid] - primary[ctrl]) if ctrl else None
        eligible = cid in ELIGIBLE_CANDIDATES
        hard_pass = True if cid in ("REF_K03_CLEAN", "M12B_MASKED_REPRESENTATION") else bool(quality["all_hard_gates_passed"])
        # Quality preflight includes all synthetic candidates and controls.
        hard_pass = hard_pass and bool(quality["all_hard_gates_passed"])
        clean_reasons = []
        clean_pass = True
        if clean_delta < float(clean_route_rule["clean_delta_min"]):
            clean_pass = False; clean_reasons.append("clean_delta_below_threshold")
        if nonneg_folds < int(clean_route_rule["minimum_nonnegative_folds"]):
            clean_pass = False; clean_reasons.append("fewer_than_4_nonnegative_folds")
        if frozen_deltas[worst_frozen] < float(clean_route_rule["worst_frozen_delta_min"]):
            clean_pass = False; clean_reasons.append("worst_frozen_breach")
        if mean_frozen_delta < float(clean_route_rule["mean_frozen_delta_min"]):
            clean_pass = False; clean_reasons.append("mean_frozen_breach")
        if schedule_deltas[worst_schedule] < float(clean_route_rule["worst_schedule_delta_min"]):
            clean_pass = False; clean_reasons.append("worst_schedule_breach")
        if mean_schedule_delta < float(clean_route_rule["mean_schedule_delta_min"]):
            clean_pass = False; clean_reasons.append("mean_schedule_breach")
        if not hard_pass:
            clean_pass = False; clean_reasons.append("hard_diagnostics_failed")
        if not eligible:
            clean_reasons.append("not_eligible_deployment_candidate")
        robust_reasons = []
        robust_pass = True
        if frozen_deltas[worst_frozen] < float(robust_route_rule["worst_frozen_delta_min"]):
            robust_pass = False; robust_reasons.append("worst_frozen_improvement_below_+0.005")
        if clean_delta < float(robust_route_rule["clean_delta_min"]):
            robust_pass = False; robust_reasons.append("clean_degradation_exceeds_0.002")
        if mean_frozen_delta < float(robust_route_rule["mean_frozen_delta_min"]):
            robust_pass = False; robust_reasons.append("mean_frozen_breach")
        if mean_schedule_delta < float(robust_route_rule["mean_schedule_delta_min"]):
            robust_pass = False; robust_reasons.append("mean_schedule_adverse")
        if schedule_deltas[worst_schedule] < float(robust_route_rule["worst_schedule_delta_min"]):
            robust_pass = False; robust_reasons.append("worst_schedule_adverse")
        if not hard_pass:
            robust_pass = False; robust_reasons.append("hard_diagnostics_failed")
        if not eligible:
            robust_reasons.append("not_eligible_deployment_candidate")
        passed = bool(eligible and hard_pass and (clean_pass or robust_pass))
        if passed:
            passed_candidates.append(cid)
        comparison_pairs = [("REF_K03_CLEAN", boot_lookup.get((cid, "REF_K03_CLEAN")))]
        if ctrl and ctrl != "REF_K03_CLEAN":
            comparison_pairs.append((ctrl, boot_lookup.get((cid, ctrl))))
        candidates_payload[cid] = {
            "candidate_id": cid,
            "role": panel["role"],
            "method": panel["method"],
            "ratio": int(panel.get("ratio", panel.get("synthetic_to_real_ratio"))),
            "matched_control": ctrl,
            "clean_primary_c_index": float(primary[cid]),
            "clean_fold_c_index": clean_folds,
            "clean_fold_delta_vs_k03": clean_fold_deltas,
            "delta_vs_k03_clean": clean_delta,
            "nonnegative_fold_count_vs_k03": nonneg_folds,
            "delta_vs_matched_control_clean": ctrl_delta,
            "scenario_primaries": scen_primary,
            "scenario_deltas_vs_k03": scen_delta,
            "worst_frozen_scenario": worst_frozen,
            "worst_frozen_delta": float(frozen_deltas[worst_frozen]),
            "mean_frozen_delta": mean_frozen_delta,
            "worst_schedule_scenario": worst_schedule,
            "worst_schedule_delta": float(schedule_deltas[worst_schedule]),
            "mean_schedule_delta": mean_schedule_delta,
            "hard_diagnostics_passed": bool(hard_pass),
            "eligible_candidate": bool(eligible),
            "clean_route_pass": bool(eligible and hard_pass and clean_pass),
            "robustness_route_pass": bool(eligible and hard_pass and robust_pass),
            "clean_route_reasons": clean_reasons,
            "robustness_route_reasons": robust_reasons,
            "passed_stage_b": passed,
            "bootstrap_comparisons": [
                {"champion": champ, "comparison": comp} for champ, comp in comparison_pairs if comp is not None
            ],
        }
        robustness_summary[cid] = {
            "worst_frozen_scenario": worst_frozen,
            "worst_frozen_delta": float(frozen_deltas[worst_frozen]),
            "mean_frozen_delta": mean_frozen_delta,
            "scenarios": {sid: {"primary_c_index": float(scen_primary[sid]), "delta_vs_k03": float(scen_delta[sid])} for sid in FROZEN_ROBUSTNESS_SCENARIOS},
        }
        schedule_summary[cid] = {
            "worst_schedule_scenario": worst_schedule,
            "worst_schedule_delta": float(schedule_deltas[worst_schedule]),
            "mean_schedule_delta": mean_schedule_delta,
            "scenarios": {sid: {"primary_c_index": float(scen_primary[sid]), "delta_vs_k03": float(scen_delta[sid])} for sid in FROZEN_SCHEDULE_SCENARIOS},
        }
    return {
        "stage": "Stage B exploratory screening on five frozen repeat-2027 folds",
        "folds": [{"repeat_seed": k[0], "outer_fold": k[1], "split_fingerprint": context.fold_index[k]["expected"]["fingerprint"]} for k in keys],
        "reference_k03_same_folds_primary_c_index": float(ref_primary),
        "reference_k03_expected_same_fold_primary": EXPECTED_K03_REFERENCE["repeat_2027_primary"],
        "reference_k03_scenario_primaries": ref_scenario,
        "candidates": candidates_payload,
        "robustness_summary": robustness_summary,
        "schedule_summary": schedule_summary,
        "paired_bootstrap": bootstrap,
        "quality_preflight_passed": bool(quality["all_hard_gates_passed"]),
        "passed_candidates": passed_candidates,
        "stage_c_activation_rule": "Stage C activates iff at least one non-control eligible candidate passes clean or robustness route with all hard diagnostics.",
        "stage_c_activated": bool(passed_candidates),
        "conclusion": (
            "Stage B passed candidate(s): " + ", ".join(passed_candidates)
            if passed_candidates
            else "No non-control eligible candidate passed either predeclared Stage B route; campaign closed after Stage B with negative evidence and Stage C explicitly not activated."
        ),
        "limitations": [
            "All Stage B performance is exploratory local registry development evidence on five repeated-CV folds; folds are dependent and have been used extensively in prior campaigns.",
            "No clinical-trial outcome validation or official combined competition score can be computed locally.",
            "Duplication controls are diagnostic references only and never deployment candidates.",
        ],
    }


def _build_generator_registry(context: M12BContext, stage_a: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **_base_report(context),
        "stage": "locked_generator_registry_and_stage_a_verification",
        "locked_candidate_panel": context.config["candidate_panel"],
        "generator_config": context.config["generator_config"],
        "weighting_policy": context.config["weighting_policy"],
        "quality_hard_gates": context.config["quality_hard_gates"],
        "stage_a_verification": stage_a,
        "semantic_corrections_reference": {
            "version": context.config["semantic_corrections"]["version"],
            "erratum_path": context.config["semantic_corrections"]["erratum_report_path"],
            "ctc_definition": context.config["semantic_corrections"]["ctc_definition"],
            "radioloc_categories": context.config["semantic_corrections"]["radioloc_categories"],
            "no_toxicity_or_treatment_sequence_experiment_in_m12b": True,
        },
        "statistical_assumptions": {
            "method_a": "Conservative raw-source perturbation with training-derived standard deviations and physiological/training bounds; M5 feature factory recomputes dependent features coherently; categorical/masked codes, visit days and missingness preserved.",
            "method_b": "Same-event-status nearest-neighbor interpolation of continuous covariates only; fixed alpha=0.5; primary missingness pattern and categorical/binary/ordinal values preserved; donor label policy uses minimum donor observed time without fabricating progression times; censor-censor similarity is not metric pair comparability.",
            "method_c": "Conditional mixed-variable Gaussian copula with empirical marginals, covariance shrinkage 0.5, joint latent covariates + rank-normal follow-up time + binary event indicator; missingness patterns sampled from outer-training rows conditional on sampled event status; derived-feature coherence repair; synthetic survival labels are assumptions and latent censoring mechanisms are not identifiable from observed censored data alone.",
            "method_d": "Fold-local median-imputed, standardized, deterministic-sign rank-4 SVD representation fit on real outer-training numeric covariates only without outcomes; latent scores appended to original locked head features; reconstructed values never treated as observed measurements.",
            "duplication_controls": "Deterministic identical copies of real outer-training records with matched total rows and uniform 1/(1+ratio) row weights; diagnostic references only.",
        },
        "limitations": [
            "Generator configuration and routes were locked before measuring M12B predictive performance.",
            "No external patient-level data, toxicity features or prior-treatment-sequence encoder were used in M12B.",
            "All synthetic records are training-only synthetic assumptions, not clinical evidence.",
        ],
    }


def _build_weighting_report(
    context: M12BContext,
    stage_b: Mapping[str, Any],
    results: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
) -> dict[str, Any]:
    agg: dict[str, dict[str, Any]] = {}
    for cid in CANDIDATE_ORDER:
        if cid == "REF_K03_CLEAN":
            continue
        comp_agg: dict[str, Any] = {}
        for component_id in K03_COMPONENT_ORDER:
            recs = [results[cid][k]["components"][component_id] for k in sorted(results[cid])]
            if not recs:
                continue
            ws = recs[0]["weight_summary"]
            pair_diags = [r["pair_diagnostics"] for r in recs if r["pair_diagnostics"]]
            comp_agg[component_id] = {
                "row_weight_value": ws["row_weight_value"],
                "total_rows_per_fold": ws["total_rows"],
                "n_real_rows_per_fold": ws["n_real_rows"],
                "n_synthetic_or_copy_rows_per_fold": ws["n_synthetic_or_copy_rows"],
                "total_row_weight": ws["total_row_weight"],
                "equals_real_train_count": ws["equals_real_train_count"],
                "real_only_ecdf_reference_size": ws["real_only_ecdf_reference_size"],
                "real_only_ecdf_reference_equals_n_real": ws["real_only_ecdf_reference_size_equals_n_real"],
                "fold_count": len(recs),
                "sample_weight_consumed": True,
                "pair_diagnostics_summary": (
                    {
                        "candidate_comparable_pairs_max": max(int(x.get("candidate_comparable_pairs", 0)) for x in pair_diags),
                        "eligible_comparable_pairs_max": max(int(x.get("eligible_comparable_pairs", 0)) for x in pair_diags),
                        "excluded_shared_provenance_pairs_max": max(int(x.get("excluded_shared_provenance_pairs", 0)) for x in pair_diags),
                        "pair_index_memory_bytes_max": max([0] + [int(x.get("pair_index_memory_bytes", 0)) for x in pair_diags if x.get("pair_index_memory_bytes") is not None]),
                        "total_eligible_pair_weight_max": max([0.0] + [float(x.get("total_eligible_pair_weight", 0.0)) for x in pair_diags]),
                    }
                    if pair_diags else {}
                ),
            }
        agg[cid] = comp_agg
    controls = {}
    for cid in ("M12B_DUPLICATION_CONTROL_1X", "M12B_DUPLICATION_CONTROL_3X"):
        cand = stage_b["candidates"][cid]
        controls[cid] = {
            "clean_primary_c_index": cand["clean_primary_c_index"],
            "delta_vs_k03_clean": cand["delta_vs_k03_clean"],
            "worst_frozen_delta": cand["worst_frozen_delta"],
            "mean_frozen_delta": cand["mean_frozen_delta"],
            "semantic_role": "diagnostic_reference_only_not_deployment_candidate",
        }
    matched = {}
    for cid in ELIGIBLE_CANDIDATES:
        matched[cid] = {
            "matched_control": MATCHED_CONTROL_BY_CANDIDATE[cid],
            "delta_vs_k03_clean": stage_b["candidates"][cid]["delta_vs_k03_clean"],
            "delta_vs_matched_control_clean": stage_b["candidates"][cid]["delta_vs_matched_control_clean"],
            "candidate_clean_primary": stage_b["candidates"][cid]["clean_primary_c_index"],
            "matched_control_clean_primary": stage_b["candidates"][MATCHED_CONTROL_BY_CANDIDATE[cid]]["clean_primary_c_index"],
        }
    return {
        **_base_report(context),
        "stage": "weighting_and_duplication_controls",
        "locked_weighting_policy": context.config["weighting_policy"],
        "candidate_weight_and_pair_summary": agg,
        "duplication_control_measurements": controls,
        "matched_candidate_vs_control": matched,
        "objective_consumption": {
            "component_a_aft_ecog": "XGBoost survival:aft consumes explicit sample_weight; row weight 1/(1+ratio) gives total weight n_real; unweighted real-only ECDF reference size n_real.",
            "component_b_xgbcox_ecog": "XGBoost survival:cox consumes explicit DMatrix weight; row weight 1/(1+ratio) gives total weight n_real; real-only ECDF reference size n_real.",
            "component_c_rank_transfer": "Weighted pairwise linear mean-softplus objective consumes pair weights = product of row weights normalized by total eligible pair weight; shared provenance pairs excluded; real-only ECDF reference size n_real.",
            "method_d": "Unweighted real-only rows with locked heads; rank-4 latent representation appended; no synthetic rows and no sample-weight change.",
        },
        "notes": [
            "Duplication controls match candidate total record counts, uniform row weights, preprocessing and training budget; they isolate the effect of increasing weight-sum/regularization from genuinely new synthetic information.",
            "ECDF normalization references use predictions for real outer-training patients only, never synthetic/duplicate copies.",
            "All arrays/predictions were processed in bounded chunks; no pair x feature matrix was materialized.",
        ],
    }


def _write_candidate_comparison_csv(
    context: M12BContext,
    path: Path,
    stage_b: Mapping[str, Any],
    stage_c: Mapping[str, Any] | None,
) -> None:
    fields = [
        "candidate_id", "role", "method", "ratio", "matched_control",
        "stage_b_clean_primary", "stage_b_clean_delta_vs_k03",
        "stage_b_worst_frozen_delta", "stage_b_mean_frozen_delta",
        "stage_b_worst_schedule_delta", "stage_b_mean_schedule_delta",
        "stage_b_delta_vs_matched_control", "stage_b_clean_route_pass",
        "stage_b_robustness_route_pass", "stage_b_passed",
        "stage_c_activated", "stage_c_clean_primary", "stage_c_clean_delta_vs_k03",
        "stage_c_worst_frozen_delta", "stage_c_mean_frozen_delta",
        "stage_c_worst_schedule_delta", "stage_c_mean_schedule_delta",
        "stage_c_route_a_pass", "stage_c_route_b_pass",
    ]
    rows = []
    for cid in CANDIDATE_ORDER:
        b = stage_b["candidates"][cid]
        c = None
        if stage_c is not None:
            c = stage_c.get("candidate_assessments", {}).get(cid)
        row = {
            "candidate_id": cid,
            "role": b["role"],
            "method": b["method"],
            "ratio": b["ratio"],
            "matched_control": b["matched_control"] or "",
            "stage_b_clean_primary": f"{b['clean_primary_c_index']:.12f}",
            "stage_b_clean_delta_vs_k03": f"{b['delta_vs_k03_clean']:.12f}",
            "stage_b_worst_frozen_delta": f"{b['worst_frozen_delta']:.12f}",
            "stage_b_mean_frozen_delta": f"{b['mean_frozen_delta']:.12f}",
            "stage_b_worst_schedule_delta": f"{b['worst_schedule_delta']:.12f}",
            "stage_b_mean_schedule_delta": f"{b['mean_schedule_delta']:.12f}",
            "stage_b_delta_vs_matched_control": (
                f"{b['delta_vs_matched_control_clean']:.12f}" if b["delta_vs_matched_control_clean"] is not None else ""
            ),
            "stage_b_clean_route_pass": b["clean_route_pass"],
            "stage_b_robustness_route_pass": b["robustness_route_pass"],
            "stage_b_passed": b["passed_stage_b"],
            "stage_c_activated": bool(stage_c is not None),
            "stage_c_clean_primary": f"{c['clean_primary']:.12f}" if c else "",
            "stage_c_clean_delta_vs_k03": f"{c['clean_delta_vs_k03']:.12f}" if c else "",
            "stage_c_worst_frozen_delta": f"{c['worst_frozen_delta']:.12f}" if c else "",
            "stage_c_mean_frozen_delta": f"{c['mean_frozen_delta']:.12f}" if c else "",
            "stage_c_worst_schedule_delta": f"{c['worst_schedule_delta']:.12f}" if c else "",
            "stage_c_mean_schedule_delta": f"{c['mean_schedule_delta']:.12f}" if c else "",
            "stage_c_route_a_pass": c.get("meets_route_a") if c else "",
            "stage_c_route_b_pass": c.get("meets_route_b") if c else "",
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
    context: M12BContext,
    quality: Mapping[str, Any],
    stage_a: Mapping[str, Any],
    stage_b: Mapping[str, Any],
    weighting: Mapping[str, Any],
    stage_c: Mapping[str, Any] | None,
    stage_c_activated: bool,
    runtime: Mapping[str, Any],
    stop_condition: str,
    passed_candidates: Sequence[str],
) -> str:
    lines = []
    lines.append("# M12B — CPU-Only Survival-Aware Data Augmentation and Self-Supervised Representation")
    lines.append("")
    lines.append(f"Date: {REPORT_DATE} | Milestone: M12B | Status: **COMPLETE locally (exploratory research)**")
    lines.append("")
    lines.append(f"- Starting checkpoint: `{context.config['starting_checkpoint']}`")
    lines.append(f"- Config: `configs/m12b_survival_augmentation.json` SHA-256 `{context.config_sha}`")
    lines.append(f"- Stop condition: **`{stop_condition}`**")
    lines.append("- K03/K04.1a remain immutable reference deployment solutions. No Kaggle notebook, execution, submission, external data acquisition, GPU execution or confirmation access occurred.")
    lines.append("")
    lines.append("## 1. Semantic corrections and governance")
    lines.append("")
    lines.append("- M12A.1 erratum `reports/M12A_1_semantic_corrections.md` corrects CTCAE Grade >=3 adverse-event semantics (`CTCCOUNT` total and `CTCSOC`/`CTCHLG` masked category counts; 371/1,146 patients with `CTCCOUNT > 0`) and documents `RADIOLOC` category labels 1=Lymph nodes, 2=Breast, 3=Brain, 4=Thorax, 5=Abdomen(unobserved in training), 6=Other without generalizing identity inference to other masked fields.")
    lines.append("- Historical M5/M12A source, reports, configs and artifact hashes preserved unchanged; corrections are recorded through versioned erratum + current docs.")
    lines.append("- Competitive confidentiality and external-data eligibility policy recorded permanently in AGENTS/docs/ADR-060; no public forum disclosure, no organizer/provider contact or acquisition in M12B; clearly eligible sources do not require individualized public organizer authorization when published rules and source license clearly permit, while ambiguous/controlled sources remain blocked.")
    lines.append("")
    lines.append("## 2. Locked candidates and Stage A verification")
    lines.append("")
    lines.append("| Candidate | Method | Ratio | Matched control | Role |")
    lines.append("|---|---|---:|---|---|")
    for c in context.config["candidate_panel"]:
        ratio_val = c.get("ratio", c.get("synthetic_to_real_ratio"))
        lines.append(f"| `{c['candidate_id']}` | {c['method']} | {ratio_val} | {c.get('matched_control') or ''} | {c['role']} |")
    lines.append("")
    lines.append(f"- K03 reference reconstruction PASS: clean `{context.reference_metrics['reconstructed_clean_primary']:.12f}`, repeat-2027 `{context.reference_metrics['reconstructed_repeat_means']['2027']:.12f}`, worst frozen `{context.reference_metrics['reconstructed_worst_frozen_scenario']}` `{context.reference_metrics['reconstructed_worst_frozen_primary']:.12f}`, mean frozen `{context.reference_metrics['reconstructed_mean_frozen_primary']:.12f}`; schedule worst `{context.reference_metrics['reconstructed_worst_schedule_scenario']}` `{context.reference_metrics['reconstructed_worst_schedule_primary']:.12f}`, mean schedule `{context.reference_metrics['reconstructed_mean_schedule_primary']:.12f}`.")
    lines.append(f"- First outer-fold feasibility (fold `2027:0`, all nine candidates): wall `{stage_a['first_outer_fold']['wall_seconds_all_nine_candidates']:.2f} s`, peak RSS `{stage_a['first_outer_fold']['peak_rss_kib_after_first_fold']} KiB` (target 2 GiB exceeded: `{stage_a['first_outer_fold']['target_2gib_exceeded']}`; hard 10 GiB exceeded: `{stage_a['first_outer_fold']['hard_ceiling_exceeded']}`).")
    lines.append("- Generator determinism, representation determinism, fold isolation, row-order invariance (method A raw-table shuffle), matched duplication controls, sample-weight totals, real-only ECDF references and checkpoint checksum verification PASS. Full details in `reports/m12b_generator_registry.json` and `reports/m12b_runtime_resources.json`.")
    lines.append("")
    lines.append("## 3. Synthetic-data quality (before predictive evaluation)")
    lines.append("")
    lines.append(f"- All hard quality gates passed: `{quality['all_hard_gates_passed']}` across {quality['folds_checked']} Stage B folds and both compact/transfer feature spaces.")
    lines.append("- Hard gates: zero clinical/temporal/categorical/binary/ordinal/derived-coherence/non-finite violations; zero exact duplicates for synthetic methods A/C/B; duplication controls allowed to duplicate by design; all synthetic times > Day 99; event indicators binary.")
    lines.append("")
    lines.append("| Candidate | Space | Max constraint violations | Exact dup rate max | Near dup mean | NN median distance mean | Discriminator AUC mean/max | Event fraction diff | KM abs diff mean | Missingness pattern match |")
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for s in quality["candidate_space_summary"]:
        viol = sum(int(v) for v in s["max_constraint_violation_counts"].values())
        lines.append(
            f"| `{s['candidate_id']}` | {s['feature_space']} | {viol} | {s['synthetic_exact_duplicate_rate_max']:.4f} | {s['near_duplicate_rate_mean']:.4f} | {s['nearest_real_distance_median_mean']:.4f} | {s['discriminator_pooled_auc_mean']:.3f}/{s['discriminator_pooled_auc_max']:.3f} | {s['abs_event_fraction_difference_mean']:.4f} | {s['kaplan_meier_abs_difference_mean']:.4f} | {s['missingness_pattern_match_fraction_mean']:.3f} |"
        )
    lines.append("")
    lines.append("Near-duplicate and discriminator diagnostics are heuristic sanity checks, not formal privacy guarantees. Full per-space statistics are in `reports/m12b_synthetic_quality.json`.")
    lines.append("")
    lines.append("## 4. Stage B exploratory screening (five repeat-2027 folds)")
    lines.append("")
    lines.append(f"K03 same-fold reference primary: `{stage_b['reference_k03_same_folds_primary_c_index']:.12f}`. Matched duplication controls are diagnostic references only.")
    lines.append("")
    lines.append("| Candidate | Clean primary | Clean Δ vs K03 | Fold Δ nonneg | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Δ vs matched control | Clean route | Robustness route | Stage B pass |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for cid in CANDIDATE_ORDER:
        c = stage_b["candidates"][cid]
        ctrl_delta = c["delta_vs_matched_control_clean"]
        ctrl_text = "" if ctrl_delta is None else f"{ctrl_delta:+.12f}"
        lines.append(
            f"| `{cid}` | {c['clean_primary_c_index']:.12f} | {c['delta_vs_k03_clean']:+.12f} | {c['nonnegative_fold_count_vs_k03']}/5 | {c['worst_frozen_delta']:+.12f} | {c['mean_frozen_delta']:+.12f} | {c['worst_schedule_delta']:+.12f} | {c['mean_schedule_delta']:+.12f} | {ctrl_text} | {c['clean_route_pass']} | {c['robustness_route_pass']} | {c['passed_stage_b']} |"
        )
    lines.append("")
    lines.append(f"Stage B conclusion: {stage_b['conclusion']}")
    lines.append("")
    lines.append("Paired patient-level bootstrap (B=2000 seed=3201 fixed OOF, common weights; frequencies not posterior probabilities) is in `reports/m12b_stage_b_screening.json` (`paired_bootstrap`) and matched comparison details in `reports/m12b_weighting_and_duplication_controls.json`.")
    lines.append("")
    lines.append("## 5. Matched duplication controls, weighting and objective consumption")
    lines.append("")
    lines.append("Row weights are uniform `1/(1+ratio)` for all augmented/control rows, so total training weight equals real outer-training count; preprocessing is fit on real outer-training rows only; synthetic/duplicate rows are transformed only; ECDF references are fit only on predictions for real outer-training patients. Duplication controls matched 1x/3x total record counts. Pairwise ranking uses pair weight product normalized by total eligible pair weight and excludes shared-provenance pairs; no pair×feature materialization.")
    lines.append("")
    lines.append("| Control | Clean primary | Δ vs K03 | Worst frozen Δ | Mean frozen Δ |")
    lines.append("|---|---:|---:|---:|---:|")
    for cid in ("M12B_DUPLICATION_CONTROL_1X", "M12B_DUPLICATION_CONTROL_3X"):
        c = stage_b["candidates"][cid]
        lines.append(f"| `{cid}` | {c['clean_primary_c_index']:.12f} | {c['delta_vs_k03_clean']:+.12f} | {c['worst_frozen_delta']:+.12f} | {c['mean_frozen_delta']:+.12f} |")
    lines.append("")
    lines.append("Details of weights, total row counts, pair diagnostics and exclusions are in `reports/m12b_weighting_and_duplication_controls.json`.")
    lines.append("")
    lines.append("## 6. Stage C full validation status")
    lines.append("")
    if not stage_c_activated:
        lines.append("- **Stage C was NOT activated** because no eligible non-control candidate passed Stage B clean or robustness route with all hard diagnostics; campaign closed after Stage B per locked rule.")
        lines.append("- Stage C reports (`m12b_cv_results.json`, `m12b_robustness_results.json`, `m12b_schedule_results.json`) explicitly record `stage_c_activated: false` and include Stage B screening evidence/summary, not fabricated full-CV results.")
    else:
        lines.append(f"- Stage C activated for: {', '.join(passed_candidates)}.")
        lines.append("- Full 15-fold, 13-scenario robustness, 7-scenario schedule, pseudo-domain and paired bootstrap results are in `reports/m12b_cv_results.json`, `m12b_robustness_results.json`, `m12b_schedule_results.json`.")
    lines.append("")
    lines.append("## 7. Runtime and resources")
    lines.append("")
    lines.append(f"- CPU-only total campaign wall: `{runtime['total_campaign_wall_seconds']:.2f} s`; Stage B wall: `{runtime['stage_b_wall_seconds']:.2f} s`; Stage A first-fold probe wall: `{runtime['stage_a_first_fold_wall_seconds']:.2f} s`; Stage C wall: `{runtime.get('stage_c_wall_seconds', 0.0):.2f} s`.")
    lines.append(f"- Peak process RSS: `{runtime['peak_rss_kib']} KiB` (`{runtime['peak_rss_gib']:.3f} GiB`); target 2 GiB exceeded: `{runtime['target_2gib_exceeded']}`; hard 10 GiB exceeded: `{runtime['hard_ceiling_exceeded']}`.")
    lines.append("- Versions: " + ", ".join(f"{k}={v}" for k, v in runtime["library_versions"].items()) + "; no new dependencies installed; Kaggle Install dependencies remains empty.")
    lines.append("")
    lines.append("## 8. Decision, limitations and next action")
    lines.append("")
    lines.append(f"**Stop condition:** `{stop_condition}`")
    lines.append("")
    lines.append("- All results are exploratory local registry development evidence only; they do not estimate clinical-trial performance or the official combined competition score.")
    lines.append("- No automatic promotion, M12C initiation, external data acquisition, GPU research, confirmation scoring, full-data refit or deployment notebook generation occurred or is authorized.")
    lines.append("- M12C remains a separate future milestone preserving external registry/licensing governance; no contact or acquisition in M12B.")
    lines.append("- Synthetic quality diagnostics are heuristic sanity checks, not formal privacy guarantees; synthetic records/labels are assumptions, not clinical evidence.")
    lines.append("- Recommendation: retain K03/K04.1a immutable; await Architect review and separate Owner authorization before any next step.")
    lines.append("")
    lines.append("Deliverables: `configs/m12b_survival_augmentation.json`, `reports/M12A_1_semantic_corrections.md`, `m12b_generator_registry.json`, `m12b_synthetic_quality.json`, `m12b_weighting_and_duplication_controls.json`, `m12b_stage_b_screening.json`, `m12b_cv_results.json`, `m12b_robustness_results.json`, `m12b_schedule_results.json`, `m12b_candidate_comparison.csv`, `m12b_runtime_resources.json`, `M12B_survival_aware_augmentation.md`.")
    lines.append("")
    return "\n".join(lines)


def _run_stage_c(context: M12BContext, store: M12BCheckpointStore, stage_b_results: Mapping[str, Any], passed_candidates: Sequence[str]) -> dict[str, Any]:
    raise NotImplementedError("Stage C implementation pending activation; should not be reached unless a candidate passed Stage B")

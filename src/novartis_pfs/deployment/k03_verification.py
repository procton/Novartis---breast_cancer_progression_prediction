"""K03 frozen-validation verification of the accepted M7 three-component ensemble.

Reproduces the predeclared M7 ensemble ENS_K02_XGBCOX_RANK on all 15 frozen
development outer folds, independently refits each clean component on each
outer-training fold using the authoritative K03 component pipeline, validates
component checkpoints/evidence and all 13 frozen robustness scenarios, and
recomputes the paired bootstrap comparison against fixed K02.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_M7_IDS,
    K03_COMPONENT_ORDER,
    K03_M7_CONFIG_SHA256,
    K03_CANDIDATE_ID,
    K03PipelineError,
    _build_component_dataset,
    _fit_component_model,
    aggregate_run_summary,
    fit_k03_production_model,
    load_k03_config,
    predict_k03_inference,
    resolve_development_partition,
    run_k03_calibration,
    sha256_file,
    sha256_text,
    parse_validation_config_text,
)
from novartis_pfs.features.m5_factory import load_m5_feature_sources, m5_feature_specs
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import (
    _atomic_write_json,
    _canonical_json,
    _convert_results_to_repeats,
)
from novartis_pfs.modeling.m5_runner import _aggregate_primary_from_repeats
from novartis_pfs.modeling.m7_analysis import _aggregate_scenario_rows
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.preprocessing_m5 import (
    GuardedM5Preprocessor,
    M5ClinicalPreprocessor,
)
from novartis_pfs.modeling.types import FoldPartition, split_feature_dataset
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import (
    MetricError,
    fold_registry_concordance,
    pairwise_diagnostics,
)

K03_VERIFICATION_VERSION = "k03-verification-v1"
REPORT_DATE = "2026-12-23"
EXACT_TOLERANCE = 1e-12
ROUNDED_REFERENCE_TOLERANCE = 1e-9


class K03VerificationError(RuntimeError):
    """K03 frozen-validation or accepted-M7 reproduction failure."""


def _load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise K03VerificationError(f"Required JSON evidence not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    root = Path(__file__).resolve().parents[3]
    return root / p


def _verify_component_config_against_m7(
    k03_config: Mapping[str, Any], m7_config: Mapping[str, Any]
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    all_match = True
    for component_id in K03_COMPONENT_ORDER:
        comp = k03_config["components"][component_id]
        m7_id = K03_COMPONENT_M7_IDS[component_id]
        m7_cand = next((c for c in m7_config["candidates"] if str(c["candidate_id"]) == m7_id), None)
        if m7_cand is None:
            raise K03VerificationError(f"M7 candidate missing: {m7_id}")
        expected_pairs = {
            "candidate_id": m7_id,
            "family": m7_cand["family"],
            "model_kind": m7_cand["model_kind"],
            "model_params": dict(m7_cand["model_params"]),
            "blocks": list(m7_cand["blocks"]) if m7_cand.get("blocks") is not None else None,
            "feature_space": m7_cand.get("feature_space"),
            "policy": m7_cand["policy"],
            "augmentation_plan": m7_cand["augmentation_plan"],
            "training_mode": m7_cand["training_mode"],
        }
        checks[component_id] = {}
        for key, expected in expected_pairs.items():
            actual = comp.get("m7_candidate_id") if key == "candidate_id" else comp.get(key)
            if key == "blocks" and actual is not None:
                actual = list(actual)
            same = actual == expected
            checks[component_id][key] = {"m7_value": expected, "k03_value": actual, "match": bool(same)}
            all_match = all_match and same
        if not all_match:
            raise K03VerificationError(
                "K03 component definition differs from accepted M7 configuration: "
                + json.dumps(checks, sort_keys=True)
            )
    return {"all_components_match_accepted_m7_config": bool(all_match), "components": checks}


def _load_m7_checkpoint(
    *,
    m7_root: Path,
    candidate_id: str,
    repeat_seed: int,
    outer_fold: int,
    expected_fold: Mapping[str, Any],
    expected_fingerprint: str,
) -> dict[str, Any]:
    path = m7_root / f"fold_{candidate_id}_{repeat_seed}_{outer_fold}.json"
    if not path.is_file():
        raise K03VerificationError(f"M7 local checkpoint missing: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "checkpoint_sha256" not in data:
        raise K03VerificationError(f"M7 checkpoint missing checksum: {path.name}")
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if sha256_text(_canonical_json(base)) != data["checkpoint_sha256"]:
        raise K03VerificationError(f"M7 checkpoint checksum mismatch: {path.name}")
    if (
        data.get("schema_version") != "m7-fold-checkpoint-v1"
        or int(data.get("repeat_seed", -1)) != int(repeat_seed)
        or int(data.get("outer_fold", -1)) != int(outer_fold)
        or str(data.get("candidate_id")) != candidate_id
        or data.get("experiment_fingerprint") != expected_fingerprint
        or data.get("split_fingerprint") != str(expected_fold["fingerprint"])
    ):
        raise K03VerificationError(f"M7 checkpoint identity/fingerprint mismatch: {path.name}")
    for key in ("clean_result", "clean_predictions", "training_reference_scores", "scenario_results", "scenario_predictions"):
        if key not in data:
            raise K03VerificationError(f"M7 checkpoint missing {key}: {path.name}")
    if len(data["training_reference_scores"]) != len(data["training_reference_ids"]):
        raise K03VerificationError(f"M7 checkpoint training reference length mismatch: {path.name}")
    return data


def _prediction_map(payload: Mapping[str, Any]) -> dict[str, float]:
    return {
        str(x["USUBJID"]): float(x["prediction"])
        for x in payload["clean_predictions"]
    }


def _scenario_prediction_map(payload: Mapping[str, Any], scenario_id: str) -> dict[str, float]:
    return {
        str(x["USUBJID"]): float(x["prediction"])
        for x in payload["scenario_predictions"][scenario_id]
    }


def _score_values(
    val_ids: Sequence[str],
    predictions: Sequence[float] | np.ndarray,
    target_lookup: Mapping[str, tuple[int, float]],
    expected_fold: Mapping[str, Any],
    context: str,
):
    ids = [str(v) for v in val_ids]
    pred = np.asarray(predictions, dtype=float).reshape(-1)
    if len(pred) != len(ids) or not bool(np.isfinite(pred).all()):
        raise K03VerificationError(f"{context}: invalid prediction length or non-finite values")
    times = np.asarray([target_lookup[p][1] for p in ids], dtype=float)
    events = np.asarray([target_lookup[p][0] for p in ids], dtype=int)
    score = fold_registry_concordance(times, pred, events)
    for field_name in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field_name == "n_patients" else field_name)
        if int(actual) != int(expected_fold[field_name]):
            raise K03VerificationError(
                f"{context}: fold {field_name} {actual} differs from frozen {expected_fold[field_name]}"
            )
    return score, pred


def _map_validation_predictions(
    val_ids: Sequence[str], partition: FoldPartition, raw_predictions: np.ndarray
) -> np.ndarray:
    ids = list(str(v) for v in partition.alignment.patient_ids)
    expected = [str(v) for v in val_ids]
    if ids == expected:
        return np.asarray(raw_predictions, dtype=float)
    index = {pid: i for i, pid in enumerate(ids)}
    if set(ids) != set(expected):
        raise K03VerificationError("Refit validation IDs differ from expected fold IDs")
    order = np.asarray([index[pid] for pid in expected], dtype=int)
    return np.asarray(raw_predictions, dtype=float)[order]


def _maker_preprocessor(component_manifest: Mapping[str, Any], prep_config, kinds: Mapping[str, str]):
    return M5ClinicalPreprocessor(
        dict(kinds),
        list(component_manifest["raw_feature_columns"]),
        config=prep_config,
        feature_blocks=component_manifest["feature_blocks"],
        acquisition_sensitive_raw_features=component_manifest["acquisition_sensitive_features"],
        acquisition_restricted=bool(component_manifest["acquisition_restricted"]),
    )


def _refit_component_fold(
    *,
    component_cfg: Mapping[str, Any],
    dataset: Any,
    prep_config: Any,
    kinds: Mapping[str, str],
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    protected_ids: Sequence[str],
    stage: str,
):
    outer_train, outer_val = split_feature_dataset(dataset, list(train_ids), list(val_ids))
    guard = FoldIsolationGuard(
        outer_train.alignment.patient_ids,
        protected_ids=list(protected_ids),
        stage=stage,
    )
    pre = _maker_preprocessor(dataset.manifest, prep_config, kinds)
    guarded = GuardedM5Preprocessor(pre, guard)
    guarded.fit(outer_train)
    X_train = guarded.transform(outer_train.X).reset_index(drop=True)
    X_val = guarded.transform(outer_val.X).reset_index(drop=True)
    model, diagnostics, model_params, fingerprint = _fit_component_model(
        component_cfg, X_train, outer_train.targets
    )
    train_ref = np.asarray(model.predict(X_train), dtype=float).reshape(-1)
    raw_val = np.asarray(model.predict(X_val), dtype=float).reshape(-1)
    aligned_val = _map_validation_predictions(val_ids, outer_val, raw_val)
    if not bool(np.isfinite(train_ref).all()) or not bool(np.isfinite(aligned_val).all()):
        raise K03VerificationError(f"{component_cfg['component_id']}: non-finite refit predictions")
    return {
        "model": model,
        "diagnostics": diagnostics,
        "model_params": model_params,
        "model_fingerprint": fingerprint,
        "train_reference": train_ref,
        "val_predictions": aligned_val,
        "outer_val": outer_val,
        "guarded": guarded,
    }


def run_k03_frozen_verification(
    *,
    data_root: str | Path = "data",
    k03_config_path: str | Path = "configs/k03_calibration.json",
    m7_config_path: str | Path = "configs/m7_domain_generalization.json",
    m3_config_path: str | Path = "configs/m3_validation.json",
    m3_manifest_path: str | Path = "reports/m3_fold_manifest.json",
    m7_artifacts_root: str | Path | None = None,
    local_artifacts_root: str | Path = "artifacts/k03",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    config, config_sha = load_k03_config(k03_config_path)
    m7_path = _resolve_repo_path(m7_config_path)
    m7_config_sha = sha256_file(m7_path)
    if m7_config_sha != K03_M7_CONFIG_SHA256 or m7_config_sha != str(config["m7_reference"]["config_sha256"]):
        raise K03VerificationError("M7 configuration SHA-256 differs from K03 locked reference")
    m7_config = _load_json(m7_path)
    component_verification = _verify_component_config_against_m7(config, m7_config)
    # Accepted M7 evidence.
    m7_cv = _load_json(_resolve_repo_path(config["m7_reference"]["cv_results_path"]))
    m7_ensemble = _load_json(_resolve_repo_path(config["m7_reference"]["ensemble_pilot_path"]))
    m7_rob = _load_json(_resolve_repo_path(config["m7_reference"]["robustness_results_path"]))
    m7_paired = _load_json(_resolve_repo_path(config["m7_reference"]["paired_comparisons_path"]))
    m7_fp = str(config["m7_reference"]["experiment_fingerprint"])
    if m7_cv.get("experiment_fingerprint") != m7_fp:
        raise K03VerificationError("M7 CV evidence fingerprint mismatch")
    if m7_ensemble.get("schema_version") != "m7-ensemble-pilot-v1":
        raise K03VerificationError("M7 ensemble evidence schema mismatch")
    ensemble_id = str(config["ensemble_id"])
    if ensemble_id not in m7_ensemble.get("ensembles", {}):
        raise K03VerificationError("Accepted M7 ensemble not found in ensemble pilot evidence")
    accepted_ens = m7_ensemble["ensembles"][ensemble_id]
    if list(accepted_ens.get("components", [])) != [K03_COMPONENT_M7_IDS[c] for c in K03_COMPONENT_ORDER]:
        raise K03VerificationError("Accepted M7 ensemble component order mismatch")
    expected = config["m7_reference"]["expected_results"]
    expected_scenarios = list(config["m7_reference"].get("scenarios", [])) or [
        "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
        "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
        "S05e_prior_history_absent", "S03_input_ablation",
        "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    ]
    scenarios = list(m7_rob["scenarios_evaluated"])
    if set(scenarios) != set(expected_scenarios) or len(scenarios) != 13:
        raise K03VerificationError("M7 robustness scenario set mismatch")
    # Check accepted values against evidence.
    checks: dict[str, bool] = {
        "m7_ensemble_primary_matches_config": abs(
            float(accepted_ens["summary"]["primary_mean_outer_fold_c_index"])
            - float(expected["clean_primary_exact"])
        ) <= ROUNDED_REFERENCE_TOLERANCE,
        "m7_ensemble_worst_scenario_matches_config": str(accepted_ens["worst_stress_scenario"])
        == str(expected["worst_stress_scenario"]),
        "m7_ensemble_worst_primary_matches_config": abs(
            float(accepted_ens["worst_stress_primary"])
            - float(expected["worst_stressed_exact"])
        ) <= ROUNDED_REFERENCE_TOLERANCE,
        "m7_ensemble_mean_primary_matches_config": abs(
            float(accepted_ens["mean_stressed_primary"])
            - float(expected["mean_stressed_exact"])
        ) <= ROUNDED_REFERENCE_TOLERANCE,
    }
    if not all(checks.values()):
        raise K03VerificationError("Accepted M7 evidence does not match locked K03 reference values")
    # M7 config / M7 CV config SHA.
    if m7_cv.get("config_sha256") != m7_config_sha:
        raise K03VerificationError("M7 CV evidence config SHA mismatch")
    m7_root = _resolve_repo_path(m7_artifacts_root or config["m7_reference"]["local_artifacts_root"])
    if not m7_root.is_dir():
        raise K03VerificationError(f"M7 local checkpoint directory not found: {m7_root}")
    # Frozen M3 validation contract.
    contract, bundle = verify_frozen_m3_framework(data_root, m3_config_path, m3_manifest_path)
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if len(dev_ids) != 974 or len(confirm_ids) != 172:
        raise K03VerificationError("Frozen M3 partition sizes differ from 974/172")
    validation_config, _ = parse_validation_config_text(
        Path(m3_config_path).read_text(encoding="utf-8"),
        expected_sha256=str(config["validation"]["m3_config_sha256"]),
    )
    dev_sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    if list(str(v) for v in dev_sources.alignment.patient_ids) != dev_ids:
        raise K03VerificationError("Development source alignment mismatch")
    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    # Build component datasets/preprocessing templates once.
    specs_all = m5_feature_specs()
    component_contexts: dict[str, dict[str, Any]] = {}
    for component_id in K03_COMPONENT_ORDER:
        comp_cfg = config["components"][component_id]
        dataset, kinds, prep_config, _pre = _build_component_dataset(dev_sources, comp_cfg, config)
        component_contexts[component_id] = {
            "cfg": comp_cfg,
            "dataset": dataset,
            "kinds": kinds,
            "prep_config": prep_config,
        }
    # M7 component fold evidence maps.
    m7_component_fold_index = {}
    for cid in K03_COMPONENT_M7_IDS.values():
        if cid not in m7_cv["model_summaries"]:
            raise K03VerificationError(f"M7 component missing from CV evidence: {cid}")
        m7_component_fold_index[cid] = {
            (int(f["repeat_seed"]), int(f["outer_fold"])): f
            for f in m7_cv["model_summaries"][cid]["fold_results"]
        }
    m7_robustness_fold_index = {}
    for cid in K03_COMPONENT_M7_IDS.values():
        if cid not in m7_rob["stress_by_model"]:
            raise K03VerificationError(f"M7 component missing from robustness evidence: {cid}")
        m7_robustness_fold_index[cid] = {}
        for sid, sc in m7_rob["stress_by_model"][cid]["scenarios"].items():
            m7_robustness_fold_index[cid][sid] = {
                (int(f["repeat_seed"]), int(f["outer_fold"])): f
                for f in sc["folds"]
            }
    m7_ensemble_fold_index = {
        (int(f["repeat_seed"]), int(f["outer_fold"])): f
        for f in accepted_ens["clean_fold_results"]
    }
    m7_ensemble_scenario_fold_index = {}
    for sid in scenarios:
        m7_ensemble_scenario_fold_index[sid] = {
            (int(f["repeat_seed"]), int(f["outer_fold"])): f
            for f in accepted_ens["scenarios"][sid]["folds"]
        }
    fold_meta = {
        (int(repeat.repeat_seed), int(fold.outer_fold)): {
            "repeat_index": int(repeat.repeat_index),
            "repeat_seed": int(repeat.repeat_seed),
            "outer_fold": int(fold.outer_fold),
            "train_ids": sorted(str(v) for v in fold.training_ids),
            "val_ids": sorted(str(v) for v in fold.validation_ids),
            "expected": contract.expected_folds[(int(repeat.repeat_seed), int(fold.outer_fold))],
        }
        for repeat in bundle.repeats
        for fold in repeat.folds
    }
    if set(fold_meta) != set(contract.expected_folds):
        raise K03VerificationError("M3 bundle fold set mismatch")
    # Refit and compare per fold.
    fold_results = []
    component_reproduction_rows = {cid: [] for cid in K03_COMPONENT_M7_IDS.values()}
    component_repro_diffs = {
        cid: {"prediction_max_abs_diff": 0.0, "train_ref_max_abs_diff": 0.0, "c_index_max_abs_diff": 0.0, "refit_folds": 0}
        for cid in K03_COMPONENT_M7_IDS.values()
    }
    checkpoint_validation = {
        "component_folds_validated": 0,
        "scenario_folds_validated": 0,
        "max_component_scenario_score_diff": 0.0,
        "max_component_clean_score_diff": 0.0,
    }
    ensemble_clean_pred_maps: dict[tuple[int, int], dict[str, float]] = {}
    component_clean_pred_maps: dict[str, dict[tuple[int, int], dict[str, float]]] = {
        cid: {} for cid in K03_COMPONENT_M7_IDS.values()
    }
    ensemble_scenario_rows: dict[str, list[dict[str, Any]]] = {sid: [] for sid in scenarios}
    ensemble_scenario_fold_records: dict[str, list[dict[str, Any]]] = {sid: [] for sid in scenarios}
    max_ensemble_fold_diff = 0.0
    max_scenario_fold_diff = 0.0
    for key in sorted(fold_meta):
        seed, outer_fold = key
        meta = fold_meta[key]
        expected_fold = meta["expected"]
        train_ids = meta["train_ids"]
        val_ids = meta["val_ids"]
        if len(val_ids) != int(expected_fold["n_patients"]):
            raise K03VerificationError(f"Fold {key} validation patient count mismatch")
        component_refit_outputs: dict[str, Any] = {}
        component_checkpoint_outputs: dict[str, Any] = {}
        for component_id in K03_COMPONENT_ORDER:
            m7_id = K03_COMPONENT_M7_IDS[component_id]
            ctx = component_contexts[component_id]
            checkpoint = _load_m7_checkpoint(
                m7_root=m7_root,
                candidate_id=m7_id,
                repeat_seed=seed,
                outer_fold=outer_fold,
                expected_fold=expected_fold,
                expected_fingerprint=m7_fp,
            )
            clean = checkpoint["clean_result"]
            checkpoint_validation["component_folds_validated"] += 1
            if (
                int(clean["n_patients"]) != int(expected_fold["n_patients"])
                or int(clean["events"]) != int(expected_fold["events"])
                or int(clean["censored"]) != int(expected_fold["censored"])
                or int(clean["comparable_pairs"]) != int(expected_fold["comparable_pairs"])
            ):
                raise K03VerificationError(f"{m7_id} {key}: checkpoint fold counts mismatch")
            cp_pred_map = _prediction_map(checkpoint)
            if sorted(cp_pred_map) != val_ids:
                raise K03VerificationError(f"{m7_id} {key}: checkpoint clean prediction IDs mismatch")
            if checkpoint["training_reference_ids"] != train_ids:
                raise K03VerificationError(f"{m7_id} {key}: checkpoint training reference IDs mismatch")
            refit = _refit_component_fold(
                component_cfg=ctx["cfg"],
                dataset=ctx["dataset"],
                prep_config=ctx["prep_config"],
                kinds=ctx["kinds"],
                train_ids=train_ids,
                val_ids=val_ids,
                protected_ids=sorted(set(val_ids) | set(confirm_ids)),
                stage=f"k03_verify:{component_id}:{seed}:{outer_fold}",
            )
            score, aligned_val = _score_values(
                val_ids,
                refit["val_predictions"],
                dev_target_lookup,
                expected_fold,
                f"{m7_id}:refit:{key}",
            )
            cp_val = np.asarray([cp_pred_map[pid] for pid in val_ids], dtype=float)
            pred_diff = float(np.max(np.abs(aligned_val - cp_val)))
            cp_train_ref = np.asarray(checkpoint["training_reference_scores"], dtype=float)
            refit_train_ref = np.asarray(refit["train_reference"], dtype=float)
            if len(cp_train_ref) != len(refit_train_ref):
                raise K03VerificationError(f"{m7_id} {key}: training reference length mismatch")
            train_diff = float(np.max(np.abs(refit_train_ref - cp_train_ref)))
            cp_cindex = float(clean["c_index"])
            cindex_diff = abs(float(score.c_index) - cp_cindex)
            m7_cv_fold = m7_component_fold_index[m7_id][key]
            m7_cv_cindex_diff = abs(float(score.c_index) - float(m7_cv_fold["c_index"]))
            if pred_diff > EXACT_TOLERANCE or train_diff > EXACT_TOLERANCE or cindex_diff > EXACT_TOLERANCE or m7_cv_cindex_diff > EXACT_TOLERANCE:
                raise K03VerificationError(
                    f"{m7_id} {key}: component refit mismatch pred={pred_diff} ref={train_diff} "
                    f"c={cindex_diff} m7_cv={m7_cv_cindex_diff}"
                )
            component_repro_diffs[m7_id]["prediction_max_abs_diff"] = max(
                component_repro_diffs[m7_id]["prediction_max_abs_diff"], pred_diff
            )
            component_repro_diffs[m7_id]["train_ref_max_abs_diff"] = max(
                component_repro_diffs[m7_id]["train_ref_max_abs_diff"], train_diff
            )
            component_repro_diffs[m7_id]["c_index_max_abs_diff"] = max(
                component_repro_diffs[m7_id]["c_index_max_abs_diff"],
                max(cindex_diff, m7_cv_cindex_diff),
            )
            component_repro_diffs[m7_id]["refit_folds"] += 1
            component_reproduction_rows[m7_id].append(
                {
                    "repeat_seed": seed,
                    "outer_fold": outer_fold,
                    "refit_c_index": float(score.c_index),
                    "checkpoint_c_index": cp_cindex,
                    "m7_evidence_c_index": float(m7_cv_fold["c_index"]),
                    "prediction_max_abs_diff": pred_diff,
                    "train_reference_max_abs_diff": train_diff,
                    "c_index_abs_diff": cindex_diff,
                }
            )
            if refit["model_fingerprint"] and clean.get("model_structure_hashes"):
                m7_hash = clean["model_structure_hashes"]
                if isinstance(m7_hash, list) and m7_hash and str(m7_hash[0]):
                    if str(m7_hash[0]) != refit["model_fingerprint"]:
                        raise K03VerificationError(f"{m7_id} {key}: model structure fingerprint mismatch")
            # Checkpoint scenario validation against M7 robustness evidence.
            for sid in scenarios:
                if sid not in checkpoint["scenario_results"] or sid not in checkpoint["scenario_predictions"]:
                    raise K03VerificationError(f"{m7_id} {key}: missing checkpoint scenario {sid}")
                sr = checkpoint["scenario_results"][sid]
                cp_scen_map = _scenario_prediction_map(checkpoint, sid)
                if sorted(cp_scen_map) != val_ids:
                    raise K03VerificationError(f"{m7_id} {key}/{sid}: scenario prediction IDs mismatch")
                m7_fold = m7_robustness_fold_index[m7_id][sid].get(key)
                if m7_fold is None:
                    raise K03VerificationError(f"{m7_id} {key}/{sid}: missing M7 robustness fold evidence")
                sc_diff = abs(float(sr["c_index"]) - float(m7_fold["stressed_c_index"]))
                component_clean_diff = abs(float(clean["c_index"]) - float(m7_fold["clean_c_index"]))
                checkpoint_validation["scenario_folds_validated"] += 1
                checkpoint_validation["max_component_scenario_score_diff"] = max(
                    checkpoint_validation["max_component_scenario_score_diff"], sc_diff
                )
                checkpoint_validation["max_component_clean_score_diff"] = max(
                    checkpoint_validation["max_component_clean_score_diff"], component_clean_diff
                )
                if sc_diff > EXACT_TOLERANCE or component_clean_diff > EXACT_TOLERANCE:
                    raise K03VerificationError(f"{m7_id} {key}/{sid}: scenario score differs from M7 evidence")
            component_checkpoint_outputs[component_id] = {
                "checkpoint": checkpoint,
                "clean_normalizer": TrainingReferenceECDF.fit(checkpoint["training_reference_scores"]),
                "clean_pred_map": cp_pred_map,
            }
            component_refit_outputs[component_id] = {
                "refit": refit,
                "normalizer": TrainingReferenceECDF.fit(refit["train_reference"]),
                "val_prediction": aligned_val,
            }
            component_clean_pred_maps[m7_id][key] = {
                pid: float(pred) for pid, pred in zip(val_ids, aligned_val)
            }
        weights = config["ensemble"]["weights"]
        # Fresh ensemble from independently refit components.
        fresh_norm = {
            cid: component_refit_outputs[cid]["normalizer"].transform(
                component_refit_outputs[cid]["val_prediction"]
            )
            for cid in K03_COMPONENT_ORDER
        }
        fresh_ensemble = np.mean(
            np.vstack([fresh_norm[cid] for cid in K03_COMPONENT_ORDER]), axis=0
        )
        # Checkpoint ensemble from accepted local checkpoints.
        cp_norm = {
            cid: component_checkpoint_outputs[cid]["clean_normalizer"].transform(
                [component_checkpoint_outputs[cid]["clean_pred_map"][pid] for pid in val_ids]
            )
            for cid in K03_COMPONENT_ORDER
        }
        cp_ensemble = np.mean(
            np.vstack([cp_norm[cid] for cid in K03_COMPONENT_ORDER]), axis=0
        )
        ensemble_fresh_diff = float(np.max(np.abs(fresh_ensemble - cp_ensemble)))
        if ensemble_fresh_diff > EXACT_TOLERANCE:
            raise K03VerificationError(f"Fold {key}: fresh vs checkpoint ensemble max diff {ensemble_fresh_diff}")
        score_ens, ens_pred = _score_values(
            val_ids, fresh_ensemble, dev_target_lookup, expected_fold, f"ensemble:{key}"
        )
        cp_ensemble_score, _ = _score_values(
            val_ids, cp_ensemble, dev_target_lookup, expected_fold, f"checkpoint_ensemble:{key}"
        )
        m7_ens_fold = m7_ensemble_fold_index[key]
        fold_diff = abs(float(score_ens.c_index) - float(m7_ens_fold["c_index"]))
        cp_fold_diff = abs(float(score_ens.c_index) - float(cp_ensemble_score.c_index))
        max_ensemble_fold_diff = max(max_ensemble_fold_diff, fold_diff, cp_fold_diff)
        if fold_diff > EXACT_TOLERANCE or cp_fold_diff > EXACT_TOLERANCE:
            raise K03VerificationError(
                f"Fold {key}: ensemble C-index mismatch m7={fold_diff} cp={cp_fold_diff}"
            )
        ensemble_clean_pred_maps[key] = {
            pid: float(v) for pid, v in zip(val_ids, ens_pred)
        }
        fold_results.append(
            {
                "repeat_index": int(meta["repeat_index"]),
                "repeat_seed": seed,
                "outer_fold": outer_fold,
                "split_fingerprint": str(expected_fold["fingerprint"]),
                "n_patients": int(score_ens.n),
                "events": int(score_ens.events),
                "censored": int(score_ens.censored),
                "comparable_pairs": int(score_ens.comparable_pairs),
                "c_index": float(score_ens.c_index),
                "checkpoint_ensemble_c_index": float(cp_ensemble_score.c_index),
                "m7_evidence_c_index": float(m7_ens_fold["c_index"]),
                "m7_c_index_abs_diff": fold_diff,
                "fresh_vs_checkpoint_prediction_max_abs_diff": ensemble_fresh_diff,
                "component_refit_c_indices": {
                    K03_COMPONENT_M7_IDS[cid]: float(
                        next(
                            row["refit_c_index"]
                            for row in component_reproduction_rows[
                                K03_COMPONENT_M7_IDS[cid]
                            ]
                            if row["repeat_seed"] == seed
                            and row["outer_fold"] == outer_fold
                        )
                    )
                    for cid in K03_COMPONENT_ORDER
                },
            }
        )
        # Ensemble robustness from checksum-validated component scenario predictions.
        for sid in scenarios:
            scenario_norm = {}
            component_identical = []
            for component_id in K03_COMPONENT_ORDER:
                m7_id = K03_COMPONENT_M7_IDS[component_id]
                cp = component_checkpoint_outputs[component_id]
                smap = _scenario_prediction_map(cp["checkpoint"], sid)
                if set(smap) != set(val_ids):
                    raise K03VerificationError(f"{m7_id} {key}/{sid}: scenario prediction IDs mismatch")
                scenario_norm[component_id] = cp["clean_normalizer"].transform(
                    [smap[pid] for pid in val_ids]
                )
                component_identical.append(
                    bool(cp["checkpoint"]["scenario_results"][sid].get("predictions_identical_to_clean", False))
                )
            ens_stress = np.mean(
                np.vstack([scenario_norm[cid] for cid in K03_COMPONENT_ORDER]), axis=0
            )
            score_s, ens_stress_aligned = _score_values(
                val_ids,
                ens_stress,
                dev_target_lookup,
                expected_fold,
                f"ensemble:{sid}:{key}",
            )
            m7_scen_fold = m7_ensemble_scenario_fold_index[sid][key]
            m7_stressed_value = float(m7_scen_fold["stressed_c_index"])
            scen_diff = abs(float(score_s.c_index) - m7_stressed_value)
            max_scenario_fold_diff = max(max_scenario_fold_diff, scen_diff)
            if scen_diff > EXACT_TOLERANCE:
                raise K03VerificationError(
                    f"Fold {key}/{sid}: ensemble stressed C-index differs from M7 evidence by {scen_diff}"
                )
            ensemble_scenario_rows[sid].append(
                {
                    "repeat_index": int(meta["repeat_index"]),
                    "repeat_seed": seed,
                    "outer_fold": outer_fold,
                    "clean_c_index": float(score_ens.c_index),
                    "stressed_c_index": float(score_s.c_index),
                    "delta_stressed_minus_clean": float(score_s.c_index - score_ens.c_index),
                    "comparable_pairs": int(score_s.comparable_pairs),
                    "predictions_identical_to_clean": bool(
                        np.array_equal(ens_stress_aligned, ens_pred)
                    ),
                    "component_predictions_identical_to_clean": component_identical,
                    "outcomes_unchanged": True,
                    "preprocessing_refit_on_stress": False,
                    "clean_fitted_pipeline_reused": True,
                    "invariant_required": False,
                }
            )
            ensemble_scenario_fold_records[sid].append(
                {
                    "repeat_seed": seed,
                    "outer_fold": outer_fold,
                    "c_index": float(score_s.c_index),
                    "clean_c_index": float(score_ens.c_index),
                    "delta_stressed_minus_clean": float(score_s.c_index - score_ens.c_index),
                    "m7_evidence_c_index": m7_stressed_value,
                    "abs_diff": scen_diff,
                }
            )
    # Explicit final verification statuses.
    ensemble_repeats = _convert_results_to_repeats(fold_results)
    ensemble_summary = _aggregate_primary_from_repeats(ensemble_repeats)
    clean_primary = float(ensemble_summary["primary_mean_outer_fold_c_index"])
    fixed_k02_primary = float(
        m7_cv["model_summaries"]["REF_K02_AFT_ECOG_CLEAN"]["summary"]["primary_mean_outer_fold_c_index"]
    )
    delta_vs_k02 = clean_primary - fixed_k02_primary
    if abs(clean_primary - float(expected["clean_primary_exact"])) > ROUNDED_REFERENCE_TOLERANCE:
        raise K03VerificationError("Reproduced ensemble clean primary differs from accepted M7 value")
    if abs(delta_vs_k02 - float(expected["delta_versus_fixed_k02_exact"])) > ROUNDED_REFERENCE_TOLERANCE:
        raise K03VerificationError("Reproduced ensemble delta vs fixed K02 differs from accepted M7 value")
    # Scenario aggregates and worst/mean comparison.
    scenario_aggregates = {
        sid: _aggregate_scenario_rows(ensemble_scenario_rows[sid], sid)
        for sid in scenarios
    }
    worst_sid = min(
        scenarios,
        key=lambda sid: (scenario_aggregates[sid]["stressed_primary_c_index"], sid),
    )
    worst_primary = float(scenario_aggregates[worst_sid]["stressed_primary_c_index"])
    mean_stressed = float(
        np.mean([scenario_aggregates[sid]["stressed_primary_c_index"] for sid in scenarios])
    )
    mean_stressed_delta = float(
        np.mean([scenario_aggregates[sid]["paired_delta_stressed_minus_clean"] for sid in scenarios])
    )
    if abs(worst_primary - float(expected["worst_stressed_exact"])) > ROUNDED_REFERENCE_TOLERANCE:
        raise K03VerificationError("Reproduced ensemble worst stress differs from accepted M7 value")
    if abs(mean_stressed - float(expected["mean_stressed_exact"])) > ROUNDED_REFERENCE_TOLERANCE:
        raise K03VerificationError("Reproduced ensemble mean stress differs from accepted M7 value")
    if worst_sid != str(expected["worst_stress_scenario"]):
        raise K03VerificationError("Reproduced ensemble worst stress scenario differs from accepted M7 value")
    # Paired bootstrap vs fixed K02 using frozen protocol.
    labeled = bundle.labeled.set_index("USUBJID").loc[dev_ids]
    strata_by_id = {pid: str(row.cell) for pid, row in labeled.iterrows()}
    fold_specs = []
    for key in sorted(fold_meta):
        meta = fold_meta[key]
        val_ids = meta["val_ids"]
        preds_by_model = {
            "ENS_K02_XGBCOX_RANK": [ensemble_clean_pred_maps[key][pid] for pid in val_ids],
            "REF_K02_AFT_ECOG_CLEAN": [
                component_clean_pred_maps["REF_K02_AFT_ECOG_CLEAN"][key][pid] for pid in val_ids
            ],
        }
        fold_specs.append(
            {
                "repeat_index": int(meta["repeat_index"]),
                "repeat_seed": int(meta["repeat_seed"]),
                "outer_fold": int(meta["outer_fold"]),
                "validation_ids": val_ids,
                "event": np.asarray([dev_target_lookup[pid][0] for pid in val_ids], dtype=int),
                "time": np.asarray([dev_target_lookup[pid][1] for pid in val_ids], dtype=float),
                "predictions_by_model": preds_by_model,
            }
        )
    bootstrap = paired_patient_bootstrap(
        development_ids=dev_ids,
        event=np.asarray([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int),
        time=np.asarray([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float),
        strata=[strata_by_id[pid] for pid in dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model={
            "ENS_K02_XGBCOX_RANK": clean_primary,
            "REF_K02_AFT_ECOG_CLEAN": fixed_k02_primary,
        },
        comparisons=[("ENS_K02_XGBCOX_RANK", "REF_K02_AFT_ECOG_CLEAN")],
        n_resamples=int(expected["pairwise_bootstrap_vs_fixed_k02"]["bootstrap_replicates"]),
        seed=int(expected["pairwise_bootstrap_vs_fixed_k02"]["seed"]),
    )
    comp_boot = bootstrap["comparisons"][0]
    accepted_boot = next(
        c["bootstrap"]
        for c in m7_ensemble["paired_comparisons"]
        if c["candidate"] == ensemble_id and c["champion"] == "REF_K02_AFT_ECOG_CLEAN"
    )
    boot_compare_keys = (
        "observed_primary_delta",
        "bootstrap_delta_ci_95_low",
        "bootstrap_delta_ci_95_high",
        "bootstrap_delta_mean",
        "bootstrap_probability_delta_gt_zero",
    )
    boot_diffs = {
        key: {
            "reproduced": float(comp_boot[key]),
            "accepted_m7": float(accepted_boot[key]),
            "abs_diff": abs(float(comp_boot[key]) - float(accepted_boot[key])),
        }
        for key in boot_compare_keys
    }
    if any(v["abs_diff"] > ROUNDED_REFERENCE_TOLERANCE for v in boot_diffs.values()):
        raise K03VerificationError(
            "Paired bootstrap vs fixed K02 does not reproduce accepted M7 protocol values: "
            + json.dumps(boot_diffs, sort_keys=True)
        )
    # Production fit and local dry run for production summaries.
    prod_t0 = time.perf_counter()
    production_result = run_k03_calibration(
        data_root=data_root,
        k03_config=config,
        validation_config_raw_text=Path(m3_config_path).read_text(encoding="utf-8"),
        inference_root=data_root,
        inference_split="test",
        output_path=None,
    )
    production_summary = aggregate_run_summary(production_result)
    production_runtime = time.perf_counter() - prod_t0
    # M7 robustness component validation summary + ensemble scenario summaries.
    component_robustness_validation = {
        cid: {
            "scenario_folds_validated": len(scenarios) * len(fold_meta),
            "max_abs_fold_score_diff_vs_m7": checkpoint_validation["max_component_scenario_score_diff"],
            "component_clean_score_max_abs_diff_vs_m7": checkpoint_validation["max_component_clean_score_diff"],
            "all_13_scenarios_checked": True,
            "all_folds_checked": True,
        }
        for cid in K03_COMPONENT_M7_IDS.values()
    }
    fixed_payload = {
        "schema_version": "k03-fixed-config-cv-v1",
        "date": REPORT_DATE,
        "verification_version": K03_VERIFICATION_VERSION,
        "starting_checkpoint": config["starting_checkpoint"],
        "candidate_id": K03_CANDIDATE_ID,
        "ensemble_id": ensemble_id,
        "k03_config_sha256": config_sha,
        "m7_config_sha256": m7_config_sha,
        "m7_experiment_fingerprint": m7_fp,
        "component_config_verification": component_verification,
        "accepted_m7_reference": {
            "source_evidence_paths": {
                "cv_results": config["m7_reference"]["cv_results_path"],
                "ensemble_pilot": config["m7_reference"]["ensemble_pilot_path"],
                "robustness_results": config["m7_reference"]["robustness_results_path"],
                "paired_comparisons": config["m7_reference"]["paired_comparisons_path"],
            },
            "expected_results": dict(expected),
            "evidence_consistency_checks": checks,
        },
        "reproduced_ensemble": {
            "clean_primary_c_index": clean_primary,
            "fixed_k02_clean_primary_c_index": fixed_k02_primary,
            "delta_versus_fixed_k02": float(delta_vs_k02),
            "pair_count_weighted_sensitivity": float(
                ensemble_summary["pair_count_weighted_within_fold_c_index"]
            ),
            "fold_sd_ddof1": float(ensemble_summary["fold_sd_ddof1"]),
            "fold_min_c_index": float(ensemble_summary["fold_min_c_index"]),
            "fold_max_c_index": float(ensemble_summary["fold_max_c_index"]),
            "repeat_means": ensemble_summary["repeat_means"],
            "fold_count": len(fold_results),
            "all_15_outer_folds_complete": len(fold_results) == 15,
            "fold_results": fold_results,
            "component_refit_reproduction": {
                cid: {
                    **vals,
                    "tolerance": EXACT_TOLERANCE,
                    "passed": bool(
                        vals["prediction_max_abs_diff"] <= EXACT_TOLERANCE
                        and vals["train_ref_max_abs_diff"] <= EXACT_TOLERANCE
                        and vals["c_index_max_abs_diff"] <= EXACT_TOLERANCE
                    ),
                    "fold_details": component_reproduction_rows[cid],
                }
                for cid, vals in component_repro_diffs.items()
            },
            "checkpoint_and_evidence_diff": {
                "max_ensemble_fold_c_index_diff": float(max_ensemble_fold_diff),
                "max_ensemble_scenario_fold_c_index_diff": float(max_scenario_fold_diff),
                "tolerance": EXACT_TOLERANCE,
            },
            "numerical_tolerances": {
                "component_prediction_refit_vs_checkpoint": EXACT_TOLERANCE,
                "component_training_reference_refit_vs_checkpoint": EXACT_TOLERANCE,
                "component_fold_c_index_vs_checkpoint_and_m7_evidence": EXACT_TOLERANCE,
                "ensemble_fold_c_index_vs_m7_evidence": EXACT_TOLERANCE,
                "ensemble_scenario_fold_c_index_vs_m7_evidence": EXACT_TOLERANCE,
                "rounded_reference_values_vs_exact_evidence": ROUNDED_REFERENCE_TOLERANCE,
                "bootstrap_reproduction_vs_m7_evidence": ROUNDED_REFERENCE_TOLERANCE,
            },
        },
        "paired_bootstrap_vs_fixed_k02": {
            "bootstrap_replicates": bootstrap["bootstrap_replicates"],
            "valid_replicates": bootstrap["valid_replicates"],
            "skipped_degenerate_replicates": bootstrap["skipped_degenerate_replicates"],
            "seed": bootstrap["seed"],
            "common_weights_across_models_and_repeats": bootstrap["common_weights_across_models_and_repeats"],
            "fixed_oof_resampling_not_refitting_or_selection": bootstrap["fixed_oof_resampling_not_refitting_or_selection"],
            "comparison": comp_boot,
            "accepted_m7_bootstrap": accepted_boot,
            "reproduction_diffs": boot_diffs,
            "status": "PASS",
            "limitations": bootstrap["limitations"],
        },
        "production_fit": {
            "runtime_seconds": float(production_runtime),
            "summary": production_summary,
        },
        "status": "PASS",
        "execution": {
            "wall_seconds": float(time.perf_counter() - t0),
            "local_checkpoint_root": m7_root.as_posix(),
        },
    }
    # Robustness payload.
    ensemble_robustness = {
        "clean_primary_c_index": clean_primary,
        "scenarios": scenario_aggregates,
        "worst_stress_scenario": worst_sid,
        "worst_stress_primary": worst_primary,
        "worst_stress_delta": float(
            scenario_aggregates[worst_sid]["paired_delta_stressed_minus_clean"]
        ),
        "mean_stressed_primary": mean_stressed,
        "mean_stressed_delta": mean_stressed_delta,
        "scenario_fold_records": ensemble_scenario_fold_records,
    }
    robustness_payload = {
        "schema_version": "k03-robustness-results-v1",
        "date": REPORT_DATE,
        "verification_version": K03_VERIFICATION_VERSION,
        "starting_checkpoint": config["starting_checkpoint"],
        "candidate_id": K03_CANDIDATE_ID,
        "ensemble_id": ensemble_id,
        "k03_config_sha256": config_sha,
        "m7_config_sha256": m7_config_sha,
        "m7_experiment_fingerprint": m7_fp,
        "scenarios_evaluated": scenarios,
        "scope": {
            "development_patients_only": True,
            "confirmation_partition_accessed": False,
            "clean_component_pipelines_and_frozen_normalizers_reused_unchanged": True,
            "outcomes_unchanged_in_all_scenarios": True,
            "preprocessing_refit_on_stressed_validation": False,
            "stress_results_are_registry_robustness_proxies_not_trial_performance": True,
            "component_scenario_predictions_loaded_from_checksum_validated_m7_local_checkpoints": True,
        },
        "ensemble_robustness": ensemble_robustness,
        "component_robustness_checkpoint_validation": component_robustness_validation,
        "accepted_m7_reference": {
            "clean_primary_c_index": float(expected["clean_primary_exact"]),
            "worst_stressed_c_index": float(expected["worst_stressed_exact"]),
            "worst_stress_scenario": str(expected["worst_stress_scenario"]),
            "mean_stressed_c_index": float(expected["mean_stressed_exact"]),
        },
        "reproduced_vs_accepted": {
            "clean_primary_abs_diff": abs(clean_primary - float(expected["clean_primary_exact"])),
            "worst_stressed_abs_diff": abs(worst_primary - float(expected["worst_stressed_exact"])),
            "mean_stressed_abs_diff": abs(mean_stressed - float(expected["mean_stressed_exact"])),
            "worst_scenario_equal": worst_sid == str(expected["worst_stress_scenario"]),
            "max_fold_scenario_abs_diff": float(max_scenario_fold_diff),
        },
        "status": "PASS",
        "execution": {
            "wall_seconds": float(time.perf_counter() - t0),
            "local_checkpoint_root": m7_root.as_posix(),
        },
    }
    return {
        "fixed_config_cv": fixed_payload,
        "robustness_results": robustness_payload,
        "production_result": production_result,
        "production_summary": production_summary,
    }

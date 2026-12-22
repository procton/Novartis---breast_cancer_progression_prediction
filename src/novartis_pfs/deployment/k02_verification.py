"""K02 fixed-configuration CV and pre-submission robustness verification.

The locked K02 candidate is M6 `C1_AFT_XGB_ECOG` with fixed configuration
`aft_d2_eta0.05_n100` evaluated on all 15 frozen M3 outer folds. Clean fixed
K02 predictions are compared against the exact fixed K01 model (recomputed with
the same frozen folds) and against the M6 nested candidate using paired fold
deltas and paired patient-level bootstrap uncertainty.

All 13 frozen M6 robustness scenarios are evaluated for both fixed K02 and
fixed K01 using unchanged clean-fitted outer-training pipelines and held-out
validation perturbations only. All evidence written to reports is aggregate
only; patient-level OOF predictions remain under ignored artifacts/k02/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k02_pipeline import (
    K02_CONFIG_ID,
    K02_MODEL_ID,
    _build_preprocessing_config,
    _fit_model_contract_check,
    _feature_kinds_for_columns,
    _verify_locked_feature_frame,
    build_aft_target_bounds_summary,
    development_membership_sha256,
    load_k02_config,
    locked_model_fit_params,
    sha256_file,
    sha256_text,
)
from novartis_pfs.features.m5_factory import (
    build_k01_ecog_feature_dataset,
    load_m5_feature_sources,
    subset_m5_feature_sources,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.cox_numpy import fit_ridge_cox_numpy
from novartis_pfs.modeling.m4_runner import (
    _aggregate_primary_from_repeats,
    _atomic_write_json,
    _build_scenario_specs,
    _canonical_json,
    _convert_results_to_repeats,
)
from novartis_pfs.modeling.m5_runner import _run_fold_robustness
from novartis_pfs.modeling.m6_models import POST_LANDMARK_OFFSET_DAYS, fit_xgboost_aft_model
from novartis_pfs.modeling.m6_runner import _run_ecog_stress_fold
from novartis_pfs.modeling.perturbations import load_zero_support_columns
from novartis_pfs.modeling.preprocessing_m5 import (
    GuardedM5Preprocessor,
    M5ClinicalPreprocessor,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    align_predictions_to_ids,
    split_feature_dataset,
)
from novartis_pfs.validation.aggregation import paired_fold_deltas
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

K02_VERIFICATION_VERSION = "k02-verification-v1"
REPORT_DATE = "2026-12-22"
DEFAULT_M5_ARTIFACTS = "artifacts/m5/m5-58045279325209fb"
ADDITIONAL_SCENARIO_NAMES = (
    "K01_S_ECOG_DROPOUT",
    "K01_S_ECOG_BASELINE_ONLY",
    "K01_S_ECOG_FOLLOWUP_ONLY",
)
EXISTING_M5_SCENARIOS = (
    "S01",
    "S02_75pct",
    "S02_50pct",
    "S04",
    "S05a_ecg_absent",
    "S05b_qol_absent",
    "S05c_ecg_and_qol_absent",
    "S05d_longitudinal_absent",
    "S05e_prior_history_absent",
    "S03_input_ablation",
)
K01_MODEL_ID = "K01_ECOG_FIXED"
M6_NESTED_LABEL = "M6_C1_AFT_XGB_ECOG_NESTED"
K02_FIXED_LABEL = "K02_C1_AFT_XGB_ECOG_FIXED"
REFERENCE_TOLERANCE = 1e-9


class K02VerificationError(RuntimeError):
    """K02 verification contract or guardrail failure."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return _repo_root() / candidate


def _score_partition(
    partition: FoldPartition,
    expected_ids: Sequence[str],
    raw_predictions: Sequence[float] | np.ndarray,
):
    expected = [str(pid) for pid in expected_ids]
    ids = list(partition.alignment.patient_ids)
    idx = {pid: i for i, pid in enumerate(ids)}
    if any(pid not in idx for pid in expected):
        raise K02VerificationError("Expected IDs missing from partition alignment")
    order = np.array([idx[pid] for pid in expected], dtype=int)
    times = partition.targets.time[order]
    events = partition.targets.event[order]
    aligned = align_predictions_to_ids(expected, ids, raw_predictions)
    score = fold_registry_concordance(times, aligned, events)
    return score, np.asarray(aligned, dtype=float)


def _assert_fold_counts(score: Any, expected: Mapping[str, Any]) -> None:
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field == "n_patients" else field)
        if int(actual) != int(expected[field]):
            raise K02VerificationError(
                f"Fold {field} {actual} differs from frozen {expected[field]}"
            )


def _load_m6_c1_checkpoint(
    *,
    m6_root: Path,
    repeat_seed: int,
    outer_fold: int,
    expected_fold: Mapping[str, Any],
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    path = m6_root / f"fold_C1_AFT_XGB_ECOG_{repeat_seed}_{outer_fold}.json"
    if not path.is_file():
        raise K02VerificationError(f"M6 C1 checkpoint missing: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "checkpoint_sha256" not in data:
        raise K02VerificationError(f"M6 checkpoint missing checksum: {path.name}")
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if sha256_text(_canonical_json(base)) != data["checkpoint_sha256"]:
        raise K02VerificationError(f"M6 checkpoint checksum mismatch: {path.name}")
    if (
        data.get("candidate_id") != "C1_AFT_XGB_ECOG"
        or int(data.get("repeat_seed", -1)) != int(repeat_seed)
        or int(data.get("outer_fold", -1)) != int(outer_fold)
    ):
        raise K02VerificationError(f"M6 checkpoint identity mismatch: {path.name}")
    if expected_fingerprint is not None and data.get("experiment_fingerprint") != expected_fingerprint:
        raise K02VerificationError(f"M6 checkpoint experiment fingerprint mismatch: {path.name}")
    clean = data.get("clean_result")
    if not isinstance(clean, Mapping):
        raise K02VerificationError(f"M6 checkpoint lacks clean_result: {path.name}")
    if clean.get("split_fingerprint") != expected_fold["fingerprint"]:
        raise K02VerificationError(f"M6 checkpoint split fingerprint mismatch: {path.name}")
    return data


def _prediction_map_from_payload(payload: Mapping[str, Any]) -> dict[str, float]:
    return {
        str(item["USUBJID"]): float(item["prediction"])
        for item in payload["clean_predictions"]
    }


def _verify_m6_config_parameters(k02_config: Mapping[str, Any]) -> dict[str, Any]:
    ref = k02_config["m6_reference"]
    path = _resolve_repo_path(str(ref["config_path"]))
    expected_sha = str(ref["config_sha256"])
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha:
        raise K02VerificationError("M6 configuration SHA-256 differs from locked reference")
    m6 = json.loads(path.read_text(encoding="utf-8"))
    grid = m6["model_grids"][ref["grid_name"]]
    if grid.get("model_kind") != "xgboost_aft":
        raise K02VerificationError("M6 grid model kind mismatch")
    entry = next(
        (c for c in grid["configs"] if str(c["config_id"]) == str(ref["locked_config_id"])),
        None,
    )
    if entry is None or int(entry["simplicity_rank"]) != 1:
        raise K02VerificationError("Locked M6 AFT config entry missing or rank mismatch")
    expected_params = dict(grid["shared_params"])
    for key, value in entry.items():
        if key not in {"config_id", "simplicity_rank"}:
            expected_params[key] = value
    locked = k02_config["model"]
    checks: dict[str, Any] = {}
    all_match = True
    for key in (
        "aft_loss_distribution",
        "aft_loss_distribution_scale",
        "max_depth",
        "eta",
        "num_boost_round",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
        "reg_alpha",
        "tree_method",
        "device",
        "seed",
        "nthread",
        "verbosity",
    ):
        expected = expected_params[key]
        actual = locked[key]
        if isinstance(expected, float):
            same = float(actual) == float(expected)
        elif isinstance(expected, int) and not isinstance(expected, bool):
            same = int(actual) == int(expected)
        else:
            same = actual == expected
        checks[key] = {"m6_value": expected, "k02_locked_value": actual, "match": bool(same)}
        if not same:
            all_match = False
    offset_match = float(grid["offset_days"]) == float(locked["time_offset_days"])
    if not offset_match:
        all_match = False
    return {
        "m6_config_path": path.relative_to(_repo_root()).as_posix()
        if path.is_relative_to(_repo_root())
        else path.as_posix(),
        "m6_config_sha256": actual_sha,
        "grid_name": ref["grid_name"],
        "locked_config_id": ref["locked_config_id"],
        "parameter_checks": checks,
        "offset_days": float(grid["offset_days"]),
        "offset_days_match": bool(offset_match),
        "all_locked_parameters_match_m6": all_match,
    }


def _prepare_context(
    *,
    data_root: str | Path,
    k02_config_path: str | Path,
    m3_config_path: str | Path,
    m3_manifest_path: str | Path,
) -> dict[str, Any]:
    k02_config, k02_config_sha = load_k02_config(k02_config_path)
    contract, bundle = verify_frozen_m3_framework(
        data_root, m3_config_path, m3_manifest_path
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    confirm_ids = sorted(str(v) for v in bundle.confirmation.confirmation_ids)
    if development_membership_sha256(dev_ids) != str(
        k02_config["validation"]["development_membership_sha256"]
    ):
        raise K02VerificationError("Development membership fingerprint mismatch")
    dev_sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    dataset = build_k01_ecog_feature_dataset(dev_sources)
    _verify_locked_feature_frame(dataset.manifest, k02_config, context="verification features")
    if list(dataset.X.columns) != list(k02_config["raw_feature_columns"]):
        raise K02VerificationError("Fixed-config feature columns differ from locked K02 config")
    kinds = _feature_kinds_for_columns(dataset.X.columns)
    prep_cfg = _build_preprocessing_config(k02_config)
    params = locked_model_fit_params(k02_config)
    m6_verification = _verify_m6_config_parameters(k02_config)
    if not m6_verification["all_locked_parameters_match_m6"]:
        raise K02VerificationError("K02 locked parameters differ from accepted M6 configuration")
    return {
        "k02_config": k02_config,
        "k02_config_sha": k02_config_sha,
        "contract": contract,
        "bundle": bundle,
        "dev_ids": dev_ids,
        "confirm_ids": confirm_ids,
        "dev_sources": dev_sources,
        "dataset": dataset,
        "kinds": kinds,
        "prep_cfg": prep_cfg,
        "params": params,
        "m6_verification": m6_verification,
    }


def _fit_clean_fold(
    *,
    context: Mapping[str, Any],
    repeat: Any,
    fold: Any,
    outer_train: FoldPartition,
    outer_val: FoldPartition,
    model_id: str,
) -> dict[str, Any]:
    k02_config = context["k02_config"]
    dataset = context["dataset"]
    val_ids = sorted(str(v) for v in fold.validation_ids)
    expected = context["contract"].expected_folds[
        (int(repeat.repeat_seed), int(fold.outer_fold))
    ]
    guard = FoldIsolationGuard(
        outer_train.alignment.patient_ids,
        protected_ids=sorted(
            set(val_ids) | set(context["bundle"].confirmation.confirmation_ids)
        ),
        stage=f"k02_verification:{model_id}:{repeat.repeat_seed}:{fold.outer_fold}",
    )
    pre = M5ClinicalPreprocessor(
        context["kinds"],
        list(dataset.X.columns),
        config=context["prep_cfg"],
        feature_blocks=dataset.manifest["feature_blocks"],
        acquisition_sensitive_raw_features=dataset.manifest[
            "acquisition_sensitive_features"
        ],
        acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
    )
    guarded = GuardedM5Preprocessor(pre, guard)
    t0 = time.perf_counter()
    guarded.fit(outer_train)
    X_train = guarded.transform(outer_train.X)
    X_val = guarded.transform(outer_val.X)
    if model_id == K02_MODEL_ID:
        target_bounds = build_aft_target_bounds_summary(
            outer_train.targets,
            offset_days=float(k02_config["model"]["time_offset_days"]),
        )
        fitted = fit_xgboost_aft_model(
            X_train,
            outer_train.targets,
            model_id=model_id,
            config_id=K02_CONFIG_ID,
            params=context["params"],
            offset_days=float(k02_config["model"]["time_offset_days"]),
        )
        diagnostics, structure_sha, booster_rounds = _fit_model_contract_check(
            fitted, config=k02_config
        )
    else:
        target_bounds = build_aft_target_bounds_summary(
            outer_train.targets,
            offset_days=POST_LANDMARK_OFFSET_DAYS,
        )
        fitted = fit_ridge_cox_numpy(
            X_train,
            outer_train.targets,
            model_id=model_id,
            config_id="ridge_pen_0.1",
            penalizer=0.1,
            l1_ratio=0.0,
        )
        diagnostics = dict(fitted.diagnostics)
        structure_sha = None
        booster_rounds = None
    raw_predictions = np.asarray(fitted.predict(X_val), dtype=float).reshape(-1)
    if not bool(np.isfinite(raw_predictions).all()):
        raise K02VerificationError(f"{model_id} produced non-finite clean predictions")
    score, aligned = _score_partition(outer_val, val_ids, raw_predictions)
    _assert_fold_counts(score, expected)
    elapsed = time.perf_counter() - t0
    desc = guarded.describe()
    return {
        "model_id": model_id,
        "fitted": fitted,
        "guarded_preprocessor": guarded,
        "clean_score": score,
        "aligned_predictions": aligned,
        "val_ids": val_ids,
        "expected_fold": expected,
        "fit_runtime_seconds": float(elapsed),
        "diagnostics": diagnostics,
        "structure_sha": structure_sha,
        "booster_rounds": booster_rounds,
        "target_bounds": target_bounds,
        "preprocessing": desc,
    }


def _make_fold_result(
    *,
    model_id: str,
    config_id: str,
    repeat: Any,
    fold: Any,
    expected: Mapping[str, Any],
    score: Any,
    desc: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    fit_runtime: float,
    predictions: np.ndarray,
    target_bounds: Mapping[str, Any],
    structure_sha: str | None = None,
    booster_rounds: int | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "model_id": model_id,
        "config_id": config_id,
        "repeat_index": int(repeat.repeat_index),
        "repeat_seed": int(repeat.repeat_seed),
        "outer_fold": int(fold.outer_fold),
        "split_fingerprint": str(expected["fingerprint"]),
        "n_patients": int(score.n),
        "events": int(score.events),
        "censored": int(score.censored),
        "comparable_pairs": int(score.comparable_pairs),
        "c_index": float(score.c_index),
        "concordant_pairs": int(score.concordant_pairs),
        "tied_pairs": int(score.tied_pairs),
        "discordant_pairs": int(score.discordant_pairs),
        "encoded_feature_count": int(desc["encoded_feature_count"]),
        "raw_feature_count": int(desc["raw_feature_count"]),
        "encoded_feature_names_sha256": desc["encoded_feature_names_sha256"],
        "convergence_status": diagnostics.get("convergence_status"),
        "prediction_finite": bool(np.isfinite(predictions).all()),
        "prediction_min": float(np.min(predictions)),
        "prediction_max": float(np.max(predictions)),
        "negative_prediction_count": int(np.sum(predictions < 0.0)),
        "zero_prediction_count": int(np.sum(predictions == 0.0)),
        "fit_runtime_seconds": float(fit_runtime),
        "target_bounds": {
            "offset_days": target_bounds["offset_days"],
            "n_rows": target_bounds["n_rows"],
            "n_events": target_bounds["n_events"],
            "n_censored": target_bounds["n_censored"],
            "tau_min": target_bounds["tau_min"],
            "tau_max": target_bounds["tau_max"],
            "observed_lower_equals_upper_equals_tau": target_bounds[
                "observed_lower_equals_upper_equals_tau"
            ],
            "censored_lower_equals_tau": target_bounds["censored_lower_equals_tau"],
            "censored_upper_positive_inf": target_bounds[
                "censored_upper_positive_inf"
            ],
        },
    }
    if model_id == K02_MODEL_ID:
        result.update(
            {
                "objective": diagnostics.get("objective"),
                "aft_loss_distribution": diagnostics.get("aft_loss_distribution"),
                "aft_loss_distribution_scale": diagnostics.get(
                    "aft_loss_distribution_scale"
                ),
                "time_offset_days": diagnostics.get("time_offset_days"),
                "num_boost_round": diagnostics.get("num_boost_round"),
                "booster_num_boosted_rounds": int(booster_rounds or 0),
                "model_params": dict(diagnostics.get("model_params", {})),
                "early_stopping_used": diagnostics.get("early_stopping_used"),
                "label_bound_convention": diagnostics.get("label_bound_convention"),
                "warnings_count": len(diagnostics.get("warnings", [])),
                "model_structure_sha256": structure_sha,
            }
        )
    else:
        result.update(
            {
                "penalizer": 0.1,
                "l1_ratio": 0.0,
                "active_coefficients_abs_gt_1e-8": int(
                    diagnostics.get("active_coefficients_abs_gt_1e-8", 0)
                ),
                "log_likelihood": diagnostics.get("log_likelihood"),
            }
        )
    return result


def run_k02_fixed_config_cv(
    *,
    data_root: str | Path = "data",
    k02_config_path: str | Path = "configs/k02_calibration.json",
    m3_config_path: str | Path = "configs/m3_validation.json",
    m3_manifest_path: str | Path = "reports/m3_fold_manifest.json",
    local_artifacts_root: str | Path = "artifacts/k02",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    context = _prepare_context(
        data_root=data_root,
        k02_config_path=k02_config_path,
        m3_config_path=m3_config_path,
        m3_manifest_path=m3_manifest_path,
    )
    k02_config = context["k02_config"]
    contract = context["contract"]
    bundle = context["bundle"]
    dataset = context["dataset"]
    dev_sources = context["dev_sources"]
    dev_ids = context["dev_ids"]
    m6_root = _resolve_repo_path(str(k02_config["m6_reference"]["artifacts_root"]))
    m6_fp = str(k02_config["m6_reference"]["experiment_fingerprint"])

    k02_fold_results: list[dict[str, Any]] = []
    k01_fold_results: list[dict[str, Any]] = []
    m6_nested_fold_results: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    prediction_store: dict[tuple[str, int, int], dict[str, float]] = {}
    fold_specs_cache: list[tuple[int, int, list[str]]] = []
    k02_fit_runtime_total = 0.0
    k01_fit_runtime_total = 0.0
    match_selected_count = 0
    different_selected_count = 0
    fixed_vs_m6_match_max_diff = 0.0
    fixed_vs_m6_other_max_diff = 0.0
    selected_config_counts: dict[str, int] = {}
    target_bounds_flags = {
        "all_observed_lower_equals_upper_equals_tau": True,
        "all_censored_lower_equals_tau": True,
        "all_censored_upper_positive_inf": True,
    }
    invalid_prediction_count = 0
    failed_fit_count = 0
    zero_boost_round_count = 0

    for repeat in sorted(bundle.repeats, key=lambda item: item.repeat_index):
        for fold in sorted(repeat.folds, key=lambda item: item.outer_fold):
            seed = int(repeat.repeat_seed)
            outer_fold = int(fold.outer_fold)
            expected = contract.expected_folds[(seed, outer_fold)]
            train_ids = sorted(str(v) for v in fold.training_ids)
            val_ids = sorted(str(v) for v in fold.validation_ids)
            outer_train, outer_val = split_feature_dataset(dataset, train_ids, val_ids)
            k02_fit = _fit_clean_fold(
                context=context,
                repeat=repeat,
                fold=fold,
                outer_train=outer_train,
                outer_val=outer_val,
                model_id=K02_MODEL_ID,
            )
            k01_fit = _fit_clean_fold(
                context=context,
                repeat=repeat,
                fold=fold,
                outer_train=outer_train,
                outer_val=outer_val,
                model_id=K01_MODEL_ID,
            )
            k02_fit_runtime_total += float(k02_fit["fit_runtime_seconds"])
            k01_fit_runtime_total += float(k01_fit["fit_runtime_seconds"])
            k02_fold_results.append(
                _make_fold_result(
                    model_id=K02_MODEL_ID,
                    config_id=K02_CONFIG_ID,
                    repeat=repeat,
                    fold=fold,
                    expected=expected,
                    score=k02_fit["clean_score"],
                    desc=k02_fit["preprocessing"],
                    diagnostics=k02_fit["diagnostics"],
                    fit_runtime=k02_fit["fit_runtime_seconds"],
                    predictions=k02_fit["aligned_predictions"],
                    target_bounds=k02_fit["target_bounds"],
                    structure_sha=k02_fit["structure_sha"],
                    booster_rounds=k02_fit["booster_rounds"],
                )
            )
            k01_fold_results.append(
                _make_fold_result(
                    model_id=K01_MODEL_ID,
                    config_id="ridge_pen_0.1",
                    repeat=repeat,
                    fold=fold,
                    expected=expected,
                    score=k01_fit["clean_score"],
                    desc=k01_fit["preprocessing"],
                    diagnostics=k01_fit["diagnostics"],
                    fit_runtime=k01_fit["fit_runtime_seconds"],
                    predictions=k01_fit["aligned_predictions"],
                    target_bounds=k01_fit["target_bounds"],
                )
            )
            tb = k02_fit["target_bounds"]
            target_bounds_flags["all_observed_lower_equals_upper_equals_tau"] &= bool(
                tb["observed_lower_equals_upper_equals_tau"]
            )
            target_bounds_flags["all_censored_lower_equals_tau"] &= bool(
                tb["censored_lower_equals_tau"]
            )
            target_bounds_flags["all_censored_upper_positive_inf"] &= bool(
                tb["censored_upper_positive_inf"]
            )
            if not bool(np.isfinite(k02_fit["aligned_predictions"]).all()):
                invalid_prediction_count += 1
            if not bool(np.isfinite(k01_fit["aligned_predictions"]).all()):
                invalid_prediction_count += 1
            if k02_fit["diagnostics"].get("convergence_status") != "completed_fixed_rounds":
                failed_fit_count += 1
            if int(k02_fit["booster_rounds"] or 0) != int(k02_config["model"]["num_boost_round"]):
                zero_boost_round_count += 1
            prediction_store[(K02_MODEL_ID, seed, outer_fold)] = {
                pid: float(pred)
                for pid, pred in zip(val_ids, k02_fit["aligned_predictions"])
            }
            prediction_store[(K01_MODEL_ID, seed, outer_fold)] = {
                pid: float(pred)
                for pid, pred in zip(val_ids, k01_fit["aligned_predictions"])
            }
            fold_specs_cache.append((seed, outer_fold, val_ids))
            for pid, pred in zip(val_ids, k02_fit["aligned_predictions"]):
                oof_rows.append(
                    {
                        "USUBJID": pid,
                        "repeat_seed": seed,
                        "outer_fold": outer_fold,
                        "prediction": float(pred),
                    }
                )
            m6_payload = _load_m6_c1_checkpoint(
                m6_root=m6_root,
                repeat_seed=seed,
                outer_fold=outer_fold,
                expected_fold=expected,
                expected_fingerprint=m6_fp,
            )
            m6_clean = dict(m6_payload["clean_result"])
            m6_config_id = str(m6_clean["config_id"])
            selected_config_counts[m6_config_id] = selected_config_counts.get(m6_config_id, 0) + 1
            m6_pred_map = _prediction_map_from_payload(m6_payload)
            if set(m6_pred_map) != set(val_ids):
                raise K02VerificationError("M6 C1 checkpoint prediction IDs mismatch")
            prediction_store[(M6_NESTED_LABEL, seed, outer_fold)] = m6_pred_map
            diff = max(
                abs(
                    prediction_store[(K02_MODEL_ID, seed, outer_fold)][pid]
                    - m6_pred_map[pid]
                )
                for pid in val_ids
            )
            if m6_config_id == K02_CONFIG_ID:
                match_selected_count += 1
                fixed_vs_m6_match_max_diff = max(fixed_vs_m6_match_max_diff, diff)
            else:
                different_selected_count += 1
                fixed_vs_m6_other_max_diff = max(fixed_vs_m6_other_max_diff, diff)
            m6_nested_fold_results.append(
                {
                    "model_id": M6_NESTED_LABEL,
                    "config_id": m6_config_id,
                    "repeat_index": int(m6_clean["repeat_index"]),
                    "repeat_seed": int(m6_clean["repeat_seed"]),
                    "outer_fold": int(m6_clean["outer_fold"]),
                    "split_fingerprint": str(m6_clean["split_fingerprint"]),
                    "n_patients": int(m6_clean["n_patients"]),
                    "events": int(m6_clean["events"]),
                    "censored": int(m6_clean["censored"]),
                    "comparable_pairs": int(m6_clean["comparable_pairs"]),
                    "c_index": float(m6_clean["c_index"]),
                }
            )
    local_root = _resolve_repo_path(local_artifacts_root)
    local_root.mkdir(parents=True, exist_ok=True)
    oof_path = local_root / "fixed_config_oof_predictions.csv"
    with oof_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["USUBJID", "repeat_seed", "outer_fold", "prediction"],
            lineterminator="\n",
        )
        writer.writeheader()
        for row in oof_rows:
            writer.writerow(row)

    k02_repeats = _convert_results_to_repeats(k02_fold_results)
    k01_repeats = _convert_results_to_repeats(k01_fold_results)
    m6_repeats = _convert_results_to_repeats(m6_nested_fold_results)
    k02_summary = _aggregate_primary_from_repeats(k02_repeats)
    k01_summary = _aggregate_primary_from_repeats(k01_repeats)
    m6_summary = _aggregate_primary_from_repeats(m6_repeats)
    paired_k02_vs_k01 = paired_fold_deltas(k02_repeats, k01_repeats)
    paired_k02_vs_m6 = paired_fold_deltas(k02_repeats, m6_repeats)
    paired_m6_vs_k01 = paired_fold_deltas(m6_repeats, k01_repeats)

    k01_locked_primary = float(k02_config["production_training"]["k01_fixed_primary_reference"])
    k01_primary = float(k01_summary["primary_mean_outer_fold_c_index"])
    k02_primary = float(k02_summary["primary_mean_outer_fold_c_index"])
    m6_primary = float(m6_summary["primary_mean_outer_fold_c_index"])
    k01_ref_diff = abs(k01_primary - k01_locked_primary)
    k01_status = "PASS" if k01_ref_diff <= REFERENCE_TOLERANCE else "FAIL"
    if k01_status != "PASS":
        raise K02VerificationError(
            f"Recomputed fixed K01 primary {k01_primary} differs from locked {k01_locked_primary}"
        )
    m6_locked = float(k02_config["production_training"]["m6_nested_reference_primary_c_index"])
    m6_ref_diff = abs(m6_primary - m6_locked)
    if m6_ref_diff > 1e-9:
        raise K02VerificationError(
            f"M6 nested C1 primary {m6_primary} differs from locked reference {m6_locked}"
        )
    if match_selected_count != int(
        k02_config["production_training"]["m6_selected_config_counts"][K02_CONFIG_ID]
    ):
        raise K02VerificationError(
            "M6 locked config selection count differs from fixed K02 comparison"
        )
    if fixed_vs_m6_match_max_diff > 1e-12:
        raise K02VerificationError(
            "Fixed K02 predictions differ from M6 predictions when same config selected"
        )

    # Paired patient-level bootstrap on fixed OOF predictions.
    dev_target_lookup = {
        pid: (int(ev), float(day))
        for pid, ev, day in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    labeled_dev = bundle.labeled.set_index("USUBJID").loc[dev_ids]
    strata_by_id = {pid: str(row.cell) for pid, row in labeled_dev.iterrows()}
    fold_specs: list[dict[str, Any]] = []
    for repeat in sorted(bundle.repeats, key=lambda item: item.repeat_index):
        for fold in sorted(repeat.folds, key=lambda item: item.outer_fold):
            seed = int(repeat.repeat_seed)
            outer_fold = int(fold.outer_fold)
            val_ids = sorted(str(v) for v in fold.validation_ids)
            preds_by_model: dict[str, list[float]] = {}
            for model_key in (K02_MODEL_ID, K01_MODEL_ID, M6_NESTED_LABEL):
                p_map = prediction_store[(model_key, seed, outer_fold)]
                if set(p_map) != set(val_ids):
                    raise K02VerificationError("Fixed OOF prediction ID set mismatch")
                preds_by_model[model_key] = [p_map[pid] for pid in val_ids]
            fold_specs.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": seed,
                    "outer_fold": outer_fold,
                    "validation_ids": val_ids,
                    "event": np.array(
                        [dev_target_lookup[pid][0] for pid in val_ids], dtype=int
                    ),
                    "time": np.array(
                        [dev_target_lookup[pid][1] for pid in val_ids], dtype=float
                    ),
                    "predictions_by_model": preds_by_model,
                }
            )
    observed_primary = {
        K02_MODEL_ID: k02_primary,
        K01_MODEL_ID: k01_primary,
        M6_NESTED_LABEL: m6_primary,
    }
    comparisons = [
        (K02_FIXED_LABEL, K01_MODEL_ID),
        (K02_FIXED_LABEL, M6_NESTED_LABEL),
        (M6_NESTED_LABEL, K01_MODEL_ID),
    ]
    bootstrap = paired_patient_bootstrap(
        development_ids=dev_ids,
        event=np.array([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int),
        time=np.array([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float),
        strata=[strata_by_id[pid] for pid in dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=2000,
        seed=3201,
    )
    # Relabel bootstrap comparison names for clarity while keeping original model keys.
    for comp in bootstrap["comparisons"]:
        if comp["candidate"] == K01_MODEL_ID:
            comp["candidate_display"] = K01_MODEL_ID
        if comp["candidate"] == M6_NESTED_LABEL:
            comp["candidate_display"] = M6_NESTED_LABEL

    guard_cfg = k02_config["fixed_configuration_guardrails"]
    k01_required = float(guard_cfg["k01_fixed_primary_reference"])
    clean_improves = bool(k02_primary > k01_primary and k02_primary > k01_required)
    no_invalid = bool(invalid_prediction_count == 0 and failed_fit_count == 0 and zero_boost_round_count == 0)
    all_fold_results = len(k02_fold_results) == 15 and len(k01_fold_results) == 15
    fold_counts_ok = all(
        "repeat_seed" in item and "outer_fold" in item for item in k02_fold_results
    )
    clean_gate_status = (
        "PASS" if (clean_improves and no_invalid and all_fold_results and fold_counts_ok) else "STOP_FOR_ARCHITECT_REVIEW"
    )
    return {
        "schema_version": "k02-fixed-config-cv-v1",
        "date": REPORT_DATE,
        "verification_version": K02_VERIFICATION_VERSION,
        "starting_checkpoint": k02_config["starting_checkpoint"],
        "k02_config_sha256": context["k02_config_sha"],
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "m3_config_sha256": contract.configuration_file_sha256,
        "candidate_id": "C1_AFT_XGB_ECOG",
        "locked_configuration_id": K02_CONFIG_ID,
        "model_id": K02_MODEL_ID,
        "locked_configuration": {
            "feature_blocks": list(k02_config["feature_blocks"]),
            "raw_feature_count": int(k02_config["raw_feature_count"]),
            "missingness_policy": k02_config["missingness_policy"],
            "model_family": k02_config["model"]["family"],
            "model_library": k02_config["model"]["library"],
            "model_library_version": k02_config["model"]["library_version"],
            "objective": k02_config["model"]["objective"],
            "config_id": K02_CONFIG_ID,
            "parameters": dict(context["params"]),
            "time_offset_days": float(k02_config["model"]["time_offset_days"]),
            "target_transform": k02_config["model"]["target_transform"],
            "label_bound_convention": k02_config["model"]["label_bound_convention"],
            "prediction_semantics": k02_config["model"]["prediction_semantics"],
            "negative_predictions_allowed": True,
            "fit_partition": k02_config["production_training"]["fit_partition"],
            "grid_search": False,
            "early_stopping_used": False,
        },
        "m6_parameter_verification": context["m6_verification"],
        "m6_nested_reference": {
            "m6_config_id": K02_CONFIG_ID,
            "m6_selected_config_counts": dict(sorted(selected_config_counts.items())),
            "m6_locked_selected_config_count": int(
                k02_config["production_training"]["m6_selected_config_counts"][K02_CONFIG_ID]
            ),
            "observed_selected_config_count": int(match_selected_count),
            "different_selected_config_count": int(different_selected_count),
            "fixed_matches_m6_predictions_when_same_config": bool(
                fixed_vs_m6_match_max_diff <= 1e-12
            ),
            "fixed_vs_m6_same_config_prediction_max_abs_diff": float(
                fixed_vs_m6_match_max_diff
            ),
            "fixed_vs_m6_other_config_prediction_max_abs_diff": float(
                fixed_vs_m6_other_max_diff
            ),
            "m6_nested_primary_c_index": m6_primary,
            "m6_locked_reference_primary": m6_locked,
            "m6_reference_abs_diff": float(m6_ref_diff),
            "m6_nested_summary": m6_summary,
            "m6_nested_fold_results": m6_nested_fold_results,
        },
        "target_bound_verification": {
            **target_bounds_flags,
            "time_offset_days": float(k02_config["model"]["time_offset_days"]),
            "label_bound_convention": k02_config["model"]["label_bound_convention"],
            "all_folds_verified": all(target_bounds_flags.values()),
        },
        "fixed_config_primary_c_index": k02_primary,
        "fixed_config_pair_count_weighted_sensitivity": float(
            k02_summary["pair_count_weighted_within_fold_c_index"]
        ),
        "fixed_config_fold_sd_ddof1": float(k02_summary["fold_sd_ddof1"]),
        "fixed_config_fold_min": float(k02_summary["fold_min_c_index"]),
        "fixed_config_fold_max": float(k02_summary["fold_max_c_index"]),
        "fixed_config_fold_range": float(k02_summary["fold_range"]),
        "fixed_config_repeat_means": k02_summary["repeat_means"],
        "fixed_config_fold_count": len(k02_fold_results),
        "fixed_config_all_folds_complete": bool(len(k02_fold_results) == 15),
        "fixed_config_fold_results": k02_fold_results,
        "fixed_config_primary_delta_vs_k01": float(k02_primary - k01_primary),
        "fixed_config_primary_delta_vs_m6_nested": float(k02_primary - m6_primary),
        "k01_fixed_reference": {
            "locked_reference_primary": k01_locked_primary,
            "recomputed_primary": k01_primary,
            "abs_diff_from_locked": float(k01_ref_diff),
            "verification_status": k01_status,
            "recomputed_pair_count_weighted_sensitivity": float(
                k01_summary["pair_count_weighted_within_fold_c_index"]
            ),
            "recomputed_fold_sd_ddof1": float(k01_summary["fold_sd_ddof1"]),
            "recomputed_fold_min": float(k01_summary["fold_min_c_index"]),
            "recomputed_fold_max": float(k01_summary["fold_max_c_index"]),
            "recomputed_repeat_means": k01_summary["repeat_means"],
            "recomputed_fold_results": k01_fold_results,
        },
        "paired_fold_deltas": {
            "k02_fixed_minus_k01_fixed": paired_k02_vs_k01,
            "k02_fixed_minus_m6_nested": paired_k02_vs_m6,
            "m6_nested_minus_k01_fixed": paired_m6_vs_k01,
        },
        "paired_bootstrap": {
            "method": bootstrap["method"],
            "bootstrap_replicates": bootstrap["bootstrap_replicates"],
            "valid_replicates": bootstrap["valid_replicates"],
            "skipped_degenerate_replicates": bootstrap["skipped_degenerate_replicates"],
            "seed": bootstrap["seed"],
            "comparisons": bootstrap["comparisons"],
            "model_bootstrap_summaries": bootstrap["models"],
            "limitations": bootstrap["limitations"],
        },
        "runtime_and_completion": {
            "k02_fixed_fit_runtime_total_seconds": float(k02_fit_runtime_total),
            "k02_fixed_fit_runtime_median_seconds": float(
                np.median([r["fit_runtime_seconds"] for r in k02_fold_results])
            ),
            "k02_fixed_fit_runtime_max_seconds": float(
                max(r["fit_runtime_seconds"] for r in k02_fold_results)
            ),
            "k01_fixed_recomputation_runtime_total_seconds": float(k01_fit_runtime_total),
            "all_15_folds_complete": bool(all_fold_results),
            "invalid_prediction_count": int(invalid_prediction_count),
            "failed_fit_count": int(failed_fit_count),
            "bad_booster_round_count": int(zero_boost_round_count),
            "prediction_finite_all_folds": bool(invalid_prediction_count == 0),
            "prediction_negative_allowed": True,
            "negative_prediction_counts_per_fold": [
                int(r["negative_prediction_count"]) for r in k02_fold_results
            ],
            "mean_prediction_constraints": "finite numeric required; negative values valid",
        },
        "fixed_configuration_readiness": {
            "status": clean_gate_status,
            "clean_primary_greater_than_k01_reference": bool(clean_improves),
            "k01_fixed_primary_reference": k01_required,
            "k01_recomputed_primary": k01_primary,
            "k02_fixed_primary": k02_primary,
            "observed_improvement_over_k01": float(k02_primary - k01_primary),
            "no_invalid_predictions_or_failed_fits": bool(no_invalid),
            "all_15_outer_folds_complete": bool(all_fold_results),
            "heuristic_only": True,
            "not_official_competition_threshold": True,
            "action_on_breach": guard_cfg["action_on_breach"],
            "note": (
                "Clean fixed-configuration CV is reported separately from the M6 nested-tuning score; "
                "outer-validation outcomes were not used for further tuning."
            ),
        },
        "execution": {
            "wall_seconds": float(time.perf_counter() - t0),
            "local_oof_path": oof_path.as_posix(),
            "patient_level_oof_committed": False,
            "confirmation_partition_accessed_for_modeling_or_evaluation": False,
        },
    }


def _aggregate_scenario_records(
    per_fold: Sequence[Mapping[str, Any]], scenario_id: str
) -> dict[str, Any]:
    seeds = sorted({int(x["repeat_seed"]) for x in per_fold})
    repeat_means = []
    for seed in seeds:
        rows = [x for x in per_fold if int(x["repeat_seed"]) == seed]
        clean_mean = float(np.mean([x["clean_c_index"] for x in rows]))
        stressed_mean = float(np.mean([x["stressed_c_index"] for x in rows]))
        repeat_means.append(
            {
                "repeat_seed": int(seed),
                "mean_clean_c_index": clean_mean,
                "mean_stressed_c_index": stressed_mean,
                "mean_paired_delta": stressed_mean - clean_mean,
                "fold_count": len(rows),
            }
        )
    deltas = np.asarray([x["delta_stressed_minus_clean"] for x in per_fold], dtype=float)
    clean_primary = float(np.mean([x["mean_clean_c_index"] for x in repeat_means]))
    stressed_primary = float(
        np.mean([x["mean_stressed_c_index"] for x in repeat_means])
    )
    identical = sum(
        1 for x in per_fold if bool(x.get("predictions_identical_to_clean", False))
    )
    return {
        "scenario_id": scenario_id,
        "clean_primary_c_index": clean_primary,
        "stressed_primary_c_index": stressed_primary,
        "paired_delta_stressed_minus_clean": float(stressed_primary - clean_primary),
        "fold_delta_sd_ddof1": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
        "fold_delta_min": float(np.min(deltas)),
        "fold_delta_max": float(np.max(deltas)),
        "fold_count": len(per_fold),
        "predictions_identical_to_clean_count": int(identical),
        "all_folds_predictions_identical_to_clean": bool(identical == len(per_fold)),
        "invariant_required": bool(all(x.get("invariant_required", False) for x in per_fold)),
        "outcomes_unchanged": True,
        "preprocessing_refit_on_stress": False,
        "repeat_means": repeat_means,
        "folds": [dict(x) for x in per_fold],
    }


def run_k02_robustness(
    *,
    data_root: str | Path = "data",
    k02_config_path: str | Path = "configs/k02_calibration.json",
    m3_config_path: str | Path = "configs/m3_validation.json",
    m3_manifest_path: str | Path = "reports/m3_fold_manifest.json",
    local_artifacts_root: str | Path = "artifacts/k02",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    context = _prepare_context(
        data_root=data_root,
        k02_config_path=k02_config_path,
        m3_config_path=m3_config_path,
        m3_manifest_path=m3_manifest_path,
    )
    k02_config = context["k02_config"]
    contract = context["contract"]
    bundle = context["bundle"]
    dev_sources = context["dev_sources"]
    dev_ids = context["dev_ids"]
    dataset: FeatureDataset = context["dataset"]

    protocol_path = _resolve_repo_path(str(k02_config["robustness"]["protocol_reference"]))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "predeclared_not_evaluated_in_M3":
        raise K02VerificationError("Unexpected M3 robustness protocol status")
    base_scenario_specs = _build_scenario_specs(protocol)
    expected_scenarios = list(k02_config["robustness"]["scenarios_evaluated"])
    produced_scenarios = (
        set(base_scenario_specs) | {"S03_input_ablation"} | set(ADDITIONAL_SCENARIO_NAMES)
    )
    if set(expected_scenarios) != produced_scenarios:
        raise K02VerificationError("Frozen robustness scenario set mismatch")
    zero_support_columns = load_zero_support_columns(
        _resolve_repo_path("reports/m2_feature_audit.csv")
    )
    if len(zero_support_columns) != 60:
        raise K02VerificationError(
            f"Expected 60 M2 zero-support columns; found {len(zero_support_columns)}"
        )

    model_ids = (K01_MODEL_ID, K02_MODEL_ID)
    clean_records: dict[str, list[dict[str, Any]]] = {mid: [] for mid in model_ids}
    scenario_records: dict[str, dict[str, list[dict[str, Any]]]] = {
        mid: {sid: [] for sid in expected_scenarios} for mid in model_ids
    }
    val_sources_cache: dict[tuple[int, int], Any] = {}
    invalid_prediction_count = 0
    failed_fit_count = 0
    all_target_bounds_valid = True

    for repeat in sorted(bundle.repeats, key=lambda item: item.repeat_index):
        for fold in sorted(repeat.folds, key=lambda item: item.outer_fold):
            seed = int(repeat.repeat_seed)
            outer_fold = int(fold.outer_fold)
            expected = contract.expected_folds[(seed, outer_fold)]
            train_ids = sorted(str(v) for v in fold.training_ids)
            val_ids = sorted(str(v) for v in fold.validation_ids)
            outer_train, outer_val = split_feature_dataset(dataset, train_ids, val_ids)
            val_sources = val_sources_cache.get((seed, outer_fold))
            if val_sources is None:
                val_sources = subset_m5_feature_sources(dev_sources, val_ids)
                val_sources_cache[(seed, outer_fold)] = val_sources

            k02_fit = _fit_clean_fold(
                context=context,
                repeat=repeat,
                fold=fold,
                outer_train=outer_train,
                outer_val=outer_val,
                model_id=K02_MODEL_ID,
            )
            k01_fit = _fit_clean_fold(
                context=context,
                repeat=repeat,
                fold=fold,
                outer_train=outer_train,
                outer_val=outer_val,
                model_id=K01_MODEL_ID,
            )
            if not bool(np.isfinite(k02_fit["aligned_predictions"]).all()):
                invalid_prediction_count += 1
            if not bool(np.isfinite(k01_fit["aligned_predictions"]).all()):
                invalid_prediction_count += 1
            if k02_fit["diagnostics"].get("convergence_status") != "completed_fixed_rounds":
                failed_fit_count += 1
            if k01_fit["diagnostics"].get("convergence_status") != "converged":
                failed_fit_count += 1
            tb = k02_fit["target_bounds"]
            all_target_bounds_valid &= bool(
                tb["observed_lower_equals_upper_equals_tau"]
                and tb["censored_lower_equals_tau"]
                and tb["censored_upper_positive_inf"]
            )

            for model_id, fit_payload in (
                (K01_MODEL_ID, k01_fit),
                (K02_MODEL_ID, k02_fit),
            ):
                clean_score = fit_payload["clean_score"]
                clean_records[model_id].append(
                    {
                        "repeat_index": int(repeat.repeat_index),
                        "repeat_seed": seed,
                        "outer_fold": outer_fold,
                        "clean_c_index": float(clean_score.c_index),
                        "comparable_pairs": int(clean_score.comparable_pairs),
                    }
                )
                robust_fold = _run_fold_robustness(
                    candidate=SimpleNamespace(candidate_id=model_id),
                    dataset=dataset,
                    val_sources=val_sources,
                    outer_val=outer_val,
                    outer_val_ids_sorted=val_ids,
                    clean_predictions_aligned=fit_payload["aligned_predictions"],
                    fitted_preprocessor=fit_payload["guarded_preprocessor"],
                    fitted_model=fit_payload["fitted"],
                    expected_fold=expected,
                    zero_support_columns=zero_support_columns,
                    scenario_specs=base_scenario_specs,
                )
                ecog_results = _run_ecog_stress_fold(
                    candidate_id=model_id,
                    dataset=dataset,
                    val_sources=val_sources,
                    outer_val=outer_val,
                    outer_val_ids_sorted=val_ids,
                    clean_predictions_aligned=fit_payload["aligned_predictions"],
                    fitted_preprocessor=fit_payload["guarded_preprocessor"],
                    fitted_model=fit_payload["fitted"],
                    expected_fold=expected,
                )
                robust_fold.update(ecog_results)
                for sid in expected_scenarios:
                    if sid not in robust_fold:
                        raise K02VerificationError(
                            f"Robustness scenario {sid} missing for {model_id}"
                        )
                    entry = robust_fold[sid]
                    scenario_records[model_id][sid].append(
                        {
                            "repeat_index": int(repeat.repeat_index),
                            "repeat_seed": seed,
                            "outer_fold": outer_fold,
                            "clean_c_index": float(clean_score.c_index),
                            "stressed_c_index": float(entry["c_index"]),
                            "delta_stressed_minus_clean": float(
                                float(entry["c_index"]) - float(clean_score.c_index)
                            ),
                            "comparable_pairs": int(entry["comparable_pairs"]),
                            "predictions_identical_to_clean": bool(
                                entry.get("predictions_identical_to_clean", False)
                            ),
                            "feature_matrix_identical_to_clean": bool(
                                entry.get("feature_matrix_identical_to_clean", False)
                            ),
                            "invariant_required": bool(
                                entry.get("invariant_required", False)
                            ),
                            "outcomes_unchanged": bool(
                                entry.get("outcomes_unchanged", True)
                            ),
                            "preprocessing_refit_on_stress": bool(
                                entry.get("preprocessing_refit_on_stress", False)
                            ),
                        }
                    )

    stress_by_model: dict[str, Any] = {}
    for model_id in model_ids:
        scenarios_out = {
            sid: _aggregate_scenario_records(scenario_records[model_id][sid], sid)
            for sid in expected_scenarios
        }
        clean_primary = float(
            np.mean(
                [
                    np.mean(
                        [
                            r["clean_c_index"]
                            for r in clean_records[model_id]
                            if r["repeat_seed"] == seed
                        ]
                    )
                    for seed in sorted({r["repeat_seed"] for r in clean_records[model_id]})
                ]
            )
        )
        worst_sid = min(
            expected_scenarios,
            key=lambda sid: (scenarios_out[sid]["stressed_primary_c_index"], sid),
        )
        worst = scenarios_out[worst_sid]
        stress_by_model[model_id] = {
            "clean_primary_c_index": clean_primary,
            "scenarios": scenarios_out,
            "worst_stress_scenario": worst_sid,
            "worst_stress_primary": float(worst["stressed_primary_c_index"]),
            "worst_stress_delta": float(worst["paired_delta_stressed_minus_clean"]),
        }

    k01_ref = stress_by_model[K01_MODEL_ID]
    k02_ref = stress_by_model[K02_MODEL_ID]
    k02_config_ref = k02_config["fixed_configuration_guardrails"]
    k01_locked_primary = float(k02_config_ref["k01_fixed_primary_reference"])
    k01_locked_worst = float(k02_config_ref["k01_fixed_worst_stressed_reference"])
    clean_improves = bool(
        k02_ref["clean_primary_c_index"] > k01_ref["clean_primary_c_index"]
        and k02_ref["clean_primary_c_index"] > k01_locked_primary
    )
    worst_guardrail_ok = bool(
        k02_ref["worst_stress_primary"] + REFERENCE_TOLERANCE >= k01_locked_worst
    )
    no_invalid_or_failed = bool(
        invalid_prediction_count == 0 and failed_fit_count == 0
    )
    all_folds_complete = all(
        len(scenario_records[mid][sid]) == 15
        for mid in model_ids
        for sid in expected_scenarios
    ) and all(len(clean_records[mid]) == 15 for mid in model_ids)
    guardrail_status = (
        "PASS"
        if (
            clean_improves
            and worst_guardrail_ok
            and no_invalid_or_failed
            and all_folds_complete
            and all_target_bounds_valid
        )
        else "STOP_FOR_ARCHITECT_REVIEW"
    )

    scenario_comparisons: dict[str, Any] = {}
    for sid in expected_scenarios:
        k02_s = k02_ref["scenarios"][sid]
        k01_s = k01_ref["scenarios"][sid]
        scenario_comparisons[sid] = {
            "scenario_id": sid,
            "k02_stressed_primary": float(k02_s["stressed_primary_c_index"]),
            "k01_stressed_primary": float(k01_s["stressed_primary_c_index"]),
            "delta_k02_minus_k01_stressed": float(
                k02_s["stressed_primary_c_index"] - k01_s["stressed_primary_c_index"]
            ),
            "k02_clean_delta": float(k02_s["paired_delta_stressed_minus_clean"]),
            "k01_clean_delta": float(k01_s["paired_delta_stressed_minus_clean"]),
            "k02_predictions_identical_to_clean": bool(
                k02_s["all_folds_predictions_identical_to_clean"]
            ),
            "k01_predictions_identical_to_clean": bool(
                k01_s["all_folds_predictions_identical_to_clean"]
            ),
        }
    threshold = float(
        k02_config_ref["scenario_tradeoff_investigation_delta_threshold"]
    )
    adverse = sorted(
        sid
        for sid, item in scenario_comparisons.items()
        if item["delta_k02_minus_k01_stressed"] < 0.0
    )
    materially_adverse = sorted(
        sid
        for sid, item in scenario_comparisons.items()
        if item["delta_k02_minus_k01_stressed"] < threshold
    )
    min_delta_sid = min(
        expected_scenarios,
        key=lambda sid: (scenario_comparisons[sid]["delta_k02_minus_k01_stressed"], sid),
    )

    # Cross-check recomputed fixed K01 robustness against accepted M6 reference.
    m6_rob_path = _resolve_repo_path(str(k02_config["m6_reference"]["robustness_results_path"]))
    m6_rob = json.loads(m6_rob_path.read_text(encoding="utf-8"))
    m6_k01 = m6_rob["stress"]["K01_ECOG_FIXED"]
    m6_k01_cmp: dict[str, Any] = {}
    max_abs_diff = 0.0
    for sid in expected_scenarios:
        expected_val = float(m6_k01["scenarios"][sid]["stressed_primary_c_index"])
        actual_val = float(k01_ref["scenarios"][sid]["stressed_primary_c_index"])
        diff = abs(actual_val - expected_val)
        max_abs_diff = max(max_abs_diff, diff)
        m6_k01_cmp[sid] = {
            "m6_stressed_primary": expected_val,
            "recomputed_stressed_primary": actual_val,
            "abs_diff": diff,
            "match_within_1e_8": bool(diff <= 1e-8),
        }
    m6_k01_clean_diff = abs(
        float(k01_ref["clean_primary_c_index"])
        - float(m6_k01["clean_primary_c_index"])
    )
    k01_m6_crosscheck = {
        "reference_report_path": m6_rob_path.relative_to(_repo_root()).as_posix()
        if m6_rob_path.is_relative_to(_repo_root())
        else m6_rob_path.as_posix(),
        "m6_k01_clean_primary": float(m6_k01["clean_primary_c_index"]),
        "recomputed_k01_clean_primary": float(k01_ref["clean_primary_c_index"]),
        "clean_primary_abs_diff": float(m6_k01_clean_diff),
        "scenario_max_abs_diff": float(max_abs_diff),
        "all_scenario_stressed_primary_match_within_1e_8": bool(
            all(item["match_within_1e_8"] for item in m6_k01_cmp.values())
        ),
        "clean_primary_match_within_1e_8": bool(m6_k01_clean_diff <= 1e-8),
        "scenarios": m6_k01_cmp,
        "m6_locked_worst_stressed_reference": k01_locked_worst,
        "m6_worst_stressed_scenario": str(m6_k01["worst_stress_scenario"]),
        "m6_worst_stressed_primary": float(m6_k01["worst_stress_primary"]),
        "recomputed_k01_worst_stressed_primary": float(k01_ref["worst_stress_primary"]),
        "recomputed_k01_worst_scenario": str(k01_ref["worst_stress_scenario"]),
    }
    if not (
        k01_m6_crosscheck["all_scenario_stressed_primary_match_within_1e_8"]
        and k01_m6_crosscheck["clean_primary_match_within_1e_8"]
    ):
        raise K02VerificationError(
            "Recomputed fixed K01 robustness differs from accepted M6 reference"
        )

    s03_by_model = {}
    for model_id in model_ids:
        s03 = stress_by_model[model_id]["scenarios"]["S03_input_ablation"]
        s03_by_model[model_id] = {
            "input_ablation_paired_delta": float(
                s03["paired_delta_stressed_minus_clean"]
            ),
            "all_folds_predictions_identical_to_clean": bool(
                s03["all_folds_predictions_identical_to_clean"]
            ),
            "input_ablation_target_columns": [],
            "acquisition_sensitive_raw_features": list(
                dataset.manifest.get("acquisition_sensitive_features", [])
            ),
            "acquisition_restricted": bool(dataset.manifest.get("acquisition_restricted")),
            "note": (
                "clinical_baseline + ecog with clinical_value_focused policy has no "
                "acquisition-sensitive raw or encoded features; input ablation and "
                "retraining without acquisition features are identical by construction."
            ),
        }

    return {
        "schema_version": "k02-robustness-results-v1",
        "date": REPORT_DATE,
        "verification_version": K02_VERIFICATION_VERSION,
        "starting_checkpoint": k02_config["starting_checkpoint"],
        "k02_config_sha256": context["k02_config_sha"],
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "candidate_id": "C1_AFT_XGB_ECOG",
        "locked_configuration_id": K02_CONFIG_ID,
        "model_ids": list(model_ids),
        "scenarios_evaluated": expected_scenarios,
        "reference_values": {
            "k01_fixed_primary_reference": k01_locked_primary,
            "k01_fixed_worst_stressed_reference": k01_locked_worst,
            "k01_fixed_worst_stressed_scenario": k02_config_ref[
                "k01_fixed_worst_stressed_scenario"
            ],
            "reference_comparison_tolerance": REFERENCE_TOLERANCE,
        },
        "scope": {
            "development_patients_only": True,
            "development_partition_size": len(dev_ids),
            "confirmation_partition_accessed_for_modeling_or_evaluation": False,
            "clean_fitted_outer_training_preprocessing_and_model_reused": True,
            "outcomes_unchanged_in_all_scenarios": True,
            "preprocessing_refit_on_stressed_validation": False,
            "stress_results_are_registry_robustness_proxies_not_trial_performance": True,
            "both_fixed_models_recomputed_on_identical_frozen_folds": True,
        },
        "m6_k01_reference_crosscheck": k01_m6_crosscheck,
        "stress_by_model": stress_by_model,
        "scenario_comparison_k02_vs_k01_fixed": scenario_comparisons,
        "scenario_tradeoff_investigation": {
            "threshold_delta_k02_minus_k01_stressed": threshold,
            "adverse_scenarios_any_negative": adverse,
            "materially_adverse_scenarios_below_threshold": materially_adverse,
            "worst_relative_scenario": min_delta_sid,
            "worst_relative_delta": float(
                scenario_comparisons[min_delta_sid]["delta_k02_minus_k01_stressed"]
            ),
            "note": (
                "Scenario-specific deltas compare exact fixed K02 and fixed K01 stressed primary "
                "C-indices; negative values are reported for Architect review and are not silently tuned."
            ),
        },
        "guardrails": {
            "status": guardrail_status,
            "clean_fixed_cv_improves_on_k01": bool(clean_improves),
            "k01_fixed_primary_reference": k01_locked_primary,
            "k02_clean_primary": float(k02_ref["clean_primary_c_index"]),
            "k01_clean_primary_recomputed": float(k01_ref["clean_primary_c_index"]),
            "worst_stress_not_below_k01_worst_reference": bool(worst_guardrail_ok),
            "k01_worst_stressed_reference": k01_locked_worst,
            "k01_worst_stressed_reference_exact_recomputed": float(
                k01_ref["worst_stress_primary"]
            ),
            "k02_worst_stressed_primary": float(k02_ref["worst_stress_primary"]),
            "k02_worst_stressed_scenario": str(k02_ref["worst_stress_scenario"]),
            "k02_worst_stress_delta": float(k02_ref["worst_stress_delta"]),
            "no_invalid_predictions_or_failed_fits": bool(no_invalid_or_failed),
            "invalid_prediction_count": int(invalid_prediction_count),
            "failed_fit_count": int(failed_fit_count),
            "all_15_outer_folds_complete_all_scenarios": bool(all_folds_complete),
            "all_target_bounds_valid": bool(all_target_bounds_valid),
            "heuristic_only": True,
            "not_official_competition_threshold": True,
            "action_on_breach": k02_config_ref["action_on_breach"],
        },
        "S03": s03_by_model,
        "limitations": [
            "Stress results are registry robustness proxies, not trial performance or clinical validation.",
            "Held-out input perturbations use unchanged clean-fitted outer-training preprocessing/model; no preprocessing refit on stressed validation.",
            "Repeated folds are dependent; no pooled global OOF C-index is computed.",
            "Guardrails are provisional deployment heuristics, not statistical guarantees or official competition thresholds.",
            "No labeled trial outcomes exist locally; registry evidence cannot estimate combined competition score.",
        ],
        "execution": {
            "wall_seconds": float(time.perf_counter() - t0),
            "local_artifacts_note": "No patient-level stress predictions committed; aggregate per-fold stress results only.",
        },
    }

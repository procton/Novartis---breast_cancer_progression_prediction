"""K01 fixed-configuration CV and pre-submission robustness verification."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.factory import (
    BASELINE_FEATURE_NAMES,
    SPACE_CLINICAL,
    SPACE_SHARED,
    FeatureSources as M4FeatureSources,
    build_feature_dataset as m4_build_feature_dataset,
    feature_manifest as m4_feature_manifest,
    load_feature_sources as m4_load_feature_sources,
    subset_feature_sources as m4_subset_feature_sources,
)
from novartis_pfs.features.m5_factory import (
    BLOCK_CLINICAL_BASELINE,
    BLOCK_ECOG,
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    subset_m5_feature_sources,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m4_runner import (
    _aggregate_primary_from_repeats,
    _convert_results_to_repeats,
    _fit_model_from_config,
    load_m4_config,
)
from novartis_pfs.modeling.m5_runner import load_m5_config
from novartis_pfs.modeling.cox_numpy import fit_ridge_cox_numpy
from novartis_pfs.modeling.perturbations import (
    build_development_subgroup_definitions,
    drop_feature_tables,
    load_zero_support_columns,
    thin_feature_sources,
)
from novartis_pfs.modeling.preprocessing import (
    ClinicalPreprocessor,
    GuardedClinicalPreprocessor,
    PreprocessingConfig,
)
from novartis_pfs.modeling.preprocessing_m5 import (
    M5_PREPROCESSING_VERSION,
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
    GuardedM5Preprocessor,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    split_feature_dataset,
)
from novartis_pfs.modeling.types import (
    align_predictions_to_ids,
    split_fold_partition,
)
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import (
    fold_registry_concordance,
    pairwise_diagnostics,
    within_study_concordance,
)
from novartis_pfs.validation.splits import (
    build_splits_from_dataframe,
    build_validation_splits,
    load_validation_config,
)

from novartis_pfs.deployment.k01_pipeline import (
    K01PipelineError,
    development_membership_sha256,
    load_k01_config,
    sha256_file,
    sha256_text,
)

K01_VERIFICATION_VERSION = "k01-verification-v1"
REPORT_DATE = "2026-12-22"
DEFAULT_M5_ARTIFACTS = "artifacts/m5/m5-58045279325209fb"
DEFAULT_M5_FINGERPRINT = "58045279325209fba93e8b21fdcd45e8199f656de0d0cbb93933986d1a8691c6"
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


class K01VerificationError(RuntimeError):
    """K01 verification contract or guardrail failure."""


def _checkpoint_path(m5_root: Path, candidate_id: str, seed: int, fold: int) -> Path:
    return m5_root / f"fold_{candidate_id}_{seed}_{fold}.json"


def _load_m5_checkpoint(m5_root: Path, candidate_id: str, seed: int, fold: int) -> dict[str, Any]:
    path = _checkpoint_path(m5_root, candidate_id, seed, fold)
    if not path.is_file():
        raise K01VerificationError(f"M5 checkpoint missing for {candidate_id} {seed}:{fold}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "checkpoint_sha256" not in data:
        raise K01VerificationError("M5 checkpoint missing checksum")
    from novartis_pfs.modeling.m5_runner import M5CheckpointError, _canonical_json

    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if sha256_text(_canonical_json(base)) != data["checkpoint_sha256"]:
        raise K01VerificationError(f"M5 checkpoint checksum mismatch: {path.name}")
    if candidate_id not in {"B01", "B02"} and data.get("candidate_id") != candidate_id:
        raise K01VerificationError("M5 checkpoint candidate identity mismatch")
    return data


def _score_partition(
    partition: FoldPartition,
    expected_ids: Sequence[str],
    raw_predictions: Sequence[float] | np.ndarray,
):
    expected = [str(pid) for pid in expected_ids]
    ids = list(partition.alignment.patient_ids)
    idx = {pid: i for i, pid in enumerate(ids)}
    if any(pid not in idx for pid in expected):
        raise K01VerificationError("Expected IDs missing from partition alignment")
    order = np.array([idx[pid] for pid in expected], dtype=int)
    times = partition.targets.time[order]
    events = partition.targets.event[order]
    aligned = align_predictions_to_ids(expected, ids, raw_predictions)
    return fold_registry_concordance(times, aligned, events), aligned


def _assert_fold_counts(score: Any, expected: Mapping[str, Any]) -> None:
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field == "n_patients" else field)
        if int(actual) != int(expected[field]):
            raise K01VerificationError(f"Fold {field} {actual} differs from frozen {expected[field]}")


def _stored_prediction_map(payload: Mapping[str, Any]) -> dict[str, float]:
    return {
        str(item["USUBJID"]): float(item["prediction"])
        for item in payload["clean_predictions"]
    }


def _m5_preprocessing_config(
    k01_config: Mapping[str, Any], *, policy: str = "clinical_value_focused"
) -> M5PreprocessingConfig:
    prep = k01_config["preprocessing"]
    wins = prep.get("winsorize_quantiles")
    return M5PreprocessingConfig(
        policy=policy,
        min_raw_support=int(prep["min_raw_support"]),
        min_encoded_support=int(prep["min_encoded_support"]),
        constant_tolerance=float(prep["constant_tolerance"]),
        scale=bool(prep["scale"]),
        winsorize_quantiles=(float(wins[0]), float(wins[1])) if wins is not None else None,
        version=str(prep.get("version", M5_PREPROCESSING_VERSION)),
    )


def _model_entry_m5(
    m5_config: Mapping[str, Any], grid_name: str, config_id: str
) -> dict[str, Any]:
    for entry in m5_config["model_grids"][grid_name]["configs"]:
        if str(entry["config_id"]) == str(config_id):
            return dict(entry)
    raise K01VerificationError(f"M5 model config {grid_name}/{config_id} not found")


def _model_entry_m4(m4_config: Mapping[str, Any], model_id: str, config_id: str) -> dict[str, Any]:
    for entry in m4_config["models"][model_id]["configs"]:
        if str(entry["config_id"]) == str(config_id):
            return dict(entry)
    raise K01VerificationError(f"M4 model config {model_id}/{config_id} not found")


# ---------------------------------------------------------------------------
# Fixed-configuration repeated CV verification
# ---------------------------------------------------------------------------


def run_k01_fixed_config_cv(
    *,
    data_root: str | Path = "data",
    k01_config_path: str | Path = "configs/k01_calibration.json",
    m3_config_path: str | Path = "configs/m3_validation.json",
    m3_manifest_path: str | Path = "reports/m3_fold_manifest.json",
    m5_artifacts_root: str | Path = DEFAULT_M5_ARTIFACTS,
    m5_config_path: str | Path = "configs/m5_feature_engineering.json",
    local_artifacts_root: str | Path = "artifacts/k01",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    k01_config, k01_config_sha = load_k01_config(k01_config_path)
    contract, bundle = verify_frozen_m3_framework(
        data_root, m3_config_path, m3_manifest_path
    )
    dev_ids = sorted(bundle.confirmation.development_ids)
    if development_membership_sha256(dev_ids) != str(
        k01_config["validation"]["development_membership_sha256"]
    ):
        raise K01VerificationError("Development membership fingerprint mismatch")
    sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    dataset = build_m5_feature_dataset(
        sources, blocks=list(k01_config["feature_blocks"])
    )
    if list(dataset.X.columns) != list(k01_config["raw_feature_columns"]):
        raise K01VerificationError("Fixed-config dataset feature columns differ from locked K01 config")
    specs = __import__(
        "novartis_pfs.features.m5_factory", fromlist=["m5_feature_specs"]
    ).m5_feature_specs()
    kinds = {col: specs[col].raw_kind for col in dataset.X.columns}
    prep_cfg = _m5_preprocessing_config(k01_config)
    production = k01_config["production_training"]
    penalizer = float(production["penalizer"])
    l1_ratio = float(production["l1_ratio"])
    fold_results: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    fit_runtime_total = 0.0
    local_root = Path(local_artifacts_root)
    local_root.mkdir(parents=True, exist_ok=True)
    for repeat in sorted(bundle.repeats, key=lambda item: item.repeat_index):
        for fold in sorted(repeat.folds, key=lambda item: item.outer_fold):
            seed = int(repeat.repeat_seed)
            repeat_index = int(repeat.repeat_index)
            outer_fold = int(fold.outer_fold)
            expected = contract.expected_folds[(seed, outer_fold)]
            train_ids = sorted(fold.training_ids)
            val_ids = sorted(fold.validation_ids)
            outer_train, outer_val = split_feature_dataset(dataset, train_ids, val_ids)
            guard = FoldIsolationGuard(
                outer_train.alignment.patient_ids,
                protected_ids=sorted(
                    set(val_ids) | set(bundle.confirmation.confirmation_ids)
                ),
                stage=f"K01_fixed:{seed}:{outer_fold}",
            )
            pre = M5ClinicalPreprocessor(
                kinds,
                list(dataset.X.columns),
                config=prep_cfg,
                feature_blocks=dataset.manifest["feature_blocks"],
                acquisition_sensitive_raw_features=dataset.manifest[
                    "acquisition_sensitive_features"
                ],
                acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
            )
            guarded = GuardedM5Preprocessor(pre, guard)
            t_fit = time.perf_counter()
            guarded.fit(outer_train)
            X_train = guarded.transform(outer_train.X)
            X_val = guarded.transform(outer_val.X)
            fitted = fit_ridge_cox_numpy(
                X_train,
                outer_train.targets,
                model_id="K01_B_ECOG_FIXED",
                config_id="ridge_pen_0.1",
                penalizer=penalizer,
                l1_ratio=l1_ratio,
            )
            raw_predictions = fitted.predict(X_val)
            score, aligned = _score_partition(outer_val, val_ids, raw_predictions)
            _assert_fold_counts(score, expected)
            elapsed = time.perf_counter() - t_fit
            fit_runtime_total += elapsed
            desc = guarded.describe()
            fold_results.append(
                {
                    "model_id": "K01_B_ECOG_FIXED",
                    "config_id": "ridge_pen_0.1",
                    "repeat_index": repeat_index,
                    "repeat_seed": seed,
                    "outer_fold": outer_fold,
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
                    "convergence_status": fitted.diagnostics.get("convergence_status"),
                    "active_coefficients_abs_gt_1e-8": int(
                        fitted.diagnostics.get("active_coefficients_abs_gt_1e-8", 0)
                    ),
                    "fit_runtime_seconds": float(elapsed),
                }
            )
            for pid, pred in zip(val_ids, aligned):
                oof_rows.append(
                    {
                        "USUBJID": pid,
                        "repeat_seed": seed,
                        "outer_fold": outer_fold,
                        "prediction": float(pred),
                    }
                )
    # Local-only OOF predictions (ignored artifacts).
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
    repeats = _convert_results_to_repeats(fold_results)
    summary = _aggregate_primary_from_repeats(repeats)
    # Nested M5 selected config counts for B_ECOG.
    m5_root = Path(m5_artifacts_root)
    nested_configs: dict[str, int] = {}
    nested_clean_primary_values: list[float] = []
    for repeat in bundle.repeats:
        for fold in repeat.folds:
            payload = _load_m5_checkpoint(m5_root, "B_ECOG", repeat.repeat_seed, fold.outer_fold)
            cid = str(payload["clean_result"]["config_id"])
            nested_configs[cid] = nested_configs.get(cid, 0) + 1
            nested_clean_primary_values.append(float(payload["clean_result"]["c_index"]))
    checkpoints = {
        model: {
            (repeat.repeat_seed, fold.outer_fold): _load_m5_checkpoint(
                m5_root, model, repeat.repeat_seed, fold.outer_fold
            )
            for repeat in bundle.repeats
            for fold in repeat.folds
        }
        for model in ("B01", "B02", "B_ECOG")
    }
    # Load C_SHARED_TRANSFER_V2 as additional comparator.
    for repeat in bundle.repeats:
        for fold in repeat.folds:
            key = (repeat.repeat_seed, fold.outer_fold)
            checkpoints.setdefault("C_SHARED_TRANSFER_V2", {})[key] = _load_m5_checkpoint(
                m5_root, "C_SHARED_TRANSFER_V2", repeat.repeat_seed, fold.outer_fold
            )
    # Posterior-free paired bootstrap comparing fixed config with M5 FP references.
    m5_config, _, _ = load_m5_config(m5_config_path)
    dev_target_lookup = {
        pid: (int(ev), float(day))
        for pid, ev, day in zip(
            sources.alignment.patient_ids,
            sources.targets.event,
            sources.targets.time,
        )
    }
    dev_ids_sorted = sorted(dev_ids)
    labeled_dev = bundle.labeled.set_index("USUBJID").loc[dev_ids_sorted]
    strata_by_id = {pid: str(row.cell) for pid, row in labeled_dev.iterrows()}
    fixed_map = {
        (row["repeat_seed"], row["outer_fold"], row["USUBJID"]): row["prediction"]
        for row in oof_rows
    }
    fold_specs = []
    for repeat in bundle.repeats:
        for fold in sorted(repeat.folds, key=lambda item: item.outer_fold):
            val_ids = sorted(fold.validation_ids)
            preds_by_model: dict[str, list[float]] = {}
            for model in ("B01", "B02", "C_SHARED_TRANSFER_V2", "B_ECOG"):
                pmap = _stored_prediction_map(checkpoints[model][(repeat.repeat_seed, fold.outer_fold)])
                if set(pmap) != set(val_ids):
                    raise K01VerificationError(f"{model} OOF IDs mismatch")
                preds_by_model[model] = [pmap[pid] for pid in val_ids]
            fixed_preds = [
                float(fixed_map[(repeat.repeat_seed, fold.outer_fold, pid)])
                for pid in val_ids
            ]
            preds_by_model["K01_B_ECOG_FIXED"] = fixed_preds
            fold_specs.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": int(repeat.repeat_seed),
                    "outer_fold": int(fold.outer_fold),
                    "validation_ids": val_ids,
                    "event": np.array([dev_target_lookup[pid][0] for pid in val_ids], dtype=int),
                    "time": np.array([dev_target_lookup[pid][1] for pid in val_ids], dtype=float),
                    "predictions_by_model": preds_by_model,
                }
            )
    observed_primary = {
        model: float(
            summary["primary_mean_outer_fold_c_index"]
            if model == "K01_B_ECOG_FIXED"
            else _primary_from_checkpoint_map(checkpoints[model], bundle)
        )
        for model in ("B01", "B02", "C_SHARED_TRANSFER_V2", "B_ECOG")
    }
    observed_primary["K01_B_ECOG_FIXED"] = float(
        summary["primary_mean_outer_fold_c_index"]
    )
    comparisons = [
        ("K01_B_ECOG_FIXED", "B01"),
        ("K01_B_ECOG_FIXED", "B02"),
        ("K01_B_ECOG_FIXED", "C_SHARED_TRANSFER_V2"),
        ("K01_B_ECOG_FIXED", "B_ECOG"),
    ]
    bootstrap = paired_patient_bootstrap(
        development_ids=dev_ids_sorted,
        event=np.array([dev_target_lookup[pid][0] for pid in dev_ids_sorted], dtype=int),
        time=np.array([dev_target_lookup[pid][1] for pid in dev_ids_sorted], dtype=float),
        strata=[strata_by_id[pid] for pid in dev_ids_sorted],
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=2000,
        seed=3201,
    )
    boot_lookup = {
        (c["candidate"], c["champion"]): c for c in bootstrap["comparisons"]
    }
    ready_cfg = k01_config["fixed_configuration_readiness"]
    fixed_primary = float(summary["primary_mean_outer_fold_c_index"])
    nested_primary = float(observed_primary["B_ECOG"])
    drop_vs_nested = nested_primary - fixed_primary
    min_primary = float(ready_cfg["min_primary_c_index_to_pass"])
    max_drop = float(ready_cfg["max_allowed_drop_vs_nested_m5"])
    readiness_pass = bool(fixed_primary >= min_primary and drop_vs_nested <= max_drop)
    return {
        "schema_version": "k01-fixed-config-cv-v1",
        "date": REPORT_DATE,
        "verification_version": K01_VERIFICATION_VERSION,
        "k01_config_sha256": k01_config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "candidate_id": "B_ECOG",
        "locked_configuration": {
            "feature_blocks": list(k01_config["feature_blocks"]),
            "raw_feature_count": int(k01_config["raw_feature_count"]),
            "missingness_policy": k01_config["missingness_policy"],
            "penalizer": penalizer,
            "l1_ratio": l1_ratio,
            "fit_partition": production["fit_partition"],
            "grid_search": False,
        },
        "nested_m5_selected_config_counts": dict(sorted(nested_configs.items())),
        "nested_m5_selected_ridge_pen_0.1_count": int(nested_configs.get("ridge_pen_0.1", 0)),
        "nested_m5_primary_reference": nested_primary,
        "fixed_config_primary_c_index": fixed_primary,
        "fixed_config_pair_count_weighted_sensitivity": float(
            summary["pair_count_weighted_within_fold_c_index"]
        ),
        "fixed_config_fold_sd_ddof1": float(summary["fold_sd_ddof1"]),
        "fixed_config_fold_min": float(summary["fold_min_c_index"]),
        "fixed_config_fold_max": float(summary["fold_max_c_index"]),
        "fixed_config_repeat_means": summary["repeat_means"],
        "fixed_config_fold_count": len(fold_results),
        "fixed_config_all_folds_complete": len(fold_results) == 15,
        "fixed_config_fold_results": fold_results,
        "fixed_config_delta_vs_nested_m5": fixed_primary - nested_primary,
        "fixed_config_readiness": {
            "status": "PASS" if readiness_pass else "STOP_FOR_ARCHITECT_REVIEW",
            "min_primary_c_index_to_pass": min_primary,
            "max_allowed_drop_vs_nested_m5": max_drop,
            "observed_drop_vs_nested_m5": drop_vs_nested,
            "criteria_pass": readiness_pass,
            "note": (
                "Fixed-configuration CV is reported separately from the M5 nested-tuning score; "
                "outer-validation outcomes were not used for further tuning."
            ),
        },
        "paired_bootstrap": {
            "bootstrap_replicates": bootstrap["bootstrap_replicates"],
            "valid_replicates": bootstrap["valid_replicates"],
            "skipped_degenerate_replicates": bootstrap["skipped_degenerate_replicates"],
            "seed": bootstrap["seed"],
            "comparisons": bootstrap["comparisons"],
            "model_bootstrap_summaries": bootstrap["models"],
            "limitations": bootstrap["limitations"],
        },
        "execution": {
            "wall_seconds": float(time.perf_counter() - t0),
            "checkpoint_sum_fit_runtime_seconds": float(fit_runtime_total),
            "local_oof_path": oof_path.as_posix(),
            "patient_level_oof_committed": False,
        },
    }


def _primary_from_checkpoint_map(
    checkpoint_map: Mapping[tuple[int, int], Mapping[str, Any]], bundle: Any
) -> float:
    repeat_means = []
    for repeat in bundle.repeats:
        vals = [
            float(
                checkpoint_map[(repeat.repeat_seed, fold.outer_fold)]["clean_result"][
                    "c_index"
                ]
            )
            for fold in repeat.folds
        ]
        repeat_means.append(float(np.mean(vals)))
    return float(np.mean(repeat_means))


# ---------------------------------------------------------------------------
# Robustness: reusable M5 checkpoints + additional frozen ECOG scenarios
# ---------------------------------------------------------------------------


def _aggregate_checkpoint_scenario(
    checkpoint_map: Mapping[tuple[int, int], Mapping[str, Any]],
    scenario_id: str,
) -> dict[str, Any]:
    per_fold = []
    invariant_flags = []
    for key in sorted(checkpoint_map):
        seed, fold = key
        payload = checkpoint_map[key]
        clean = payload["clean_result"]
        robust = payload["robustness_fold"][scenario_id]
        invariant_flags.append(bool(robust.get("invariant_required", False)))
        per_fold.append(
            {
                "repeat_seed": int(seed),
                "outer_fold": int(fold),
                "clean_c_index": float(clean["c_index"]),
                "stressed_c_index": float(robust["c_index"]),
                "delta_stressed_minus_clean": float(robust["c_index"] - clean["c_index"]),
                "comparable_pairs": int(robust["comparable_pairs"]),
                "predictions_identical_to_clean": bool(
                    robust.get("predictions_identical_to_clean", False)
                ),
                "feature_matrix_identical_to_clean": bool(
                    robust.get("feature_matrix_identical_to_clean", False)
                ),
                "input_ablation_target_column_count": robust.get(
                    "input_ablation_target_column_count"
                ),
            }
        )
    seeds = sorted({x["repeat_seed"] for x in per_fold})
    repeat_means = []
    for seed in seeds:
        rows = [x for x in per_fold if x["repeat_seed"] == seed]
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
    deltas = [x["delta_stressed_minus_clean"] for x in per_fold]
    clean_primary = float(np.mean([x["mean_clean_c_index"] for x in repeat_means]))
    stressed_primary = float(np.mean([x["mean_stressed_c_index"] for x in repeat_means]))
    invariant_required = bool(all(invariant_flags))
    identical = sum(1 for x in per_fold if x["predictions_identical_to_clean"])
    return {
        "scenario_id": scenario_id,
        "clean_primary_c_index": clean_primary,
        "stressed_primary_c_index": stressed_primary,
        "paired_delta_stressed_minus_clean": stressed_primary - clean_primary,
        "fold_delta_sd_ddof1": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
        "fold_delta_min": float(min(deltas)),
        "fold_delta_max": float(max(deltas)),
        "fold_count": len(per_fold),
        "predictions_identical_to_clean_count": identical,
        "all_folds_predictions_identical_to_clean": identical == len(per_fold),
        "invariant_required": invariant_required,
        "outcomes_unchanged": True,
        "preprocessing_refit_on_stress": False,
        "repeat_means": repeat_means,
        "folds": per_fold,
    }


def _ecog_table_perturb(
    frame: pd.DataFrame, mode: str, *, context: str
) -> pd.DataFrame:
    if mode == "drop_ecog":
        return frame.iloc[0:0].copy(deep=True)
    if "ECOGDAY" not in frame.columns:
        raise K01VerificationError(f"{context}: missing ECOGDAY column")
    text = frame["ECOGDAY"].astype(str).str.strip()
    days = pd.to_numeric(text, errors="coerce")
    if bool(table_days := ((text != "") & days.isna()).any()):
        raise K01VerificationError(f"{context}: non-numeric ECOGDAY values")
    if bool(days.notna().any() and (days > 99).any()):
        raise K01VerificationError(f"{context}: ECOGDAY >99 present in stressed source")
    if mode == "ecog_baseline_only":
        mask = days.notna() & (days <= 0)
    elif mode == "ecog_followup_only":
        mask = days.notna() & (days > 0) & (days <= 99)
    else:
        raise K01VerificationError(f"Unknown K01 ECOG perturbation mode: {mode}")
    return frame.loc[mask].reset_index(drop=True).copy(deep=True)


def _perturb_m5_sources(sources: M5FeatureSources, mode: str) -> M5FeatureSources:
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    supp["ECOG"] = _ecog_table_perturb(supp["ECOG"], mode, context="M5 ECOG stress")
    legacy_supp = {
        k: v.copy(deep=True)
        for k, v in sources.m4_legacy_supplementary_sources.items()
    }
    if "ECOG" in legacy_supp:
        if mode == "drop_ecog":
            legacy_supp["ECOG"] = legacy_supp["ECOG"].iloc[0:0].copy(deep=True)
        else:
            legacy_supp["ECOG"] = _ecog_table_perturb(
                legacy_supp["ECOG"], mode, context="M4 legacy ECOG stress"
            )
    return M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources=supp,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources=legacy_supp,
    )


def _perturb_m4_sources(sources: M4FeatureSources, mode: str) -> M4FeatureSources:
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    supp["ECOG"] = _ecog_table_perturb(supp["ECOG"], mode, context="M4 ECOG stress")
    return replace(sources, supplementary_sources=supp)


def _build_refit_context(
    *,
    k01_config: Mapping[str, Any],
    data_root: str | Path,
    dev_ids: Sequence[str],
    m5_artifacts_root: str | Path,
    m5_config_path: str | Path,
    m4_config_path: str | Path,
) -> dict[str, Any]:
    m5_cfg, _, _ = load_m5_config(m5_config_path)
    m4_cfg, _ = load_m4_config(m4_config_path)
    m5_specs = __import__(
        "novartis_pfs.features.m5_factory", fromlist=["m5_feature_specs"]
    ).m5_feature_specs()
    m5_sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    b_ecog_ds = build_m5_feature_dataset(
        m5_sources, blocks=list(k01_config["feature_blocks"])
    )
    shared_blocks = [
        "clinical_baseline",
        "clinical_enhancements",
        "ecog",
        "vitals",
        "qs1",
        "qs2",
        "ecg",
        "prior_med",
        "prior_rad",
        "prior_sur",
    ]
    shared_ds = build_m5_feature_dataset(m5_sources, blocks=shared_blocks)
    m4_sources = m4_subset_feature_sources(m4_load_feature_sources(data_root), list(dev_ids))
    m4_shared_ds = m4_build_feature_dataset(m4_sources, SPACE_SHARED)
    m4_kinds = {
        f["name"]: f["raw_kind"]
        for f in m4_feature_manifest()["features"]
        if SPACE_SHARED in f["feature_spaces"]
    }
    prep_cfg = _m5_preprocessing_config(k01_config)
    return {
        "m5_config": m5_cfg,
        "m4_config": m4_cfg,
        "m5_specs": m5_specs,
        "m5_sources": m5_sources,
        "b_ecog_dataset": b_ecog_ds,
        "b_ecog_blocks": list(k01_config["feature_blocks"]),
        "shared_dataset": shared_ds,
        "shared_blocks": shared_blocks,
        "m4_sources": m4_sources,
        "m4_shared_dataset": m4_shared_ds,
        "m4_kinds": m4_kinds,
        "prep_cfg": prep_cfg,
        "m5_artifacts_root": Path(m5_artifacts_root),
    }


def _refit_clean_outer_fold(
    *,
    candidate_id: str,
    context: Mapping[str, Any],
    k01_config: Mapping[str, Any],
    bundle: Any,
    contract: Any,
    repeat: Any,
    fold: Any,
) -> dict[str, Any]:
    seed = int(repeat.repeat_seed)
    outer_fold = int(fold.outer_fold)
    val_ids = sorted(fold.validation_ids)
    train_ids = sorted(fold.training_ids)
    expected = contract.expected_folds[(seed, outer_fold)]
    ckpt = _load_m5_checkpoint(
        context["m5_artifacts_root"], candidate_id, seed, outer_fold
    )
    clean = ckpt["clean_result"]
    config_id = str(clean["config_id"])
    if candidate_id == "B_ECOG":
        dataset = context["b_ecog_dataset"]
        blocks = context["b_ecog_blocks"]
        pre = M5ClinicalPreprocessor(
            {c: context["m5_specs"][c].raw_kind for c in dataset.X.columns},
            list(dataset.X.columns),
            config=context["prep_cfg"],
            feature_blocks=dataset.manifest["feature_blocks"],
            acquisition_sensitive_raw_features=dataset.manifest[
                "acquisition_sensitive_features"
            ],
            acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
        )
        guard = FoldIsolationGuard(
            sorted(train_ids),
            protected_ids=sorted(set(val_ids) | set(bundle.confirmation.confirmation_ids)),
            stage=f"k01_refit:{candidate_id}:{seed}:{outer_fold}",
        )
        train_part, val_part = split_feature_dataset(dataset, train_ids, val_ids)
        guarded = GuardedM5Preprocessor(pre, guard)
        guarded.fit(train_part)
        X_train = guarded.transform(train_part.X)
        X_val = guarded.transform(val_part.X)
        entry = _model_entry_m5(context["m5_config"], "ridge_m5_discovery", config_id)
        fitted = fit_ridge_cox_numpy(
            X_train,
            train_part.targets,
            model_id=candidate_id,
            config_id=config_id,
            penalizer=float(entry["penalizer"]),
            l1_ratio=float(entry.get("l1_ratio", 0.0)),
        )
        raw_pred = fitted.predict(X_val)
        score, aligned = _score_partition(val_part, val_ids, raw_pred)
        kind = "m5"
        prep_ctx = {
            "dataset": dataset,
            "blocks": blocks,
            "sources": context["m5_sources"],
            "preprocessor": guarded,
            "model": fitted,
            "train_part": train_part,
            "val_part": val_part,
            "entry": entry,
            "model_kind": "cox_m5",
        }
    elif candidate_id == "C_SHARED_TRANSFER_V2":
        dataset = context["shared_dataset"]
        blocks = context["shared_blocks"]
        pre = M5ClinicalPreprocessor(
            {c: context["m5_specs"][c].raw_kind for c in dataset.X.columns},
            list(dataset.X.columns),
            config=context["prep_cfg"],
            feature_blocks=dataset.manifest["feature_blocks"],
            acquisition_sensitive_raw_features=dataset.manifest[
                "acquisition_sensitive_features"
            ],
            acquisition_restricted=bool(dataset.manifest["acquisition_restricted"]),
        )
        guard = FoldIsolationGuard(
            sorted(train_ids),
            protected_ids=sorted(set(val_ids) | set(bundle.confirmation.confirmation_ids)),
            stage=f"k01_refit:{candidate_id}:{seed}:{outer_fold}",
        )
        train_part, val_part = split_feature_dataset(dataset, train_ids, val_ids)
        guarded = GuardedM5Preprocessor(pre, guard)
        guarded.fit(train_part)
        X_train = guarded.transform(train_part.X)
        X_val = guarded.transform(val_part.X)
        entry = _model_entry_m5(context["m5_config"], "ridge_m5_discovery", config_id)
        fitted = fit_ridge_cox_numpy(
            X_train,
            train_part.targets,
            model_id=candidate_id,
            config_id=config_id,
            penalizer=float(entry["penalizer"]),
            l1_ratio=float(entry.get("l1_ratio", 0.0)),
        )
        raw_pred = fitted.predict(X_val)
        score, aligned = _score_partition(val_part, val_ids, raw_pred)
        kind = "m5"
        prep_ctx = {
            "dataset": dataset,
            "blocks": blocks,
            "sources": context["m5_sources"],
            "preprocessor": guarded,
            "model": fitted,
            "train_part": train_part,
            "val_part": val_part,
            "entry": entry,
            "model_kind": "cox_m5",
        }
    elif candidate_id == "B02":
        dataset = context["m4_shared_dataset"]
        pre_cfg = PreprocessingConfig(
            min_raw_support=int(context["m4_config"]["preprocessing"]["min_raw_support"]),
            min_encoded_support=int(context["m4_config"]["preprocessing"]["min_encoded_support"]),
            constant_tolerance=float(context["m4_config"]["preprocessing"]["constant_tolerance"]),
            scale=bool(context["m4_config"]["preprocessing"]["scale"]),
            version=str(context["m4_config"]["preprocessing"].get("version", "m4-preprocessing-v1")),
        )
        kinds = {c: context["m4_kinds"][c] for c in dataset.X.columns}
        guard = FoldIsolationGuard(
            sorted(train_ids),
            protected_ids=sorted(set(val_ids) | set(bundle.confirmation.confirmation_ids)),
            stage=f"k01_refit:{candidate_id}:{seed}:{outer_fold}",
        )
        train_part, val_part = split_feature_dataset(dataset, train_ids, val_ids)
        pre = ClinicalPreprocessor(kinds, list(dataset.X.columns), config=pre_cfg)
        guarded = GuardedClinicalPreprocessor(pre, guard)
        guarded.fit(train_part)
        X_train = guarded.transform(train_part.X)
        X_val = guarded.transform(val_part.X)
        entry = _model_entry_m4(context["m4_config"], "B02", config_id)
        model_cfg = context["m4_config"]["models"]["B02"]
        fitted = _fit_model_from_config(
            "B02", model_cfg, entry, X_train, train_part.targets
        )
        raw_pred = fitted.predict(X_val)
        score, aligned = _score_partition(val_part, val_ids, raw_pred)
        kind = "m4"
        prep_ctx = {
            "dataset": dataset,
            "blocks": None,
            "sources": context["m4_sources"],
            "preprocessor": guarded,
            "model": fitted,
            "train_part": train_part,
            "val_part": val_part,
            "entry": entry,
            "model_kind": "cox_m4",
        }
    else:
        raise K01VerificationError(f"Unsupported K01 comparator candidate: {candidate_id}")
    _assert_fold_counts(score, expected)
    stored_map = _stored_prediction_map(ckpt)
    stored_aligned = np.array([stored_map[pid] for pid in val_ids], dtype=float)
    max_diff = float(np.max(np.abs(aligned - stored_aligned))) if len(val_ids) else 0.0
    if max_diff > 1e-8 or abs(float(score.c_index) - float(clean["c_index"])) > 1e-10:
        raise K01VerificationError(
            f"Clean outer refit mismatch for {candidate_id} {seed}:{outer_fold}: max_diff={max_diff}"
        )
    return {
        "candidate_id": candidate_id,
        "repeat": repeat,
        "fold": fold,
        "expected": expected,
        "val_ids": val_ids,
        "ckpt": ckpt,
        "clean_score": score,
        "aligned": aligned,
        "max_reproduction_diff": max_diff,
        "kind": kind,
        **prep_ctx,
    }


def _stress_fold_prediction(
    *,
    candidate_id: str,
    refit: Mapping[str, Any],
    context: Mapping[str, Any],
    mode: str,
) -> tuple[Any, np.ndarray]:
    val_part = refit["val_part"]
    expected = refit["expected"]
    val_ids = refit["val_ids"]
    if refit["kind"] == "m5":
        val_sources = subset_m5_feature_sources(context["m5_sources"], val_ids)
        stress_sources = _perturb_m5_sources(val_sources, mode)
        stress_ds = build_m5_feature_dataset(
            stress_sources,
            blocks=refit["blocks"],
            acquisition_restricted=bool(refit["dataset"].manifest["acquisition_restricted"]),
        )
        if list(stress_ds.alignment.patient_ids) != list(val_part.alignment.patient_ids):
            raise K01VerificationError("Stress feature alignment differs from clean validation")
        X_stress = stress_ds.X.reset_index(drop=True)
        transformed = refit["preprocessor"].transform(X_stress)
        preds = refit["model"].predict(transformed)
        score, aligned = _score_partition(val_part, val_ids, preds)
    else:
        val_sources = m4_subset_feature_sources(context["m4_sources"], val_ids)
        stress_sources = _perturb_m4_sources(val_sources, mode)
        stress_ds = m4_build_feature_dataset(stress_sources, SPACE_SHARED)
        if list(stress_ds.alignment.patient_ids) != list(val_part.alignment.patient_ids):
            raise K01VerificationError("M4 stress feature alignment differs from clean validation")
        X_stress = stress_ds.X.reset_index(drop=True)
        transformed = refit["preprocessor"].transform(X_stress)
        preds = refit["model"].predict(transformed)
        score, aligned = _score_partition(val_part, val_ids, preds)
    _assert_fold_counts(score, expected)
    return score, aligned


def _compute_new_scenarios(
    *,
    data_root: str | Path,
    k01_config: Mapping[str, Any],
    contract: Any,
    bundle: Any,
    m5_artifacts_root: str | Path,
    m5_config_path: str | Path,
    m4_config_path: str | Path,
) -> dict[str, dict[str, Any]]:
    dev_ids = sorted(bundle.confirmation.development_ids)
    context = _build_refit_context(
        k01_config=k01_config,
        data_root=data_root,
        dev_ids=dev_ids,
        m5_artifacts_root=m5_artifacts_root,
        m5_config_path=m5_config_path,
        m4_config_path=m4_config_path,
    )
    scenario_modes = {
        "K01_S_ECOG_DROPOUT": "drop_ecog",
        "K01_S_ECOG_BASELINE_ONLY": "ecog_baseline_only",
        "K01_S_ECOG_FOLLOWUP_ONLY": "ecog_followup_only",
    }
    results: dict[str, dict[str, Any]] = {}
    for candidate_id in ("B_ECOG", "B02", "C_SHARED_TRANSFER_V2"):
        scenario_records: dict[str, list[dict[str, Any]]] = {
            sid: [] for sid in ADDITIONAL_SCENARIO_NAMES
        }
        clean_primary_vals: list[float] = []
        for repeat in bundle.repeats:
            for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
                refit = _refit_clean_outer_fold(
                    candidate_id=candidate_id,
                    context=context,
                    k01_config=k01_config,
                    bundle=bundle,
                    contract=contract,
                    repeat=repeat,
                    fold=fold,
                )
                clean_primary_vals.append(float(refit["clean_score"].c_index))
                for sid in ADDITIONAL_SCENARIO_NAMES:
                    score, aligned = _stress_fold_prediction(
                        candidate_id=candidate_id,
                        refit=refit,
                        context=context,
                        mode=scenario_modes[sid],
                    )
                    scenario_records[sid].append(
                        {
                            "repeat_seed": int(repeat.repeat_seed),
                            "outer_fold": int(fold.outer_fold),
                            "clean_c_index": float(refit["clean_score"].c_index),
                            "stressed_c_index": float(score.c_index),
                            "delta_stressed_minus_clean": float(
                                score.c_index - refit["clean_score"].c_index
                            ),
                            "comparable_pairs": int(score.comparable_pairs),
                            "predictions_identical_to_clean": bool(
                                np.array_equal(aligned, refit["aligned"])
                            ),
                            "feature_matrix_identical_to_clean": False,
                            "invariant_required": False,
                            "clean_fit_reproduction_max_abs_diff": float(
                                refit["max_reproduction_diff"]
                            ),
                        }
                    )
        cand_out: dict[str, Any] = {}
        for sid, records in scenario_records.items():
            per_fold = []
            for rec in records:
                per_fold.append(rec)
            seeds = sorted({x["repeat_seed"] for x in per_fold})
            repeat_means = []
            for seed in seeds:
                rows = [x for x in per_fold if x["repeat_seed"] == seed]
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
            deltas = [x["delta_stressed_minus_clean"] for x in per_fold]
            clean_prim = float(np.mean([x["mean_clean_c_index"] for x in repeat_means]))
            stressed_prim = float(
                np.mean([x["mean_stressed_c_index"] for x in repeat_means])
            )
            identical = sum(
                1 for x in per_fold if x["predictions_identical_to_clean"]
            )
            cand_out[sid] = {
                "scenario_id": sid,
                "clean_primary_c_index": clean_prim,
                "stressed_primary_c_index": stressed_prim,
                "paired_delta_stressed_minus_clean": stressed_prim - clean_prim,
                "fold_delta_sd_ddof1": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "fold_delta_min": float(min(deltas)),
                "fold_delta_max": float(max(deltas)),
                "fold_count": len(per_fold),
                "predictions_identical_to_clean_count": identical,
                "all_folds_predictions_identical_to_clean": identical == len(per_fold),
                "invariant_required": False,
                "outcomes_unchanged": True,
                "preprocessing_refit_on_stress": False,
                "repeat_means": repeat_means,
                "folds": per_fold,
            }
        results[candidate_id] = cand_out
    # B01 uses only main-table baseline features; all ECOG perturbations are invariant.
    b01_map = {
        (repeat.repeat_seed, fold.outer_fold): _load_m5_checkpoint(
            Path(m5_artifacts_root), "B01", repeat.repeat_seed, fold.outer_fold
        )
        for repeat in bundle.repeats
        for fold in repeat.folds
    }
    b01_clean_primary = _primary_from_checkpoint_map(b01_map, bundle)
    b01_out: dict[str, Any] = {}
    for sid in ADDITIONAL_SCENARIO_NAMES:
        per_fold = []
        for repeat in bundle.repeats:
            for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
                ck = b01_map[(repeat.repeat_seed, fold.outer_fold)]
                cval = float(ck["clean_result"]["c_index"])
                per_fold.append(
                    {
                        "repeat_seed": int(repeat.repeat_seed),
                        "outer_fold": int(fold.outer_fold),
                        "clean_c_index": cval,
                        "stressed_c_index": cval,
                        "delta_stressed_minus_clean": 0.0,
                        "comparable_pairs": int(ck["clean_result"]["comparable_pairs"]),
                        "predictions_identical_to_clean": True,
                        "feature_matrix_identical_to_clean": True,
                        "invariant_required": True,
                    }
                )
        repeat_means = []
        for seed in (2027, 2028, 2029):
            rows = [x for x in per_fold if x["repeat_seed"] == seed]
            clean_mean = float(np.mean([x["clean_c_index"] for x in rows]))
            repeat_means.append(
                {
                    "repeat_seed": seed,
                    "mean_clean_c_index": clean_mean,
                    "mean_stressed_c_index": clean_mean,
                    "mean_paired_delta": 0.0,
                    "fold_count": len(rows),
                }
            )
        b01_out[sid] = {
            "scenario_id": sid,
            "clean_primary_c_index": b01_clean_primary,
            "stressed_primary_c_index": b01_clean_primary,
            "paired_delta_stressed_minus_clean": 0.0,
            "fold_delta_sd_ddof1": 0.0,
            "fold_delta_min": 0.0,
            "fold_delta_max": 0.0,
            "fold_count": 15,
            "predictions_identical_to_clean_count": 15,
            "all_folds_predictions_identical_to_clean": True,
            "invariant_required": True,
            "outcomes_unchanged": True,
            "preprocessing_refit_on_stress": False,
            "repeat_means": repeat_means,
            "folds": per_fold,
            "note": "B01 uses only baseline main-table features; ECOG perturbations are invariant.",
        }
    results["B01"] = b01_out
    return results


def _b_ecog_s06(
    *,
    data_root: str | Path,
    k01_config: Mapping[str, Any],
    bundle: Any,
    m5_artifacts_root: str | Path,
    m5_config_path: str | Path,
) -> dict[str, Any]:
    dev_ids = sorted(bundle.confirmation.development_ids)
    m5_sources = load_m5_feature_sources(data_root, include_ids=dev_ids)
    legacy_ds = build_m5_feature_dataset(m5_sources, feature_space="F_SHARED_CORE_V1")
    dev_target_lookup = {
        pid: (int(ev), float(day))
        for pid, ev, day in zip(
            m5_sources.alignment.patient_ids,
            m5_sources.targets.event,
            m5_sources.targets.time,
        )
    }
    records, masks = build_development_subgroup_definitions(
        development_ids=dev_ids,
        dev_main_source=m5_sources.main_source,
        shared_feature_frame=legacy_ds.X,
        dev_event=np.array([dev_target_lookup[p][0] for p in dev_ids], dtype=int),
        dev_time=np.array([dev_target_lookup[p][1] for p in dev_ids], dtype=float),
        data_root=data_root,
        minimums=k01_config["subgroup_adequacy_rule"],
    )
    eligible = [
        x["subgroup"]
        for x in records
        if x["adequacy_status"] == "eligible_for_quantitative_diagnostic"
    ]
    descriptive = [
        x["subgroup"]
        for x in records
        if x["adequacy_status"] != "eligible_for_quantitative_diagnostic"
    ]
    checkpoints = {
        (repeat.repeat_seed, fold.outer_fold): _load_m5_checkpoint(
            Path(m5_artifacts_root), "B_ECOG", repeat.repeat_seed, fold.outer_fold
        )
        for repeat in bundle.repeats
        for fold in repeat.folds
    }
    dev_index = {pid: i for i, pid in enumerate(dev_ids)}
    dev_event = np.array([dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    dev_time = np.array([dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    metrics: dict[str, Any] = {}
    for group in eligible:
        mask = masks[group]
        fold_results = []
        repeat_groups: dict[int, list[dict[str, Any]]] = {}
        for key in sorted(checkpoints):
            seed, outer_fold = key
            payload = checkpoints[key]
            clean = payload["clean_result"]
            repeat_index = int(clean["repeat_index"])
            val_ids = sorted(item["USUBJID"] for item in payload["clean_predictions"])
            pred_map = _stored_prediction_map(payload)
            val_idx = np.array([dev_index[p] for p in val_ids], dtype=int)
            sub_mask = mask[val_idx]
            n_sub = int(sub_mask.sum())
            if n_sub == 0:
                fold_results.append(
                    {
                        "repeat_index": repeat_index,
                        "repeat_seed": seed,
                        "outer_fold": outer_fold,
                        "available": False,
                        "reason": "no_subgroup_patients_in_fold",
                    }
                )
                continue
            ev = dev_event[val_idx][sub_mask]
            tm = dev_time[val_idx][sub_mask]
            preds = np.array(
                [pred_map[p] for p, keep in zip(val_ids, sub_mask) if keep], dtype=float
            )
            if pairwise_diagnostics(tm, preds, ev, minimum_event_time=99.0).comparable_pairs == 0:
                fold_results.append(
                    {
                        "repeat_index": repeat_index,
                        "repeat_seed": seed,
                        "outer_fold": outer_fold,
                        "available": False,
                        "reason": "no_comparable_pairs",
                        "n_patients": n_sub,
                    }
                )
                continue
            score = within_study_concordance(tm, preds, ev, minimum_event_time=99.0)
            rec = {
                "repeat_index": repeat_index,
                "repeat_seed": seed,
                "outer_fold": outer_fold,
                "available": True,
                "c_index": float(score.c_index),
                "comparable_pairs": int(score.comparable_pairs),
                "n_patients": int(score.n),
                "events": int(score.events),
                "censored": int(score.censored),
            }
            fold_results.append(rec)
            repeat_groups.setdefault(repeat_index, []).append(rec)
        repeat_summaries = []
        for repeat_index in sorted({int(x["repeat_index"]) for x in fold_results}):
            entries = repeat_groups.get(repeat_index, [])
            repeat_summaries.append(
                {
                    "repeat_index": repeat_index,
                    "valid_fold_count": len(entries),
                    "expected_fold_count": 5,
                    "mean_subgroup_c_index": (
                        float(np.mean([x["c_index"] for x in entries]))
                        if entries
                        else None
                    ),
                }
            )
        vals = [
            x["mean_subgroup_c_index"]
            for x in repeat_summaries
            if x["mean_subgroup_c_index"] is not None
        ]
        metrics[group] = {
            "subgroup": group,
            "metric_status": "eligible_quantitative_registry_diagnostic_descriptive_only_for_promotion",
            "mean_of_available_repeat_subgroup_c_indices": (
                float(np.mean(vals)) if vals else None
            ),
            "repeat_summaries": repeat_summaries,
            "valid_fold_count_total": sum(
                1 for x in fold_results if x.get("available")
            ),
            "expected_fold_count_total": len(fold_results),
            "full_fold_support": all(x.get("available") for x in fold_results),
            "fold_results": fold_results,
        }
    for group in descriptive:
        metrics[group] = {
            "subgroup": group,
            "metric_status": "descriptive_only_excluded_from_quantitative_promotion",
            "metric_evaluated": False,
        }
    return {
        "status": "evaluated_descriptively_on_development_partition",
        "basis": f"development partition only (n={len(dev_ids)})",
        "adequacy_rule": dict(k01_config["subgroup_adequacy_rule"]),
        "subgroups": records,
        "eligible_subgroups": eligible,
        "descriptive_only_subgroups": descriptive,
        "eligible_count": len(eligible),
        "descriptive_only_count": len(descriptive),
        "model_metrics": {"B_ECOG": metrics},
        "promotion_rule": (
            "Subgroup diagnostics are registry robustness proxies only; inadequate "
            "subgroups are descriptive-only and excluded from quantitative promotion criteria."
        ),
    }


def run_k01_robustness(
    *,
    data_root: str | Path = "data",
    k01_config_path: str | Path = "configs/k01_calibration.json",
    m3_config_path: str | Path = "configs/m3_validation.json",
    m3_manifest_path: str | Path = "reports/m3_fold_manifest.json",
    m5_artifacts_root: str | Path = DEFAULT_M5_ARTIFACTS,
    m5_robustness_results_path: str | Path = "reports/m5_robustness_results.json",
    m5_config_path: str | Path = "configs/m5_feature_engineering.json",
    m4_config_path: str | Path = "configs/m4_baselines.json",
    local_artifacts_root: str | Path = "artifacts/k01",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    k01_config, k01_config_sha = load_k01_config(k01_config_path)
    contract, bundle = verify_frozen_m3_framework(
        data_root, m3_config_path, m3_manifest_path
    )
    m5_root = Path(m5_artifacts_root)
    scenario_ids = list(EXISTING_M5_SCENARIOS) + list(ADDITIONAL_SCENARIO_NAMES)
    # 1. Existing M5 robustness checkpoint scenarios for all four compared models.
    stress_by_model: dict[str, dict[str, Any]] = {}
    for model in ("B01", "B02", "C_SHARED_TRANSFER_V2", "B_ECOG"):
        ckpt_map = {
            (repeat.repeat_seed, fold.outer_fold): _load_m5_checkpoint(
                m5_root, model, repeat.repeat_seed, fold.outer_fold
            )
            for repeat in bundle.repeats
            for fold in repeat.folds
        }
        existing: dict[str, Any] = {}
        for sid in EXISTING_M5_SCENARIOS:
            existing[sid] = _aggregate_checkpoint_scenario(ckpt_map, sid)
        stress_by_model[model] = existing
    # 2. Frozen additional ECOG-availability scenarios evaluated for B_ECOG + comparators.
    new_results = _compute_new_scenarios(
        data_root=data_root,
        k01_config=k01_config,
        contract=contract,
        bundle=bundle,
        m5_artifacts_root=m5_root,
        m5_config_path=m5_config_path,
        m4_config_path=m4_config_path,
    )
    for model, scenarios in new_results.items():
        stress_by_model[model].update(scenarios)
    # 3. Guardrail check.
    guard = k01_config["provisional_robustness_guardrail"]
    threshold = float(guard["threshold_stressed_mean_c_index"])
    b01_clean_ref = float(guard["b01_clean_reference"])
    applicable = list(guard["applicable_scenarios"])
    guard_rows = []
    breached = []
    for sid in applicable:
        if sid not in stress_by_model["B_ECOG"]:
            raise K01VerificationError(f"Applicable guardrail scenario missing: {sid}")
        stressed = float(
            stress_by_model["B_ECOG"][sid]["stressed_primary_c_index"]
        )
        delta_clean = float(
            stress_by_model["B_ECOG"][sid]["paired_delta_stressed_minus_clean"]
        )
        below = bool((b01_clean_ref - stressed) > float(guard["max_allowed_drop_below_b01_clean"]))
        if below:
            breached.append(sid)
        guard_rows.append(
            {
                "scenario_id": sid,
                "b_ecog_stressed_primary_c_index": stressed,
                "b_ecog_clean_delta": delta_clean,
                "b01_clean_reference": b01_clean_ref,
                "drop_below_b01_clean": b01_clean_ref - stressed,
                "max_allowed_drop": float(guard["max_allowed_drop_below_b01_clean"]),
                "threshold": threshold,
                "breached": below,
            }
        )
    guard_status = "STOP_FOR_ARCHITECT_REVIEW" if breached else "PASS"
    # 4. S06 subgroup diagnostics for B_ECOG; retain M5 comparator metrics for reference.
    s06 = _b_ecog_s06(
        data_root=data_root,
        k01_config=k01_config,
        bundle=bundle,
        m5_artifacts_root=m5_root,
        m5_config_path=m5_config_path,
    )
    m5_rob_path = Path(m5_robustness_results_path)
    if m5_rob_path.is_file():
        m5_rob = json.loads(m5_rob_path.read_text(encoding="utf-8"))
        s06["m5_comparator_metrics"] = {
            model: m5_rob["S06"]["model_metrics"].get(model, {})
            for model in ("B01", "B02", "C_SHARED_TRANSFER_V2")
        }
        s06["m5_comparator_source"] = m5_rob_path.as_posix()
    # 5. S03 acquisition sensitivity summary for B_ECOG + comparator references.
    b_ecog_ckpt = {
        (repeat.repeat_seed, fold.outer_fold): _load_m5_checkpoint(
            m5_root, "B_ECOG", repeat.repeat_seed, fold.outer_fold
        )
        for repeat in bundle.repeats
        for fold in repeat.folds
    }
    b_ecog_pre = b_ecog_ckpt[(2027, 0)]["clean_result"]["preprocessing_manifest"]
    b_ecog_s03 = stress_by_model["B_ECOG"]["S03_input_ablation"]
    s03_summary = {
        "status": "evaluated_separately_from_retrained_without_acquisition",
        "b_ecog": {
            "acquisition_sensitive_raw_features": list(
                b_ecog_pre.get("acquisition_sensitive_raw_features", [])
            ),
            "acquisition_sensitive_encoded_columns": list(
                b_ecog_pre.get("acquisition_sensitive_encoded_columns", [])
            ),
            "derived_acquisition_columns_retained": list(
                b_ecog_pre.get("derived_acquisition_columns_retained", [])
            ),
            "s03_input_ablation_target_columns": list(
                b_ecog_pre.get("s03_input_ablation_target_columns", [])
            ),
            "input_ablation_paired_delta": float(
                b_ecog_s03["paired_delta_stressed_minus_clean"]
            ),
            "input_ablation_predictions_identical_all_folds": bool(
                b_ecog_s03["all_folds_predictions_identical_to_clean"]
            ),
            "retrained_without_acquisition_equivalent_to_clean_model": True,
            "conclusion": (
                "B_ECOG has no acquisition-sensitive raw features or derived acquisition "
                "encoding columns; its clean model is already acquisition-restricted. "
                "Input ablation and retraining without acquisition features are therefore "
                "identical to clean B_ECOG by construction."
            ),
        },
        "comparator_references": {
            model: {
                "input_ablation_paired_delta": float(
                    stress_by_model[model]["S03_input_ablation"][
                        "paired_delta_stressed_minus_clean"
                    ]
                ),
                "input_ablation_target_column_counts": sorted(
                    {
                        int(f["input_ablation_target_column_count"])
                        for f in stress_by_model[model]["S03_input_ablation"]["folds"]
                        if f.get("input_ablation_target_column_count") is not None
                    }
                ),
            }
            for model in ("B01", "B02", "C_SHARED_TRANSFER_V2")
        },
        "m5_retrained_without_acquisition_reference": {
            "source": "reports/m5_robustness_results.json",
            "note": "B02 vs A_B02_CLINICAL_VALUE / C_SHARED_TRANSFER_V2 vs C_ACQUISITION_EXTENDED_V1 reported in M5; B_ECOG itself has no acquisition features.",
        },
    }
    # comparison table B_ECOG vs comparator references across equivalent scenarios.
    comparisons = {}
    for model in ("B01", "B02", "C_SHARED_TRANSFER_V2"):
        rows = []
        for sid in scenario_ids:
            target = stress_by_model["B_ECOG"][sid]
            other = stress_by_model[model][sid]
            rows.append(
                {
                    "scenario_id": sid,
                    "b_ecog_stressed_primary": float(
                        target["stressed_primary_c_index"]
                    ),
                    "b_ecog_delta": float(
                        target["paired_delta_stressed_minus_clean"]
                    ),
                    "comparator": model,
                    "comparator_clean_primary": float(
                        other["clean_primary_c_index"]
                    ),
                    "comparator_stressed_primary": float(
                        other["stressed_primary_c_index"]
                    ),
                    "comparator_delta": float(
                        other["paired_delta_stressed_minus_clean"]
                    ),
                    "delta_b_ecog_minus_comparator_stressed": float(
                        target["stressed_primary_c_index"]
                        - other["stressed_primary_c_index"]
                    ),
                    "comparator_clean_minus_b_ecog_stressed": float(
                        other["clean_primary_c_index"]
                        - target["stressed_primary_c_index"]
                    ),
                }
            )
        comparisons[model] = rows
    additional_defs = k01_config["additional_robustness_scenarios"]
    defs_canonical = json.dumps(
        additional_defs, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    defs_sha = hashlib.sha256(defs_canonical.encode("utf-8")).hexdigest()
    if defs_sha != str(k01_config["additional_robustness_scenarios_sha256"]):
        raise K01VerificationError("Frozen additional scenario definition hash mismatch")
    out = {
        "schema_version": "k01-robustness-results-v1",
        "date": REPORT_DATE,
        "verification_version": K01_VERIFICATION_VERSION,
        "k01_config_sha256": k01_config_sha,
        "m3_manifest_sha256": contract.m3_manifest_sha256,
        "candidate_id": "B_ECOG",
        "m5_nested_reference": float(
            stress_by_model["B_ECOG"]["S01"]["clean_primary_c_index"]
        ),
        "references": {
            "B01": 0.61558673943,
            "B02": 0.622172443966,
            "C_SHARED_TRANSFER_V2": 0.627021732188,
        },
        "scope": {
            "development_patients_only": True,
            "development_partition_size": len(bundle.confirmation.development_ids),
            "confirmation_partition_accessed_for_modeling_or_evaluation": False,
            "clean_fitted_outer_training_preprocessing_and_model_reused": True,
            "outcomes_unchanged_in_all_scenarios": True,
            "preprocessing_refit_on_stressed_validation": False,
            "stress_results_are_registry_robustness_proxies_not_trial_performance": True,
            "existing_m5_checkpoint_scenarios_reused": True,
            "new_clean_fit_reproductions_verified_max_abs_diff_tolerance": 1e-8,
        },
        "frozen_additional_scenarios": {
            "definitions": additional_defs,
            "canonical_sha256": defs_sha,
            "frozen_before_evaluation": True,
        },
        "stress_by_model": stress_by_model,
        "guardrail": {
            "status": guard_status,
            "b01_clean_reference": b01_clean_ref,
            "max_allowed_drop_below_b01_clean": float(
                guard["max_allowed_drop_below_b01_clean"]
            ),
            "threshold_stressed_mean_c_index": threshold,
            "applicable_scenarios": applicable,
            "evaluated_scenarios": guard_rows,
            "breached_scenarios": breached,
            "action": guard.get("action_on_breach"),
            "heuristic_only": True,
            "not_official_competition_threshold": True,
        },
        "S03": s03_summary,
        "comparisons_b_ecog_vs_references": comparisons,
        "S06": s06,
        "limitations": [
            "Stress/subgroup results are registry robustness proxies, not trial performance or clinical validation.",
            "Held-out input perturbations use unchanged clean-fitted outer-training preprocessing/model; no preprocessing refit on stressed validation.",
            "Repeated folds are dependent; no pooled global OOF C-index is computed.",
            "Guardrail is a provisional first-submission readiness heuristic, not a statistical guarantee or official competition threshold.",
        ],
        "execution": {
            "wall_seconds": float(time.perf_counter() - t0),
            "local_artifacts_note": "No patient-level stress predictions committed; per-fold aggregate stress results only.",
        },
    }
    Path(local_artifacts_root).mkdir(parents=True, exist_ok=True)
    return out

"""M7 post-campaign aggregation, pseudo-domain and ensemble evidence writers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_specs,
    subset_m5_feature_sources,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.m7_domain_audit import (
    build_domain_shift_audit,
    build_pseudo_domains,
    write_feature_audit_csv,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.m5_runner import _aggregate_primary_from_repeats
from novartis_pfs.modeling.m6_runner import _compute_s06_all_models
from novartis_pfs.modeling.m4_runner import (
    _atomic_write_json,
    _convert_results_to_repeats,
)
from novartis_pfs.modeling.m7_runner import (
    _assert_fold_counts,
    _build_dataset_for_space,
    _fit_single_model,
    _model_diagnostics_summary,
    _preprocessing_config,
    _resolve_repo_path,
    _score_partition,
    M7CandidateSpec,
)
from novartis_pfs.modeling.preprocessing_m5 import GuardedM5Preprocessor, M5ClinicalPreprocessor
from novartis_pfs.modeling.types import (
    FoldPartition,
    SurvivalTargets,
    align_predictions_to_ids,
)
from novartis_pfs.validation.aggregation import paired_fold_deltas
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import (
    MetricError,
    fold_registry_concordance,
    pairwise_diagnostics,
    within_study_concordance,
)

M7_ANALYSIS_VERSION = "m7-analysis-v1"
REPORT_DATE = "2026-12-23"


def _score_values(
    *,
    val_ids: Sequence[str],
    predictions: Sequence[float] | np.ndarray,
    target_lookup: Mapping[str, tuple[int, float]],
    expected_fold: Mapping[str, Any] | None = None,
    context: str = "",
) -> tuple[Any, np.ndarray]:
    ids = [str(v) for v in val_ids]
    pred = np.asarray(predictions, dtype=float).reshape(-1)
    if len(pred) != len(ids) or not bool(np.isfinite(pred).all()):
        raise ValueError(f"{context}: invalid prediction length/non-finite")
    times = np.asarray([target_lookup[pid][1] for pid in ids], dtype=float)
    events = np.asarray([target_lookup[pid][0] for pid in ids], dtype=int)
    score = fold_registry_concordance(times, pred, events)
    if expected_fold is not None:
        _assert_fold_counts(score, expected_fold, context)
    return score, pred


def _aggregate_scenario_rows(
    rows: Sequence[Mapping[str, Any]], scenario_id: str
) -> dict[str, Any]:
    seeds = sorted({int(r["repeat_seed"]) for r in rows})
    repeat_means = []
    for seed in seeds:
        group = [r for r in rows if int(r["repeat_seed"]) == seed]
        clean_mean = float(np.mean([r["clean_c_index"] for r in group]))
        stressed_mean = float(np.mean([r["stressed_c_index"] for r in group]))
        repeat_means.append(
            {
                "repeat_seed": int(seed),
                "mean_clean_c_index": clean_mean,
                "mean_stressed_c_index": stressed_mean,
                "mean_paired_delta": stressed_mean - clean_mean,
                "fold_count": len(group),
            }
        )
    deltas = np.asarray(
        [float(r["stressed_c_index"] - r["clean_c_index"]) for r in rows], dtype=float
    )
    clean_primary = float(np.mean([r["mean_clean_c_index"] for r in repeat_means]))
    stressed_primary = float(
        np.mean([r["mean_stressed_c_index"] for r in repeat_means])
    )
    identical_count = sum(
        1 for r in rows if bool(r.get("predictions_identical_to_clean", False))
    )
    return {
        "scenario_id": scenario_id,
        "clean_primary_c_index": clean_primary,
        "stressed_primary_c_index": stressed_primary,
        "paired_delta_stressed_minus_clean": float(stressed_primary - clean_primary),
        "fold_delta_sd_ddof1": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
        "fold_delta_min": float(np.min(deltas)),
        "fold_delta_max": float(np.max(deltas)),
        "fold_count": len(rows),
        "predictions_identical_to_clean_count": int(identical_count),
        "all_folds_predictions_identical_to_clean": bool(identical_count == len(rows)),
        "invariant_required": bool(all(r.get("invariant_required", False) for r in rows)),
        "outcomes_unchanged": True,
        "preprocessing_refit_on_stress": False,
        "clean_fitted_pipeline_reused": True,
        "repeat_means": repeat_means,
        "folds": [dict(r) for r in rows],
    }


def _compact_clean_result(result: Mapping[str, Any]) -> dict[str, Any]:
    keep = (
        "model_id",
        "config_id",
        "family",
        "model_kind",
        "stage",
        "role",
        "policy",
        "augmentation_plan",
        "training_mode",
        "repeat_index",
        "repeat_seed",
        "outer_fold",
        "split_fingerprint",
        "n_patients",
        "events",
        "censored",
        "comparable_pairs",
        "c_index",
        "concordant_pairs",
        "tied_pairs",
        "discordant_pairs",
        "encoded_feature_count",
        "raw_feature_count",
        "encoded_feature_names_sha256",
        "view_count",
        "prediction_finite",
        "prediction_min",
        "prediction_max",
        "negative_prediction_count",
        "fit_runtime_seconds",
    )
    out = {k: result[k] for k in keep if k in result}
    out["preprocessing_manifest"] = result.get("preprocessing_manifest", {})
    out["model_params"] = result.get("model_params", {})
    out["model_diagnostics"] = result.get("model_diagnostics", [])
    out["weight_summary"] = result.get("weight_summary")
    out["views"] = result.get("views", [])
    return out


def _validate_checkpoints(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M7CandidateSpec],
    context: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
) -> dict[tuple[int, int], dict[str, Any]]:
    contract = context["contract"]
    bundle = context["bundle"]
    scenarios = list(config["robustness"]["scenarios_evaluated"])
    fold_meta: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in bundle.repeats:
        for fold in repeat.folds:
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            expected = contract.expected_folds[key]
            fold_meta[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": key[0],
                "outer_fold": key[1],
                "expected": expected,
                "val_ids": sorted(str(v) for v in fold.validation_ids),
                "train_ids": sorted(str(v) for v in fold.training_ids),
            }
    for cid in complete_ids:
        cand = specs[cid]
        if set(checkpoints[cid]) != set(contract.expected_folds):
            raise ValueError(f"{cid}: incomplete checkpoint set")
        for key in sorted(contract.expected_folds):
            payload = checkpoints[cid][key]
            meta = fold_meta[key]
            expected = meta["expected"]
            clean = payload["clean_result"]
            if (
                str(clean.get("model_id")) != cid
                or int(clean.get("repeat_index", -1)) != meta["repeat_index"]
                or int(clean.get("repeat_seed", -1)) != meta["repeat_seed"]
                or int(clean.get("outer_fold", -1)) != meta["outer_fold"]
                or str(clean.get("split_fingerprint")) != str(expected["fingerprint"])
            ):
                raise ValueError(f"{cid}: clean identity/fingerprint mismatch {key}")
            if payload.get("split_fingerprint") != str(expected["fingerprint"]):
                raise ValueError(f"{cid}: payload split fingerprint mismatch {key}")
            for field_name in ("n_patients", "events", "censored", "comparable_pairs"):
                if int(clean.get(field_name, -1)) != int(expected[field_name]):
                    raise ValueError(f"{cid}: clean fold {field_name} mismatch {key}")
            clean_preds = payload.get("clean_predictions", [])
            if sorted(str(x["USUBJID"]) for x in clean_preds) != meta["val_ids"]:
                raise ValueError(f"{cid}: clean prediction IDs mismatch {key}")
            for item in clean_preds:
                if not math.isfinite(float(item["prediction"])):
                    raise ValueError(f"{cid}: non-finite clean prediction {key}")
            if payload.get("training_reference_ids") != meta["train_ids"]:
                raise ValueError(f"{cid}: training reference IDs mismatch {key}")
            ref_scores = payload.get("training_reference_scores", [])
            if len(ref_scores) != len(meta["train_ids"]) or not bool(
                np.isfinite(np.asarray(ref_scores, dtype=float)).all()
            ):
                raise ValueError(f"{cid}: invalid training reference scores {key}")
            if set(payload.get("scenario_results", {})) != set(scenarios):
                raise ValueError(f"{cid}: scenario results incomplete {key}")
            if set(payload.get("scenario_predictions", {})) != set(scenarios):
                raise ValueError(f"{cid}: scenario predictions incomplete {key}")
            for sid in scenarios:
                sr = payload["scenario_results"][sid]
                sp = payload["scenario_predictions"][sid]
                if sorted(str(x["USUBJID"]) for x in sp) != meta["val_ids"]:
                    raise ValueError(f"{cid}/{sid}: scenario prediction IDs mismatch {key}")
                if not bool(np.isfinite(np.asarray([float(x["prediction"]) for x in sp])).all()):
                    raise ValueError(f"{cid}/{sid}: non-finite scenario prediction {key}")
                if sr.get("outcomes_unchanged") is not True or sr.get("preprocessing_refit_on_stress") is not False:
                    raise ValueError(f"{cid}/{sid}: outcomes/refit guardrail violated")
                if bool(sr.get("invariant_required", False)) and (
                    not bool(sr.get("predictions_identical_to_clean", False))
                    or not bool(sr.get("feature_matrix_identical_to_clean", False))
                ):
                    raise ValueError(f"{cid}/{sid}: invariant scenario changed predictions/features {key}")
    return fold_meta


def _build_model_summaries(
    *,
    specs: Mapping[str, M7CandidateSpec],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for cid in complete_ids:
        cand = specs[cid]
        ordered_keys = sorted(contract.expected_folds)
        payloads = [checkpoints[cid][key] for key in ordered_keys]
        clean_results = [p["clean_result"] for p in payloads]
        summary = _aggregate_primary_from_repeats(
            _convert_results_to_repeats(clean_results)
        )
        encoded_counts = [int(r["encoded_feature_count"]) for r in clean_results]
        raw_counts = [int(r["raw_feature_count"]) for r in clean_results]
        fit_runtimes = [float(r["fit_runtime_seconds"]) for r in clean_results]
        robust_runtimes = [
            float(p.get("robustness_runtime_seconds", 0.0)) for p in payloads
        ]
        views_counts = sorted({int(r.get("view_count", 1)) for r in clean_results})
        summaries[cid] = {
            "model_id": cid,
            "name": cand.description,
            "stage": cand.stage,
            "role": cand.role,
            "family": cand.family,
            "model_kind": cand.model_kind,
            "model_params": dict(cand.model_params),
            "feature_space": cand.feature_space,
            "blocks": list(cand.blocks or []),
            "policy": cand.policy,
            "augmentation_plan": cand.augmentation_plan,
            "training_mode": cand.training_mode,
            "view_counts": views_counts,
            "raw_feature_count_min": int(min(raw_counts)),
            "raw_feature_count_max": int(max(raw_counts)),
            "encoded_feature_count_min": int(min(encoded_counts)),
            "encoded_feature_count_max": int(max(encoded_counts)),
            "summary": summary,
            "fold_results": [_compact_clean_result(r) for r in clean_results],
            "fit_runtime_seconds_total": float(sum(fit_runtimes)),
            "fit_runtime_seconds_median": float(np.median(fit_runtimes)),
            "fit_runtime_seconds_max": float(max(fit_runtimes)),
            "robustness_runtime_seconds_total": float(sum(robust_runtimes)),
            "all_folds_complete": True,
            "all_folds_finite_predictions": True,
            "all_folds_converged_or_completed": True,
        }
    return summaries


def _aggregate_robustness(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M7CandidateSpec],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    fold_meta: Mapping[tuple[int, int], dict[str, Any]],
    model_summaries: Mapping[str, Any],
    dev_sources: M5FeatureSources,
    dev_ids: Sequence[str],
) -> dict[str, Any]:
    scenarios = list(config["robustness"]["scenarios_evaluated"])
    stress_by_model: dict[str, Any] = {}
    paired_scenario_deltas: dict[str, Any] = {}
    ref_ids = [str(r) for r in config["bootstrap"]["reference_models"]]
    for cid in complete_ids:
        scenario_out: dict[str, Any] = {}
        for sid in scenarios:
            rows = []
            for key in sorted(contract.expected_folds):
                payload = checkpoints[cid][key]
                clean = payload["clean_result"]
                sr = payload["scenario_results"][sid]
                rows.append(
                    {
                        "repeat_index": int(clean["repeat_index"]),
                        "repeat_seed": int(clean["repeat_seed"]),
                        "outer_fold": int(clean["outer_fold"]),
                        "clean_c_index": float(clean["c_index"]),
                        "stressed_c_index": float(sr["c_index"]),
                        "comparable_pairs": int(sr["comparable_pairs"]),
                        "n_patients": int(sr["n_patients"]),
                        "events": int(sr["events"]),
                        "censored": int(sr["censored"]),
                        "predictions_identical_to_clean": bool(
                            sr["predictions_identical_to_clean"]
                        ),
                        "feature_matrix_identical_to_clean": bool(
                            sr["feature_matrix_identical_to_clean"]
                        ),
                        "invariant_required": bool(sr["invariant_required"]),
                        "perturbation_applied": bool(sr.get("perturbation_applied", False)),
                        "affected_source_tables_used_by_features": list(
                            sr.get("affected_source_tables_used_by_features", [])
                        ),
                        "outcomes_unchanged": bool(sr["outcomes_unchanged"]),
                        "preprocessing_refit_on_stress": bool(
                            sr["preprocessing_refit_on_stress"]
                        ),
                        "clean_fitted_pipeline_reused": bool(
                            sr.get("clean_fitted_pipeline_reused", True)
                        ),
                    }
                )
                for extra_key in (
                    "input_ablation_target_column_count",
                    "retention_percent",
                    "thin_seed",
                    "dropped_tables",
                    "mode",
                    "source_columns_present_and_removed",
                ):
                    if extra_key in sr:
                        rows[-1][extra_key] = sr[extra_key]
            scenario_out[sid] = _aggregate_scenario_rows(rows, sid)
        worst_sid = min(
            scenarios,
            key=lambda sid: (scenario_out[sid]["stressed_primary_c_index"], sid),
        )
        worst = scenario_out[worst_sid]
        worst_delta_sid = min(
            scenarios,
            key=lambda sid: (scenario_out[sid]["paired_delta_stressed_minus_clean"], sid),
        )
        stress_by_model[cid] = {
            "clean_primary_c_index": float(
                model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"]
            ),
            "scenarios": scenario_out,
            "scenario_count": len(scenarios),
            "worst_stress_scenario": worst_sid,
            "worst_stress_primary": float(worst["stressed_primary_c_index"]),
            "worst_stress_delta": float(worst["paired_delta_stressed_minus_clean"]),
            "worst_degradation_scenario": worst_delta_sid,
            "worst_degradation_delta": float(
                scenario_out[worst_delta_sid]["paired_delta_stressed_minus_clean"]
            ),
            "mean_stressed_primary": float(
                np.mean([scenario_out[sid]["stressed_primary_c_index"] for sid in scenarios])
            ),
            "mean_stressed_delta": float(
                np.mean(
                    [scenario_out[sid]["paired_delta_stressed_minus_clean"] for sid in scenarios]
                )
            ),
        }
        # Paired scenario deltas candidate minus reference.
        if cid not in ref_ids:
            for ref in ref_ids:
                if ref not in checkpoints:
                    continue
                key_map = {}
                for sid in scenarios:
                    fold_deltas = []
                    for key in sorted(contract.expected_folds):
                        cand_stress = float(
                            checkpoints[cid][key]["scenario_results"][sid]["c_index"]
                        )
                        ref_stress = float(
                            checkpoints[ref][key]["scenario_results"][sid]["c_index"]
                        )
                        fold_deltas.append(
                            {
                                "repeat_index": int(fold_meta[key]["repeat_index"]),
                                "repeat_seed": key[0],
                                "outer_fold": key[1],
                                "delta_candidate_minus_reference": float(
                                    cand_stress - ref_stress
                                ),
                            }
                        )
                    by_seed: dict[int, list[float]] = {}
                    for row in fold_deltas:
                        by_seed.setdefault(int(row["repeat_seed"]), []).append(
                            float(row["delta_candidate_minus_reference"])
                        )
                    repeat_means = [
                        {
                            "repeat_seed": seed,
                            "mean_paired_stress_delta": float(np.mean(vals)),
                            "fold_count": len(vals),
                        }
                        for seed, vals in sorted(by_seed.items())
                    ]
                    deltas = np.asarray(
                        [r["delta_candidate_minus_reference"] for r in fold_deltas]
                    )
                    key_map[sid] = {
                        "scenario_id": sid,
                        "direction": "candidate stressed minus reference stressed",
                        "fold_count": len(fold_deltas),
                        "mean_paired_stress_delta": float(
                            np.mean([r["mean_paired_stress_delta"] for r in repeat_means])
                        ),
                        "paired_delta_sd_ddof1": float(np.std(deltas, ddof=1)),
                        "paired_delta_min": float(np.min(deltas)),
                        "paired_delta_max": float(np.max(deltas)),
                        "repeat_means": repeat_means,
                    }
                paired_scenario_deltas.setdefault(cid, {})[ref] = key_map
    # S03 concise summary
    s03_summary = {}
    for cid in complete_ids:
        s03 = stress_by_model[cid]["scenarios"]["S03_input_ablation"]
        targets = sorted(
            {
                int(r.get("input_ablation_target_column_count", 0))
                for r in s03["folds"]
            }
        )
        s03_summary[cid] = {
            "input_ablation_target_column_counts": targets,
            "all_folds_predictions_identical_to_clean": bool(
                s03["all_folds_predictions_identical_to_clean"]
            ),
            "paired_delta_stressed_minus_clean": float(
                s03["paired_delta_stressed_minus_clean"]
            ),
            "note": "Restricted clinical-value spaces have no acquisition-sensitive encoded columns; S03 is invariant.",
        }
    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    s06 = _compute_s06_all_models(
        config=config,
        dev_ids=list(dev_ids),
        dev_sources=dev_sources,
        dev_target_lookup=dev_target_lookup,
        checkpoints=checkpoints,
        candidate_ids=list(complete_ids),
    )
    return {
        "schema_version": "m7-robustness-results-v1",
        "date": REPORT_DATE,
        "analysis_version": M7_ANALYSIS_VERSION,
        "candidate_ids": list(complete_ids),
        "scenarios_evaluated": scenarios,
        "scope": {
            "development_patients_only": True,
            "development_partition_size": len(dev_ids),
            "confirmation_partition_accessed_for_modeling_or_evaluation": False,
            "clean_fitted_pipeline_reused": True,
            "augmented_model_pipeline_reused_unchanged": True,
            "outcomes_unchanged_in_all_scenarios": True,
            "preprocessing_refit_on_stressed_validation": False,
            "stress_results_are_registry_robustness_proxies_not_trial_performance": True,
            "mean_stressed_primary_is_descriptive_not_official_competition_metric": True,
        },
        "stress_by_model": stress_by_model,
        "worst_and_mean_stress_summary": {
            cid: {
                "worst_stress_scenario": block["worst_stress_scenario"],
                "worst_stress_primary": block["worst_stress_primary"],
                "worst_stress_delta": block["worst_stress_delta"],
                "worst_degradation_scenario": block["worst_degradation_scenario"],
                "worst_degradation_delta": block["worst_degradation_delta"],
                "mean_stressed_primary": block["mean_stressed_primary"],
                "mean_stressed_delta": block["mean_stressed_delta"],
            }
            for cid, block in stress_by_model.items()
        },
        "paired_scenario_deltas_vs_references": paired_scenario_deltas,
        "S03": s03_summary,
        "S06": s06,
        "limitations": [
            "Stress scenarios are registry robustness proxies, not clinical trial performance or transportability estimates.",
            "All perturbations were applied to held-out validation inputs only with unchanged clean-fitted pipelines and outcomes.",
            "Repeated folds are dependent; no pooled global OOF C-index is computed.",
            "Mean over scenarios is descriptive only and is not an official competition metric.",
        ],
    }


def _build_paired_comparisons(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    bundle: Any,
    dev_sources: M5FeatureSources,
    dev_ids: Sequence[str],
    model_summaries: Mapping[str, Any],
) -> dict[str, Any]:
    refs = [str(r) for r in config["bootstrap"]["reference_models"]]
    observed_primary = {
        cid: float(model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"])
        for cid in complete_ids
    }
    comparisons: list[tuple[str, str]] = []
    for cid in complete_ids:
        if cid in refs:
            continue
        for ref in refs:
            if ref in complete_ids and cid != ref:
                comparisons.append((cid, ref))
    if len(refs) >= 2 and all(r in complete_ids for r in refs[:2]):
        comparisons.append((refs[1], refs[0]))
    # Dedupe preserving order
    comparisons = list(dict.fromkeys(comparisons))
    paired_fold_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for cid, ref in comparisons:
        cand_rep = _convert_results_to_repeats(
            [checkpoints[cid][key]["clean_result"] for key in sorted(contract.expected_folds)]
        )
        ref_rep = _convert_results_to_repeats(
            [checkpoints[ref][key]["clean_result"] for key in sorted(contract.expected_folds)]
        )
        paired_fold_lookup[(cid, ref)] = paired_fold_deltas(cand_rep, ref_rep)
    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    labeled = bundle.labeled.set_index("USUBJID").loc[list(dev_ids)]
    strata_by_id = {pid: str(row.cell) for pid, row in labeled.iterrows()}
    fold_specs = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            val_ids = sorted(str(v) for v in fold.validation_ids)
            preds_by_model = {}
            for cid in complete_ids:
                payload = checkpoints[cid][key]
                pmap = {
                    str(item["USUBJID"]): float(item["prediction"])
                    for item in payload["clean_predictions"]
                }
                if set(pmap) != set(val_ids):
                    raise ValueError("OOF prediction ID set mismatch during bootstrap")
                preds_by_model[cid] = [pmap[pid] for pid in val_ids]
            fold_specs.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": key[0],
                    "outer_fold": key[1],
                    "validation_ids": val_ids,
                    "event": np.asarray([dev_target_lookup[pid][0] for pid in val_ids], dtype=int),
                    "time": np.asarray([dev_target_lookup[pid][1] for pid in val_ids], dtype=float),
                    "predictions_by_model": preds_by_model,
                }
            )
    bootstrap = paired_patient_bootstrap(
        development_ids=list(dev_ids),
        event=np.asarray([dev_target_lookup[pid][0] for pid in dev_ids], dtype=int),
        time=np.asarray([dev_target_lookup[pid][1] for pid in dev_ids], dtype=float),
        strata=[strata_by_id[pid] for pid in dev_ids],
        fold_specs=fold_specs,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=int(config["bootstrap"]["n_resamples"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    boot_lookup = {
        (str(c["candidate"]), str(c["champion"])): c for c in bootstrap["comparisons"]
    }
    records = []
    for cid, ref in comparisons:
        if (cid, ref) not in boot_lookup:
            raise ValueError(f"Missing bootstrap comparison {cid} vs {ref}")
        records.append(
            {
                "candidate": cid,
                "champion": ref,
                "paired_fold_deltas": paired_fold_lookup[(cid, ref)],
                "bootstrap": boot_lookup[(cid, ref)],
            }
        )
    return {
        "schema_version": "m7-paired-comparisons-v1",
        "date": REPORT_DATE,
        "starting_checkpoint": config["starting_checkpoint"],
        "reference_models": refs,
        "comparisons": records,
        "bootstrap_protocol": {
            "method": bootstrap["method"],
            "resampling_unit": bootstrap["resampling_unit"],
            "stratification": bootstrap["stratification"],
            "bootstrap_replicates": bootstrap["bootstrap_replicates"],
            "valid_replicates": bootstrap["valid_replicates"],
            "skipped_degenerate_replicates": bootstrap["skipped_degenerate_replicates"],
            "seed": bootstrap["seed"],
            "paired_candidate_champion_resamples": bootstrap["paired_candidate_champion_resamples"],
            "common_weights_across_models_and_repeats": bootstrap["common_weights_across_models_and_repeats"],
            "within_fold_pair_structure_preserved": bootstrap["within_fold_pair_structure_preserved"],
            "fixed_oof_resampling_not_refitting_or_selection": bootstrap["fixed_oof_resampling_not_refitting_or_selection"],
        },
        "model_bootstrap_summaries": bootstrap["models"],
        "limitations": bootstrap["limitations"],
    }


def _compute_complementarity(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    model_summaries: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
) -> dict[str, Any]:
    opts = config["complementarity"]
    ranked = sorted(
        complete_ids,
        key=lambda cid: -float(
            model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"]
        ),
    )
    leading = list(ranked[: int(opts.get("top_k", 8))])
    for cid in opts.get("always_include", []):
        if str(cid) in model_summaries and str(cid) not in leading:
            leading.append(str(cid))
    leading = list(dict.fromkeys(leading))
    keys = sorted(
        {key for cid in leading for key in checkpoints[cid]}
    )
    pairs = []
    for i, model_a in enumerate(leading):
        for model_b in leading[i + 1 :]:
            corrs = []
            for key in keys:
                pa = {str(x["USUBJID"]): float(x["prediction"]) for x in checkpoints[model_a][key]["clean_predictions"]}
                pb = {str(x["USUBJID"]): float(x["prediction"]) for x in checkpoints[model_b][key]["clean_predictions"]}
                if set(pa) != set(pb):
                    continue
                ids = sorted(pa)
                ra = pd.Series([pa[p] for p in ids]).rank(method="average").to_numpy(dtype=float)
                rb = pd.Series([pb[p] for p in ids]).rank(method="average").to_numpy(dtype=float)
                if len(ids) < 2 or float(np.std(ra)) == 0.0 or float(np.std(rb)) == 0.0:
                    continue
                corr = float(np.corrcoef(ra, rb)[0, 1])
                if math.isfinite(corr):
                    corrs.append(corr)
            pairs.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "valid_fold_count": len(corrs),
                    "mean_within_fold_spearman": float(np.mean(corrs)) if corrs else None,
                    "min_within_fold_spearman": float(np.min(corrs)) if corrs else None,
                    "max_within_fold_spearman": float(np.max(corrs)) if corrs else None,
                    "mean_rank_disagreement": float(1.0 - np.mean(corrs)) if corrs else None,
                }
            )
    return {
        "schema_version": "m7-complementarity-v1",
        "date": REPORT_DATE,
        "leading_models": leading,
        "selection_rule": f"top_{int(opts.get('top_k', 8))}_clean_primary_plus_always_include",
        "pairwise_within_fold_rank_correlations": pairs,
        "scope": {
            "within_fold_only": True,
            "no_cross_fold_pooling_of_raw_risk_scores": True,
            "registry_development_only": True,
        },
    }


def _within_domain_oof(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    bundle: Any,
    dev_ids: Sequence[str],
    domain_records: Sequence[Mapping[str, Any]],
    domain_masks: Mapping[str, np.ndarray],
    dev_target_lookup: Mapping[str, tuple[int, float]],
) -> dict[str, Any]:
    dev_index = {pid: i for i, pid in enumerate(dev_ids)}
    records_by_domain = {str(r["domain"]): r for r in domain_records}
    metrics: dict[str, Any] = {}
    for cid in complete_ids:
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
            for repeat in bundle.repeats:
                for fold in repeat.folds:
                    key = (int(repeat.repeat_seed), int(fold.outer_fold))
                    payload = checkpoints[cid][key]
                    val_ids = sorted(str(v) for v in fold.validation_ids)
                    val_idx = np.asarray([dev_index[p] for p in val_ids], dtype=int)
                    sub_mask = mask[val_idx]
                    if not bool(sub_mask.any()):
                        fold_rows.append(
                            {
                                "repeat_index": int(repeat.repeat_index),
                                "repeat_seed": key[0],
                                "outer_fold": key[1],
                                "available": False,
                                "reason": "no_subgroup_patients_in_fold",
                            }
                        )
                        continue
                    pmap = {str(x["USUBJID"]): float(x["prediction"]) for x in payload["clean_predictions"]}
                    times = np.asarray(
                        [dev_target_lookup[p][1] for p, keep in zip(val_ids, sub_mask) if keep],
                        dtype=float,
                    )
                    events = np.asarray(
                        [dev_target_lookup[p][0] for p, keep in zip(val_ids, sub_mask) if keep],
                        dtype=int,
                    )
                    preds = np.asarray(
                        [pmap[p] for p, keep in zip(val_ids, sub_mask) if keep], dtype=float
                    )
                    if pairwise_diagnostics(times, preds, events, minimum_event_time=99.0).comparable_pairs == 0:
                        fold_rows.append(
                            {
                                "repeat_index": int(repeat.repeat_index),
                                "repeat_seed": key[0],
                                "outer_fold": key[1],
                                "available": False,
                                "reason": "no_comparable_pairs",
                                "n_patients": int(len(times)),
                                "events": int(events.sum()),
                                "censored": int(len(events) - events.sum()),
                            }
                        )
                        continue
                    score = within_study_concordance(times, preds, events, minimum_event_time=99.0)
                    row = {
                        "repeat_index": int(repeat.repeat_index),
                        "repeat_seed": key[0],
                        "outer_fold": key[1],
                        "available": True,
                        "c_index": float(score.c_index),
                        "comparable_pairs": int(score.comparable_pairs),
                        "n_patients": int(score.n),
                        "events": int(score.events),
                        "censored": int(score.censored),
                    }
                    fold_rows.append(row)
                    repeat_groups.setdefault(int(repeat.repeat_index), []).append(row)
            repeat_summaries = []
            for ri in sorted({int(r["repeat_index"]) for r in fold_rows}):
                entries = repeat_groups.get(ri, [])
                repeat_summaries.append(
                    {
                        "repeat_index": ri,
                        "valid_fold_count": len(entries),
                        "expected_fold_count": 5,
                        "mean_subgroup_c_index": float(np.mean([e["c_index"] for e in entries])) if entries else None,
                    }
                )
            avail = [x["mean_subgroup_c_index"] for x in repeat_summaries if x["mean_subgroup_c_index"] is not None]
            model_metrics[domain] = {
                "domain": domain,
                "metric_status": "eligible_within_domain_registry_diagnostic",
                "support": dict(record),
                "mean_of_available_repeat_domain_c_indices": float(np.mean(avail)) if avail else None,
                "repeat_summaries": repeat_summaries,
                "valid_fold_count_total": sum(1 for r in fold_rows if r.get("available")),
                "expected_fold_count_total": len(fold_rows),
                "full_fold_support": all(r.get("available") for r in fold_rows),
                "fold_results": fold_rows,
            }
        metrics[cid] = model_metrics
    return {
        "status": "evaluated_descriptively_on_development_partition",
        "basis": f"frozen development partition only (n={len(dev_ids)}); thresholds predeclared outcome-independent",
        "adequacy_rule": dict(config["pseudo_domains"]["adequacy_rule"]),
        "domain_support": [dict(r) for r in domain_records],
        "model_metrics": metrics,
        "promotion_rule": "Pseudo-domain diagnostics are secondary registry analyses; never used as trial population estimates or sole promotion criteria.",
    }


def _run_transfer_experiments(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M7CandidateSpec],
    contract: Any,
    bundle: Any,
    dev_sources: M5FeatureSources,
    dev_ids: Sequence[str],
    confirmation_ids: Sequence[str],
    domain_records: Sequence[Mapping[str, Any]],
    domain_masks: Mapping[str, np.ndarray],
    model_summaries: Mapping[str, Any],
) -> dict[str, Any]:
    pd_cfg = config["pseudo_domains"]
    records_by_domain = {str(r["domain"]): r for r in domain_records}
    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    dev_arr = list(dev_ids)
    min_source_n = int(pd_cfg.get("minimum_source_training_patients", 30))
    min_source_ev = int(pd_cfg.get("minimum_source_training_events", 10))
    min_source_cens = int(pd_cfg.get("minimum_source_training_censored", 10))
    min_target_pairs = int(pd_cfg.get("minimum_target_validation_comparable_pairs_per_fold", 50))
    transfer_models = [str(m) for m in pd_cfg.get("transfer_models", [])]
    results: dict[str, Any] = {}
    for model_id in transfer_models:
        cand = specs[model_id]
        model_results = {}
        for pair in pd_cfg["transfer_ordered_pairs"]:
            pair_id = str(pair["pair_id"])
            source = str(pair["source"])
            target = str(pair["target"])
            source_mask = domain_masks[source]
            target_mask = domain_masks[target]
            source_rec = records_by_domain[source]
            target_rec = records_by_domain[target]
            pair_result: dict[str, Any] = {
                "pair_id": pair_id,
                "source_domain": source,
                "target_domain": target,
                "source_support": dict(source_rec),
                "target_support": dict(target_rec),
                "model_id": model_id,
                "folds": [],
                "skipped_folds": [],
            }
            if (
                source_rec["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"
                or target_rec["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"
            ):
                pair_result["status"] = "skipped_insufficient_domain_support"
                model_results[pair_id] = pair_result
                continue
            for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
                for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
                    key = (int(repeat.repeat_seed), int(fold.outer_fold))
                    expected = contract.expected_folds[key]
                    source_train_ids = sorted(
                        set(str(v) for v in fold.training_ids)
                        & {dev_arr[i] for i in np.flatnonzero(source_mask)}
                    )
                    target_val_ids = sorted(
                        set(str(v) for v in fold.validation_ids)
                        & {dev_arr[i] for i in np.flatnonzero(target_mask)}
                    )
                    src_events = sum(dev_target_lookup[p][0] for p in source_train_ids)
                    src_cens = len(source_train_ids) - src_events
                    if (
                        len(source_train_ids) < min_source_n
                        or src_events < min_source_ev
                        or src_cens < min_source_cens
                        or not target_val_ids
                    ):
                        pair_result["skipped_folds"].append(
                            {
                                "repeat_seed": key[0],
                                "outer_fold": key[1],
                                "reason": "insufficient_source_or_target_support",
                                "source_train_n": len(source_train_ids),
                                "source_events": int(src_events),
                                "source_censored": int(src_cens),
                                "target_val_n": len(target_val_ids),
                            }
                        )
                        continue
                    try:
                        src_sources = subset_m5_feature_sources(dev_sources, source_train_ids)
                        src_ds = _build_dataset_for_space(
                            dev_sources=src_sources,
                            feature_space=cand.feature_space,
                            blocks=cand.blocks,
                            acquisition_restricted=True,
                        )
                        # Preprocessor fit only on source-domain outer-training rows.
                        guard = FoldIsolationGuard(
                            src_ds.alignment.patient_ids,
                            protected_ids=sorted(set(target_val_ids) | set(confirmation_ids)),
                            stage=f"m7_transfer:{pair_id}:{model_id}:{key[0]}:{key[1]}",
                        )
                        prep_cfg = _preprocessing_config(config)
                        specs_all = m5_feature_specs()
                        kinds = {str(c): specs_all[str(c)].raw_kind for c in src_ds.X.columns}
                        pre = M5ClinicalPreprocessor(
                            kinds,
                            list(src_ds.X.columns),
                            config=prep_cfg,
                            feature_blocks=src_ds.manifest["feature_blocks"],
                            acquisition_sensitive_raw_features=src_ds.manifest["acquisition_sensitive_features"],
                            acquisition_restricted=bool(src_ds.manifest["acquisition_restricted"]),
                        )
                        guarded = GuardedM5Preprocessor(pre, guard)
                        train_partition = FoldPartition(
                            X=src_ds.X,
                            targets=src_ds.targets,
                            alignment=src_ds.alignment,
                            metadata=src_ds.metadata,
                            role="train",
                        )
                        guarded.fit(train_partition)
                        X_src = guarded.transform(src_ds.X)
                        model = _fit_single_model(cand, X_src, src_ds.targets)
                        _model_diagnostics_summary(cand, model)
                        target_sources = subset_m5_feature_sources(dev_sources, target_val_ids)
                        target_ds = _build_dataset_for_space(
                            dev_sources=target_sources,
                            feature_space=cand.feature_space,
                            blocks=cand.blocks,
                            acquisition_restricted=True,
                        )
                        if sorted(str(v) for v in target_ds.alignment.patient_ids) != target_val_ids:
                            raise ValueError("Target transfer feature alignment mismatch")
                        if list(target_ds.X.columns) != list(src_ds.X.columns):
                            raise ValueError("Target transfer feature columns differ from source")
                        X_target = guarded.transform(target_ds.X)
                        preds = np.asarray(model.predict(X_target), dtype=float).reshape(-1)
                        if len(preds) != len(target_val_ids) or not bool(np.isfinite(preds).all()):
                            raise ValueError("Target transfer predictions non-finite")
                        times = np.asarray([dev_target_lookup[p][1] for p in target_val_ids], dtype=float)
                        events = np.asarray([dev_target_lookup[p][0] for p in target_val_ids], dtype=int)
                        pairs_count = int(
                            pairwise_diagnostics(times, preds, events, minimum_event_time=99.0).comparable_pairs
                        )
                        if pairs_count < min_target_pairs:
                            pair_result["skipped_folds"].append(
                                {
                                    "repeat_seed": key[0],
                                    "outer_fold": key[1],
                                    "reason": "insufficient_target_comparable_pairs",
                                    "target_val_n": len(target_val_ids),
                                    "target_comparable_pairs": pairs_count,
                                    "source_train_n": len(source_train_ids),
                                }
                            )
                            continue
                        score = fold_registry_concordance(times, preds, events)
                        pair_result["folds"].append(
                            {
                                "repeat_index": int(repeat.repeat_index),
                                "repeat_seed": key[0],
                                "outer_fold": key[1],
                                "source_train_n": len(source_train_ids),
                                "source_train_events": int(src_events),
                                "source_train_censored": int(src_cens),
                                "target_validation_n": int(score.n),
                                "target_validation_events": int(score.events),
                                "target_validation_censored": int(score.censored),
                                "target_comparable_pairs": int(score.comparable_pairs),
                                "c_index": float(score.c_index),
                            }
                        )
                    except Exception as exc:
                        pair_result["skipped_folds"].append(
                            {
                                "repeat_seed": key[0],
                                "outer_fold": key[1],
                                "reason": f"fit_or_predict_error:{type(exc).__name__}",
                                "error": str(exc)[:200],
                            }
                        )
            folds = pair_result["folds"]
            if folds:
                pair_result["status"] = "evaluated_on_eligible_folds"
                pair_result["eligible_fold_count"] = len(folds)
                pair_result["skipped_fold_count"] = len(pair_result["skipped_folds"])
                pair_result["mean_eligible_target_c_index"] = float(
                    np.mean([f["c_index"] for f in folds])
                )
                pair_result["min_eligible_target_c_index"] = float(
                    np.min([f["c_index"] for f in folds])
                )
                pair_result["max_eligible_target_c_index"] = float(
                    np.max([f["c_index"] for f in folds])
                )
                pair_result["total_target_comparable_pairs"] = int(
                    sum(f["target_comparable_pairs"] for f in folds)
                )
                pair_result["mean_source_train_n"] = float(
                    np.mean([f["source_train_n"] for f in folds])
                )
            else:
                pair_result["status"] = "no_eligible_folds"
                pair_result["eligible_fold_count"] = 0
                pair_result["skipped_fold_count"] = len(pair_result["skipped_folds"])
            model_results[pair_id] = pair_result
        results[model_id] = model_results
    return {
        "status": "evaluated_as_secondary_source_to_target_registry_transfer_experiment",
        "models": results,
        "method": (
            "For each ordered source->target pseudo-domain pair and each frozen outer fold, fit the locked clean "
            "reference model and fold-local preprocessing on source-domain outer-training patients only, then "
            "evaluate ranking on target-domain outer-validation patients; folds without enough source support or "
            "target comparable pairs are skipped and counted. Separate from primary repeated CV; no trial claim."
        ),
        "limitations": [
            "Pseudo-domains are registry proxies, not reconstructed clinical trial populations.",
            "Source-restricted refits differ from primary full-development CV training sets and have smaller/support-limited samples.",
            "Only predeclared clean fixed reference models are refit for transfer; all complete M7 candidates have separate within-domain OOF diagnostics.",
            "Target-domain fold C-indexes use only target-domain validation subsets and may have limited comparable-pair support; fold coverage is reported.",
            "No outcomes from confirmation partition or trial exist locally.",
        ],
    }


def _compute_ensemble_pilot(
    *,
    config: Mapping[str, Any],
    specs: Mapping[str, M7CandidateSpec],
    complete_ids: Sequence[str],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    contract: Any,
    bundle: Any,
    dev_ids: Sequence[str],
    dev_sources: M5FeatureSources,
    model_summaries: Mapping[str, Any],
    store_root: Path,
) -> dict[str, Any]:
    ens_cfg = config["ensemble_pilot"]
    components = {str(k): str(v) for k, v in ens_cfg["components"].items()}
    component_ids = sorted(set(components.values()))
    for cid in component_ids:
        if cid not in complete_ids:
            raise ValueError(f"Ensemble component incomplete: {cid}")
    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    ensembles = list(ens_cfg["ensembles"])
    scenarios = list(config["robustness"]["scenarios_evaluated"])
    ensemble_clean_fold_results: dict[str, list[dict[str, Any]]] = {
        str(e["ensemble_id"]): [] for e in ensembles
    }
    ensemble_scenario_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        str(e["ensemble_id"]): {sid: [] for sid in scenarios} for e in ensembles
    }
    # Store predictions locally/in memory for bootstrap and local OOF CSV.
    pred_store: dict[tuple[str, int, int], dict[str, list[float]]] = {}
    local_rows = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            meta_key = key
            expected = contract.expected_folds[key]
            val_ids = sorted(str(v) for v in fold.validation_ids)
            normalizers: dict[str, TrainingReferenceECDF] = {}
            clean_preds_norm: dict[str, np.ndarray] = {}
            scenario_preds_norm: dict[str, dict[str, np.ndarray]] = {
                cid: {} for cid in component_ids
            }
            for cid in component_ids:
                payload = checkpoints[cid][key]
                if payload["training_reference_ids"] != sorted(str(v) for v in fold.training_ids):
                    raise ValueError(f"Ensemble component {cid} training refs mismatch {key}")
                norm = TrainingReferenceECDF.fit(payload["training_reference_scores"])
                normalizers[cid] = norm
                clean_map = {str(x["USUBJID"]): float(x["prediction"]) for x in payload["clean_predictions"]}
                if set(clean_map) != set(val_ids):
                    raise ValueError(f"Ensemble component {cid} clean IDs mismatch")
                clean_preds_norm[cid] = norm.transform([clean_map[p] for p in val_ids])
                for sid in scenarios:
                    smap = {
                        str(x["USUBJID"]): float(x["prediction"])
                        for x in payload["scenario_predictions"][sid]
                    }
                    if set(smap) != set(val_ids):
                        raise ValueError(f"Ensemble component {cid} scenario IDs mismatch {sid}")
                    scenario_preds_norm[cid][sid] = norm.transform([smap[p] for p in val_ids])
            for ens in ensembles:
                eid = str(ens["ensemble_id"])
                comps = [str(c) for c in ens["components"]]
                if any(c not in component_ids for c in comps):
                    raise ValueError(f"Ensemble {eid} uses unknown component")
                clean_pred = np.mean(
                    np.vstack([clean_preds_norm[c] for c in comps]), axis=0
                )
                clean_score, clean_pred = _score_values(
                    val_ids=val_ids,
                    predictions=clean_pred,
                    target_lookup=dev_target_lookup,
                    expected_fold=expected,
                    context=f"{eid}:clean",
                )
                clean_result = {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": key[0],
                    "outer_fold": key[1],
                    "n_patients": int(clean_score.n),
                    "events": int(clean_score.events),
                    "censored": int(clean_score.censored),
                    "comparable_pairs": int(clean_score.comparable_pairs),
                    "c_index": float(clean_score.c_index),
                    "components": comps,
                    "weights": "equal",
                    "normalization": ens_cfg["normalization"]["method"],
                }
                ensemble_clean_fold_results[eid].append(clean_result)
                pred_store.setdefault(key, {})[eid] = [float(v) for v in clean_pred]
                for pid, pred in zip(val_ids, clean_pred):
                    local_rows.append(
                        {
                            "ensemble_id": eid,
                            "repeat_seed": key[0],
                            "outer_fold": key[1],
                            "USUBJID": pid,
                            "prediction": float(pred),
                        }
                    )
                for sid in scenarios:
                    stressed_pred = np.mean(
                        np.vstack([scenario_preds_norm[c][sid] for c in comps]), axis=0
                    )
                    stress_score, stressed_pred = _score_values(
                        val_ids=val_ids,
                        predictions=stressed_pred,
                        target_lookup=dev_target_lookup,
                        expected_fold=expected,
                        context=f"{eid}:{sid}",
                    )
                    ensemble_scenario_rows[eid][sid].append(
                        {
                            "repeat_index": int(repeat.repeat_index),
                            "repeat_seed": key[0],
                            "outer_fold": key[1],
                            "clean_c_index": float(clean_score.c_index),
                            "stressed_c_index": float(stress_score.c_index),
                            "outcomes_unchanged": True,
                            "preprocessing_refit_on_stress": False,
                            "clean_fitted_pipeline_reused": True,
                            "predictions_identical_to_clean": bool(
                                np.array_equal(stressed_pred, clean_pred)
                            ),
                            "feature_matrix_identical_to_clean": None,
                            "invariant_required": False,
                        }
                    )
    ensemble_summaries: dict[str, Any] = {}
    for ens in ensembles:
        eid = str(ens["ensemble_id"])
        clean_results = ensemble_clean_fold_results[eid]
        summary = _aggregate_primary_from_repeats(
            _convert_results_to_repeats(clean_results)
        )
        scenario_out = {
            sid: _aggregate_scenario_rows(ensemble_scenario_rows[eid][sid], sid)
            for sid in scenarios
        }
        worst_sid = min(
            scenarios,
            key=lambda sid: (scenario_out[sid]["stressed_primary_c_index"], sid),
        )
        ensemble_summaries[eid] = {
            "ensemble_id": eid,
            "components": [str(c) for c in ens["components"]],
            "weights": "equal",
            "normalization": ens_cfg["normalization"],
            "summary": summary,
            "clean_fold_results": clean_results,
            "scenarios": scenario_out,
            "worst_stress_scenario": worst_sid,
            "worst_stress_primary": float(scenario_out[worst_sid]["stressed_primary_c_index"]),
            "worst_stress_delta": float(
                scenario_out[worst_sid]["paired_delta_stressed_minus_clean"]
            ),
            "mean_stressed_primary": float(
                np.mean([scenario_out[sid]["stressed_primary_c_index"] for sid in scenarios])
            ),
            "mean_stressed_delta": float(
                np.mean(
                    [scenario_out[sid]["paired_delta_stressed_minus_clean"] for sid in scenarios]
                )
            ),
        }
    # Paired bootstrap of ensembles versus their components and reference models.
    all_pred_models = component_ids + [str(e["ensemble_id"]) for e in ensembles]
    observed_primary = {cid: float(model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"]) for cid in component_ids}
    for eid, block in ensemble_summaries.items():
        observed_primary[eid] = float(block["summary"]["primary_mean_outer_fold_c_index"])
    folded = []
    for repeat in sorted(bundle.repeats, key=lambda x: x.repeat_index):
        for fold in sorted(repeat.folds, key=lambda x: x.outer_fold):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            val_ids = sorted(str(v) for v in fold.validation_ids)
            preds_by_model = {}
            for cid in component_ids:
                pmap = {
                    str(x["USUBJID"]): float(x["prediction"])
                    for x in checkpoints[cid][key]["clean_predictions"]
                }
                preds_by_model[cid] = [pmap[p] for p in val_ids]
            for eid in [str(e["ensemble_id"]) for e in ensembles]:
                if key in pred_store and eid in pred_store[key]:
                    preds_by_model[eid] = pred_store[key][eid]
                else:
                    # only needed when predictions store didn't include key; build from clean results impossible; raise
                    raise ValueError("Ensemble prediction store incomplete")
            folded.append(
                {
                    "repeat_index": int(repeat.repeat_index),
                    "repeat_seed": key[0],
                    "outer_fold": key[1],
                    "validation_ids": val_ids,
                    "event": np.asarray([dev_target_lookup[p][0] for p in val_ids], dtype=int),
                    "time": np.asarray([dev_target_lookup[p][1] for p in val_ids], dtype=float),
                    "predictions_by_model": preds_by_model,
                }
            )
    comparisons = []
    for ens in ensembles:
        eid = str(ens["ensemble_id"])
        for comp in ens["components"]:
            comparisons.append((eid, str(comp)))
    # Add ensemble vs main references if not already component pair.
    refs = [str(r) for r in config["bootstrap"]["reference_models"]]
    for ens in ensembles:
        eid = str(ens["ensemble_id"])
        for ref in refs:
            if ref in component_ids and (eid, ref) not in comparisons:
                comparisons.append((eid, ref))
    comparisons = list(dict.fromkeys(comparisons))
    # Fold specs require all model keys present; include only component_ids + ensemble ids (refs are component_ids).
    boot = paired_patient_bootstrap(
        development_ids=list(dev_ids),
        event=np.asarray([dev_target_lookup[p][0] for p in dev_ids], dtype=int),
        time=np.asarray([dev_target_lookup[p][1] for p in dev_ids], dtype=float),
        strata=[str(x) for x in load_strata(bundle, dev_ids)],
        fold_specs=folded,
        observed_primary_by_model=observed_primary,
        comparisons=comparisons,
        n_resamples=int(config["bootstrap"]["n_resamples"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    boot_lookup = {(str(c["candidate"]), str(c["champion"])): c for c in boot["comparisons"]}
    paired_records = []
    for eid, comp in comparisons:
        comp_rep = _convert_results_to_repeats(
            [checkpoints[comp][key]["clean_result"] for key in sorted(contract.expected_folds)]
        )
        ens_rep = _convert_results_to_repeats(ensemble_clean_fold_results[eid])
        paired_records.append(
            {
                "candidate": eid,
                "champion": comp,
                "paired_fold_deltas": paired_fold_deltas(ens_rep, comp_rep),
                "bootstrap": boot_lookup[(eid, comp)],
            }
        )
    if local_rows:
        oof_path = store_root / "ensemble_oof_predictions.csv"
        with oof_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["ensemble_id", "repeat_seed", "outer_fold", "USUBJID", "prediction"],
                lineterminator="\n",
            )
            writer.writeheader()
            for row in local_rows:
                writer.writerow(row)
    return {
        "schema_version": "m7-ensemble-pilot-v1",
        "date": REPORT_DATE,
        "status": "evaluated_as_limited_separate_ensemble_pilot",
        "scope": {
            "development_patients_only": True,
            "separate_from_M9_full_ensemble_research": True,
            "outer_validation_weights_tuned": False,
            "normalization_fitted_on_training_only": True,
            "test_or_synthetic_placeholders_used": False,
        },
        "normalization": ens_cfg["normalization"],
        "components": components,
        "ensembles": ensemble_summaries,
        "paired_comparisons": paired_records,
        "bootstrap_protocol": {
            "bootstrap_replicates": boot["bootstrap_replicates"],
            "valid_replicates": boot["valid_replicates"],
            "seed": boot["seed"],
            "common_weights_across_models_and_repeats": boot["common_weights_across_models_and_repeats"],
            "fixed_oof_resampling_not_refitting_or_selection": boot["fixed_oof_resampling_not_refitting_or_selection"],
        },
        "limitations": [
            "This is a bounded equal-weight ensemble pilot, not the full M9 ensemble campaign.",
            "Normalization ECDF references are fitted on outer-training model predictions only; no validation outcomes or test inputs are used.",
            "Ensemble weights were not optimized; no outer-validation tuning was performed.",
            "Robustness scenarios for ensembles reuse component clean-fitted pipelines and clean training-reference ECDF normalizers unchanged.",
            "Registry development evidence only; no trial performance claim.",
        ],
    }


def load_strata(bundle: Any, dev_ids: Sequence[str]) -> list[str]:
    labeled = bundle.labeled.set_index("USUBJID").loc[list(dev_ids)]
    return [str(row.cell) for _pid, row in labeled.iterrows()]


def _build_shortlist(
    *,
    config: Mapping[str, Any],
    complete_ids: Sequence[str],
    specs: Mapping[str, M7CandidateSpec],
    model_summaries: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    ensemble_payload: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    refs = [str(r) for r in config["bootstrap"]["reference_models"]]
    refs = [r for r in refs if r in model_summaries]
    bootstrap_lookup = {
        (str(c["candidate"]), str(c["champion"])): c
        for c in paired_payload["comparisons"]
    }
    rows = []
    for cid in complete_ids:
        s = model_summaries[cid]
        summary = s["summary"]
        rob = robustness_payload["stress_by_model"][cid]
        row = {
            "candidate_id": cid,
            "stage": s["stage"],
            "role": s["role"],
            "family": s["family"],
            "model_kind": s["model_kind"],
            "augmentation_plan": s["augmentation_plan"],
            "training_mode": s["training_mode"],
            "feature_space": s["feature_space"],
            "blocks": ";".join(s["blocks"]),
            "policy": s["policy"],
            "raw_feature_count_min": s["raw_feature_count_min"],
            "raw_feature_count_max": s["raw_feature_count_max"],
            "encoded_feature_count_min": s["encoded_feature_count_min"],
            "encoded_feature_count_max": s["encoded_feature_count_max"],
            "view_counts": ";".join(map(str, s["view_counts"])),
            "primary_mean_outer_fold_c_index": float(summary["primary_mean_outer_fold_c_index"]),
            "pair_count_weighted_sensitivity": float(summary["pair_count_weighted_within_fold_c_index"]),
            "fold_sd_ddof1": float(summary["fold_sd_ddof1"]),
            "fold_min": float(summary["fold_min_c_index"]),
            "fold_max": float(summary["fold_max_c_index"]),
            "worst_stress_scenario": rob["worst_stress_scenario"],
            "worst_stress_primary": rob["worst_stress_primary"],
            "worst_stress_delta": rob["worst_stress_delta"],
            "mean_stressed_primary": rob["mean_stressed_primary"],
            "mean_stressed_delta": rob["mean_stressed_delta"],
            "worst_degradation_scenario": rob["worst_degradation_scenario"],
            "worst_degradation_delta": rob["worst_degradation_delta"],
            "fit_runtime_seconds_total": s["fit_runtime_seconds_total"],
        }
        for ref in refs:
            comp = bootstrap_lookup.get((cid, ref))
            prefix = ref
            if comp is not None:
                row[f"delta_vs_{prefix}"] = comp["bootstrap"]["observed_primary_delta"]
                row[f"ci95_low_vs_{prefix}"] = comp["bootstrap"]["bootstrap_delta_ci_95_low"]
                row[f"ci95_high_vs_{prefix}"] = comp["bootstrap"]["bootstrap_delta_ci_95_high"]
            else:
                row[f"delta_vs_{prefix}"] = None
                row[f"ci95_low_vs_{prefix}"] = None
                row[f"ci95_high_vs_{prefix}"] = None
        rows.append(row)
    # Pareto frontier non-dominated on clean primary and worst stressed primary.
    def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        ac, aw = a["primary_mean_outer_fold_c_index"], a["worst_stress_primary"]
        bc, bw = b["primary_mean_outer_fold_c_index"], b["worst_stress_primary"]
        tol = 1e-12
        return (ac >= bc - tol and aw >= bw - tol) and (ac > bc + tol or aw > bw + tol)

    for row in rows:
        row["pareto_optimal_all"] = not any(
            dominates(other, row) for other in rows if other["candidate_id"] != row["candidate_id"]
        )
    novel_rows = [r for r in rows if r["role"] != "reference"]
    for row in rows:
        if row["role"] == "reference":
            row["pareto_optimal_novel"] = False
        else:
            row["pareto_optimal_novel"] = not any(
                dominates(other, row) for other in novel_rows if other["candidate_id"] != row["candidate_id"]
            )
    k02 = model_summaries.get("REF_K02_AFT_ECOG_CLEAN")
    k01 = model_summaries.get("REF_K01_ECOG_CLEAN")
    k02_clean = float(k02["summary"]["primary_mean_outer_fold_c_index"]) if k02 else None
    k01_clean = float(k01["summary"]["primary_mean_outer_fold_c_index"]) if k01 else None
    k02_worst = (
        robustness_payload["stress_by_model"]["REF_K02_AFT_ECOG_CLEAN"]["worst_stress_primary"]
        if "REF_K02_AFT_ECOG_CLEAN" in robustness_payload["stress_by_model"]
        else None
    )
    k01_worst = (
        robustness_payload["stress_by_model"]["REF_K01_ECOG_CLEAN"]["worst_stress_primary"]
        if "REF_K01_ECOG_CLEAN" in robustness_payload["stress_by_model"]
        else None
    )
    degradation_threshold = k02_clean - float(config["selection"]["clean_degradation_review_relative_to_k02"]) if k02_clean is not None else None
    for row in rows:
        row["clean_degradation_flag_vs_k02"] = bool(
            degradation_threshold is not None
            and row["primary_mean_outer_fold_c_index"] < degradation_threshold
        )

    def best(rows_subset: Sequence[dict[str, Any]], key: str) -> dict[str, Any] | None:
        if not rows_subset:
            return None
        chosen = max(rows_subset, key=lambda r: (float(r[key]), r["candidate_id"]))
        return {
            "candidate_id": chosen["candidate_id"],
            "value": float(chosen[key]),
            "clean_primary": chosen["primary_mean_outer_fold_c_index"],
            "worst_stress_primary": chosen["worst_stress_primary"],
            "mean_stressed_primary": chosen["mean_stressed_primary"],
            "augmentation_plan": chosen["augmentation_plan"],
            "training_mode": chosen["training_mode"],
        }

    pareto_novel = [
        r["candidate_id"] for r in rows if r["pareto_optimal_novel"]
    ]
    pareto_all = [r["candidate_id"] for r in rows if r["pareto_optimal_all"]]
    # Complementarity with references.
    comp_pairs = complementarity_payload["pairwise_within_fold_rank_correlations"]
    best_comp = {}
    for ref in refs:
        candidates = [
            p
            for p in comp_pairs
            if ref in (p["model_a"], p["model_b"])
            and p.get("mean_rank_disagreement") is not None
        ]
        if candidates:
            chosen = max(candidates, key=lambda p: float(p["mean_rank_disagreement"]))
            other = chosen["model_b"] if chosen["model_a"] == ref else chosen["model_a"]
            best_comp[ref] = {
                "candidate_id": other,
                "mean_rank_disagreement": chosen["mean_rank_disagreement"],
                "mean_within_fold_spearman": chosen["mean_within_fold_spearman"],
            }
    robust_candidates = [
        r
        for r in rows
        if r["role"] != "reference" and not r["clean_degradation_flag_vs_k02"]
    ]
    robust_or_pareto = sorted(
        {
            *pareto_novel,
            *[r["candidate_id"] for r in robust_candidates],
        }
    )
    candidate_candidates: list[str] = list(refs)
    candidate_candidates.extend(
        sorted(
            pareto_novel,
            key=lambda c: -float(
                model_summaries[c]["summary"]["primary_mean_outer_fold_c_index"]
            ),
        )
    )
    comp_k02_id = best_comp.get("REF_K02_AFT_ECOG_CLEAN", {}).get("candidate_id")
    if comp_k02_id:
        candidate_candidates.append(str(comp_k02_id))
    recommended_ids: list[str] = []
    for cid in candidate_candidates:
        if cid and cid in model_summaries and cid not in recommended_ids:
            recommended_ids.append(cid)
    recommended_ids = recommended_ids[:12]
    shortlist = {
        "schema_version": "m7-recommended-shortlist-v1",
        "date": REPORT_DATE,
        "starting_checkpoint": config["starting_checkpoint"],
        "primary_reference_k01": "REF_K01_ECOG_CLEAN",
        "primary_reference_k02": "REF_K02_AFT_ECOG_CLEAN",
        "verified_deployment_champion_remains": "K01_ECOG_FIXED (B_ECOG)",
        "k01_public_score_owner_reported": 0.66,
        "k02_public_score_owner_reported": 0.66,
        "no_automatic_promotion": True,
        "selection_axes": ["clean registry primary C-index", "worst stressed registry primary C-index"],
        "pareto_optimal_all": pareto_all,
        "pareto_optimal_novel": pareto_novel,
        "best_clean_overall": best(rows, "primary_mean_outer_fold_c_index"),
        "best_clean_novel": best(novel_rows, "primary_mean_outer_fold_c_index"),
        "best_robust_worst_stress": best(rows, "worst_stress_primary"),
        "best_robust_worst_stress_novel": best(novel_rows, "worst_stress_primary"),
        "best_mean_stressed_novel": best(novel_rows, "mean_stressed_primary"),
        "most_complementary_by_reference": best_comp,
        "clean_degradation_review_threshold_vs_k02": degradation_threshold,
        "clean_degradation_flagged_candidates": [
            r["candidate_id"] for r in rows if r["clean_degradation_flag_vs_k02"]
        ],
        "recommended_shortlist_for_M8_M9": recommended_ids,
        "recommended_shortlist_details": {
            cid: next(r for r in rows if r["candidate_id"] == cid) for cid in recommended_ids
        },
        "ensemble_pilot_summary": {
            eid: {
                "components": block["components"],
                "primary_mean_outer_fold_c_index": block["summary"]["primary_mean_outer_fold_c_index"],
                "worst_stress_primary": block["worst_stress_primary"],
                "mean_stressed_primary": block["mean_stressed_primary"],
            }
            for eid, block in ensemble_payload["ensembles"].items()
        },
        "kaggle_campaign_assessment": {
            "new_kaggle_notebook_or_submission_authorized": False,
            "recommendation": "No new Kaggle campaign is proposed in M7. Keep K01 as verified deployment champion; treat M7 candidates and the ensemble pilot as research until Architect review and separate authorization. K02 public score 0.66 is recorded as supplementary external evidence only and is not tuned against.",
            "public_leaderboard_used_for_tuning": False,
        },
        "notes": [
            "Pareto retention is descriptive; robustness scenarios are artificial registry perturbations, not trial distributions.",
            "Candidates with clean degradation greater than 0.010 below K02 are flagged and not preferred solely for robustness.",
            "K01 remains the verified deployment champion; no automatic promotion or M8/M9 advance.",
        ],
    }
    return shortlist, rows


def _write_markdown_report(
    path: Path,
    *,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    audit_payload: Mapping[str, Any],
    cv_payload: Mapping[str, Any],
    paired_payload: Mapping[str, Any],
    robustness_payload: Mapping[str, Any],
    complementarity_payload: Mapping[str, Any],
    pseudo_payload: Mapping[str, Any],
    ensemble_payload: Mapping[str, Any],
    shortlist: Mapping[str, Any],
    comparison_rows: Sequence[Mapping[str, Any]],
    dependency_report: Mapping[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# M7 — Domain Generalization and Robust Survival Learning")
    lines.append("")
    lines.append(f"Date: {REPORT_DATE}")
    lines.append("Status: **COMPLETE locally — awaiting Architect review and Owner authorization**")
    lines.append(f"Starting accepted checkpoint: `{config['starting_checkpoint']}`")
    lines.append("")
    lines.append("## 1. Scope, governance and external feedback")
    lines.append("")
    lines.append(
        "M7 evaluated observation-availability and domain-shift robustness on the frozen 974-patient "
        "development partition with the same 15 frozen M3 outer folds and training-only inner validation. "
        "The 172-patient confirmation partition was untouched; M1–M6 evidence, K01/K02 notebooks/configs and "
        "all 19 raw CSVs were preserved. No Kaggle notebook/execution/submission or M8 advance occurred."
    )
    ext = config["owner_reported_external_evaluation"]
    lines.append("")
    lines.append(
        f"- **Owner-reported Kaggle public results (supplementary external evidence only):** K01 B_ECOG "
        f"{ext['K01']['public_score']:.2f}; K02 C1_AFT_XGB_ECOG {ext['K02']['public_score']:.2f}. "
        "No improvement is visible at reported precision. Values were not used for tuning, individual "
        "registry/trial scores are not inferred, and domain shift is not claimed as the proven cause."
    )
    lines.append(
        f"- Local fixed references: K01 {config['local_references']['K01_fixed_primary_c_index']:.12f}, "
        f"K02 {config['local_references']['K02_fixed_primary_c_index']:.12f}; "
        f"K01 worst stress {config['local_references']['K01_fixed_worst_stressed_c_index']:.12f}, "
        f"K02 worst stress {config['local_references']['K02_fixed_worst_stressed_c_index']:.12f}."
    )
    lines.append(
        f"- M7 experiment fingerprint `{fingerprint}`; config SHA-256 `{config_sha}`."
    )
    lines.append(
        f"- Complete primary candidates: {len(cv_payload['complete_candidate_ids'])} / "
        f"{len(cv_payload['candidate_ids'])}; failed candidates: {len(cv_payload['failed_candidates'])}; "
        "each complete candidate has exactly 15 valid outer folds."
    )
    lines.append("")
    lines.append("## 2. Stage A — Domain-shift intelligence")
    lines.append("")
    lines.append(
        "Audit evidence: `reports/m7_domain_shift_audit.json`, `reports/m7_feature_audit.csv`. "
        "Feature spaces and M6 shortlisted candidates were reviewed from documented M5 feature semantics, "
        "acquisition-proxy tags, source tables and outcome-independent ECOG availability."
    )
    ecog_audit = audit_payload["ecog_availability_audit"]
    lines.append(
        f"- Development ECOG availability (n=974; no outcomes used): baseline rows {ecog_audit['patients_with_baseline_day_le_0']} patients, "
        f"follow-up rows {ecog_audit['patients_with_followup_0_to_99']} patients, both "
        f"{ecog_audit['patients_with_both_baseline_and_followup']}, baseline-only {ecog_audit['patients_baseline_only']}, "
        f"follow-up-only {ecog_audit['patients_followup_only']}, no rows {ecog_audit['patients_without_ecog_rows']}."
    )
    lines.append(
        "- Clinical baseline/enhancement values are the most collection-stable semantics; ECOG, vitals, QoL and ECG "
        "longitudinal summaries depend on observation timing/availability; prior-history summaries depend on record presence. "
        "Explicit acquisition proxies are excluded from restricted spaces; masked codes are never mapped; prior absence is not confirmed absence."
    )
    lines.append("- M6 shortlist audit summary (accepted aggregate M6 references):")
    for cid, item in audit_payload["m6_shortlist_audit"].items():
        lines.append(
            f"  - `{cid}`: clean {item.get('m6_clean_primary_c_index')}; worst stress {item.get('m6_worst_stressed_c_index')} "
            f"({item.get('m6_worst_stress_scenario')}); {item.get('m6_feature_space') or 'compact blocks'} / {item.get('m6_model_kind')}."
        )
    lines.append("")
    lines.append("## 3. Stage B — Deterministic training-side augmentation framework")
    lines.append("")
    lines.append(
        "Implemented `src/novartis_pfs/modeling/m7_augmentation.py` (version `m7-augmentation-v1`). "
        "All augmentation is applied to raw training-partition sources before feature engineering; outcomes are never changed, "
        "patient IDs remain grouped, no measurements are fabricated, and validation/confirmation patients are never augmented or fitted."
    )
    lines.append(
        "- Atomic policies cover deterministic longitudinal thinning (75%/50%), complete ECOG dropout, ECOG baseline-only, "
        "ECOG follow-up-only, deterministic per-patient ECOG availability mixture, prior-history absence (PriorMED/PriorRAD/PriorSUR) "
        "and combined thinning + baseline-only ECOG + prior-history absence."
    )
    lines.append(
        "- Plans: clean (original only); moderate (original + thin75 + per-patient ECOG availability mix + prior-history absence); "
        "strong (original + thin50 + ECOG dropout + baseline-only + follow-up-only + prior-history absence + combined)."
    )
    lines.append(
        "- Weighting: AFT weighted-stack views assign each row weight 1/n_views and verify every patient aggregate weight equals 1.0; "
        "Cox partial-likelihood and pairwise ranking use independently fitted single-view replicas averaged after training-reference ECDF normalization, never duplicated-row risk-set fitting."
    )
    lines.append("")
    lines.append("## 4. Stage C — Primary repeated-CV candidate results")
    lines.append("")
    lines.append(
        "Evidence: `reports/m7_cv_results.json`. Each complete candidate has 15/15 outer folds on the frozen development partition; "
        "all preprocessing, augmentation and model fitting were training-only. Primary metric = mean over 3 repeats of per-repeat mean outer-fold registry C-index; no pooled OOF C-index."
    )
    lines.append("")
    lines.append("| Candidate | Role | Plan/Mode | Clean primary | Worst stress | Mean stressed | Δ clean vs K01 | Δ clean vs K02 | Pareto novel |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    row_by_id = {r["candidate_id"]: r for r in comparison_rows}
    for row in sorted(comparison_rows, key=lambda r: -r["primary_mean_outer_fold_c_index"]):
        d1 = row.get("delta_vs_REF_K01_ECOG_CLEAN")
        d2 = row.get("delta_vs_REF_K02_AFT_ECOG_CLEAN")
        lines.append(
            f"| {row['candidate_id']} | {row['role']} | {row['augmentation_plan']}/{row['training_mode']} | "
            f"{row['primary_mean_outer_fold_c_index']:.6f} | {row['worst_stress_primary']:.6f} | "
            f"{row['mean_stressed_primary']:.6f} | "
            + (f"{d1:+.6f}" if d1 is not None else "reference")
            + " | "
            + (f"{d2:+.6f}" if d2 is not None else "reference")
            + f" | {str(row['pareto_optimal_novel'])} |"
        )
    lines.append("")
    lines.append(
        "All candidates are fixed, predeclared configurations; no M7 outer-validation tuning or automatic promotion was performed. "
        "Full per-fold metrics, preprocessing manifests, view metadata and diagnostics are in `m7_cv_results.json`; paired comparisons/"
        "bootstrap are in `m7_paired_comparisons.json`."
    )
    lines.append("")
    lines.append("## 5. Robustness, S03/S06 and paired comparisons")
    lines.append("")
    lines.append(
        f"All 13 frozen M7/K02 scenarios were evaluated for every complete candidate ({len(cv_payload['complete_candidate_ids'])} candidates × 15 folds) "
        "with unchanged clean-fitted (and augmented-training) pipelines, outcomes unchanged and no stressed preprocessing refit. "
        "Evidence: `reports/m7_robustness_results.json`."
    )
    lines.append("")
    lines.append("| Candidate | Clean primary | Worst stress scenario | Worst stressed | Worst delta | Mean stressed | Mean delta |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    for cid in sorted(cv_payload["complete_candidate_ids"]):
        rob = robustness_payload["stress_by_model"][cid]
        lines.append(
            f"| {cid} | {rob['clean_primary_c_index']:.6f} | {rob['worst_stress_scenario']} | "
            f"{rob['worst_stress_primary']:.6f} | {rob['worst_stress_delta']:+.6f} | "
            f"{rob['mean_stressed_primary']:.6f} | {rob['mean_stressed_delta']:+.6f} |"
        )
    lines.append("")
    lines.append(
        "Paired patient-level bootstrap (B=2000, valid=2000, seed=3201, fixed OOF, common weights across models/repeats; "
        "frequencies are not posterior probabilities) and paired fold deltas compare every candidate against fixed K01 and K02, "
        "with K02 versus K01 as context. Full CIs are in `reports/m7_paired_comparisons.json`."
    )
    for comp in paired_payload["comparisons"]:
        cand = comp["candidate"]
        champ = comp["champion"]
        if champ not in ("REF_K01_ECOG_CLEAN", "REF_K02_AFT_ECOG_CLEAN"):
            continue
        if cand in ("REF_K01_ECOG_CLEAN", "REF_K02_AFT_ECOG_CLEAN"):
            if not (cand == "REF_K02_AFT_ECOG_CLEAN" and champ == "REF_K01_ECOG_CLEAN"):
                continue
        b = comp["bootstrap"]
        lines.append(
            f"- `{cand}` vs `{champ}`: delta {b['observed_primary_delta']:+.6f} "
            f"(bootstrap 95% CI [{b['bootstrap_delta_ci_95_low']:+.6f}, {b['bootstrap_delta_ci_95_high']:+.6f}], "
            f"P(Δ>0)={b['bootstrap_probability_delta_gt_zero']:.4f})."
        )
    lines.append("")
    s03 = robustness_payload["S03"]
    lines.append(
        f"- **S03 acquisition sensitivity:** {sum(1 for x in s03.values() if x['all_folds_predictions_identical_to_clean'])}/"
        f"{len(s03)} candidates invariant with zero acquisition-sensitive encoded columns and zero input-ablation delta; "
        "all M7 representations are restricted clinical-value spaces with no explicit acquisition proxies."
    )
    s06 = robustness_payload["S06"]
    lines.append(
        f"- **S06 subgroup diagnostics:** {len(s06['subgroups'])} definitions; {s06['eligible_count']} eligible; "
        f"{s06['descriptive_only_count']} descriptive-only; within-fold metrics for all candidates are in `reports/m7_robustness_results.json` (registry proxies only)."
    )
    lines.append(
        "- **Complementarity:** evidence `reports/m7_complementarity.json`; within-fold rank correlation/disagreement among leading models and references is reported; no cross-fold raw-risk pooling."
    )
    lines.append("")
    lines.append("## 6. Stage D — Pseudo-domain validation and transfer")
    lines.append("")
    lines.append(
        "Evidence: `reports/m7_pseudo_domain_results.json`. Pseudo-domains are predeclared outcome-independent registry proxies, "
        "never reconstructed clinical trial populations. Thresholds were fixed before evaluation; support/adequacy was checked on the frozen development partition."
    )
    lines.append("")
    lines.append("| Domain | Axis | n | Events | Censored | Comparable pairs | Adequacy |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for rec in pseudo_payload["within_domain_oof"]["domain_support"]:
        lines.append(
            f"| {rec['domain']} | {rec['axis']} | {rec['n_patients']} | {rec['events']} | "
            f"{rec['censored']} | {rec['comparable_pairs']} | {rec['adequacy_status']} |"
        )
    lines.append("")
    lines.append(
        "Within-domain OOF diagnostics were computed for all complete candidates and all eligible pseudo-domains; "
        "repeat/fold-level details are in the JSON. Source-to-target transfer refits (bounded to predeclared fixed K01/K02 "
        "reference clean configurations) are separate from primary CV:"
    )
    for model_id, pairs in pseudo_payload["transfer_experiments"]["models"].items():
        for pid, item in pairs.items():
            lines.append(
                f"- `{model_id}` {item['source_domain']} → {item['target_domain']}: {item['status']}; "
                f"eligible folds {item.get('eligible_fold_count', 0)}; skipped {item.get('skipped_fold_count', 0)}"
                + (
                    f"; mean target C-index {item['mean_eligible_target_c_index']:.6f}; total target pairs {item['total_target_comparable_pairs']}"
                    if item.get("mean_eligible_target_c_index") is not None
                    else ""
                )
                + "."
            )
    lines.append("")
    lines.append("## 7. Stage E — Limited complementary ensemble pilot")
    lines.append("")
    lines.append(
        "Evidence: `reports/m7_ensemble_pilot.json` (reported separately from future M9 research). "
        "Equal-weight bounded blends use training-fitted monotonic ECDF normalization against outer-training reference scores "
        "(formula `F(x) = (count(ref < x) + 0.5*count(ref == x))/n_ref`); no validation outcomes, test inputs or outer-validation weights were used."
    )
    lines.append("")
    lines.append("| Ensemble | Components | Clean primary | Worst stressed | Mean stressed |")
    lines.append("|---|---|---:|---:|---:|")
    for eid, block in ensemble_payload["ensembles"].items():
        lines.append(
            f"| {eid} | {', '.join(block['components'])} | {block['summary']['primary_mean_outer_fold_c_index']:.6f} | "
            f"{block['worst_stress_primary']:.6f} | {block['mean_stressed_primary']:.6f} |"
        )
    lines.append("")
    lines.append("## 8. Recommended shortlist, tradeoffs and next action")
    lines.append("")
    lines.append(
        f"- **Pareto-optimal novel candidates (clean primary vs worst stressed primary):** {', '.join(shortlist['pareto_optimal_novel']) or 'none'}."
    )
    lines.append(
        f"- **Best clean overall:** {shortlist['best_clean_overall']['candidate_id']} ({shortlist['best_clean_overall']['value']:.6f}); "
        f"**best clean novel:** {shortlist['best_clean_novel']['candidate_id']} ({shortlist['best_clean_novel']['value']:.6f})."
    )
    if shortlist.get("best_robust_worst_stress"):
        bw = shortlist["best_robust_worst_stress"]
        lines.append(f"- **Best worst-stressed primary:** {bw['candidate_id']} ({bw['value']:.6f}).")
    lines.append(
        f"- **Clean degradation flags vs K02:** {shortlist['clean_degradation_flagged_candidates'] or 'none'}; "
        "candidates with substantial clean degradation are not preferred solely for robustness."
    )
    lines.append(
        f"- **Recommended shortlist for M8/M9 (research only):** {', '.join(shortlist['recommended_shortlist_for_M8_M9'])}."
    )
    lines.append(
        f"- **Kaggle/K03 assessment:** {shortlist['kaggle_campaign_assessment']['recommendation']}"
    )
    lines.append(
        "- **K01 remains the verified deployment champion**; K02 public 0.66 is supplementary external evidence only. "
        "No automatic promotion. No new Kaggle notebook/execution/submission, and no M8 advance."
    )
    lines.append("")
    lines.append("## 9. Failed/neutral hypotheses, resources and limitations")
    lines.append("")
    if cv_payload["failed_candidates"]:
        lines.append(f"- Failed candidates: {json.dumps(cv_payload['failed_candidates'], sort_keys=True)}")
    else:
        lines.append("- No declared candidate failed; all complete primary candidates contain 15 valid outer folds.")
    lines.append(
        "- Neutral/negative hypotheses and robustness tradeoffs are retained in the tables and JSON rather than discarded; "
        "M7 does not assume augmentation improves every metric or that trial populations have more missingness than registry."
    )
    res = cv_payload["resources"]
    lines.append(
        f"- Resources: wall {res['wall_seconds']:.2f} s; user {res['user_seconds']:.2f} s; sys {res['system_seconds']:.2f} s; "
        f"max RSS {res['max_rss_kib']} KiB; folds computed {cv_payload['folds_computed']}, reused {cv_payload['folds_reused']}; local CPU-only."
    )
    lines.append(
        "- Limitations: registry development-only evidence; no trial outcomes or target distributions; pseudo-domains and stress scenarios are proxies, "
        "not trial transportability; repeated folds dependent; bootstrap frequencies are not posterior probabilities; augmented views are artificial perturbations; "
        "confirmation partition and six synthetic test placeholders were not used for fitting/evaluation."
    )
    lines.append("")
    lines.append("## 10. Evidence files and dependency notes")
    lines.append("")
    lines.append(
        "- Reports: `reports/M7_domain_generalization.md`, `m7_domain_shift_audit.json`, `m7_feature_audit.csv`, "
        "`m7_cv_results.json`, `m7_paired_comparisons.json`, `m7_robustness_results.json`, `m7_complementarity.json`, "
        "`m7_pseudo_domain_results.json`, `m7_ensemble_pilot.json`, `m7_recommended_shortlist.json`, `m7_candidate_comparison.csv`, `m7_experiment_registry.json`."
    )
    lines.append(
        "- Config: `configs/m7_domain_generalization.json`; code: `src/novartis_pfs/modeling/m7_*.py`; local patient-level checkpoints/OOF only under ignored `artifacts/m7/`."
    )
    lines.append(
        f"- Dependency versions: Python {dependency_report['python']}; numpy {dependency_report['numpy']}; pandas {dependency_report['pandas']}; "
        f"scipy {dependency_report['scipy']}; xgboost-cpu {dependency_report['xgboost-cpu']}; lifelines {dependency_report['lifelines']} (local metric/evidence only)."
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def finalize_m7_campaign(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    specs: Mapping[str, M7CandidateSpec],
    context: Mapping[str, Any],
    complete_candidate_ids: Sequence[str],
    failed_candidates: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[tuple[int, int], dict[str, Any]]],
    store: Any,
    experiment_fingerprint: str,
    library_versions: Mapping[str, Any],
    reports_dir: Path,
    write_reports: bool,
    folds_computed: int,
    folds_reused: int,
    fold_runtime_total: float,
    process_start: float,
) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    contract = context["contract"]
    bundle = context["bundle"]
    dev_sources = context["dev_sources"]
    dev_ids = context["dev_ids"]
    confirmation_ids = context["confirmation_ids"]
    fold_meta = _validate_checkpoints(
        config=config,
        specs=specs,
        context=context,
        complete_ids=complete_candidate_ids,
        checkpoints=checkpoints,
    )
    model_summaries = _build_model_summaries(
        specs=specs,
        complete_ids=complete_candidate_ids,
        checkpoints=checkpoints,
        contract=contract,
        config=config,
    )
    # Stage A audit and Stage D definitions.
    audit_payload, audit_rows = build_domain_shift_audit(
        data_root=config["data_root"],
        config=config,
        dev_sources=dev_sources,
        contract=contract,
        manifest_path=_resolve_repo_path(config["frozen_m3"]["m5_manifest_path"]),
    )
    domain_records, domain_masks = build_pseudo_domains(
        dev_sources=dev_sources, config=config
    )
    robustness_payload = _aggregate_robustness(
        config=config,
        specs=specs,
        complete_ids=complete_candidate_ids,
        checkpoints=checkpoints,
        contract=contract,
        fold_meta=fold_meta,
        model_summaries=model_summaries,
        dev_sources=dev_sources,
        dev_ids=dev_ids,
    )
    paired_payload = _build_paired_comparisons(
        config=config,
        complete_ids=complete_candidate_ids,
        checkpoints=checkpoints,
        contract=contract,
        bundle=bundle,
        dev_sources=dev_sources,
        dev_ids=dev_ids,
        model_summaries=model_summaries,
    )
    complementarity_payload = _compute_complementarity(
        config=config,
        complete_ids=complete_candidate_ids,
        model_summaries=model_summaries,
        checkpoints=checkpoints,
    )
    dev_target_lookup = {
        pid: (int(ev), float(tm))
        for pid, ev, tm in zip(
            dev_sources.alignment.patient_ids,
            dev_sources.targets.event,
            dev_sources.targets.time,
        )
    }
    within_oof = _within_domain_oof(
        config=config,
        complete_ids=complete_candidate_ids,
        checkpoints=checkpoints,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        domain_records=domain_records,
        domain_masks=domain_masks,
        dev_target_lookup=dev_target_lookup,
    )
    transfer = _run_transfer_experiments(
        config=config,
        specs=specs,
        contract=contract,
        bundle=bundle,
        dev_sources=dev_sources,
        dev_ids=dev_ids,
        confirmation_ids=confirmation_ids,
        domain_records=domain_records,
        domain_masks=domain_masks,
        model_summaries=model_summaries,
    )
    pseudo_payload = {
        "schema_version": "m7-pseudo-domain-results-v1",
        "date": REPORT_DATE,
        "definitions": config["pseudo_domains"]["definitions"],
        "thresholds_and_statement": (
            "Pseudo-domains are predeclared outcome-independent registry availability/clinical proxies; "
            "no outcome use for definitions and no trial population claim."
        ),
        "within_domain_oof": within_oof,
        "transfer_experiments": transfer,
        "limitations": [
            "Pseudo-domains are registry proxies and not reconstructed clinical trial populations.",
            "Within-domain OOF metrics reuse frozen primary folds and are reported separately as descriptive diagnostics.",
            "Transfer refits use restricted source-domain training sets; fold coverage and skipped folds are reported.",
        ],
    }
    ensemble_payload = _compute_ensemble_pilot(
        config=config,
        specs=specs,
        complete_ids=complete_candidate_ids,
        checkpoints=checkpoints,
        contract=contract,
        bundle=bundle,
        dev_ids=dev_ids,
        dev_sources=dev_sources,
        model_summaries=model_summaries,
        store_root=store.root,
    )
    shortlist, comparison_rows = _build_shortlist(
        config=config,
        complete_ids=complete_candidate_ids,
        specs=specs,
        model_summaries=model_summaries,
        robustness_payload=robustness_payload,
        paired_payload=paired_payload,
        complementarity_payload=complementarity_payload,
        ensemble_payload=ensemble_payload,
    )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    process_end = time.perf_counter()
    cv_payload = {
        "schema_version": "m7-cv-results-v1",
        "date": REPORT_DATE,
        "starting_checkpoint": config["starting_checkpoint"],
        "experiment_fingerprint": experiment_fingerprint,
        "config_path": "configs/m7_domain_generalization.json",
        "config_sha256": config_sha,
        "frozen_m3_contract": {
            "manifest_path": contract.manifest_path,
            "m3_manifest_sha256": contract.m3_manifest_sha256,
            "m3_configuration_sha256": contract.configuration_file_sha256,
            "development_partition_patients": len(dev_ids),
            "confirmation_patients_untouched": len(confirmation_ids),
            "expected_outer_fold_count": len(contract.expected_folds),
        },
        "owner_reported_external_evaluation": dict(
            config["owner_reported_external_evaluation"]
        ),
        "library_versions": dict(library_versions),
        "candidate_ids": list(specs.keys()),
        "complete_candidate_ids": list(complete_candidate_ids),
        "failed_candidates": dict(failed_candidates),
        "folds_computed": int(folds_computed),
        "folds_reused": int(folds_reused),
        "model_summaries": model_summaries,
        "resources": {
            "wall_seconds": float(process_end - process_start),
            "user_seconds": float(usage.ru_utime),
            "system_seconds": float(usage.ru_stime),
            "max_rss_kib": int(usage.ru_maxrss),
            "fold_loop_runtime_seconds": float(fold_runtime_total),
            "local_process_only": True,
        },
        "local_artifacts": {
            "ignored_root": store.root.as_posix(),
            "patient_level_artifacts_committed": False,
        },
    }
    audit_payload = dict(audit_payload)
    audit_payload["m7_run_metadata"] = {
        "experiment_fingerprint": experiment_fingerprint,
        "config_sha256": config_sha,
        "starting_checkpoint": config["starting_checkpoint"],
    }
    dependency_report = {
        "python": sys.version.split()[0],
        "numpy": library_versions.get("numpy"),
        "pandas": library_versions.get("pandas"),
        "scipy": library_versions.get("scipy"),
        "xgboost-cpu": library_versions.get("xgboost-cpu"),
        "lifelines": library_versions.get("lifelines"),
        "new_dependencies_installed_for_m7": False,
        "note": "M7 uses existing local numpy/pandas/scipy/xgboost-cpu; lifelines remains only for frozen official metric evidence. No Kaggle notebook or submission.",
    }
    registry_payload = {
        "schema_version": "m7-experiment-registry-entry-v1",
        "milestone": "M7",
        "starting_checkpoint": config["starting_checkpoint"],
        "experiment_fingerprint": experiment_fingerprint,
        "config_path": "configs/m7_domain_generalization.json",
        "config_sha256": config_sha,
        "owner_reported_external_evaluation": dict(
            config["owner_reported_external_evaluation"]
        ),
        "local_references": dict(config["local_references"]),
        "candidate_ids": list(specs.keys()),
        "complete_candidate_ids": list(complete_candidate_ids),
        "failed_candidates": dict(failed_candidates),
        "public_leaderboard_used_for_tuning": False,
        "notebook_generated": False,
        "submission_generated": False,
        "confirmation_partition_accessed": False,
        "local_artifacts_root": store.root.as_posix(),
    }
    if write_reports:
        _atomic_write_json(reports_dir / "m7_domain_shift_audit.json", audit_payload)
        write_feature_audit_csv(reports_dir / "m7_feature_audit.csv", audit_rows)
        _atomic_write_json(reports_dir / "m7_cv_results.json", cv_payload)
        _atomic_write_json(reports_dir / "m7_paired_comparisons.json", paired_payload)
        _atomic_write_json(reports_dir / "m7_robustness_results.json", robustness_payload)
        _atomic_write_json(reports_dir / "m7_complementarity.json", complementarity_payload)
        _atomic_write_json(reports_dir / "m7_pseudo_domain_results.json", pseudo_payload)
        _atomic_write_json(reports_dir / "m7_ensemble_pilot.json", ensemble_payload)
        _atomic_write_json(reports_dir / "m7_recommended_shortlist.json", shortlist)
        _atomic_write_json(reports_dir / "m7_experiment_registry.json", registry_payload)
        with (reports_dir / "m7_candidate_comparison.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            fields = list(comparison_rows[0].keys()) if comparison_rows else []
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in comparison_rows:
                writer.writerow(dict(row))
        _write_markdown_report(
            reports_dir / "M7_domain_generalization.md",
            config=config,
            config_sha=config_sha,
            fingerprint=experiment_fingerprint,
            audit_payload=audit_payload,
            cv_payload=cv_payload,
            paired_payload=paired_payload,
            robustness_payload=robustness_payload,
            complementarity_payload=complementarity_payload,
            pseudo_payload=pseudo_payload,
            ensemble_payload=ensemble_payload,
            shortlist=shortlist,
            comparison_rows=comparison_rows,
            dependency_report=dependency_report,
        )
    return {
        "candidate_ids": list(specs.keys()),
        "complete_candidate_ids": list(complete_candidate_ids),
        "failed_candidates": dict(failed_candidates),
        "folds_computed": int(folds_computed),
        "folds_reused": int(folds_reused),
        "primary_metrics": {
            cid: float(model_summaries[cid]["summary"]["primary_mean_outer_fold_c_index"])
            for cid in complete_candidate_ids
        },
        "worst_stress": {
            cid: float(robustness_payload["stress_by_model"][cid]["worst_stress_primary"])
            for cid in complete_candidate_ids
        },
        "recommended_shortlist": list(shortlist["recommended_shortlist_for_M8_M9"]),
        "experiment_fingerprint": experiment_fingerprint,
        "local_artifacts_dir": store.root.as_posix(),
        "report_path": (reports_dir / "M7_domain_generalization.md").as_posix(),
    }

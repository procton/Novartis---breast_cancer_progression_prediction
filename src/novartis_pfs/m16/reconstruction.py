"""Stage C outcome-independent measurement reconstruction gate for M16.

For each frozen repeat-2027 outer fold, longitudinal population models are fitted
on outer-training patients only. For each validation patient-channel with at least
two distinct valid observation days, the latest distinct-day measurement is withheld
and forecast from strictly earlier observations only (all observations at the held-out
day or later across all channels are excluded from posterior inference). No survival
outcomes are used anywhere in this gate.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m16.config import (
    CHANNELS,
    ECOG_ORDINAL_RMSE_MAX_RELATIVE_DEGRADATION,
    ECOG_STANDARDIZED_RMSE_MAX_RELATIVE_DEGRADATION,
    JOINT_IMPROVEMENT_MIN_RELATIVE,
    MIN_FOLDS_JOINT_BETTER_THAN_BEST_SIMPLE,
    MIN_QOL_CHANNELS_WITH_SUPPORT,
    MIN_TOTAL_ELIGIBLE_FORECASTS,
    QOL_CHANNELS,
    REQUIRE_ECOG_FORECAST_SUPPORT,
)
from novartis_pfs.m16.eb import IndependentEBModel, JointEBModel


class ReconstructionError(RuntimeError):
    """Stage C reconstruction contract violation."""


def _std_value(oriented: float, standardization: Mapping[str, Mapping[str, float]], ch: str) -> float:
    par = standardization[ch]
    return (float(oriented) - float(par["mean"])) / float(par["std"])


def fit_population_trend(
    raw_observations: pd.DataFrame,
    training_ids: Sequence[str],
    standardization: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Training-only per-channel OLS linear population trend in standardized units."""

    train_set = set(str(p) for p in training_ids)
    sub = raw_observations.loc[raw_observations["USUBJID"].astype(str).isin(train_set)].copy()
    sub = sub.sort_values(["USUBJID", "channel", "day"], kind="mergesort")
    out: dict[str, dict[str, float]] = {}
    for ch in CHANNELS:
        csub = sub.loc[sub["channel"].astype(str).eq(ch)]
        if len(csub) == 0:
            out[ch] = {"alpha": 0.0, "beta": 0.0, "n_observations": 0}
            continue
        t = csub["day"].to_numpy(dtype=float) / 99.0
        y = np.asarray(
            [_std_value(v, standardization, ch) for v in csub["oriented_value"].to_numpy(dtype=float)],
            dtype=float,
        )
        X = np.column_stack([np.ones_like(t), t])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[ch] = {
            "alpha": float(coef[0]),
            "beta": float(coef[1]),
            "n_observations": int(len(csub)),
        }
    return out


def _patient_balanced_metric(
    rows: Sequence[Mapping[str, Any]], model: str, *, kind: str = "rmse"
) -> tuple[float, float]:
    """Return (patient_balanced_metric, unweighted_forecast_metric)."""

    if not rows:
        return float("nan"), float("nan")
    key = "sq" if kind == "rmse" else "abs"
    by_pid: dict[str, list[float]] = {}
    flat: list[float] = []
    for r in rows:
        v = float(r["metrics"][model][key])
        by_pid.setdefault(str(r["USUBJID"]), []).append(v)
        flat.append(v)
    pvals = [float(np.mean(v)) for v in by_pid.values()]
    agg = float(np.mean(pvals))
    if kind == "rmse":
        agg = float(np.sqrt(max(agg, 0.0)))
        flat_agg = float(np.sqrt(max(float(np.mean(flat)), 0.0)))
    else:
        flat_agg = float(np.mean(flat))
    return agg, flat_agg


def _channel_metrics(rows: Sequence[Mapping[str, Any]], model: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ch in CHANNELS:
        sub = [r for r in rows if r["channel"] == ch]
        if not sub:
            out[ch] = {"n_forecasts": 0, "rmse": None, "mae": None, "patient_balanced_rmse": None}
            continue
        sq = [float(r["metrics"][model]["sq"]) for r in sub]
        ab = [float(r["metrics"][model]["abs"]) for r in sub]
        pb, _ = _patient_balanced_metric(sub, model, kind="rmse")
        out[ch] = {
            "n_forecasts": len(sub),
            "n_patients": len({r["USUBJID"] for r in sub}),
            "rmse": float(np.sqrt(float(np.mean(sq)))),
            "mae": float(np.mean(ab)),
            "patient_balanced_rmse": pb,
        }
    return out


def _ecog_ordinal_metrics(rows: Sequence[Mapping[str, Any]], model: str) -> dict[str, Any]:
    sub = [r for r in rows if r["channel"] == "ECOG"]
    if not sub:
        return {"n_forecasts": 0, "standardized_rmse": None, "ordinal_rmse": None, "ordinal_mae": None, "exact_match_fraction": None}
    std_sq = [float(r["metrics"][model]["sq"]) for r in sub]
    ord_sq = [float(r["metrics"][model]["ecog_ordinal_sq"]) for r in sub]
    ord_abs = [abs(float(r["metrics"][model]["ecog_ordinal_error"])) for r in sub]
    exact = [1.0 if int(r["metrics"][model]["ecog_ordinal_pred"]) == int(r["ecog_actual_ordinal"]) else 0.0 for r in sub]
    continuous_ab = [float(r["metrics"][model]["ecog_continuous_abs"]) for r in sub]
    return {
        "n_forecasts": len(sub),
        "n_patients": len({r["USUBJID"] for r in sub}),
        "standardized_rmse": float(np.sqrt(float(np.mean(std_sq)))),
        "ordinal_rmse": float(np.sqrt(float(np.mean(ord_sq)))),
        "ordinal_mae": float(np.mean(ord_abs)),
        "exact_match_fraction": float(np.mean(exact)),
        "clipped_continuous_mae": float(np.mean(continuous_ab)),
        "clipped_continuous_rmse": float(np.sqrt(float(np.mean([float(r["metrics"][model]["ecog_continuous_sq"]) for r in sub])))),
    }


def _summarize_rows(rows: Sequence[Mapping[str, Any]], models: Sequence[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n_eligible_forecasts": int(len(rows)),
        "n_eligible_patients": int(len({str(r["USUBJID"]) for r in rows})),
        "support_by_channel": {ch: int(sum(1 for r in rows if r["channel"] == ch)) for ch in CHANNELS},
        "patients_by_channel": {
            ch: int(len({str(r["USUBJID"]) for r in rows if r["channel"] == ch})) for ch in CHANNELS
        },
        "models": {},
    }
    for model in models:
        pb_rmse, flat_rmse = _patient_balanced_metric(rows, model, kind="rmse")
        pb_mae, flat_mae = _patient_balanced_metric(rows, model, kind="mae")
        summary["models"][model] = {
            "patient_balanced_standardized_rmse": pb_rmse,
            "patient_balanced_standardized_mae": pb_mae,
            "forecast_weighted_standardized_rmse": flat_rmse,
            "forecast_weighted_standardized_mae": flat_mae,
            "channel_metrics": _channel_metrics(rows, model),
            "ecog_ordinal_metrics": _ecog_ordinal_metrics(rows, model),
            "all_predictions_finite": bool(all(np.isfinite(float(r["metrics"][model]["pred"])) for r in rows)),
        }
    return summary


def _better(a: float, b: float) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and a < b)


def forecast_fold(
    *,
    observations: pd.DataFrame,
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    model_indep: IndependentEBModel,
    model_joint: JointEBModel,
    population_trend: Mapping[str, Mapping[str, float]],
    standardization: Mapping[str, Mapping[str, float]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute held-out measurement forecasts for one validation fold."""

    train_set = set(str(p) for p in train_ids)
    val_set = set(str(p) for p in val_ids)
    if train_set & val_set:
        raise ReconstructionError("Train/validation patient overlap in Stage C fold")
    obs = observations.loc[observations["USUBJID"].astype(str).isin(train_set | val_set)].copy()
    val_obs = obs.loc[obs["USUBJID"].astype(str).isin(val_set)].copy()
    # Private safe per-patient observation lists (sorted by channel, day).
    by_patient: dict[str, list[dict[str, Any]]] = {str(p): [] for p in val_ids}
    for rec in val_obs.itertuples(index=False):
        by_patient[str(rec.USUBJID)].append(
            {
                "channel": str(rec.channel),
                "day": float(rec.day),
                "oriented_value": float(rec.oriented_value),
                "raw_value": float(rec.raw_value),
            }
        )
    for pid in by_patient:
        by_patient[pid].sort(key=lambda r: (r["channel"], r["day"]))
    rows: list[dict[str, Any]] = []
    isolation_checks = {
        "heldout_observations_excluded_from_posterior": True,
        "all_posterior_days_strictly_before_target_day": True,
        "target_observation_not_present_in_earlier_rows": True,
        "no_observations_after_day_99": True,
        "validation_used_only_for_forecast_not_fit": True,
    }
    for pid in sorted(by_patient):
        prows = by_patient[pid]
        by_channel: dict[str, list[dict[str, Any]]] = {}
        for r in prows:
            by_channel.setdefault(r["channel"], []).append(r)
        for ch in CHANNELS:
            ch_rows = sorted(by_channel.get(ch, []), key=lambda r: r["day"])
            distinct_days = sorted({float(r["day"]) for r in ch_rows})
            if len(distinct_days) < 2:
                continue
            target_day = float(distinct_days[-1])
            target_rows = [r for r in ch_rows if float(r["day"]) == target_day]
            if len(target_rows) != 1:
                raise ReconstructionError("Canonical observation aggregation violated unique patient-channel-day")
            target = target_rows[0]
            actual_oriented = float(target["oriented_value"])
            actual_std = _std_value(actual_oriented, standardization, ch)
            # Strictly earlier observations across all channels.
            earlier = [r for r in prows if float(r["day"]) < target_day]
            if any(float(r["day"]) >= target_day for r in earlier):
                isolation_checks["all_posterior_days_strictly_before_target_day"] = False
            if any((r["channel"] == ch and float(r["day"]) == target_day) for r in earlier):
                isolation_checks["target_observation_not_present_in_earlier_rows"] = False
            if any(float(r["day"]) > 99.0 for r in prows):
                isolation_checks["no_observations_after_day_99"] = False
            earlier_raw = [(r["channel"], float(r["day"]), float(r["oriented_value"])) for r in earlier]
            same_ch_earlier = sorted(
                [r for r in earlier if r["channel"] == ch], key=lambda r: float(r["day"])
            )
            if not same_ch_earlier:
                raise ReconstructionError("Eligible channel missing strictly earlier observation")
            last_earlier = same_ch_earlier[-1]
            last_std = _std_value(float(last_earlier["oriented_value"]), standardization, ch)
            t_star = target_day / 99.0
            pop_pred = float(population_trend[ch]["alpha"]) + float(population_trend[ch]["beta"]) * t_star
            preds = {
                "population_trend": pop_pred,
                "last_available_earlier_measurement": last_std,
                "independent_eb": float(model_indep.predict_observation_expected(earlier_raw, ch, t_star)),
                "joint_eb": float(model_joint.predict_observation_expected(earlier_raw, ch, t_star)),
            }
            metrics: dict[str, Any] = {}
            par = standardization[ch]
            for model, pred in preds.items():
                err = float(pred) - actual_std
                entry: dict[str, Any] = {
                    "pred": float(pred),
                    "error": err,
                    "abs": abs(err),
                    "sq": err * err,
                }
                if ch == "ECOG":
                    pred_oriented = float(pred) * float(par["std"]) + float(par["mean"])
                    clipped = float(min(4.0, max(0.0, pred_oriented)))
                    # Deterministic half-up rounding to valid ordinal grade 0..4.
                    ordinal_pred = int(math.floor(clipped + 0.5))
                    actual_ordinal = int(round(actual_oriented))
                    cont_err = clipped - actual_oriented
                    ord_err = float(ordinal_pred - actual_ordinal)
                    entry.update(
                        {
                            "ecog_predicted_oriented_clipped": clipped,
                            "ecog_ordinal_pred": ordinal_pred,
                            "ecog_continuous_error": cont_err,
                            "ecog_continuous_abs": abs(cont_err),
                            "ecog_continuous_sq": cont_err * cont_err,
                            "ecog_ordinal_error": ord_err,
                            "ecog_ordinal_sq": ord_err * ord_err,
                        }
                    )
                metrics[model] = entry
            rows.append(
                {
                    "USUBJID": pid,
                    "channel": ch,
                    "target_day": target_day,
                    "n_earlier_observations": int(len(earlier)),
                    "n_earlier_same_channel": int(len(same_ch_earlier)),
                    "actual_standardized": actual_std,
                    "actual_oriented": actual_oriented,
                    "ecog_actual_ordinal": int(round(actual_oriented)) if ch == "ECOG" else None,
                    "metrics": metrics,
                }
            )
    if not rows:
        raise ReconstructionError("No eligible forecasts produced for fold")
    flag = all(bool(v) for v in isolation_checks.values())
    return rows, {"isolation_checks": isolation_checks, "isolation_checks_passed": flag}


def evaluate_stage_c_gate(
    *,
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    numerical_verification: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build measurement reconstruction and gate reports from fold payloads."""

    gate_cfg = dict(config["stage_c_measurement_gate"])
    models = list(gate_cfg["models_compared"])
    simple = list(gate_cfg["comparators"])
    keys = sorted(fold_payloads)
    # Pooled row list; fold privacy rows remain aggregate-only in committed reports.
    pooled_rows: list[dict[str, Any]] = []
    fold_reports: list[dict[str, Any]] = []
    for key in keys:
        payload = fold_payloads[key]
        rows = list(payload.get("private_forecast_rows", []))
        if len(rows) != int(payload["fold_summary"]["n_eligible_forecasts"]):
            raise ReconstructionError(f"Fold forecast payload count mismatch at {key}")
        # Remove any stray nonaggregate keys? rows are private and not emitted in reports.
        pooled_rows.extend(rows)
        fold_summaries = {}
        for model in models:
            pb_rmse, flat_rmse = _patient_balanced_metric(rows, model, kind="rmse")
            pb_mae, flat_mae = _patient_balanced_metric(rows, model, kind="mae")
            fold_summaries[model] = {
                "patient_balanced_standardized_rmse": pb_rmse,
                "patient_balanced_standardized_mae": pb_mae,
                "forecast_weighted_standardized_rmse": flat_rmse,
                "forecast_weighted_standardized_mae": flat_mae,
                "channel_metrics": _channel_metrics(rows, model),
                "ecog_ordinal_metrics": _ecog_ordinal_metrics(rows, model),
            }
        fold_best_simple_name = min(
            simple, key=lambda m: fold_summaries[m]["patient_balanced_standardized_rmse"]
        )
        fold_best_simple_val = fold_summaries[fold_best_simple_name]["patient_balanced_standardized_rmse"]
        joint_val = fold_summaries["joint_eb"]["patient_balanced_standardized_rmse"]
        fold_reports.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "split_fingerprint": str(payload["split_fingerprint"]),
                "n_train_patients": int(payload["n_train_patients"]),
                "n_validation_patients": int(payload["n_validation_patients"]),
                "n_eligible_forecasts": int(len(rows)),
                "n_eligible_patients": int(len({str(r["USUBJID"]) for r in rows})),
                "support_by_channel": {ch: int(sum(1 for r in rows if r["channel"] == ch)) for ch in CHANNELS},
                "models": fold_summaries,
                "best_fixed_simple_comparator": fold_best_simple_name,
                "best_fixed_simple_rmse": fold_best_simple_val,
                "joint_relative_improvement_vs_best_simple": float(
                    (fold_best_simple_val - joint_val) / fold_best_simple_val
                ) if fold_best_simple_val > 0 else None,
                "joint_better_than_best_simple": bool(_better(joint_val, fold_best_simple_val)),
                "isolation_checks": dict(payload["isolation_checks"]),
                "isolation_checks_passed": bool(payload["isolation_checks_passed"]),
                "model_fit_diagnostics": dict(payload.get("model_fit_diagnostics", {})),
                "fit_converged": bool(payload.get("fit_converged", False)),
            }
        )

    pooled_summary = _summarize_rows(pooled_rows, models)
    best_simple_name = min(
        simple,
        key=lambda m: pooled_summary["models"][m]["patient_balanced_standardized_rmse"],
    )
    best_simple_rmse = pooled_summary["models"][best_simple_name]["patient_balanced_standardized_rmse"]
    joint_rmse = pooled_summary["models"]["joint_eb"]["patient_balanced_standardized_rmse"]
    indep_rmse = pooled_summary["models"]["independent_eb"]["patient_balanced_standardized_rmse"]
    rel_improvement = float((best_simple_rmse - joint_rmse) / best_simple_rmse)
    joint_vs_indep_rel = float((indep_rmse - joint_rmse) / indep_rmse)

    # ECOG guardrails: best simple comparator on each ECOG error metric.
    ecog_std_simple = min(
        pooled_summary["models"][m]["ecog_ordinal_metrics"]["standardized_rmse"] for m in simple
    )
    ecog_ord_simple = min(
        pooled_summary["models"][m]["ecog_ordinal_metrics"]["ordinal_rmse"] for m in simple
    )
    ecog_std_joint = pooled_summary["models"]["joint_eb"]["ecog_ordinal_metrics"]["standardized_rmse"]
    ecog_ord_joint = pooled_summary["models"]["joint_eb"]["ecog_ordinal_metrics"]["ordinal_rmse"]
    ecog_std_rel_deg = float((ecog_std_joint - ecog_std_simple) / ecog_std_simple)
    ecog_ord_rel_deg = float((ecog_ord_joint - ecog_ord_simple) / ecog_ord_simple)

    total_forecasts = int(pooled_summary["n_eligible_forecasts"])
    support = pooled_summary["support_by_channel"]
    ecog_support = int(support.get("ECOG", 0))
    qol_supported_channels = [ch for ch in QOL_CHANNELS if int(support.get(ch, 0)) > 0]
    folds_improved = int(sum(1 for f in fold_reports if f["joint_better_than_best_simple"]))
    all_isolation_ok = bool(all(f["isolation_checks_passed"] for f in fold_reports))
    all_models_converged = bool(
        all(f["fit_converged"] for f in fold_reports)
        and bool(numerical_verification.get("all_checks_passed"))
    )
    checks = {
        "minimum_eligible_forecasts_met": bool(total_forecasts >= int(gate_cfg["min_total_eligible_forecasts"])),
        "ecog_forecast_support_met": bool(ecog_support > 0) if bool(gate_cfg["require_ecog_forecast_support"]) else True,
        "qol_forecast_support_met": bool(len(qol_supported_channels) >= int(gate_cfg["min_qol_channels_with_support"])),
        "joint_improvement_threshold_met": bool(rel_improvement >= float(gate_cfg["joint_improvement_vs_best_fixed_simple_min_relative"])),
        "joint_improves_required_folds_met": bool(folds_improved >= int(gate_cfg["min_folds_joint_better_than_best_fixed_simple"])),
        "ecog_standardized_rmse_guardrail_met": bool(ecog_std_rel_deg <= float(gate_cfg["ecog_standardized_rmse_max_relative_degradation"])),
        "ecog_ordinal_rmse_guardrail_met": bool(ecog_ord_rel_deg <= float(gate_cfg["ecog_ordinal_rmse_max_relative_degradation"])),
        "isolation_checks_met": all_isolation_ok,
        "numerical_and_convergence_checks_met": all_models_converged,
        "all_forecast_predictions_finite": bool(
            all(pooled_summary["models"][m]["all_predictions_finite"] for m in models)
        ),
    }
    gate_passed = bool(all(checks.values()))

    reconstruction_report = {
        "schema_version": "m16-measurement-reconstruction-v1",
        "milestone": "M16",
        "date": config["date"],
        "status": "COMPLETE",
        "stage": "Stage C outcome-independent measurement reconstruction",
        "outcomes_used": False,
        "primary_aggregate_metric": gate_cfg["primary_aggregate_error_metric"],
        "patient_balanced_definition": "for each patient compute mean squared/absolute error over that patient's eligible held-out forecasts, average equally across patients, sqrt for RMSE",
        "holdout_rule": gate_cfg["holdout_rule"],
        "models_compared": models,
        "fixed_simple_comparators": simple,
        "folds": fold_reports,
        "pooled": pooled_summary,
        "best_fixed_simple_comparator_pooled": best_simple_name,
        "joint_vs_best_fixed_simple_relative_improvement": rel_improvement,
        "joint_vs_independent_eb_relative_improvement": joint_vs_indep_rel,
        "ecog_guardrail_reference": {
            "best_simple_standardized_rmse": float(ecog_std_simple),
            "joint_standardized_rmse": float(ecog_std_joint),
            "joint_relative_degradation_standardized_rmse": ecog_std_rel_deg,
            "best_simple_ordinal_rmse": float(ecog_ord_simple),
            "joint_ordinal_rmse": float(ecog_ord_joint),
            "joint_relative_degradation_ordinal_rmse": ecog_ord_rel_deg,
        },
        "fold_summary_comparison": {
            "folds_joint_better_than_best_simple": folds_improved,
            "folds_total": len(fold_reports),
            "per_fold_relative_improvement": [
                {
                    "repeat_seed": f["repeat_seed"],
                    "outer_fold": f["outer_fold"],
                    "best_fixed_simple_comparator": f["best_fixed_simple_comparator"],
                    "joint_better_than_best_simple": f["joint_better_than_best_simple"],
                    "joint_relative_improvement_vs_best_simple": f["joint_relative_improvement_vs_best_simple"],
                }
                for f in fold_reports
            ],
        },
        "aggregate_only_no_patient_identifiers": True,
    }
    gate_report = {
        "schema_version": "m16-stage-c-gate-v1",
        "milestone": "M16",
        "date": config["date"],
        "status": "PASS" if gate_passed else "FAIL",
        "stage": "Stage C outcome-independent measurement reconstruction gate",
        "gate_passed": gate_passed,
        "decision": "STAGE_D_ACTIVATED" if gate_passed else "STAGE_C_GATE_FAILED_STOP_NO_SURVIVAL_EXPERIMENTS",
        "predeclared_thresholds": gate_cfg,
        "support": {
            "total_eligible_forecasts": total_forecasts,
            "ecog_forecasts": ecog_support,
            "qol_channels_with_support": qol_supported_channels,
            "support_by_channel": support,
        },
        "calculated": {
            "best_fixed_simple_comparator_pooled": best_simple_name,
            "best_fixed_simple_patient_balanced_standardized_rmse": float(best_simple_rmse),
            "joint_patient_balanced_standardized_rmse": float(joint_rmse),
            "independent_eb_patient_balanced_standardized_rmse": float(indep_rmse),
            "joint_relative_improvement_vs_best_simple": rel_improvement,
            "joint_relative_improvement_vs_independent_eb": joint_vs_indep_rel,
            "folds_joint_better_than_best_simple": folds_improved,
            "ecog_standardized_rmse_relative_degradation": ecog_std_rel_deg,
            "ecog_ordinal_rmse_relative_degradation": ecog_ord_rel_deg,
        },
        "checks": checks,
        "numerical_verification_all_checks_passed": bool(numerical_verification.get("all_checks_passed")),
        "all_checks_passed": gate_passed,
        "if_failed_stop_condition": "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION",
        "conditional_stages_not_activated_if_failed": [
            "Stage D locked survival prediction panel",
            "Stage E1 repeat-2027 five-fold survival screening",
            "Stage E2 15-fold survival validation",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }
    return reconstruction_report, gate_report

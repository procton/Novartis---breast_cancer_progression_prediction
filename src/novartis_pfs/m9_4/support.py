"""Pure support functions for M9.4 independent confirmation protocol.

Includes fixed panel arithmetic, development-only reference split construction
using accepted M3 stratification/ranking rules, confirmation scoring helpers,
deterministic paired patient bootstrap wrapper, rank/pair metrics and the
predeclared recommendation rule. No confirmation outcomes are loaded here;
callers supply outcomes only after predictions are frozen.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from novartis_pfs.m9.support import (
    M9SupportError,
    pair_complementarity_metrics,
    within_fold_spearman,
)
from novartis_pfs.m9_4.config import (
    M94_BOOTSTRAP_B,
    M94_BOOTSTRAP_SEED,
    M94_CHALLENGER_ID,
    M94_CTRL_ID,
    M94_EXPECTED_CONFIRM_CENSORED,
    M94_EXPECTED_CONFIRM_EVENTS,
    M94_EXPECTED_CONFIRM_SIZE,
    M94_PANEL_IDS,
    M94_ROUTE_THRESHOLDS,
    M94_REFERENCE_FOLDS,
    M94_REFERENCE_RANKING_TEMPLATE,
    M94_REFERENCE_SEED,
)
from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.validation.metric import fold_registry_concordance
from novartis_pfs.validation.splits import (
    _assign_folds,
    assign_time_strata,
    base_cell_keys,
    canonical_fingerprint,
    comparable_pair_count,
)


class M94SupportError(ValueError):
    """Invalid M9.4 calculation or contract."""


def confirmation_panel_predictions(
    *,
    k03: Sequence[float] | np.ndarray,
    t730_normalized: Sequence[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Apply frozen two-model panel formulas without re-normalizing combined scores."""

    k = np.asarray(k03, dtype=float).reshape(-1)
    t = np.asarray(t730_normalized, dtype=float).reshape(-1)
    if len(k) == 0 or len(k) != len(t):
        raise M94SupportError("M9.4 panel K03/T730 prediction lengths differ or are empty")
    if not bool(np.isfinite(k).all()) or not bool(np.isfinite(t).all()):
        raise M94SupportError("M9.4 panel predictions must be finite")
    if bool(np.any(t < -1e-12)) or bool(np.any(t > 1.0 + 1e-12)):
        raise M94SupportError("M9.4 T730 normalized predictions outside [0,1]")
    if bool(np.any(k < -1e-12)) or bool(np.any(k > 1.0 + 1e-12)):
        raise M94SupportError("M9.4 K03 normalized ensemble predictions outside [0,1]")
    challenger = 0.90 * k + 0.10 * t
    if not bool(np.isfinite(challenger).all()):
        raise M94SupportError("M9.4 challenger prediction non-finite")
    return {
        M94_CTRL_ID: k.astype(float, copy=True),
        M94_CHALLENGER_ID: challenger.astype(float, copy=True),
    }


def make_reference_split(
    development_ids: Sequence[str],
    *,
    events: Sequence[int],
    times: Sequence[float],
    m3_config: Mapping[str, Any],
    seed: int = M94_REFERENCE_SEED,
    folds: int = M94_REFERENCE_FOLDS,
    ranking_template: str = M94_REFERENCE_RANKING_TEMPLATE,
) -> dict[str, Any]:
    """Deterministically build the separate 3-fold development reference split.

    Uses the accepted M3 event-status x five-stratum definitions and the accepted
    within-stratum SHA-256 rank round-robin assignment and sparse-cell fallback.
    Only authorized development patients/outcomes are accepted here.
    """

    ids = [str(pid) for pid in development_ids]
    ev = np.asarray(events, dtype=int).reshape(-1)
    tm = np.asarray(times, dtype=float).reshape(-1)
    if len(ids) == 0 or len(ids) != len(ev) or len(ids) != len(tm):
        raise M94SupportError("M9.4 reference split input lengths differ or are empty")
    if len(set(ids)) != len(ids):
        raise M94SupportError("M9.4 reference split development IDs contain duplicates")
    if not bool(np.isfinite(tm).all()) or bool(np.any(tm <= 99.0)):
        raise M94SupportError("M9.4 reference split development times must be >99 days")
    if not bool(np.isin(ev, [0, 1]).all()):
        raise M94SupportError("M9.4 reference split events must be binary 0/1")
    if int(folds) != M94_REFERENCE_FOLDS or int(seed) != M94_REFERENCE_SEED:
        raise M94SupportError("M9.4 reference split requires seed 2031 and 3 folds")
    strata = assign_time_strata(tm, m3_config)
    frame = pd.DataFrame(
        {
            "USUBJID": ids,
            "event": ev,
            "days": tm,
            "event_status": [f"event{int(v)}" for v in ev],
            "time_stratum": strata,
            "cell": [f"event{int(v)}_{s}" for v, s in zip(ev, strata)],
        }
    ).sort_values("USUBJID", kind="mergesort").reset_index(drop=True)
    assignment, strategy, fallback_applied, fallback_reason = _assign_folds(
        frame,
        folds=int(folds),
        ranking_template=str(ranking_template),
        seed_values={"reference_seed": int(seed)},
        min_cell_count=int(folds),
        config=m3_config,
    )
    if set(assignment) != set(ids):
        raise M94SupportError("M9.4 reference split does not cover every development patient")
    fold_rows = []
    seen: set[str] = set()
    for fold in range(int(folds)):
        val_ids = sorted(uid for uid in ids if int(assignment[uid]) == fold)
        train_ids = sorted(uid for uid in ids if uid not in set(val_ids))
        if not val_ids:
            raise M94SupportError(f"M9.4 reference split fold {fold} is empty")
        if set(val_ids) & set(train_ids) or set(val_ids) | set(train_ids) != set(ids):
            raise M94SupportError("M9.4 reference split train/validation partition invalid")
        if seen & set(val_ids):
            raise M94SupportError("M9.4 reference split folds overlap")
        seen.update(val_ids)
        mask = frame["USUBJID"].astype(str).isin(val_ids).to_numpy()
        val_ev = frame.loc[mask, "event"].to_numpy(dtype=int)
        val_tm = frame.loc[mask, "days"].to_numpy(dtype=float)
        train_mask = ~mask
        cell_counts = {
            cell: int(((frame["cell"] == cell) & mask).sum()) for cell in base_cell_keys(m3_config)
        }
        dev_cell_counts = {
            cell: int((frame["cell"] == cell).sum()) for cell in base_cell_keys(m3_config)
        }
        fold_fp = canonical_fingerprint(
            f"m9-4-reference-fold-v1:{int(seed)}:{fold}", val_ids
        )
        fold_rows.append(
            {
                "fold_index": int(fold),
                "validation_fingerprint": fold_fp,
                "validation_patient_count": int(len(val_ids)),
                "training_patient_count": int(len(train_ids)),
                "validation_events": int((val_ev == 1).sum()),
                "validation_censored": int((val_ev == 0).sum()),
                "training_events": int(((frame.loc[train_mask, "event"].to_numpy(dtype=int)) == 1).sum()),
                "training_censored": int(((frame.loc[train_mask, "event"].to_numpy(dtype=int)) == 0).sum()),
                "validation_comparable_pairs": int(
                    comparable_pair_count(val_tm, val_ev, minimum_event_time=99.0)
                ),
                "validation_cell_counts": cell_counts,
                "development_cell_counts": dev_cell_counts,
                "training_validation_disjoint": True,
                "validation_ids_sorted": True,
                # Private in-memory membership for downstream cross-fitting; never commit.
                "_training_ids": train_ids,
                "_validation_ids": val_ids,
            }
        )
    if seen != set(ids) or len(seen) != len(ids):
        raise M94SupportError("M9.4 reference split coverage is incomplete or duplicated")
    overall_fp = canonical_fingerprint(
        f"m9-4-reference-split-v1:{int(seed)}",
        sorted(f"{uid}:{int(assignment[uid])}" for uid in ids),
    )
    return {
        "schema_version": "m9-4-reference-split-v1",
        "seed": int(seed),
        "folds": int(folds),
        "stratify_by": "event_status_x_time_strata",
        "ranking_template": str(ranking_template),
        "stratum_strategy_used": strategy,
        "fallback_applied": bool(fallback_applied),
        "fallback_reason": fallback_reason,
        "overall_fingerprint": overall_fp,
        "fold_rows": fold_rows,
        "assignment": assignment,
        "development_ids": ids,
        "development_events": ev,
        "development_times": tm,
        "all_checks_passed": True,
    }


def reference_split_manifest_payload(
    split: Mapping[str, Any],
    *,
    protocol_config_sha256: str,
    m3_config_sha256: str,
    m3_manifest_sha256: str,
    dev_membership_sha256: str,
    confirm_fingerprint: str,
) -> dict[str, Any]:
    rows = []
    for row in split["fold_rows"]:
        rows.append(
            {k: v for k, v in row.items() if not str(k).startswith("_")}
        )
    return {
        "schema_version": "m9-4-reference-split-manifest-v1",
        "date": "2026-12-24",
        "milestone": "M9.4A",
        "protocol_config_sha256": protocol_config_sha256,
        "m3_config_sha256": m3_config_sha256,
        "m3_fold_manifest_sha256": m3_manifest_sha256,
        "development_membership_sha256": dev_membership_sha256,
        "confirmation_membership_fingerprint": confirm_fingerprint,
        "confirmation_partition_unmodified": True,
        "m3_validation_configuration_unmodified": True,
        "reference_split": {
            "schema_version": "m9-4-reference-split-fingerprints-v1",
            "seed": int(split["seed"]),
            "folds": int(split["folds"]),
            "partition": "complete frozen 974-patient development partition",
            "stratify_by": split["stratify_by"],
            "ranking_template": split["ranking_template"],
            "ranking_algorithm": "sha256 hex digest ascending, tie-break USUBJID ascending",
            "assignment_method": "within_stratum_sha256_rank_round_robin",
            "stratum_strategy_used": split["stratum_strategy_used"],
            "fallback_applied": bool(split["fallback_applied"]),
            "fallback_reason": split["fallback_reason"],
            "overall_fingerprint": split["overall_fingerprint"],
            "fold_fingerprints": [
                {
                    "fold_index": int(r["fold_index"]),
                    "validation_fingerprint": r["validation_fingerprint"],
                }
                for r in rows
            ],
            "fold_summaries": rows,
            "all_checks_passed": bool(split["all_checks_passed"]),
            "coverage_exactly_once": True,
            "training_validation_disjoint": True,
            "development_only": True,
            "confirmation_ids_excluded": True,
            "m3_config_modified": False,
            "patient_level_membership_committed": False,
        },
        "limitations": [
            "Reference split is a new development-only configuration using accepted M3 stratification/assignment rules; it does not modify frozen M3 outer/inner validation splits.",
            "Reference folds are used only to construct the frozen training-only ECDF distribution for the TabICLv2 RMST730 component.",
        ],
    }


def _confirmation_strata(events: np.ndarray, times: np.ndarray, m3_config: Mapping[str, Any]) -> list[str]:
    strata = assign_time_strata(times, m3_config)
    return [f"event{int(v)}_{s}" for v, s in zip(events, strata)]


def evaluate_predictions_on_targets(
    *,
    model_predictions: Mapping[str, Sequence[float] | np.ndarray],
    patient_ids: Sequence[str],
    events: Sequence[int],
    times: Sequence[float],
    m3_config: Mapping[str, Any],
    protocol_shas: Mapping[str, Any],
    config: Mapping[str, Any],
    n_resamples: int = M94_BOOTSTRAP_B,
    seed: int = M94_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Score clean and stress predictions on one frozen confirmation target set.

    Called only after prediction artifacts are frozen and all targets are
    validated against the locked partition identity. Returns aggregate-only
    metrics, uncertainty, adequacy diagnostics and recommendation decision.
    """

    ids = [str(pid) for pid in patient_ids]
    ev = np.asarray(events, dtype=int).reshape(-1)
    tm = np.asarray(times, dtype=float).reshape(-1)
    if len(ids) != len(ev) or len(ids) != len(tm) or len(ids) == 0:
        raise M94SupportError("M9.4 confirmation target lengths differ or are empty")
    if len(set(ids)) != len(ids):
        raise M94SupportError("M9.4 confirmation IDs contain duplicates")
    expected_cases = [
        "clean",
        *[f"frozen__{sid}" for sid in config["confirmation_evaluation"]["frozen_robustness_scenarios"]],
        *[f"schedule__{sid}" for sid in config["confirmation_evaluation"]["schedule_stress_scenarios"]],
    ]
    # model_predictions is keyed by candidate -> case -> array.
    if set(model_predictions) != {M94_CTRL_ID, M94_CHALLENGER_ID}:
        raise M94SupportError("M9.4 confirmation predictions must contain exactly the two locked panel models")
    clean_scores: dict[str, Any] = {}
    clean_pred_arrays: dict[str, np.ndarray] = {}
    for cid in M94_PANEL_IDS:
        if cid not in model_predictions:
            raise M94SupportError(f"M9.4 missing model predictions: {cid}")
        cases = model_predictions[cid]
        if set(cases) != set(expected_cases):
            raise M94SupportError(f"M9.4 prediction case set mismatch for {cid}")
        clean_pred = np.asarray(cases["clean"], dtype=float).reshape(-1)
        if len(clean_pred) != len(ids) or not bool(np.isfinite(clean_pred).all()):
            raise M94SupportError(f"M9.4 clean predictions invalid for {cid}")
        clean_pred_arrays[cid] = clean_pred
        score = fold_registry_concordance(tm, clean_pred, ev)
        clean_scores[cid] = {
            "c_index": float(score.c_index),
            "n_patients": int(score.n),
            "events": int(score.events),
            "censored": int(score.censored),
            "comparable_pairs": int(score.comparable_pairs),
        }
    k03_clean = clean_scores[M94_CTRL_ID]
    w10_clean = clean_scores[M94_CHALLENGER_ID]
    if int(k03_clean["n_patients"]) != M94_EXPECTED_CONFIRM_SIZE or int(k03_clean["events"]) != M94_EXPECTED_CONFIRM_EVENTS or int(k03_clean["censored"]) != M94_EXPECTED_CONFIRM_CENSORED:
        raise M94SupportError("M9.4 confirmation target counts do not match locked 172/91/81 contract")
    if (int(w10_clean["n_patients"]), int(w10_clean["events"]), int(w10_clean["censored"]), int(w10_clean["comparable_pairs"])) != (
        int(k03_clean["n_patients"]), int(k03_clean["events"]), int(k03_clean["censored"]), int(k03_clean["comparable_pairs"])
    ):
        raise M94SupportError("M9.4 panel models scored on inconsistent confirmation fold counts")
    try:
        pair_metrics = pair_complementarity_metrics(
            candidate=clean_pred_arrays[M94_CHALLENGER_ID],
            reference=clean_pred_arrays[M94_CTRL_ID],
            event=ev,
            time=tm,
        )
    except M9SupportError as exc:
        raise M94SupportError(str(exc)) from exc
    spearman = within_fold_spearman(
        clean_pred_arrays[M94_CHALLENGER_ID], clean_pred_arrays[M94_CTRL_ID]
    )
    tau = kendalltau(
        clean_pred_arrays[M94_CHALLENGER_ID], clean_pred_arrays[M94_CTRL_ID], variant="b"
    ).statistic
    rank_agreement = {
        "spearman": float(spearman) if spearman is not None and math.isfinite(float(spearman)) else None,
        "kendall_tau_b": float(tau) if tau is not None and math.isfinite(float(tau)) else None,
        "constant_prediction_rank_undefined": bool(spearman is None),
    }
    strata = _confirmation_strata(ev, tm, m3_config)
    single_fold = [
        {
            "repeat_index": 0,
            "outer_fold": 0,
            "validation_ids": ids,
            "event": ev,
            "time": tm,
            "predictions_by_model": {
                M94_CTRL_ID: clean_pred_arrays[M94_CTRL_ID],
                M94_CHALLENGER_ID: clean_pred_arrays[M94_CHALLENGER_ID],
            },
        }
    ]
    observed_primary = {cid: float(clean_scores[cid]["c_index"]) for cid in M94_PANEL_IDS}
    try:
        boot_raw = paired_patient_bootstrap(
            development_ids=ids,
            event=ev,
            time=tm,
            strata=strata,
            fold_specs=single_fold,
            observed_primary_by_model=observed_primary,
            comparisons=[(M94_CHALLENGER_ID, M94_CTRL_ID)],
            n_resamples=int(n_resamples),
            seed=int(seed),
        )
    except ValueError as exc:
        raise M94SupportError(f"M9.4 confirmation bootstrap failed: {exc}") from exc
    diff = boot_raw["comparisons"][0]
    observed_delta = float(observed_primary[M94_CHALLENGER_ID] - observed_primary[M94_CTRL_ID])
    if abs(float(diff["observed_primary_delta"]) - observed_delta) > 1e-12:
        raise M94SupportError("M9.4 bootstrap observed delta mismatch")
    boot_summary = {
        "method": boot_raw["method"],
        "resampling_unit": "patient identifier; single frozen 172-patient confirmation holdout",
        "stratification": "accepted M3 event status x five observed-time strata",
        "repeat_cv_aggregation_applies": False,
        "single_independent_holdout": True,
        "paired_candidate_champion_resamples": True,
        "common_patient_resampling_weights": True,
        "bootstrap_replicates": int(boot_raw["bootstrap_replicates"]),
        "valid_replicates": int(boot_raw["valid_replicates"]),
        "skipped_degenerate_replicates": int(boot_raw["skipped_degenerate_replicates"]),
        "seed": int(boot_raw["seed"]),
        "bootstrap_delta_mean": float(diff["bootstrap_delta_mean"]),
        "bootstrap_delta_sd": float(diff["bootstrap_delta_sd"]),
        "bootstrap_delta_ci_95_low": float(diff["bootstrap_delta_ci_95_low"]),
        "bootstrap_delta_ci_95_high": float(diff["bootstrap_delta_ci_95_high"]),
        "bootstrap_probability_delta_gt_zero": float(diff["bootstrap_probability_delta_gt_zero"]),
        "models": boot_raw["models"],
        "conditional_on_frozen_predictions_not_refitting": True,
        "frequencies_not_posterior_probabilities": True,
    }
    stress_results: dict[str, dict[str, Any]] = {}
    for case_key in expected_cases[1:]:
        per_model = {}
        for cid in M94_PANEL_IDS:
            arr = np.asarray(model_predictions[cid][case_key], dtype=float).reshape(-1)
            if len(arr) != len(ids) or not bool(np.isfinite(arr).all()):
                raise M94SupportError(f"M9.4 stress prediction invalid: {cid}:{case_key}")
            sc = fold_registry_concordance(tm, arr, ev)
            per_model[cid] = {
                "c_index": float(sc.c_index),
                "n_patients": int(sc.n),
                "events": int(sc.events),
                "censored": int(sc.censored),
                "comparable_pairs": int(sc.comparable_pairs),
            }
        stress_results[case_key] = {
            "k03_c_index": per_model[M94_CTRL_ID]["c_index"],
            "challenger_c_index": per_model[M94_CHALLENGER_ID]["c_index"],
            "delta_challenger_minus_k03": float(
                per_model[M94_CHALLENGER_ID]["c_index"] - per_model[M94_CTRL_ID]["c_index"]
            ),
            "k03_counts": {k: per_model[M94_CTRL_ID][k] for k in ("n_patients", "events", "censored", "comparable_pairs")},
            "challenger_counts": {k: per_model[M94_CHALLENGER_ID][k] for k in ("n_patients", "events", "censored", "comparable_pairs")},
        }
    frozen_sids = list(config["confirmation_evaluation"]["frozen_robustness_scenarios"])
    sched_sids = list(config["confirmation_evaluation"]["schedule_stress_scenarios"])
    frozen_k03 = {sid: float(stress_results[f"frozen__{sid}"]["k03_c_index"]) for sid in frozen_sids}
    frozen_w10 = {sid: float(stress_results[f"frozen__{sid}"]["challenger_c_index"]) for sid in frozen_sids}
    sched_k03 = {sid: float(stress_results[f"schedule__{sid}"]["k03_c_index"]) for sid in sched_sids}
    sched_w10 = {sid: float(stress_results[f"schedule__{sid}"]["challenger_c_index"]) for sid in sched_sids}
    worst_f_k03_sid = min(frozen_k03, key=lambda s: (frozen_k03[s], s))
    worst_f_w10_sid = min(frozen_w10, key=lambda s: (frozen_w10[s], s))
    worst_s_k03_sid = min(sched_k03, key=lambda s: (sched_k03[s], s))
    worst_s_w10_sid = min(sched_w10, key=lambda s: (sched_w10[s], s))
    robustness_summary = {
        "frozen_scenarios": {
            "k03_worst": {"scenario_id": worst_f_k03_sid, "c_index": frozen_k03[worst_f_k03_sid]},
            "challenger_worst": {"scenario_id": worst_f_w10_sid, "c_index": frozen_w10[worst_f_w10_sid]},
            "k03_mean": float(np.mean(list(frozen_k03.values()))),
            "challenger_mean": float(np.mean(list(frozen_w10.values()))),
            "worst_delta_challenger_minus_k03": float(frozen_w10[worst_f_w10_sid] - frozen_k03[worst_f_k03_sid]),
            "mean_delta_challenger_minus_k03": float(np.mean(list(frozen_w10.values())) - np.mean(list(frozen_k03.values()))),
        },
        "schedule_scenarios": {
            "k03_worst": {"scenario_id": worst_s_k03_sid, "c_index": sched_k03[worst_s_k03_sid]},
            "challenger_worst": {"scenario_id": worst_s_w10_sid, "c_index": sched_w10[worst_s_w10_sid]},
            "k03_mean": float(np.mean(list(sched_k03.values()))),
            "challenger_mean": float(np.mean(list(sched_w10.values()))),
            "worst_delta_challenger_minus_k03": float(sched_w10[worst_s_w10_sid] - sched_k03[worst_s_k03_sid]),
            "mean_delta_challenger_minus_k03": float(np.mean(list(sched_w10.values())) - np.mean(list(sched_k03.values()))),
            "scenario_deltas": {
                sid: float(sched_w10[sid] - sched_k03[sid]) for sid in sched_sids
            },
        },
        "per_scenario": stress_results,
        "confirmation_stress_validation_features_only": True,
        "confirmation_stress_fitted_state_unchanged": True,
    }
    decision = assess_recommendation(
        clean_delta=observed_delta,
        bootstrap_ci_low=float(diff["bootstrap_delta_ci_95_low"]),
        bootstrap_ci_high=float(diff["bootstrap_delta_ci_95_high"]),
        worst_frozen_delta=float(robustness_summary["frozen_scenarios"]["worst_delta_challenger_minus_k03"]),
        mean_frozen_delta=float(robustness_summary["frozen_scenarios"]["mean_delta_challenger_minus_k03"]),
        mean_schedule_delta=float(robustness_summary["schedule_scenarios"]["mean_delta_challenger_minus_k03"]),
        worst_schedule_delta=float(robustness_summary["schedule_scenarios"]["worst_delta_challenger_minus_k03"]),
    )
    # Subgroup adequacy diagnostics: accepted M3 S06 floors. Inadequate cells are descriptive-only.
    subgroup_rule = config["confirmation_evaluation"]["subgroup_adequacy"]
    cell_labels = _confirmation_strata(ev, tm, m3_config)
    subgroup_rows = []
    for cell in sorted(set(cell_labels)):
        mask = np.asarray([x == cell for x in cell_labels], dtype=bool)
        n = int(mask.sum())
        e = int((ev[mask] == 1).sum())
        c = int((ev[mask] == 0).sum())
        pairs = int(comparable_pair_count(tm[mask], ev[mask], minimum_event_time=99.0)) if n else 0
        adequate = bool(
            n >= int(subgroup_rule["n_patients_min"])
            and e >= int(subgroup_rule["events_min"])
            and c >= int(subgroup_rule["censored_min"])
            and pairs > 0
        )
        row = {
            "stratum": cell,
            "n_patients": n,
            "events": e,
            "censored": c,
            "comparable_pairs": pairs,
            "adequacy_status": "eligible_descriptive" if adequate else "inadequate_descriptive_only",
            "k03_c_index": None,
            "challenger_c_index": None,
            "delta_challenger_minus_k03": None,
        }
        if adequate:
            sc_k = fold_registry_concordance(tm[mask], clean_pred_arrays[M94_CTRL_ID][mask], ev[mask])
            sc_w = fold_registry_concordance(tm[mask], clean_pred_arrays[M94_CHALLENGER_ID][mask], ev[mask])
            row["k03_c_index"] = float(sc_k.c_index)
            row["challenger_c_index"] = float(sc_w.c_index)
            row["delta_challenger_minus_k03"] = float(sc_w.c_index - sc_k.c_index)
        subgroup_rows.append(row)
    return {
        "schema_version": "m9-4-confirmation-scoring-v1",
        "date": "2026-12-24",
        "milestone": "M9.4B",
        "protocol_shas": dict(protocol_shas),
        "total_config_sha256": str(protocol_shas.get("protocol_config_sha256")),
        "panel_models": list(M94_PANEL_IDS),
        "confirmation_target_contract": {
            "n_patients": len(ids),
            "events": int((ev == 1).sum()),
            "censored": int((ev == 0).sum()),
            "exactly_locked_172_91_81": True,
        },
        "primary_endpoint": {
            "metric": "lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)",
            "direction": "higher prediction = higher risk of earlier progression",
            "models": clean_scores,
            "delta_challenger_minus_k03": observed_delta,
        },
        "paired_confidence_interval": boot_summary,
        "comparable_pair_counts": int(pair_metrics["total_comparable_pairs"]),
        "pair_complementarity_challenger_vs_k03": {
            "total_comparable_pairs": int(pair_metrics["total_comparable_pairs"]),
            "pair_ranking_disagreement_count": int(pair_metrics["pair_ranking_disagreement_count"]),
            "pair_ranking_disagreement_fraction": float(pair_metrics["pair_ranking_disagreement_fraction"]),
            "concordant_pairs_recovered_equivalent": float(pair_metrics["concordant_pairs_recovered_equivalent"]),
            "concordant_pairs_lost_equivalent": float(pair_metrics["concordant_pairs_lost_equivalent"]),
            "net_concordance_change_equivalent_pairs": float(pair_metrics["net_concordance_change_equivalent_pairs"]),
            "strictly_recovered_pairs": int(pair_metrics["strictly_recovered_pairs"]),
            "strictly_lost_pairs": int(pair_metrics["strictly_lost_pairs"]),
            "challenger_concordance_on_disagreement_pairs": (
                float(pair_metrics["candidate_concordance_on_ranking_disagreement_pairs"])
                if pair_metrics["candidate_concordance_on_ranking_disagreement_pairs"] is not None else None
            ),
            "reference_concordance_on_disagreement_pairs": (
                float(pair_metrics["reference_concordance_on_ranking_disagreement_pairs"])
                if pair_metrics["reference_concordance_on_ranking_disagreement_pairs"] is not None else None
            ),
            "net_concordance_change_equivalent_pairs_per_total_pairs": float(pair_metrics["net_concordance_change_equivalent_pairs"] / pair_metrics["total_comparable_pairs"]),
        },
        "prediction_rank_agreement": rank_agreement,
        "frozen_robustness_summary": robustness_summary["frozen_scenarios"],
        "schedule_stress_summary": robustness_summary["schedule_scenarios"],
        "stress_scenarios_detail": robustness_summary["per_scenario"],
        "subgroup_adequacy": {
            "rule": {"n_patients_min": 100, "events_min": 30, "censored_min": 30, "require_positive_comparable_pairs": True},
            "sparse_subgroups_descriptive_only_no_metrics": True,
            "strata": subgroup_rows,
        },
        "recommendation": decision,
        "limitations": [
            "Single independent holdout; repeated CV aggregation does not apply.",
            "Paired bootstrap intervals are conditional on frozen fitted predictions and do not include refitting, model-selection or selection uncertainty.",
            "Confirmation registry concordance is not clinical-trial performance or the official combined trial/registry score; trial outcomes are unavailable locally.",
            "Bootstrap probabilities are not posterior probabilities; no statistical significance claim is made if the 95% CI includes zero.",
            "Pseudo-domain / subgroup diagnostics use accepted adequacy criteria; sparse subgroups are descriptive only and never promotion criteria.",
            "The challenger was selected for development consistency and simplicity, not because it passed previous screening thresholds; no automatic deployment promotion is authorized.",
        ],
    }


def assess_recommendation(
    *,
    clean_delta: float,
    bootstrap_ci_low: float,
    bootstrap_ci_high: float,
    worst_frozen_delta: float,
    mean_frozen_delta: float,
    mean_schedule_delta: float,
    worst_schedule_delta: float,
) -> dict[str, Any]:
    """Apply the predeclared prospective confirmation recommendation criteria."""

    thresholds = dict(M94_ROUTE_THRESHOLDS)
    checks = {
        "clean_delta_ge_0.003": bool(float(clean_delta) >= thresholds["confirmation_clean_c_index_delta_vs_k03_min"]),
        "worst_frozen_delta_ge_-0.002": bool(float(worst_frozen_delta) >= thresholds["worst_frozen_robustness_delta_vs_k03_min"]),
        "mean_frozen_delta_ge_-0.002": bool(float(mean_frozen_delta) >= thresholds["mean_frozen_robustness_delta_vs_k03_min"]),
        "mean_schedule_delta_ge_-0.002": bool(float(mean_schedule_delta) >= thresholds["mean_schedule_stress_delta_vs_k03_min"]),
        "worst_schedule_delta_ge_-0.003": bool(float(worst_schedule_delta) >= thresholds["worst_schedule_stress_delta_vs_k03_min"]),
    }
    criteria_met = all(checks.values())
    schedule_contradictory = not (checks["mean_schedule_delta_ge_-0.002"] and checks["worst_schedule_delta_ge_-0.003"])
    if criteria_met:
        recommendation = "RECOMMEND_CHALLENGER_M9_1_W10_FOR_ARCHITECT_REVIEW"
    else:
        recommendation = "RECOMMEND_RETAIN_K03"
    ci_includes_zero = bool(float(bootstrap_ci_low) <= 0.0 <= float(bootstrap_ci_high))
    ci_crosses_threshold = bool(float(bootstrap_ci_low) <= 0.003 <= float(bootstrap_ci_high))
    # Explicit inconclusive uncertainty flag without changing rule-based decision.
    inconclusive = bool(
        (criteria_met and ci_includes_zero)
        or ((not criteria_met) and ci_crosses_threshold)
    )
    uncertainty_notes = []
    if ci_includes_zero:
        uncertainty_notes.append("paired bootstrap 95% CI includes zero; no statistical significance claim is permitted")
    else:
        uncertainty_notes.append("paired bootstrap 95% CI excludes zero; report interval as conditional on frozen predictions")
    if (not criteria_met) and ci_crosses_threshold:
        uncertainty_notes.append("criteria not met, but paired CI does not exclude the +0.003 clean-delta threshold; result is inconclusive")
    if criteria_met and ci_includes_zero:
        uncertainty_notes.append("criteria met by point estimates, but paired CI includes zero; result is inconclusive")
    if schedule_contradictory:
        uncertainty_notes.append("material contradictory schedule-stress pattern detected")
    return {
        "schema_version": "m9-4-confirmation-recommendation-v1",
        "date": "2026-12-24",
        "default_champion": M94_CTRL_ID,
        "challenger": M94_CHALLENGER_ID,
        "prospective_engineering_criteria_not_statistical_guarantees": True,
        "thresholds": thresholds,
        "criteria_checks": checks,
        "criteria_met": bool(criteria_met),
        "recommendation": recommendation,
        "recommend_challenger": bool(criteria_met),
        "retain_k03": bool(not criteria_met),
        "inconclusive": inconclusive,
        "paired_ci_includes_zero": ci_includes_zero,
        "paired_ci_upper_exceeds_0.003": bool(float(bootstrap_ci_high) >= 0.003),
        "material_contradictory_schedule_pattern": bool(schedule_contradictory),
        "automatic_promotion_authorized": False,
        "interpretation": (
            "All prospective confirmation criteria met; challenger may be recommended for Architect review only, with no automatic promotion."
            if criteria_met
            else "One or more prospective confirmation criteria not met; recommend retaining K03 as deployment champion."
        ) + (" Result explicitly marked inconclusive under predeclared CI uncertainty rule." if inconclusive else ""),
        "uncertainty_notes": uncertainty_notes,
    }

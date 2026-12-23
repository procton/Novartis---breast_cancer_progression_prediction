"""Censoring-aware target adaptation for M8B foundation-model research.

The accepted M8A Kaplan-Meier jackknife RMST pseudo-observation layer remains the
only candidate target layer used by M8B foundation-model configurations. The
integrated IPCW RMST alternative is implemented as an investigated, training-only
cross-fitted aggregate estimator/diagnostic and is explicitly not adopted as a
per-patient target in the default campaign.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m8a.pseudo import (
    HorizonSupportPolicy,
    M8APseudoError,
    build_training_pseudo_targets,
    horizon_support_summary,
    kaplan_meier_rmst,
    pseudo_summary,
)
from novartis_pfs.m8b.config import M8BConfigError


class M8BTargetError(RuntimeError):
    """Invalid survival target adaptation input or contract failure."""


def build_candidate_pseudo_targets(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    horizon_days: float,
    support_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Training-partition-only accepted KM jackknife RMST pseudo targets."""

    try:
        policy = HorizonSupportPolicy.from_mapping(support_policy)
    except (KeyError, TypeError, ValueError) as exc:
        raise M8BTargetError(f"Invalid predeclared support policy: {exc}") from exc
    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event, dtype=int).reshape(-1)
    if len(t) != len(e) or len(t) == 0:
        raise M8BTargetError("time/event must be aligned non-empty vectors")
    if not bool(np.isfinite(t).all()) or bool(np.any(t <= 0.0)):
        raise M8BTargetError("Landmark-relative training times must be finite and > 0")
    if not bool(np.isin(e, [0, 1]).all()):
        raise M8BTargetError("event indicators must be binary 0/1")
    try:
        built = build_training_pseudo_targets(t, e, float(horizon_days), policy)
    except M8APseudoError as exc:
        raise M8BTargetError(str(exc)) from exc
    if built["support"].get("supported") is not True:
        raise M8BTargetError("Horizon support gate failed without silent substitution")
    if built["pseudo_summary"].get("clipped") is not False:
        raise M8BTargetError("Pseudo-observation clipping policy violation")
    return built


def _validate_survival_vectors(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    *,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event, dtype=int).reshape(-1)
    if len(t) == 0 or len(t) != len(e):
        raise M8BTargetError(f"{label}: time/event must be aligned non-empty vectors")
    if not bool(np.isfinite(t).all()) or bool(np.any(t <= 0.0)):
        raise M8BTargetError(f"{label}: landmark-relative times must be finite and > 0")
    if not bool(np.isin(e, [0, 1]).all()):
        raise M8BTargetError(f"{label}: event indicators must be binary 0/1")
    return t, e


def add_one_validation_pseudo_targets(
    training_time: Sequence[float] | np.ndarray,
    training_event: Sequence[int] | np.ndarray,
    validation_time: Sequence[float] | np.ndarray,
    validation_event: Sequence[int] | np.ndarray,
    horizon_days: float,
    support_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Independent add-one inner-validation RMST pseudo-targets from a frozen inner-training reference.

    For each inner-validation patient i, using only the frozen inner-training
    outcomes and that patient's own outcome/time:

        pseudo_validation_i = (n_train + 1) * RMST(training + patient_i; H)
                              - n_train * RMST(training; H)

    No other inner-validation patient's outcome participates, and no
    outer-validation outcome is ever used. The horizon-support gate is checked
    on the frozen inner-training reference with the predeclared existing policy.
    Pseudo-observations are never clipped.
    """

    try:
        policy = HorizonSupportPolicy.from_mapping(support_policy)
    except (KeyError, TypeError, ValueError) as exc:
        raise M8BTargetError(f"Invalid predeclared support policy: {exc}") from exc
    train_t, train_e = _validate_survival_vectors(training_time, training_event, label="inner-training")
    val_t, val_e = _validate_survival_vectors(validation_time, validation_event, label="inner-validation")
    h = float(horizon_days)
    if not np.isfinite(h) or h <= 0.0:
        raise M8BTargetError("Horizon must be finite and strictly positive")
    support = horizon_support_summary(train_t, train_e, h, policy)
    if support.get("supported") is not True:
        raise M8BTargetError(
            f"Inner-training horizon {h} support failed for add-one validation pseudo-observations: {support}"
        )
    n_train = int(len(train_t))
    if n_train < 3:
        raise M8BTargetError("Add-one validation pseudo-observations require at least 3 inner-training rows")
    try:
        rmst_train = float(kaplan_meier_rmst(train_t, train_e, h))
        pseudo = np.empty(len(val_t), dtype=float)
        combined_rmsts = np.empty(len(val_t), dtype=float)
        for i in range(len(val_t)):
            combined_t = np.append(train_t, val_t[i])
            combined_e = np.append(train_e, val_e[i])
            rmst_plus = float(kaplan_meier_rmst(combined_t, combined_e, h))
            combined_rmsts[i] = rmst_plus
            pseudo[i] = float((n_train + 1) * rmst_plus - n_train * rmst_train)
    except M8APseudoError as exc:
        raise M8BTargetError(str(exc)) from exc
    if not bool(np.isfinite(pseudo).all()):
        raise M8BTargetError("Non-finite add-one validation pseudo-observation produced")
    summary = pseudo_summary(pseudo, h)
    if summary.get("clipped") is not False:
        raise M8BTargetError("Add-one validation pseudo-observation clipping policy violation")
    return {
        "pseudo": pseudo,
        "horizon_days": h,
        "training_reference_size": n_train,
        "training_reference_rmst_days": rmst_train,
        "combined_reference_rmst_days": combined_rmsts.astype(float),
        "support": support,
        "pseudo_summary": summary,
        "formula": "(n_train + 1) * RMST(training + patient_i; H) - n_train * RMST(training; H)",
        "clipped": False,
        "uses_only_own_validation_outcome_plus_frozen_training_reference": True,
        "uses_other_validation_outcomes": False,
        "uses_outer_validation_outcomes": False,
        "assumptions_and_limitations": [
            "Frozen inner-training Kaplan-Meier RMST reference is treated as fixed; the estimator is the add-one influence/jackknife-style pseudo-observation relative to that reference.",
            "Relies on marginal non-informative censoring and inner-training horizon support; no positivity weighting is involved.",
            "Values may fall outside nominal [0,H] and are never clipped; extreme values can arise for early events or heavy censoring.",
            "Each inner-validation target uses only that patient's own outcome/time plus frozen inner-training outcomes; never treat a censored patient as a confirmed non-progressor and never use outer-validation outcomes.",
        ],
    }


def build_partition_local_pseudo_targets(
    *,
    outer_time: Sequence[float] | np.ndarray,
    outer_event: Sequence[int] | np.ndarray,
    inner_train_time: Sequence[float] | np.ndarray,
    inner_train_event: Sequence[int] | np.ndarray,
    inner_val_time: Sequence[float] | np.ndarray,
    inner_val_event: Sequence[int] | np.ndarray,
    horizon_days: float,
    support_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Strict partition-local pseudo targets for outer, inner-train and inner-validation partitions."""

    outer = build_candidate_pseudo_targets(outer_time, outer_event, horizon_days, support_policy)
    inner_train = build_candidate_pseudo_targets(inner_train_time, inner_train_event, horizon_days, support_policy)
    inner_val = add_one_validation_pseudo_targets(
        inner_train_time,
        inner_train_event,
        inner_val_time,
        inner_val_event,
        horizon_days,
        support_policy,
    )
    return {
        "horizon_days": float(horizon_days),
        "outer": outer,
        "inner_train": inner_train,
        "inner_val": inner_val,
        "outer_training_uses_only_outer_training_outcomes": True,
        "inner_training_uses_only_inner_training_outcomes": True,
        "inner_validation_reference_is_frozen_inner_training_only": True,
        "outer_validation_outcomes_used": False,
    }


def _deterministic_fold_assignment(n: int, n_folds: int, seed: int) -> np.ndarray:
    if n < 2 or n_folds < 2 or n_folds > n:
        raise M8BTargetError("Cross-fitting requires n >= 2 and 2 <= n_folds <= n")
    rng = np.random.default_rng(int(seed))
    permutation = rng.permutation(int(n))
    assignment = np.empty(int(n), dtype=int)
    assignment[permutation] = np.arange(int(n), dtype=int) % int(n_folds)
    return assignment


def _censoring_product_limit_survival(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return censor event times, risk counts and product-limit factors."""

    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event, dtype=int).reshape(-1)
    censor_times = np.unique(t[e == 0])
    at_risk = np.asarray([np.sum(t >= ct) for ct in censor_times], dtype=float)
    censored = np.asarray([np.sum((t == ct) & (e == 0)) for ct in censor_times], dtype=float)
    if np.any(at_risk <= 0) or np.any(censored <= 0) or np.any(censored > at_risk):
        raise M8BTargetError("Invalid censoring risk-set/count")
    factors = 1.0 - censored / at_risk
    if np.any(factors <= 0.0):
        raise M8BTargetError("Censoring survival reached zero; positivity violation")
    return censor_times, at_risk, factors


def evaluate_censoring_survival_left(
    query_times: Sequence[float] | np.ndarray,
    *,
    censor_times: np.ndarray,
    factors: np.ndarray,
) -> np.ndarray:
    """G_hat(T_i-) = product over censor times strictly before T_i of factors."""

    q = np.asarray(query_times, dtype=float).reshape(-1)
    if not bool(np.isfinite(q).all()):
        raise M8BTargetError("query times must be finite")
    order = np.argsort(censor_times)
    ct = np.asarray(censor_times, dtype=float)[order]
    fac = np.asarray(factors, dtype=float)[order]
    cumulative = np.cumprod(fac)
    # Number of censor event times strictly less than each query time.
    idx = np.searchsorted(ct, q, side="left") - 1
    out = np.ones_like(q, dtype=float)
    mask = idx >= 0
    out[mask] = cumulative[idx[mask]]
    if np.any(out <= 0.0):
        raise M8BTargetError("Censoring survival left-limit <= 0; positivity violation")
    return out


def cross_fitted_ipcw_rmst_estimator(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    horizon_days: float,
    *,
    n_folds: int = 3,
    seed: int = 2027,
    min_censoring_survival: float = 1e-6,
    weight_stabilization: str = "none",
) -> dict[str, Any]:
    """Investigated integrated IPCW RMST aggregate estimator (not adopted as target).

    Uses training-only cross-fitting of the marginal censoring distribution:
    for each fold, G_hat is fitted from the other folds' censor indicators/times
    and evaluated at T_i- for subjects in the held-out fold. The aggregate
    estimator is

        RMST_IPCW(H) = H - (1/n) * sum_i I(T_i <= H) * delta_i * (H - T_i) / G_hat(T_i-).

    Patients censored before H are never relabeled as confirmed non-progressors:
    they simply contribute no observed event term, and the influence-style target
    is not adopted as a per-patient outcome. Positivity violations fail loudly.
    """

    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event, dtype=int).reshape(-1)
    if len(t) == 0 or len(t) != len(e):
        raise M8BTargetError("time/event must be aligned non-empty vectors")
    if not bool(np.isfinite(t).all()) or bool(np.any(t < 0.0)):
        raise M8BTargetError("times must be finite and non-negative")
    if not bool(np.isin(e, [0, 1]).all()):
        raise M8BTargetError("event must be binary 0/1")
    h = float(horizon_days)
    if not np.isfinite(h) or h <= 0.0:
        raise M8BTargetError("horizon must be finite and strictly positive")
    if weight_stabilization != "none":
        raise M8BTargetError(
            "Only unstabilized IPCW investigation is implemented; any stabilization must be explicitly predeclared"
        )
    assignment = _deterministic_fold_assignment(len(t), int(n_folds), int(seed))
    censoring_survival = np.empty(len(t), dtype=float)
    fold_summaries = []
    weights_at_event = []
    for fold in range(int(n_folds)):
        held = assignment == fold
        fit_mask = ~held
        t_fit, e_fit = t[fit_mask], e[fit_mask]
        if len(t_fit) == 0:
            raise M8BTargetError("Cross-fitting training fold is empty")
        censor_times, at_risk, factors = _censoring_product_limit_survival(t_fit, e_fit)
        g_held = evaluate_censoring_survival_left(
            t[held], censor_times=censor_times, factors=factors
        )
        censoring_survival[held] = g_held
        min_g = float(np.min(g_held))
        fold_summaries.append(
            {
                "fold": int(fold),
                "n_held_out": int(held.sum()),
                "min_censoring_survival_left": min_g,
                "censoring_events_in_fit": int(np.sum(e_fit == 0)),
            }
        )
    min_g_all = float(np.min(censoring_survival))
    if min_g_all < float(min_censoring_survival):
        raise M8BTargetError(
            f"Positivity violation: minimum cross-fitted censoring survival {min_g_all} below {min_censoring_survival}"
        )
    contributions = np.zeros(len(t), dtype=float)
    event_by_horizon = (e == 1) & (t <= h)
    weights = np.zeros(len(t), dtype=float)
    weights[event_by_horizon] = 1.0 / censoring_survival[event_by_horizon]
    contributions[event_by_horizon] = (h - t[event_by_horizon]) / censoring_survival[event_by_horizon]
    weights_at_event.extend(weights[weights > 0].tolist())
    rmst_ipcw = h - float(np.sum(contributions)) / float(len(t))
    # Influence-style per-subject candidate values for investigation only.
    influence_values = h - contributions
    return {
        "approach": "cross_fitted_integrated_ipcw_rmst_investigation_only",
        "adopted_as_candidate_target": False,
        "horizon_days": h,
        "n_patients": int(len(t)),
        "n_cross_fitting_folds": int(n_folds),
        "cross_fitting_seed": int(seed),
        "cross_fitting_training_only": True,
        "weight_stabilization": weight_stabilization,
        "min_censoring_survival_left": min_g_all,
        "max_event_weight": float(np.max(weights)) if np.any(weights > 0) else 0.0,
        "mean_event_weight": float(np.mean(weights[weights > 0])) if np.any(weights > 0) else 0.0,
        "rmst_ipcw_days": rmst_ipcw,
        "rmst_km_day_reference": kaplan_meier_rmst(t, e, h),
        "influence_values_min": float(np.min(influence_values)),
        "influence_values_max": float(np.max(influence_values)),
        "influence_values_clipped": False,
        "early_censored_labeled_confirmed_non_progressor": False,
        "fold_summaries": fold_summaries,
        "documented_limitations": [
            "Integrated IPCW RMST is an aggregate estimator; per-subject influence values are not validated individual survival targets.",
            "Assumes independent censoring conditional on the cross-fitting folds; marginal censoring product-limit is a working nuisance model.",
            "Requires positivity G_hat(T_i-)>0; extreme weights near horizon can make the influence values high-variance.",
            "Never treat censored patients as confirmed non-progressors; not adopted for M8B candidate targets by default.",
        ],
    }


def validate_pseudo_config_contract(config: Mapping[str, Any]) -> None:
    pseudo = config.get("pseudo_observation_adaptation", {})
    if pseudo.get("adopted_for_foundation_candidates") != (
        "training-only Kaplan-Meier jackknife RMST pseudo-observations with the frozen support policy and no clipping"
    ):
        raise M8BConfigError("Pseudo-observation adopted target contract mismatch")
    if pseudo.get("ipcw_alternative", {}).get("adopted_as_default") is not False:
        raise M8BConfigError("IPCW alternative must not be adopted by default")
    if not isinstance(pseudo.get("support_policy"), Mapping):
        raise M8BConfigError("Missing pseudo support policy")

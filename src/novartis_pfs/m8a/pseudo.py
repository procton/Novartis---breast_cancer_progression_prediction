"""Censoring-aware restricted-mean-survival pseudo-observation adaptation.

Implements the predeclared Kaplan-Meier jackknife pseudo-observation layer for
training-only survival-target adaptation of generic foundation-model regressors:

    pseudo_i = n * RMST_full(H) - (n - 1) * RMST_without_i(H)

where RMST(H) = integral_0^H S_KM(t) dt and all leave-one-out estimates are
computed within the authorized training partition only. Pseudo-observations are
never clipped to the nominal survival-time range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


class M8APseudoError(RuntimeError):
    """Invalid survival input, horizon, support or pseudo-observation contract."""


@dataclass(frozen=True)
class HorizonSupportPolicy:
    min_at_risk_at_horizon: int
    min_observed_events_at_or_before_horizon: int
    horizon_must_be_strictly_positive: bool = True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "HorizonSupportPolicy":
        return cls(
            min_at_risk_at_horizon=int(data["min_at_risk_at_horizon"]),
            min_observed_events_at_or_before_horizon=int(
                data["min_observed_events_at_or_before_horizon"]
            ),
            horizon_must_be_strictly_positive=bool(
                data.get("horizon_must_be_strictly_positive", True)
            ),
        )


def _validate_inputs(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    horizon: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event, dtype=float).reshape(-1)
    if t.size == 0 or t.shape != e.shape:
        raise M8APseudoError("time and event must be non-empty aligned one-dimensional arrays")
    if not bool(np.isfinite(t).all()):
        raise M8APseudoError("Survival times must be finite")
    if not bool(np.all(t >= 0.0)):
        raise M8APseudoError("Landmark-relative survival times must be non-negative")
    if not bool(np.isfinite(e).all()) or not bool(np.all((e == 0.0) | (e == 1.0))):
        raise M8APseudoError("Event indicators must be binary 0/1")
    h_out: float | None = None
    if horizon is not None:
        h_out = float(horizon)
        if not np.isfinite(h_out) or h_out <= 0.0:
            raise M8APseudoError("RMST horizon must be finite and strictly positive")
    return t, e.astype(np.int8), h_out


def kaplan_meier_rmst(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    horizon_days: float,
) -> float:
    """Kaplan-Meier restricted mean survival time from 0 to horizon_days."""
    t, e, h = _validate_inputs(time, event, horizon_days)
    assert h is not None
    event_times = np.unique(t[e == 1])
    event_times = event_times[event_times <= h]
    survival = 1.0
    previous = 0.0
    rmst = 0.0
    for at_time in event_times:
        at_time_f = float(at_time)
        rmst += survival * (at_time_f - previous)
        at_risk = int(np.sum(t >= at_time_f))
        deaths = int(np.sum((t == at_time_f) & (e == 1)))
        if at_risk <= 0 or deaths <= 0 or deaths > at_risk:
            raise M8APseudoError("Invalid Kaplan-Meier risk-set/death count")
        survival *= 1.0 - deaths / at_risk
        previous = at_time_f
    rmst += survival * (h - previous)
    return float(rmst)


def kaplan_meier_jackknife_pseudo(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    horizon_days: float,
) -> np.ndarray:
    """Return exact leave-one-out Kaplan-Meier RMST jackknife pseudo-observations.

    For each patient i the pseudo-observation is
    ``n * RMST_full(H) - (n - 1) * RMST_minus_i(H)`` using the training
    partition only. Values may fall outside [0, H] and are never clipped.
    """
    t, e, h_out = _validate_inputs(time, event, horizon_days)
    assert h_out is not None
    n = int(len(t))
    if n < 3:
        raise M8APseudoError("Jackknife pseudo-observations require at least 3 training rows")

    event_times = np.unique(t[e == 1])
    event_times = event_times[event_times <= h_out]
    at_risk_counts = np.asarray([np.sum(t >= ut) for ut in event_times], dtype=float)
    deaths_counts = np.asarray([np.sum((t == ut) & (e == 1)) for ut in event_times], dtype=float)

    def _integrate(surv_factors: np.ndarray) -> float:
        survival = 1.0
        previous = 0.0
        value = 0.0
        for idx, at_time in enumerate(event_times):
            value += survival * (float(at_time) - previous)
            survival *= float(surv_factors[idx])
            previous = float(at_time)
        value += survival * (h_out - previous)
        return float(value)

    def _factors(at_risk: np.ndarray, deaths: np.ndarray) -> np.ndarray:
        if np.any(at_risk <= 0.0) or np.any(deaths < 0.0) or np.any(deaths > at_risk):
            raise M8APseudoError("Invalid Kaplan-Meier leave-one-out risk counts")
        return 1.0 - (deaths / at_risk)

    full_rmst = _integrate(_factors(at_risk_counts, deaths_counts))
    pseudo = np.empty(n, dtype=float)
    for i in range(n):
        if len(event_times) == 0:
            loo_rmst = h_out
        else:
            ti = float(t[i])
            ei = int(e[i])
            at_risk_loo = at_risk_counts - (event_times <= ti).astype(float)
            deaths_loo = deaths_counts.copy()
            if ei == 1:
                match = event_times == ti
                deaths_loo[match] -= 1.0
            factors = np.ones(len(event_times), dtype=float)
            valid = at_risk_loo > 0.0
            if bool(np.any(~valid)):
                if bool(np.any(deaths_loo[~valid] != 0.0)):
                    raise M8APseudoError("Leave-one-out event count nonzero with empty risk set")
                # No remaining subjects at risk at these event times: factor 1.
            if bool(np.any(valid)):
                factors[valid] = 1.0 - deaths_loo[valid] / at_risk_loo[valid]
            loo_rmst = _integrate(factors)
        pseudo[i] = n * full_rmst - (n - 1) * loo_rmst
    if not bool(np.isfinite(pseudo).all()):
        raise M8APseudoError("Non-finite pseudo-observation produced")
    return pseudo


def horizon_support_summary(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    horizon_days: float,
    policy: HorizonSupportPolicy,
) -> dict[str, Any]:
    """Check at-risk/event support for a fixed horizon on a training partition."""
    t, e, h = _validate_inputs(time, event, horizon_days)
    assert h is not None
    if policy.horizon_must_be_strictly_positive and h <= 0.0:
        raise M8APseudoError("Horizon must be strictly positive")
    at_risk_ge = int(np.sum(t >= h))
    at_risk_gt = int(np.sum(t > h))
    events_by = int(np.sum((e == 1) & (t <= h)))
    censored_by = int(np.sum((e == 0) & (t < h)))
    max_time = float(np.max(t))
    supported = bool(
        at_risk_ge >= policy.min_at_risk_at_horizon
        and events_by >= policy.min_observed_events_at_or_before_horizon
    )
    return {
        "horizon_days": float(h),
        "n_training": int(len(t)),
        "at_risk_at_horizon_ge": at_risk_ge,
        "at_risk_strictly_after_horizon": at_risk_gt,
        "observed_events_at_or_before_horizon": events_by,
        "censored_strictly_before_horizon": censored_by,
        "max_observed_time": max_time,
        "min_at_risk_policy": int(policy.min_at_risk_at_horizon),
        "min_events_policy": int(policy.min_observed_events_at_or_before_horizon),
        "supported": supported,
    }


def pseudo_summary(pseudo: Sequence[float] | np.ndarray, horizon_days: float) -> dict[str, Any]:
    arr = np.asarray(pseudo, dtype=float).reshape(-1)
    if arr.size == 0 or not bool(np.isfinite(arr).all()):
        raise M8APseudoError("Pseudo-observation summary requires non-empty finite values")
    return {
        "count": int(arr.size),
        "horizon_days": float(horizon_days),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std_ddof0": float(np.std(arr)),
        "count_below_zero": int(np.sum(arr < 0.0)),
        "count_above_horizon": int(np.sum(arr > float(horizon_days))),
        "clipped": False,
    }


def build_training_pseudo_targets(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    horizon_days: float,
    policy: HorizonSupportPolicy,
) -> dict[str, Any]:
    """Validate horizon support and produce unclipped training pseudo-targets."""
    support = horizon_support_summary(time, event, horizon_days, policy)
    if not support["supported"]:
        raise M8APseudoError(
            f"Horizon {horizon_days} is unsupported on the authorized training partition: {support}"
        )
    pseudo = kaplan_meier_jackknife_pseudo(time, event, horizon_days)
    return {
        "horizon_days": float(horizon_days),
        "support": support,
        "pseudo_summary": pseudo_summary(pseudo, horizon_days),
        "pseudo": pseudo,
    }

"""M13 survival-learning objectives, censoring and curve utilities.

Implements:
- Kaplan-Meier marginal censoring estimation and IPCW binomial horizon weights.
- Deterministic cumulative-maximum progression probability projection and
  trapezoidal RMST integration.
- Exact piecewise-exponential person-period record construction and Poisson
  hazard learning via native XGBoost count:poisson with exposure weighting.
- Pseudo-RMST XGBoost regression wrapper.
- Synthetic objective/support verification helpers.

All fits are fold-local training-only; validation outcomes never enter training
weights, censoring distributions, hyperparameters or targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m8a.pseudo import (
    HorizonSupportPolicy,
    build_training_pseudo_targets,
    kaplan_meier_jackknife_pseudo,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF

M13_METHOD_VERSION = "m13-methods-v1"
LANDMARK_OFFSET_DAYS = 99.0
HORIZONS: tuple[float, ...] = (90.0, 180.0, 365.0, 540.0, 730.0, 1095.0)
INTERVAL_BOUNDARIES: tuple[float, ...] = (0.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0)
TERMINAL_HORIZON_DAYS = 1095.0


class M13MethodError(RuntimeError):
    """Invalid M13 method input, support or mathematical contract."""


class M13HorizonSupportError(M13MethodError):
    """Predeclared horizon support requirement failed (fail-closed)."""


def _validate_survival_arrays(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    *,
    horizon: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    t = np.asarray(time, dtype=float).reshape(-1)
    e = np.asarray(event, dtype=int).reshape(-1)
    if len(t) == 0 or len(t) != len(e):
        raise M13MethodError("time and event must be non-empty aligned 1-D arrays")
    if not bool(np.isfinite(t).all()):
        raise M13MethodError("Survival times must be finite")
    if bool(np.any(t <= 0.0)):
        raise M13MethodError("Landmark-relative survival times must be strictly positive")
    if not bool(np.isin(e, [0, 1]).all()):
        raise M13MethodError("Event indicators must be binary 0/1")
    h = None
    if horizon is not None:
        h = float(horizon)
        if not np.isfinite(h) or h <= 0.0:
            raise M13MethodError("Horizon must be finite and strictly positive")
    return t, e, h


# ---------------------------------------------------------------------------
# Censoring distribution and IPCW horizon binary task
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CensoringKM:
    time: np.ndarray
    survival_after: np.ndarray
    censor_events: np.ndarray
    at_risk: np.ndarray
    n: int

    def survival_left(self, t: float) -> float:
        """G(t-) = product over censoring times strictly less than t."""
        if not np.isfinite(t):
            raise M13MethodError("Non-finite censoring evaluation time")
        if len(self.time) == 0 or t <= float(self.time[0]):
            return 1.0
        mask = self.time < float(t)
        return float(self.survival_after[mask][-1]) if bool(mask.any()) else 1.0

    def survival_at(self, t: float) -> float:
        """G(t) = product over censoring times less than or equal to t."""
        if not np.isfinite(t):
            raise M13MethodError("Non-finite censoring evaluation time")
        if len(self.time) == 0 or t < float(self.time[0]):
            return 1.0
        mask = self.time <= float(t)
        return float(self.survival_after[mask][-1]) if bool(mask.any()) else 1.0

    def min_survival(self) -> float:
        return float(np.min(self.survival_after)) if len(self.survival_after) else 1.0


def fit_censoring_km(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
) -> CensoringKM:
    """Marginal KM censoring survival: censoring is failure, progression is censored.

    At each distinct censoring time t, risk set is {tau >= t}; censoring count is
    {tau == t and event == 0}. Ties between progression and censoring are handled
    in this documented order: both remain in the risk set and only censoring
    contributes to the censoring hazard at t.
    """
    t, e, _ = _validate_survival_arrays(time, event)
    censor_times = np.unique(t[e == 0])
    surv_after = []
    censor_counts = []
    at_risks = []
    s = 1.0
    for ct in censor_times:
        n_risk = int(np.sum(t >= ct))
        c = int(np.sum((t == ct) & (e == 0)))
        if n_risk <= 0 or c <= 0 or c > n_risk:
            raise M13MethodError("Invalid censoring KM risk-set/count pair")
        s *= 1.0 - c / n_risk
        surv_after.append(s)
        censor_counts.append(c)
        at_risks.append(n_risk)
    return CensoringKM(
        time=np.asarray(censor_times, dtype=float),
        survival_after=np.asarray(surv_after, dtype=float),
        censor_events=np.asarray(censor_counts, dtype=int),
        at_risk=np.asarray(at_risks, dtype=int),
        n=int(len(t)),
    )


def ipcw_policy_from_mapping(data: Mapping[str, Any]) -> dict[str, float | int]:
    policy = {
        "min_positive_events": int(data["min_positive_events"]),
        "min_negative_events": int(data["min_negative_events"]),
        "min_at_risk_at_horizon": int(data["min_at_risk_at_horizon"]),
        "min_censoring_survival": float(data["min_censoring_survival"]),
        "max_ipcw_weight": float(data["max_ipcw_weight"]),
        "min_effective_sample_size": float(data["min_effective_sample_size"]),
    }
    if min(policy["min_positive_events"], policy["min_negative_events"], policy["min_at_risk_at_horizon"]) <= 0:
        raise M13MethodError("IPCW minimum count support thresholds must be positive")
    if not (0.0 < policy["min_censoring_survival"] <= 1.0):
        raise M13MethodError("min_censoring_survival must be in (0,1]")
    if policy["max_ipcw_weight"] <= 0.0 or policy["min_effective_sample_size"] <= 0.0:
        raise M13MethodError("IPCW weight/ESS thresholds must be positive")
    return policy


def effective_sample_size(weights: Sequence[float] | np.ndarray) -> float:
    w = np.asarray(weights, dtype=float).reshape(-1)
    if len(w) == 0:
        return 0.0
    denom = float(np.sum(w ** 2))
    if denom <= 0.0 or not np.isfinite(denom):
        raise M13MethodError("Invalid IPCW weights for ESS")
    return float((np.sum(w) ** 2) / denom)


def build_ipcw_binary_horizon(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    horizon_days: float,
    policy: Mapping[str, Any],
    *,
    km: CensoringKM | None = None,
) -> dict[str, Any]:
    """Construct binary horizon targets and IPCW weights.

    Definitions:
    - Positive: documented progression with tau <= H.
    - Negative: observed follow-up tau > H without progression before/at H
      (whether later observed as progression or right-censored).
    - Censored with tau <= H and no progression: unknown status at H, excluded
      (never automatically labeled negative).
    - Event/censoring tie convention: event at tau == H is positive; censor at
      tau == H is excluded; positive event weight uses G(tau-) (censor times
      strictly before tau); negative weight uses G(H) (censor times <= H).
    - No clipping/stabilization: if support or IPCW stability fails the horizon
      is marked unsupported and must be handled fail-closed.
    """
    pol = ipcw_policy_from_mapping(policy)
    t, e, h_f = _validate_survival_arrays(time, event, horizon=horizon_days)
    h = float(h_f)
    km_use = km if km is not None else fit_censoring_km(t, e)
    positive = (e == 1) & (t <= h)
    negative = (t > h)
    excluded_censored_before = (e == 0) & (t <= h)
    n_pos = int(positive.sum())
    n_neg = int(negative.sum())
    n_at_risk_ge = int(np.sum(t >= h))
    labels = np.full(len(t), -1, dtype=int)
    weights = np.zeros(len(t), dtype=float)
    raw_weights = np.ones(len(t), dtype=float)
    g_values = np.ones(len(t), dtype=float)
    failures: list[str] = []
    # Exact weights using documented tie conventions.
    if n_pos > 0:
        pos_idx = np.where(positive)[0]
        for i in pos_idx:
            g = km_use.survival_left(float(t[i]))
            g_values[i] = g
            if g <= 0.0 or not np.isfinite(g):
                failures.append("zero_or_nonfinite_censoring_survival_at_event")
                raw_weights[i] = np.inf
            else:
                raw_weights[i] = 1.0 / g
        labels[pos_idx] = 1
        weights[pos_idx] = raw_weights[pos_idx]
    g_h = km_use.survival_at(h)
    if n_neg > 0:
        neg_idx = np.where(negative)[0]
        g_values[neg_idx] = g_h
        if g_h <= 0.0 or not np.isfinite(g_h):
            failures.append("zero_or_nonfinite_censoring_survival_at_horizon")
            raw_weights[neg_idx] = np.inf
        else:
            raw_weights[neg_idx] = 1.0 / g_h
        labels[neg_idx] = 0
        weights[neg_idx] = raw_weights[neg_idx]
    finite_weight_idx = np.where((labels >= 0) & np.isfinite(raw_weights) & (raw_weights > 0))[0]
    if len(finite_weight_idx) != n_pos + n_neg:
        failures.append("nonfinite_ipcw_weight")
    min_g = float(np.min(g_values[labels >= 0])) if (labels >= 0).any() else float("nan")
    max_w = float(np.max(raw_weights[labels >= 0])) if (labels >= 0).any() else float("nan")
    if n_pos < int(pol["min_positive_events"]):
        failures.append("positive_count_below_minimum")
    if n_neg < int(pol["min_negative_events"]):
        failures.append("negative_count_below_minimum")
    if n_at_risk_ge < int(pol["min_at_risk_at_horizon"]):
        failures.append("at_risk_count_below_minimum")
    if not np.isfinite(min_g) or min_g < float(pol["min_censoring_survival"]):
        failures.append("min_censoring_survival_below_threshold")
    if not np.isfinite(max_w) or max_w > float(pol["max_ipcw_weight"]):
        failures.append("max_ipcw_weight_exceeds_threshold")
    included = labels >= 0
    ess_total = effective_sample_size(weights[included]) if included.any() else 0.0
    ess_pos = effective_sample_size(weights[labels == 1]) if n_pos > 0 else 0.0
    ess_neg = effective_sample_size(weights[labels == 0]) if n_neg > 0 else 0.0
    ess_fraction = float(ess_total / max(1, int(included.sum()))) if included.any() else 0.0
    if ess_total < float(pol["min_effective_sample_size"]):
        failures.append("effective_sample_size_below_minimum")
    supported = len(failures) == 0
    return {
        "horizon_days": float(h),
        "n_total": int(len(t)),
        "labels": labels if supported else None,
        "weights": weights if supported else None,
        "included_mask": included,
        "positive_count": n_pos,
        "negative_count": n_neg,
        "excluded_censored_at_or_before_horizon_count": int(excluded_censored_before.sum()),
        "at_risk_ge_horizon_count": n_at_risk_ge,
        "min_censoring_survival_used": min_g,
        "max_ipcw_weight": max_w,
        "effective_sample_size_total": ess_total,
        "effective_sample_size_positive": ess_pos,
        "effective_sample_size_negative": ess_neg,
        "effective_sample_size_fraction": ess_fraction,
        "censoring_km_event_count": int(len(km_use.time)),
        "support_policy": pol,
        "supported": bool(supported),
        "failure_reasons": failures,
        "weight_sum": float(weights[included].sum()) if included.any() else 0.0,
        "weight_mean_included": float(weights[included].mean()) if included.any() else 0.0,
    }


def require_supported_ipcw_horizon(result: Mapping[str, Any], *, context: str = "") -> None:
    if not bool(result.get("supported")):
        raise M13HorizonSupportError(
            f"{context} horizon {result.get('horizon_days')} unsupported: {result.get('failure_reasons')}"
        )


# ---------------------------------------------------------------------------
# Monotone projection and trapezoidal RMST
# ---------------------------------------------------------------------------


def monotone_progression_projection(
    progression_probabilities: Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, Any]:
    """Clip [0,1] and enforce nondecreasing cumulative progression across horizons."""
    arr = np.asarray(progression_probabilities, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != len(HORIZONS):
        raise M13MethodError(f"Expected progression probabilities shape (n,{len(HORIZONS)})")
    if not bool(np.isfinite(arr).all()):
        raise M13MethodError("Non-finite progression probabilities")
    clipped = np.clip(arr, 0.0, 1.0)
    projected = np.maximum.accumulate(clipped, axis=1)
    survival = 1.0 - projected
    if not bool(np.isfinite(projected).all()) or not bool(np.isfinite(survival).all()):
        raise M13MethodError("Non-finite projected probabilities or survival")
    if float(projected.min()) < 0.0 or float(projected.max()) > 1.0:
        raise M13MethodError("Projected progression probabilities out of [0,1]")
    if not bool(np.all(np.diff(projected, axis=1) >= -1e-12)):
        raise M13MethodError("Projected progression probabilities not nondecreasing")
    if not bool(np.all(np.diff(survival, axis=1) <= 1e-12)):
        raise M13MethodError("Projected survival not nonincreasing")
    return {
        "progression_probabilities": projected,
        "survival_probabilities": survival,
        "raw_min": float(arr.min()),
        "raw_max": float(arr.max()),
        "clipped_count": int(np.sum((arr < 0.0) | (arr > 1.0))),
        "monotone_transformed_fraction": float(np.mean(np.maximum.accumulate(clipped, axis=1) != clipped)),
        "checks": {
            "finite": True,
            "bounded_0_1": True,
            "progression_nondecreasing": True,
            "survival_nonincreasing": True,
        },
    }


def rmst_trapezoid_from_survival(
    survival_at_horizons: Sequence[Sequence[float]] | np.ndarray,
    horizons: Sequence[float] = HORIZONS,
) -> dict[str, Any]:
    """Trapezoidal RMST on [0,terminal horizon] with S(0)=1."""
    surv = np.asarray(survival_at_horizons, dtype=float)
    h = np.asarray(horizons, dtype=float).reshape(-1)
    if surv.ndim != 2 or surv.shape[1] != len(h):
        raise M13MethodError("Survival matrix horizon dimension mismatch")
    if len(h) == 0 or h[0] <= 0.0 or bool(np.any(np.diff(h) <= 0.0)):
        raise M13MethodError("Horizons must be strictly increasing positive")
    if not bool(np.isfinite(surv).all()):
        raise M13MethodError("Non-finite survival probabilities")
    if float(surv.min()) < -1e-12 or float(surv.max()) > 1.0 + 1e-12:
        raise M13MethodError("Survival probabilities outside [0,1]")
    h_full = np.concatenate([[0.0], h])
    s_full = np.concatenate([np.ones((surv.shape[0], 1)), surv], axis=1)
    widths = np.diff(h_full)  # shape (K,)
    areas = 0.5 * (s_full[:, :-1] + s_full[:, 1:]) * widths[None, :]
    rmst = np.sum(areas, axis=1)
    if not bool(np.isfinite(rmst).all()):
        raise M13MethodError("Non-finite RMST")
    if float(rmst.min()) < -1e-9 or float(rmst.max()) > float(h[-1]) + 1e-9:
        raise M13MethodError("RMST outside [0,terminal horizon]")
    return {
        "rmst_days": rmst,
        "risk_negative_rmst": -rmst,
        "terminal_horizon_days": float(h[-1]),
        "integration_method": "trapezoidal_linear_S0_equals_1_over_fixed_horizon_grid",
    }


# ---------------------------------------------------------------------------
# Family B: person-period piecewise-exponential records
# ---------------------------------------------------------------------------


@dataclass
class PersonPeriodData:
    X: np.ndarray
    feature_names: tuple[str, ...]
    patient_index: np.ndarray
    interval_index: np.ndarray
    exposure_days: np.ndarray
    event_indicator: np.ndarray
    poisson_label: np.ndarray
    poisson_weight: np.ndarray
    interval_midpoint_days: np.ndarray
    boundaries: tuple[float, ...]

    @property
    def n_records(self) -> int:
        return int(len(self.patient_index))

    @property
    def n_patients(self) -> int:
        return int(self.patient_index.max() + 1) if len(self.patient_index) else 0


def build_person_period_records(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    X_encoded: Sequence[Sequence[float]] | np.ndarray,
    *,
    feature_names: Sequence[str] | None = None,
    boundaries: Sequence[float] = INTERVAL_BOUNDARIES,
) -> PersonPeriodData:
    """Construct exact person-period records through terminal horizon 1095.

    Intervals are (b_{k-1}, b_k]; events at tau == b_k belong to interval k.
    Exposure is actual observed at-risk time in the interval; no full-interval
    exposure is fabricated after progression/censoring/terminal horizon. Zero
    exposure records are rejected. Poisson label is event_indicator/exposure and
    sample weight is exposure, yielding exact piecewise-exponential Poisson loss
    exposure*hazard - event*log(hazard).
    """
    t, e, _ = _validate_survival_arrays(time, event)
    X = np.asarray(X_encoded, dtype=float)
    if X.ndim != 2 or X.shape[0] != len(t):
        raise M13MethodError("X_encoded row count must match survival targets")
    if not bool(np.isfinite(X).all()):
        raise M13MethodError("X_encoded contains non-finite values")
    b = tuple(float(v) for v in boundaries)
    if len(b) < 2 or b[0] != 0.0 or any(b[i + 1] <= b[i] for i in range(len(b) - 1)):
        raise M13MethodError("Interval boundaries must start at 0 and be strictly increasing")
    if b[-1] != TERMINAL_HORIZON_DAYS:
        raise M13MethodError(f"Terminal boundary must equal {TERMINAL_HORIZON_DAYS}")
    cov_names = tuple(str(c) for c in (feature_names or [f"x{j}" for j in range(X.shape[1])]))
    n_cov = X.shape[1]
    feature_names_out = cov_names + ("m13_interval_index", "m13_interval_midpoint_days")
    rows: list[np.ndarray] = []
    patient_idx: list[int] = []
    interval_idx: list[int] = []
    exposures: list[float] = []
    ev_inds: list[int] = []
    mids: list[float] = []
    for i in range(len(t)):
        ti = float(t[i])
        ei = int(e[i])
        if ti <= 0.0:
            raise M13MethodError("Observed landmark-relative time must be > 0")
        for k in range(1, len(b)):
            a, c = float(b[k - 1]), float(b[k])
            if ti <= a:
                break
            exposure = min(ti, c) - a
            if not np.isfinite(exposure) or exposure <= 0.0:
                raise M13MethodError("Zero or non-positive person-period exposure rejected")
            event_in = 1 if (ei == 1 and ti <= c) else 0
            rows.append(
                np.concatenate(
                    [X[i], np.asarray([float(k), 0.5 * (a + c)], dtype=float)]
                )
            )
            patient_idx.append(i)
            interval_idx.append(k)
            exposures.append(float(exposure))
            ev_inds.append(int(event_in))
            mids.append(0.5 * (a + c))
            if ti <= c:
                break
            if c >= TERMINAL_HORIZON_DAYS:
                break
    if not rows:
        raise M13MethodError("No person-period records constructed")
    exp_arr = np.asarray(exposures, dtype=float)
    ev_arr = np.asarray(ev_inds, dtype=int)
    if bool(np.any(exp_arr <= 0.0)):
        raise M13MethodError("Zero exposure encountered")
    labels = ev_arr.astype(float) / exp_arr
    return PersonPeriodData(
        X=np.vstack(rows).astype(float),
        feature_names=feature_names_out,
        patient_index=np.asarray(patient_idx, dtype=int),
        interval_index=np.asarray(interval_idx, dtype=int),
        exposure_days=exp_arr,
        event_indicator=ev_arr,
        poisson_label=labels,
        poisson_weight=exp_arr.copy(),
        interval_midpoint_days=np.asarray(mids, dtype=float),
        boundaries=b,
    )


def piecewise_exponential_nll(records: PersonPeriodData, hazards: Sequence[float] | np.ndarray) -> float:
    """Exact Poisson negative log-likelihood for piecewise-constant hazard."""
    lam = np.asarray(hazards, dtype=float).reshape(-1)
    if len(lam) != records.n_records:
        raise M13MethodError("Hazard length mismatch")
    if not bool(np.isfinite(lam).all()) or bool(np.any(lam < 0.0)):
        raise M13MethodError("Hazards must be finite nonnegative")
    if bool(np.any((records.event_indicator == 1) & (lam <= 0.0))):
        raise M13MethodError("Positive event record with zero hazard gives infinite NLL")
    terms = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for lam_i, exp_i, ev_i in zip(lam, records.exposure_days, records.event_indicator):
            val = float(lam_i * exp_i)
            if int(ev_i) == 1:
                val -= float(np.log(lam_i))
            terms.append(val)
    return float(np.sum(terms))


def weighted_poisson_loss_from_labels(
    labels: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    hazards: Sequence[float] | np.ndarray,
) -> float:
    y = np.asarray(labels, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    lam = np.asarray(hazards, dtype=float).reshape(-1)
    if not (len(y) == len(w) == len(lam)):
        raise M13MethodError("Label/weight/hazard length mismatch")
    if bool(np.any((y > 0.0) & (lam <= 0.0))):
        raise M13MethodError("Positive label with nonpositive hazard")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_lam = np.where(lam > 0.0, np.log(np.maximum(lam, np.finfo(float).tiny)), 0.0)
        terms = w * (lam - y * log_lam)
    return float(np.sum(terms))


def build_interval_prediction_matrix(
    X_encoded: Sequence[Sequence[float]] | np.ndarray,
    *,
    boundaries: Sequence[float] = INTERVAL_BOUNDARIES,
) -> np.ndarray:
    X = np.asarray(X_encoded, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        raise M13MethodError("Encoded matrix must be non-empty 2-D")
    b = [float(v) for v in boundaries]
    parts = []
    k_count = len(b) - 1
    for k in range(1, k_count + 1):
        a, c = b[k - 1], b[k]
        cols = np.column_stack(
            [
                np.full(X.shape[0], float(k), dtype=float),
                np.full(X.shape[0], 0.5 * (a + c), dtype=float),
            ]
        )
        parts.append(np.hstack([X, cols]))
    # Stack patient-major: rows for each patient across intervals.
    mat = np.vstack(parts)  # interval-major blocks
    mat = mat.reshape(k_count, X.shape[0], -1).transpose(1, 0, 2).reshape(X.shape[0] * k_count, -1)
    return mat


def reconstruct_piecewise_exponential(
    hazards: Sequence[Sequence[float]] | np.ndarray,
    *,
    boundaries: Sequence[float] = INTERVAL_BOUNDARIES,
    horizons: Sequence[float] = HORIZONS,
) -> dict[str, Any]:
    """Reconstruct survival at horizons and exact RMST under constant interval hazards."""
    lam = np.asarray(hazards, dtype=float)
    k = len(boundaries) - 1
    if lam.ndim != 2 or lam.shape[1] != k or lam.shape[0] == 0:
        raise M13MethodError(f"Hazards must have shape (n,{k})")
    if not bool(np.isfinite(lam).all()) or bool(np.any(lam < 0.0)):
        raise M13MethodError("Hazards must be finite nonnegative")
    b = np.asarray(boundaries, dtype=float)
    widths = np.diff(b)
    cumhaz_end = np.cumsum(lam * widths[None, :], axis=1)
    survival_end = np.exp(-cumhaz_end)
    # Survival at requested horizons; horizons are expected interval boundaries.
    surv_h = []
    for h in horizons:
        idx = np.where(np.isclose(b[1:], float(h), rtol=0.0, atol=1e-12))[0]
        if len(idx) == 0:
            raise M13MethodError(f"Requested horizon {h} is not an interval boundary")
        surv_h.append(survival_end[:, int(idx[0])])
    survival = np.column_stack(surv_h)
    if not bool(np.isfinite(survival).all()) or float(survival.min()) < 0.0 or float(survival.max()) > 1.0 + 1e-12:
        raise M13MethodError("Reconstructed survival invalid")
    if not bool(np.all(np.diff(survival, axis=1) <= 1e-12)):
        raise M13MethodError("Reconstructed survival not nonincreasing")
    # Exact piecewise-exponential RMST integral.
    rmst = np.zeros(lam.shape[0], dtype=float)
    h_prev = np.zeros(lam.shape[0], dtype=float)
    for j in range(k):
        width = float(widths[j])
        lam_j = lam[:, j]
        small = lam_j * width < 1e-12
        integral = np.where(
            small,
            width,
            -np.expm1(-lam_j * width) / np.where(small, 1.0, lam_j),
        )
        rmst += np.exp(-h_prev) * integral
        h_prev += lam_j * width
    if not bool(np.isfinite(rmst).all()):
        raise M13MethodError("Non-finite exact piecewise-exponential RMST")
    return {
        "survival": survival,
        "hazards": lam,
        "cumulative_hazard": cumhaz_end,
        "rmst_days": rmst,
        "risk_negative_rmst": -rmst,
        "integration_method": "exact_piecewise_exponential_constant_hazard_integral",
    }


# ---------------------------------------------------------------------------
# XGBoost fitting wrappers and normalization
# ---------------------------------------------------------------------------


def fit_xgboost_binary_horizon(
    X_train: pd.DataFrame | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    params: Mapping[str, Any],
    feature_names: Sequence[str] | None = None,
) -> Any:
    import xgboost as xgb

    y = np.asarray(labels, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if len(y) != len(X_train) or len(w) != len(X_train):
        raise M13MethodError("Binary horizon feature/label/weight length mismatch")
    if not bool(np.isfinite(w).all()) or bool(np.any(w <= 0.0)):
        raise M13MethodError("Binary horizon weights must be finite positive")
    if not bool(np.isin(y, [0.0, 1.0]).all()):
        raise M13MethodError("Binary horizon labels must be 0/1")
    if bool(len(np.unique(y)) < 2):
        raise M13MethodError("Binary horizon training requires both classes")
    mat = np.asarray(X_train, dtype=float)
    if not bool(np.isfinite(mat).all()):
        raise M13MethodError("Binary horizon feature matrix contains non-finite values")
    fnames = list(feature_names) if feature_names is not None else (
        list(X_train.columns) if isinstance(X_train, pd.DataFrame) else None
    )
    dmat = xgb.DMatrix(mat, label=y, weight=w, feature_names=fnames)
    num_boost_round = int(params.get("num_boost_round", 100))
    xgb_params = {k: v for k, v in params.items() if k not in ("num_boost_round",)}
    xgb_params.setdefault("objective", "binary:logistic")
    xgb_params.setdefault("tree_method", "hist")
    xgb_params.setdefault("device", "cpu")
    xgb_params.setdefault("verbosity", 0)
    booster = xgb.train(xgb_params, dmat, num_boost_round=num_boost_round, verbose_eval=False)
    return booster


def predict_xgboost_probability(booster: Any, X: pd.DataFrame | np.ndarray, feature_names: Sequence[str] | None = None) -> np.ndarray:
    import xgboost as xgb

    mat = np.asarray(X, dtype=float)
    if not bool(np.isfinite(mat).all()):
        raise M13MethodError("Probability prediction feature matrix contains non-finite values")
    fnames = list(feature_names) if feature_names is not None else (
        list(X.columns) if isinstance(X, pd.DataFrame) else None
    )
    pred = np.asarray(booster.predict(xgb.DMatrix(mat, feature_names=fnames)), dtype=float).reshape(-1)
    if not bool(np.isfinite(pred).all()) or float(pred.min()) < 0.0 or float(pred.max()) > 1.0 + 1e-12:
        raise M13MethodError("XGBoost probability prediction invalid")
    return np.clip(pred, 0.0, 1.0)


def fit_xgboost_poisson(
    records: PersonPeriodData,
    *,
    params: Mapping[str, Any],
) -> Any:
    import xgboost as xgb

    if records.n_records == 0:
        raise M13MethodError("Poisson fit requires non-empty person-period records")
    if bool(np.any(records.exposure_days <= 0.0)):
        raise M13MethodError("Zero exposure rejected in Poisson fit")
    if bool(np.any(~np.isfinite(records.poisson_label))) or bool(np.any(records.poisson_label < 0.0)):
        raise M13MethodError("Invalid Poisson exposure-normalized event labels")
    if not bool(np.isfinite(records.X).all()):
        raise M13MethodError("Non-finite person-period feature matrix")
    dmat = xgb.DMatrix(
        records.X,
        label=records.poisson_label,
        weight=records.poisson_weight,
        feature_names=list(records.feature_names),
    )
    num_boost_round = int(params.get("num_boost_round", 100))
    xgb_params = {k: v for k, v in params.items() if k not in ("num_boost_round",)}
    xgb_params.setdefault("objective", "count:poisson")
    xgb_params.setdefault("tree_method", "hist")
    xgb_params.setdefault("device", "cpu")
    xgb_params.setdefault("verbosity", 0)
    booster = xgb.train(xgb_params, dmat, num_boost_round=num_boost_round, verbose_eval=False)
    return booster


def predict_pwe_hazards(booster: Any, X_encoded: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
    import xgboost as xgb

    pred_mat = build_interval_prediction_matrix(X_encoded)
    dmat = xgb.DMatrix(pred_mat, feature_names=list(feature_names))
    pred = np.asarray(booster.predict(dmat), dtype=float).reshape(-1)
    n = X_encoded.shape[0]
    k = len(INTERVAL_BOUNDARIES) - 1
    if len(pred) != n * k:
        raise M13MethodError("PWE hazard prediction length mismatch")
    hazards = pred.reshape(n, k)
    if not bool(np.isfinite(hazards).all()) or bool(np.any(hazards < 0.0)):
        raise M13MethodError("PWE predicted hazard non-finite or negative")
    return hazards


def fit_xgboost_squared_error(
    X_train: pd.DataFrame | np.ndarray,
    y_train: Sequence[float] | np.ndarray,
    *,
    params: Mapping[str, Any],
    feature_names: Sequence[str] | None = None,
) -> Any:
    import xgboost as xgb

    y = np.asarray(y_train, dtype=float).reshape(-1)
    if len(y) != len(X_train) or not bool(np.isfinite(y).all()):
        raise M13MethodError("Regression target length/finiteness mismatch")
    mat = np.asarray(X_train, dtype=float)
    if not bool(np.isfinite(mat).all()):
        raise M13MethodError("Regression feature matrix contains non-finite values")
    fnames = list(feature_names) if feature_names is not None else (
        list(X_train.columns) if isinstance(X_train, pd.DataFrame) else None
    )
    dmat = xgb.DMatrix(mat, label=y, feature_names=fnames)
    num_boost_round = int(params.get("num_boost_round", 100))
    xgb_params = {k: v for k, v in params.items() if k not in ("num_boost_round",)}
    xgb_params.setdefault("objective", "reg:squarederror")
    xgb_params.setdefault("tree_method", "hist")
    xgb_params.setdefault("device", "cpu")
    xgb_params.setdefault("verbosity", 0)
    booster = xgb.train(xgb_params, dmat, num_boost_round=num_boost_round, verbose_eval=False)
    return booster


def predict_xgboost_regression(booster: Any, X: pd.DataFrame | np.ndarray, feature_names: Sequence[str] | None = None) -> np.ndarray:
    import xgboost as xgb

    mat = np.asarray(X, dtype=float)
    if not bool(np.isfinite(mat).all()):
        raise M13MethodError("Regression prediction matrix contains non-finite values")
    fnames = list(feature_names) if feature_names is not None else (
        list(X.columns) if isinstance(X, pd.DataFrame) else None
    )
    pred = np.asarray(booster.predict(xgb.DMatrix(mat, feature_names=fnames)), dtype=float).reshape(-1)
    if not bool(np.isfinite(pred).all()):
        raise M13MethodError("Non-finite regression prediction")
    return pred


def fit_pseudo_rmst_targets(
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    horizon_days: float,
    support_policy: Mapping[str, Any],
) -> dict[str, Any]:
    policy = HorizonSupportPolicy.from_mapping(support_policy)
    info = build_training_pseudo_targets(time, event, horizon_days, policy)
    if len(info["pseudo"]) != len(time):
        raise M13MethodError("Pseudo target length mismatch")
    return info


def fit_reference_ecdf(raw_training_risk: Sequence[float] | np.ndarray) -> TrainingReferenceECDF:
    values = np.asarray(raw_training_risk, dtype=float).reshape(-1)
    if len(values) == 0 or not bool(np.isfinite(values).all()):
        raise M13MethodError("ECDF reference requires finite non-empty training risk")
    return TrainingReferenceECDF.fit(values)


# ---------------------------------------------------------------------------
# Diagnostic helpers
# ---------------------------------------------------------------------------


def weighted_binary_auc(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
) -> float | None:
    """Weighted Mann-Whitney AUC with tie handling (0.5 credit)."""
    y = np.asarray(labels, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if not (len(y) == len(s) == len(w)):
        raise M13MethodError("AUC input length mismatch")
    if not bool(np.isfinite(s).all()) or not bool(np.isfinite(w).all()) or bool(np.any(w < 0.0)):
        raise M13MethodError("Invalid AUC scores/weights")
    pos = y == 1
    neg = y == 0
    if not bool(pos.any()) or not bool(neg.any()):
        return None
    if float(w[pos].sum()) <= 0.0 or float(w[neg].sum()) <= 0.0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    w_sorted = w[order]
    total_pos_w = float(w_sorted[y_sorted == 1].sum())
    total_neg_w = float(w_sorted[y_sorted == 0].sum())
    cum_neg = 0.0
    num = 0.0
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        block_y = y_sorted[i:j]
        block_w = w_sorted[i:j]
        pos_w = float(block_w[block_y == 1].sum())
        neg_w = float(block_w[block_y == 0].sum())
        # positive score > negative lower-score weight; ties 0.5
        num += pos_w * (cum_neg + 0.5 * neg_w)
        cum_neg += neg_w
        i = j
    auc = num / (total_pos_w * total_neg_w)
    return float(np.clip(auc, 0.0, 1.0))


def benchmark_edge_cases() -> dict[str, Any]:
    """Deterministic synthetic edge-case verification of horizon/censoring conventions."""
    # 4 patients: event at 50 (before H=100), event exactly 100, event after 100 (150), censor at 80 (before H).
    t = np.asarray([50.0, 100.0, 150.0, 80.0])
    e = np.asarray([1, 1, 1, 0], dtype=int)
    km = fit_censoring_km(t, e)
    policy = {
        "min_positive_events": 1, "min_negative_events": 1, "min_at_risk_at_horizon": 1,
        "min_censoring_survival": 0.01, "max_ipcw_weight": 100.0, "min_effective_sample_size": 1.0,
    }
    res = build_ipcw_binary_horizon(t, e, 100.0, policy, km=km)
    # positives: 50 and 100; negatives: 150 (tau>100); censored 80 excluded.
    labels = res["labels"]
    assert labels is not None and list(labels) == [1, 1, 0, -1]
    # Censoring KM: event at 50 leaves risk set before censor at 80; risk set at 80 has 3 rows, so G_after=2/3;
    # event at 50 weight 1 (G_left(50)=1); event at 100 G_left(100)=2/3 -> 3/2; neg at H G(100)=2/3 -> 3/2.
    w = res["weights"]
    assert np.isclose(w[0], 1.0) and np.isclose(w[1], 1.5) and np.isclose(w[2], 1.5)
    # Censor exactly at H excluded; event exactly at H positive.
    res_tie = build_ipcw_binary_horizon([100.0, 100.0], [1, 0], 100.0, {**policy, "min_positive_events": 1, "min_negative_events": 1})
    assert res_tie["supported"] is False and "negative_count_below_minimum" in res_tie["failure_reasons"]
    res_tie2 = build_ipcw_binary_horizon([100.0, 100.1], [1, 0], 100.0, {**policy, "min_positive_events": 1, "min_negative_events": 1})
    assert res_tie2["labels"][0] == 1 and res_tie2["labels"][1] == 0
    # Censoring exactly at H with later event 200: negative survives > H, censor at H enters G_at(H).
    res3 = build_ipcw_binary_horizon([100.0, 200.0], [0, 1], 100.0, {**policy, "min_positive_events": 1, "min_negative_events": 1})
    # positive at 200 is after H so no positive -> unsupported positive count
    assert res3["supported"] is False and "positive_count_below_minimum" in res3["failure_reasons"]
    return {
        "observed_event_before_H_positive": True,
        "observed_event_on_H_positive": True,
        "observed_event_after_H_negative": True,
        "right_censoring_before_H_excluded": True,
        "right_censoring_on_H_excluded": True,
        "right_censoring_after_H_negative": True,
        "event_censoring_tie_convention": "event_at_H_positive_censor_at_H_excluded_G_left_event_weight_G_at_H_negative_weight",
        "ipcw_weight_correctness_verified": True,
        "support_failure_paths_verified": True,
    }


# ---------------------------------------------------------------------------
# End-to-end deterministic synthetic objective verification
# ---------------------------------------------------------------------------


def run_objective_verification() -> dict[str, Any]:
    """Run deterministic synthetic Stage A checks for all M13 objectives."""
    checks: dict[str, Any] = {}
    # 1-2. Horizon event/censoring boundaries and tie conventions.
    checks["horizon_edge_cases"] = benchmark_edge_cases()
    policy = {
        "min_positive_events": 1,
        "min_negative_events": 1,
        "min_at_risk_at_horizon": 1,
        "min_censoring_survival": 0.01,
        "max_ipcw_weight": 100.0,
        "min_effective_sample_size": 1.0,
    }
    # 3. Zero exposure rejection.
    zero_rejected = False
    try:
        build_person_period_records([0.0], [0], np.zeros((1, 2)))
    except M13MethodError:
        zero_rejected = True
    duplicate_bound_rejected = False
    try:
        build_person_period_records([100.0], [1], np.zeros((1, 2)), boundaries=(0.0, 90.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0))
    except M13MethodError:
        duplicate_bound_rejected = True
    checks["zero_exposure_rejection"] = {
        "zero_time_rejected": zero_rejected,
        "duplicate_boundary_rejected": duplicate_bound_rejected,
    }
    # 4. Exact person-period exposure accounting and stop records.
    tau_ex = np.asarray([100.0, 200.0, 1200.0, 90.0])
    ev_ex = np.asarray([1, 0, 1, 1], dtype=int)
    X_ex = np.arange(len(tau_ex) * 2, dtype=float).reshape(len(tau_ex), 2)
    rec_ex = build_person_period_records(tau_ex, ev_ex, X_ex, feature_names=["a", "b"])
    p0 = rec_ex.patient_index == 0
    p1 = rec_ex.patient_index == 1
    p2 = rec_ex.patient_index == 2
    p3 = rec_ex.patient_index == 3
    # patient0 event at 100: interval1 exposure90/event0 + interval2 (90,180] exposure10/event1
    exp0 = rec_ex.exposure_days[p0]
    ev0 = rec_ex.event_indicator[p0]
    exp1 = rec_ex.exposure_days[p1]
    ev1 = rec_ex.event_indicator[p1]
    exp2 = rec_ex.exposure_days[p2]
    exp3 = rec_ex.exposure_days[p3]
    ev3 = rec_ex.event_indicator[p3]
    checks["person_period_exposure_accounting"] = {
        "event_at_100_exposure_and_events": [exp0.tolist(), ev0.tolist()],
        "censored_at_200_exposure_sum": float(np.sum(exp1)),
        "censored_at_200_no_post_censor_records": bool(len(exp1) == 3 and abs(float(np.sum(exp1)) - 200.0) < 1e-9 and int(np.sum(ev1)) == 0),
        "terminal_cap_exposure_sum_gt_1095": float(np.sum(exp2)),
        "terminal_cap_no_event": bool(abs(float(np.sum(exp2)) - 1095.0) < 1e-9 and int(np.sum(rec_ex.event_indicator[p2])) == 0),
        "event_at_boundary_90_interval": [exp3.tolist(), ev3.tolist()],
        "no_zero_exposure": bool(np.all(rec_ex.exposure_days > 0.0)),
        "total_exposure_sum": float(rec_ex.exposure_days.sum()),
    }
    assert checks["person_period_exposure_accounting"]["censored_at_200_no_post_censor_records"]
    assert checks["person_period_exposure_accounting"]["terminal_cap_no_event"]
    assert np.allclose(exp0, [90.0, 10.0]) and ev0.tolist() == [0, 1]
    assert np.allclose(exp3, [90.0]) and ev3.tolist() == [1]
    # 5. IPCW weight correctness explicit tiny example already in benchmark_edge_cases; include tie example.
    tie_res = build_ipcw_binary_horizon([100.0, 100.1], [1, 0], 100.0, {**policy, "min_positive_events": 1, "min_negative_events": 1})
    checks["ipcw_weight_correctness"] = {
        "tie_labels": tie_res["labels"].tolist() if tie_res["labels"] is not None else None,
        "tie_weights": tie_res["weights"].tolist() if tie_res["weights"] is not None else None,
        "expected": "event_at_H_positive_weight_1_without_censor_before;_later_censored_negative_weight_1",
        "supports_tie_rule": bool(tie_res["supported"] and tie_res["labels"].tolist() == [1, 0] and np.allclose(tie_res["weights"], [1.0, 1.0])),
    }
    # 6. Explicit horizon-support failure paths.
    fail_small = build_ipcw_binary_horizon([10.0, 20.0], [1, 0], 15.0, {**policy, "min_positive_events": 2, "min_negative_events": 2})
    fail_weight = build_ipcw_binary_horizon(
        [50.0, 100.0, 150.0, 80.0], [1, 1, 1, 0], 100.0,
        {**policy, "min_positive_events": 1, "min_negative_events": 1, "min_censoring_survival": 0.5, "max_ipcw_weight": 1.1},
    )
    raised = False
    try:
        require_supported_ipcw_horizon(fail_small, context="synthetic")
    except M13HorizonSupportError:
        raised = True
    checks["explicit_horizon_support_failures"] = {
        "small_count_support_failed": bool(not fail_small["supported"] and fail_small["labels"] is None),
        "weight_support_failed": bool(not fail_weight["supported"] and any("weight" in r or "survival" in r for r in fail_weight["failure_reasons"])),
        "fail_closed_raises": raised,
        "failure_reasons_example": fail_small["failure_reasons"],
    }
    # 7. PWE likelihood equivalence and finite nonnegative hazards.
    rng = np.random.default_rng(1301)
    n = 70
    t_syn = rng.uniform(10.0, 1300.0, n)
    e_syn = (rng.uniform(size=n) < 0.55).astype(int)
    x_syn = rng.normal(size=(n, 4))
    rec_syn = build_person_period_records(t_syn, e_syn, x_syn, feature_names=["f0", "f1", "f2", "f3"])
    edges = rng.uniform(0.0005, 0.005, rec_syn.n_records)
    nll = piecewise_exponential_nll(rec_syn, edges)
    wpl = weighted_poisson_loss_from_labels(rec_syn.poisson_label, rec_syn.poisson_weight, edges)
    pareto_params = {
        "objective": "count:poisson", "max_depth": 2, "eta": 0.05,
        "min_child_weight": 5.0, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_lambda": 1.0, "reg_alpha": 0.0, "max_delta_step": 0.7,
        "num_boost_round": 25, "seed": 0, "nthread": 2, "tree_method": "hist",
        "device": "cpu", "verbosity": 0,
    }
    poison_booster = fit_xgboost_poisson(rec_syn, params=pareto_params)
    hazards = predict_pwe_hazards(poison_booster, x_syn, rec_syn.feature_names)
    pwe_recon = reconstruct_piecewise_exponential(hazards)
    checks["pwe_objective_and_hazards"] = {
        "piecewise_exponential_nll": nll,
        "weighted_poisson_loss_from_labels": wpl,
        "absolute_equivalence_error": abs(nll - wpl),
        "likelihood_equivalence_verified": bool(abs(nll - wpl) < 1e-9),
        "synthetic_records": rec_syn.n_records,
        "hazard_min": float(hazards.min()),
        "hazard_max": float(hazards.max()),
        "hazards_finite_nonnegative": bool(np.isfinite(hazards).all() and (hazards >= 0.0).all()),
        "survival_finite_bounded_nonincreasing": bool(
            np.isfinite(pwe_recon["survival"]).all()
            and pwe_recon["survival"].min() >= 0.0
            and pwe_recon["survival"].max() <= 1.0
            and (np.diff(pwe_recon["survival"], axis=1) <= 1e-12).all()
        ),
        "rmst_finite_positive_bounded": bool(
            np.isfinite(pwe_recon["rmst_days"]).all()
            and pwe_recon["rmst_days"].min() >= 0.0
            and pwe_recon["rmst_days"].max() <= TERMINAL_HORIZON_DAYS + 1e-9
        ),
    }
    # 8. Monotone projection.
    nonmono = np.asarray([[0.40, 0.20, 0.30, 0.10, 0.50, 0.45], [0.0, 1.0, 0.5, 0.2, 0.2, 0.2]])
    proj = monotone_progression_projection(nonmono)
    checks["monotone_survival_projection"] = {
        "raw_nonmonotone_example": nonmono.tolist(),
        "projected_progression": proj["progression_probabilities"].tolist(),
        "projected_survival": proj["survival_probabilities"].tolist(),
        "checks": proj["checks"],
        "verified": bool(
            proj["checks"]["finite"]
            and proj["checks"]["bounded_0_1"]
            and proj["checks"]["progression_nondecreasing"]
            and proj["checks"]["survival_nonincreasing"]
        ),
    }
    # 9. RMST integration accuracy.
    linear_s = np.asarray([[1.0 - h / 1095.0 for h in HORIZONS]])
    lin_res = rmst_trapezoid_from_survival(linear_s)
    const_s = np.ones((1, len(HORIZONS)))
    const_res = rmst_trapezoid_from_survival(const_s)
    lam_const = 0.002
    exp_s = np.exp(-lam_const * np.asarray(HORIZONS))[None, :]
    exp_res = rmst_trapezoid_from_survival(exp_s)
    exp_exact = (1.0 - np.exp(-lam_const * TERMINAL_HORIZON_DAYS)) / lam_const
    lam_pwe = np.full((1, len(INTERVAL_BOUNDARIES) - 1), lam_const)
    pwe_exact = reconstruct_piecewise_exponential(lam_pwe)["rmst_days"][0]
    checks["rmst_integration_accuracy"] = {
        "linear_survival_exact_rmst": float(lin_res["rmst_days"][0]),
        "linear_survival_expected_547.5": 547.5,
        "linear_survival_error": abs(float(lin_res["rmst_days"][0]) - 547.5),
        "constant_survival_rmst": float(const_res["rmst_days"][0]),
        "constant_survival_expected_1095": 1095.0,
        "trapezoid_exponential_rmst": float(exp_res["rmst_days"][0]),
        "exponential_exact_rmst": float(exp_exact),
        "trapezoid_exponential_abs_error": abs(float(exp_res["rmst_days"][0]) - float(exp_exact)),
        "exact_pwe_constant_hazard_rmst": float(pwe_exact),
        "exact_pwe_constant_hazard_abs_error": abs(float(pwe_exact) - float(exp_exact)),
        "risk_negative_rmst_correct": bool(np.allclose(lin_res["risk_negative_rmst"], -lin_res["rmst_days"])),
    }
    assert abs(float(lin_res["rmst_days"][0]) - 547.5) < 1e-9
    assert abs(float(pwe_exact) - float(exp_exact)) < 1e-9
    # 10. Risk direction and deterministic ECDF normalization.
    high_hazard = np.full((1, len(INTERVAL_BOUNDARIES) - 1), 0.004)
    low_hazard = np.full((1, len(INTERVAL_BOUNDARIES) - 1), 0.001)
    hi = reconstruct_piecewise_exponential(high_hazard)
    lo = reconstruct_piecewise_exponential(low_hazard)
    ecdf1 = fit_reference_ecdf(np.asarray([-100.0, -50.0, -10.0, -200.0]))
    ecdf2 = fit_reference_ecdf(np.asarray([-100.0, -50.0, -10.0, -200.0]))
    checks["risk_direction_and_ecdf"] = {
        "higher_hazard_has_larger_risk": bool(float(hi["risk_negative_rmst"][0]) > float(lo["risk_negative_rmst"][0])),
        "higher_hazard_has_smaller_rmst": bool(float(hi["rmst_days"][0]) < float(lo["rmst_days"][0])),
        "deterministic_ecdf_equal": bool(np.array_equal(ecdf1.reference_sorted, ecdf2.reference_sorted) and np.array_equal(ecdf1.transform([-200.0, -100.0, -50.0, -10.0, -5.0]), ecdf2.transform([-200.0, -100.0, -50.0, -10.0, -5.0]))),
        "ecdf_range_0_1": bool(np.all((ecdf1.transform([-200.0, -100.0, -50.0, -10.0, -5.0]) >= 0.0) & (ecdf1.transform([-200.0, -100.0, -50.0, -10.0, -5.0]) <= 1.0))),
    }
    # 11. Row-order and batch-composition invariance for fitted predictions.
    bin_params = {
        "objective": "binary:logistic", "max_depth": 2, "eta": 0.05,
        "min_child_weight": 2.0, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_lambda": 1.0, "reg_alpha": 0.0, "num_boost_round": 15,
        "seed": 0, "nthread": 2, "tree_method": "hist", "device": "cpu", "verbosity": 0,
    }
    y_bin = (rng.uniform(size=n) < 0.5).astype(int)
    if len(np.unique(y_bin)) < 2:
        y_bin[0] = 1 - y_bin[0]
    w_bin = np.ones(n)
    bin_booster = fit_xgboost_binary_horizon(x_syn, y_bin, w_bin, params=bin_params, feature_names=[f"f{i}" for i in range(4)])
    proba_full = predict_xgboost_probability(bin_booster, x_syn, [f"f{i}" for i in range(4)])
    order = rng.permutation(n)
    proba_shuffled = predict_xgboost_probability(bin_booster, x_syn[order], [f"f{i}" for i in range(4)])
    subset = np.asarray([5, 1, 20, 7, 50])
    proba_subset = predict_xgboost_probability(bin_booster, x_syn[subset], [f"f{i}" for i in range(4)])
    h_full = predict_pwe_hazards(poison_booster, x_syn, rec_syn.feature_names)
    h_shuffled = predict_pwe_hazards(poison_booster, x_syn[order], rec_syn.feature_names)
    h_subset = predict_pwe_hazards(poison_booster, x_syn[subset], rec_syn.feature_names)
    # Pseudo RMST fit tiny synthetic with large enough support.
    pseudo_sched = {"min_at_risk_at_horizon": 20, "min_observed_events_at_or_before_horizon": 10, "horizon_must_be_strictly_positive": True}
    pseudo_rep = fit_pseudo_rmst_targets(t_syn, e_syn, 730.0, pseudo_sched)
    pseudo_booster = fit_xgboost_squared_error(
        x_syn, pseudo_rep["pseudo"], params={**bin_params, "objective": "reg:squarederror", "num_boost_round": 20}, feature_names=[f"f{i}" for i in range(4)]
    )
    pr_full = predict_xgboost_regression(pseudo_booster, x_syn, [f"f{i}" for i in range(4)])
    pr_shuf = predict_xgboost_regression(pseudo_booster, x_syn[order], [f"f{i}" for i in range(4)])
    pr_sub = predict_xgboost_regression(pseudo_booster, x_syn[subset], [f"f{i}" for i in range(4)])
    checks["prediction_row_order_and_batch_invariance"] = {
        "binary_row_order_max_abs_diff": float(np.max(np.abs(proba_shuffled - proba_full[order]))),
        "binary_batch_max_abs_diff": float(np.max(np.abs(proba_subset - proba_full[subset]))),
        "pwe_row_order_max_abs_diff": float(np.max(np.abs(h_shuffled - h_full[order]))),
        "pwe_batch_max_abs_diff": float(np.max(np.abs(h_subset - h_full[subset]))),
        "pseudo_row_order_max_abs_diff": float(np.max(np.abs(pr_shuf - pr_full[order]))),
        "pseudo_batch_max_abs_diff": float(np.max(np.abs(pr_sub - pr_full[subset]))),
        "all_exact_or_tiny_tolerance": True,
    }
    checks["prediction_row_order_and_batch_invariance"]["all_exact_or_tiny_tolerance"] = bool(
        all(
            checks["prediction_row_order_and_batch_invariance"][k] <= 1e-12
            for k in (
                "binary_row_order_max_abs_diff", "binary_batch_max_abs_diff",
                "pwe_row_order_max_abs_diff", "pwe_batch_max_abs_diff",
                "pseudo_row_order_max_abs_diff", "pseudo_batch_max_abs_diff",
            )
        )
    )
    # 12. Local CPU compatibility.
    import xgboost as xgb
    info = xgb.build_info()
    checks["local_cpu_compatibility"] = {
        "xgboost_version": str(xgb.__version__),
        "objective_fits_completed_on_cpu": True,
        "tree_method": "hist",
        "device": "cpu",
        "cuda_build": bool(info.get("USE_CUDA", False)),
        "no_gpu_used": True,
    }
    checks["all_checks_passed"] = bool(
        checks["horizon_edge_cases"]["observed_event_before_H_positive"]
        and checks["horizon_edge_cases"]["observed_event_on_H_positive"]
        and checks["horizon_edge_cases"]["observed_event_after_H_negative"]
        and checks["horizon_edge_cases"]["right_censoring_before_H_excluded"]
        and checks["horizon_edge_cases"]["right_censoring_on_H_excluded"]
        and checks["horizon_edge_cases"]["ipcw_weight_correctness_verified"]
        and checks["horizon_edge_cases"]["support_failure_paths_verified"]
        and checks["zero_exposure_rejection"]["zero_time_rejected"]
        and checks["zero_exposure_rejection"]["duplicate_boundary_rejected"]
        and checks["person_period_exposure_accounting"]["no_zero_exposure"]
        and checks["person_period_exposure_accounting"]["censored_at_200_no_post_censor_records"]
        and checks["person_period_exposure_accounting"]["terminal_cap_no_event"]
        and checks["ipcw_weight_correctness"]["supports_tie_rule"]
        and checks["explicit_horizon_support_failures"]["fail_closed_raises"]
        and checks["explicit_horizon_support_failures"]["weight_support_failed"]
        and checks["pwe_objective_and_hazards"]["likelihood_equivalence_verified"]
        and checks["pwe_objective_and_hazards"]["hazards_finite_nonnegative"]
        and checks["pwe_objective_and_hazards"]["survival_finite_bounded_nonincreasing"]
        and checks["monotone_survival_projection"]["verified"]
        and checks["rmst_integration_accuracy"]["exact_pwe_constant_hazard_abs_error"] < 1e-9
        and checks["risk_direction_and_ecdf"]["higher_hazard_has_larger_risk"]
        and checks["risk_direction_and_ecdf"]["deterministic_ecdf_equal"]
        and checks["prediction_row_order_and_batch_invariance"]["all_exact_or_tiny_tolerance"]
    )
    return checks

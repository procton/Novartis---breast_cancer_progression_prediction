"""M8C.3 hypothetical recorded-time uncertainty stress and pair-distance concordance."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.models import ModelFitError

M8C3_TIMING_VERSION = "m8c3-hypothetical-timing-stress-v1"
PAIR_DISTANCE_BINS = (
    ("0_to_14d", 0.0, 14.0),
    ("over_14_to_28d", 14.0, 28.0),
    ("over_28_to_56d", 28.0, 56.0),
    ("over_56_to_180d", 56.0, 180.0),
    ("over_180d", 180.0, None),
)


def _uniform_from_hash(seed: int, scenario_id: str, patient_id: str) -> float:
    digest = hashlib.sha256(f"{int(seed)}:{scenario_id}:{patient_id}".encode("utf-8")).hexdigest()
    # Use 53 bits for deterministic [0,1) uniform.
    integer = int(digest[:14], 16)
    return float(integer / float(1 << 54))


def perturb_recorded_times(
    *,
    time: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    patient_ids: Sequence[str],
    scenario: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply deterministic bounded time perturbation; preserve event indicators/risk set.

    This is an explicitly hypothetical measurement-uncertainty stress test, not
    an empirical model of imaging assessment schedules or clinical trial processes.
    """

    tm = np.asarray(time, dtype=float).reshape(-1).copy()
    ev = np.asarray(event, dtype=int).reshape(-1)
    ids = [str(p) for p in patient_ids]
    if len(tm) != len(ev) or len(tm) != len(ids):
        raise ModelFitError("Timing perturbation length mismatch")
    if not np.isfinite(tm).all():
        raise ModelFitError("Timing perturbation received non-finite time")
    if not np.all(np.isin(ev, [0, 1])):
        raise ModelFitError("Timing perturbation event indicator must be 0/1")
    scenario_id = str(scenario["scenario_id"])
    kind = str(scenario["kind"])
    magnitude = float(scenario["magnitude_days"])
    seed = int(scenario["seed"])
    min_time = float(scenario.get("minimum_shifted_time_days", 99.0)) + 1e-6
    if not np.isfinite(magnitude) or magnitude <= 0.0:
        raise ModelFitError("Timing perturbation magnitude must be positive finite")
    if not (min_time > 99.0):
        raise ModelFitError("Hypothetical timing perturbations must remain strictly in Day-99 risk set")
    apply_to = str(scenario.get("apply_to", "observed_events"))
    if apply_to not in {"observed_events", "all_recorded_times"}:
        raise ModelFitError(f"Unsupported timing perturbation apply_to: {apply_to}")
    if kind not in {"symmetric_uniform", "nonnegative_delay"}:
        raise ModelFitError(f"Unsupported timing perturbation kind: {kind}")
    changed = 0
    clamped = 0
    deltas: list[float] = []
    new_tm = tm.copy()
    for idx, pid in enumerate(ids):
        if apply_to == "observed_events" and int(ev[idx]) == 0:
            continue
        u = _uniform_from_hash(seed, scenario_id, pid)
        if kind == "symmetric_uniform":
            delta = magnitude * (2.0 * u - 1.0)
        else:
            delta = magnitude * u
        proposed = tm[idx] + delta
        if proposed < min_time:
            proposed = min_time
            clamped += 1
        if not math.isfinite(proposed):
            raise ModelFitError("Timing perturbation produced non-finite time")
        new_tm[idx] = proposed
        changed += 1
        deltas.append(float(proposed - tm[idx]))
    if not np.all(np.isfinite(new_tm)) or not np.all(new_tm > 99.0):
        raise ModelFitError("Timing perturbation moved observation outside Day-99 risk set")
    if not np.array_equal(ev, np.asarray(event, dtype=int)):
        raise ModelFitError("Timing perturbation changed event indicators")
    return new_tm, {
        "scenario_id": scenario_id,
        "kind": kind,
        "seed": seed,
        "magnitude_days": magnitude,
        "apply_to": apply_to,
        "minimum_shifted_time_days": min_time,
        "changed_observation_count": int(changed),
        "clamped_to_minimum_count": int(clamped),
        "delta_min_days": float(min(deltas)) if deltas else 0.0,
        "delta_mean_days": float(np.mean(deltas)) if deltas else 0.0,
        "delta_max_days": float(max(deltas)) if deltas else 0.0,
        "event_indicators_preserved": True,
        "all_times_strictly_after_day_99_landmark": True,
        "hypothetical_stress_not_empirical_measurement_error": True,
    }


def score_from_predictions_and_times(
    *,
    predictions: Sequence[float] | np.ndarray,
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Harrell C-index on predictions with exact pair convention."""

    pred = np.asarray(predictions, dtype=float).reshape(-1)
    tm = np.asarray(times, dtype=float).reshape(-1)
    ev = np.asarray(events, dtype=int).reshape(-1)
    if not (len(pred) == len(tm) == len(ev)):
        raise ModelFitError("Prediction/time/event length mismatch")
    if not np.isfinite(pred).all() or not np.isfinite(tm).all():
        raise ModelFitError("Prediction/time must be finite")
    a_idx, b_idx = build_comparable_pairs(ev, tm)
    if len(a_idx) == 0:
        raise ModelFitError("No comparable pairs for timing stress score")
    diff = pred[a_idx] - pred[b_idx]
    concordant = int(np.sum(diff > 0.0))
    tied = int(np.sum(diff == 0.0))
    discordant = int(np.sum(diff < 0.0))
    c_index = float((concordant + 0.5 * tied) / len(a_idx))
    return {
        "c_index": c_index,
        "comparable_pairs": int(len(a_idx)),
        "concordant_pairs": concordant,
        "tied_pairs": tied,
        "discordant_pairs": discordant,
    }


def pair_distance_stratified_concordance(
    *,
    predictions: Sequence[float] | np.ndarray,
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Compute concordance and comparable-pair counts by observed gap bins."""

    pred = np.asarray(predictions, dtype=float).reshape(-1)
    tm = np.asarray(times, dtype=float).reshape(-1)
    ev = np.asarray(events, dtype=int).reshape(-1)
    a_idx, b_idx = build_comparable_pairs(ev, tm)
    gaps = tm[b_idx] - tm[a_idx]
    diff = pred[a_idx] - pred[b_idx]
    bins: dict[str, Any] = {}
    for label, lower, upper in PAIR_DISTANCE_BINS:
        if lower == 0.0:
            mask = (gaps >= lower) & (gaps <= upper) if upper is not None else (gaps >= lower)
        else:
            mask = (gaps > lower) & (gaps <= upper) if upper is not None else (gaps > lower)
        n = int(np.sum(mask))
        if n == 0:
            bins[label] = {
                "lower_bound_days": lower,
                "upper_bound_days": upper,
                "comparable_pairs": 0,
                "concordant_pairs": 0,
                "tied_pairs": 0,
                "discordant_pairs": 0,
                "c_index": None,
            }
            continue
        d = diff[mask]
        c = int(np.sum(d > 0.0))
        t = int(np.sum(d == 0.0))
        dc = int(np.sum(d < 0.0))
        bins[label] = {
            "lower_bound_days": lower,
            "upper_bound_days": upper,
            "comparable_pairs": n,
            "concordant_pairs": c,
            "tied_pairs": t,
            "discordant_pairs": dc,
            "c_index": float((c + 0.5 * t) / n),
        }
    return {
        "bins": bins,
        "total_comparable_pairs": int(len(a_idx)),
        "gap_definition": "observed gap time_later - time_earlier; later censored observations provide only a lower bound on true event-time gap",
        "note": "Descriptive pair-distance-stratified official-convention concordance; not a primary pooled CV metric.",
    }

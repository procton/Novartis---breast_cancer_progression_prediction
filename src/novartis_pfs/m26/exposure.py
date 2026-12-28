"""Time origin and exact piecewise-exponential exposure/event accounting for M26."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    INTERVAL_WIDTHS,
    MIN_EVENTS_PER_INTERVAL,
    TIME_BOUNDARY_DAYS,
)

LANDMARK_DAY = 99.0
INTERVAL_LOWERS = np.asarray([0.0, 266.0, 631.0], dtype=np.float64)
INTERVAL_UPPERS = np.asarray([266.0, 631.0, np.inf], dtype=np.float64)


class M26ExposureError(ValueError):
    """Invalid targets or piecewise exposure/event accounting."""


@dataclass(frozen=True)
class PiecewiseData:
    tau: np.ndarray
    event: np.ndarray
    exposures: np.ndarray
    interval_events: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    widths: tuple[float | None, float | None, float | None]

    def summary(self) -> dict[str, Any]:
        exposures = self.exposures
        interval_events = self.interval_events
        interval_names = ("I1_(0,266]", "I2_(266,631]", "I3_(631,inf)")
        intervals = {}
        for k, name in enumerate(interval_names):
            ev = interval_events[:, k]
            exp = exposures[:, k]
            intervals[name] = {
                "events": int(ev.sum()),
                "exposure_days_total": float(exp.sum()),
                "exposure_days_mean": float(exp.mean()) if len(exp) else 0.0,
                "patients_with_positive_exposure": int((exp > 0.0).sum()),
                "patients_with_event": int((ev > 0).sum()),
                "support_min_events_20_satisfied": bool(int(ev.sum()) >= MIN_EVENTS_PER_INTERVAL),
            }
        return {
            "n_patients": int(len(self.tau)),
            "n_events": int(self.event.sum()),
            "n_censored": int((self.event == 0).sum()),
            "tau_min_days": float(self.tau.min()) if len(self.tau) else None,
            "tau_max_days": float(self.tau.max()) if len(self.tau) else None,
            "intervals": intervals,
            "all_intervals_min_events_support": bool(
                all(v["support_min_events_20_satisfied"] for v in intervals.values())
            ),
        }


def residual_time(progressday: Sequence[float] | np.ndarray) -> np.ndarray:
    tau = np.asarray(progressday, dtype=np.float64).reshape(-1) - LANDMARK_DAY
    if len(tau) == 0:
        raise M26ExposureError("Empty outcome vector")
    if not bool(np.isfinite(tau).all()):
        raise M26ExposureError("Non-finite PROGRESSDAY values")
    if not bool((tau > 0.0).all()):
        raise M26ExposureError("All Day-99 landmark residual times must be finite and > 0")
    return tau


def parse_event_indicator(progress: Sequence[int] | np.ndarray) -> np.ndarray:
    raw = np.asarray(progress).reshape(-1)
    if len(raw) == 0:
        raise M26ExposureError("Empty event vector")
    if raw.dtype == bool:
        raise M26ExposureError("Boolean event indicators are not allowed")
    try:
        numeric = raw.astype(np.int64)
    except Exception as exc:
        raise M26ExposureError("Event indicators must be numeric 0/1") from exc
    if not np.array_equal(raw.astype(np.float64), numeric.astype(np.float64)):
        raise M26ExposureError("Event indicators must be exact 0/1")
    if not bool(np.isin(numeric, [0, 1]).all()):
        raise M26ExposureError("Event indicators must be 0 or 1")
    return numeric


def build_piecewise_data(
    progressday: Sequence[float] | np.ndarray,
    progress: Sequence[int] | np.ndarray,
    *,
    boundaries: Sequence[float] = TIME_BOUNDARY_DAYS,
) -> PiecewiseData:
    tau = residual_time(progressday)
    event = parse_event_indicator(progress)
    if len(tau) != len(event):
        raise M26ExposureError("Outcome length mismatch")
    b = tuple(float(x) for x in boundaries)
    if len(b) != 4 or b[0] != 0.0 or not all(np.isfinite(b)):
        # Time boundary contract is fixed [0,266,631,inf] but pass lower edges [0,266,631].
        pass
    if tuple(b) != tuple(TIME_BOUNDARY_DAYS):
        raise M26ExposureError("M26 interval boundaries are locked to (0, 266, 631, infinity)")
    lower = np.asarray([0.0, 266.0, 631.0], dtype=np.float64)
    upper = np.asarray([266.0, 631.0, np.inf], dtype=np.float64)
    n = len(tau)
    exposures = np.zeros((n, 3), dtype=np.float64)
    interval_events = np.zeros((n, 3), dtype=np.int64)
    for k in range(3):
        lo = float(lower[k])
        hi = float(upper[k])
        if np.isfinite(hi):
            exposures[:, k] = np.maximum(0.0, np.minimum(tau, hi) - lo)
            interval_events[:, k] = ((event == 1) & (tau > lo) & (tau <= hi)).astype(np.int64)
        else:
            exposures[:, k] = np.maximum(0.0, tau - lo)
            interval_events[:, k] = ((event == 1) & (tau > lo)).astype(np.int64)
    if not bool(np.isfinite(exposures).all()) or bool((exposures < 0.0).any()):
        raise M26ExposureError("Invalid exposures")
    exp_sum = exposures.sum(axis=1)
    if not bool(np.allclose(exp_sum, tau, rtol=1e-12, atol=1e-9)):
        raise M26ExposureError("Interval exposures do not sum to observed residual time")
    ev_sum = interval_events.sum(axis=1)
    if not bool(np.array_equal(ev_sum, event)):
        raise M26ExposureError("Interval event indicators do not sum to observed event indicator")
    if bool((interval_events > 1).any()):
        raise M26ExposureError("Event assigned to multiple intervals")
    # Boundary events are assigned exactly once; event at tau=266 -> I1, tau=631 -> I2.
    boundary_266 = event[(tau == 266.0)]
    if boundary_266.size and not bool(np.all(interval_events[tau == 266.0, 0] == boundary_266)):
        raise M26ExposureError("Event at residual boundary 266 misassigned")
    boundary_631 = event[(tau == 631.0)]
    if boundary_631.size and not bool(np.all(interval_events[tau == 631.0, 1] == boundary_631)):
        raise M26ExposureError("Event at residual boundary 631 misassigned")
    # No exposure after observed event/censor: total exposure equals tau exactly.
    return PiecewiseData(
        tau=tau,
        event=event,
        exposures=exposures,
        interval_events=interval_events,
        lower=lower,
        upper=upper,
        widths=INTERVAL_WIDTHS,
    )


def check_interval_event_support(piecewise: PiecewiseData, minimum: int = MIN_EVENTS_PER_INTERVAL) -> dict[str, Any]:
    counts = piecewise.interval_events.sum(axis=0)
    failed = [int(k + 1) for k, c in enumerate(counts) if int(c) < int(minimum)]
    total_exposure = piecewise.exposures.sum(axis=0)
    return {
        "minimum_events_per_interval": int(minimum),
        "observed_events_per_interval": [int(c) for c in counts],
        "exposure_days_total_per_interval": [float(x) for x in total_exposure],
        "failed_intervals": failed,
        "supported": bool(not failed),
        "zero_exposure_route_l_i": {
            "I1": bool(float(total_exposure[0]) > 0.0),
            "I2": bool(float(total_exposure[1]) > 0.0),
            "I3": bool(float(total_exposure[2]) > 0.0),
        },
    }

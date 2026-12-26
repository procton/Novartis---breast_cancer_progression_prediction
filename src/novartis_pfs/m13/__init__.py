"""M13 nonlinear multi-horizon and censoring-aware survival learning research."""

from __future__ import annotations

from .methods import (
    M13_METHOD_VERSION,
    HORIZONS,
    INTERVAL_BOUNDARIES,
    LANDMARK_OFFSET_DAYS,
    build_person_period_records,
    build_ipcw_binary_horizon,
    fit_censoring_km,
    monotone_progression_projection,
    rmst_trapezoid_from_survival,
)

__all__ = [
    "M13_METHOD_VERSION",
    "HORIZONS",
    "INTERVAL_BOUNDARIES",
    "LANDMARK_OFFSET_DAYS",
    "build_person_period_records",
    "build_ipcw_binary_horizon",
    "fit_censoring_km",
    "monotone_progression_projection",
    "rmst_trapezoid_from_survival",
]

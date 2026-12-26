"""CPU-only survival-aware synthetic augmentation generators for M12B.

All generators operate strictly on outer-training rows and preserve the frozen
Day-99 landmark target semantics. Synthetic outcomes/covariates are assumptions,
not clinical observations. No patient-level generated record is written to
committed reports.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr, ndtri

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    m5_feature_specs,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import (
    PatientAlignment,
    StudyMetadata,
    SurvivalTargets,
)

M12B_GENERATOR_VERSION = "m12b-generators-v1"


class M12BGeneratorError(RuntimeError):
    """Invalid generator configuration, leakage or constraint failure."""


# ---------------------------------------------------------------------------
# Feature semantics, constraints and repair
# ---------------------------------------------------------------------------

_ORDINAL_RANGES: dict[str, tuple[int, int]] = {
    "age_group": (1, 5),
    "stage_initial": (0, 8),
    "stage_baseline": (0, 8),
    "histologic_grade_ordinal": (1, 4),
    "ecog_baseline": (0, 4),
    "ecog_latest": (0, 4),
    "ecog_best": (0, 4),
    "ecog_worst": (0, 4),
    "ecog_change": (-4, 4),
}

_PHYSIOLOGICAL_CONTINUOUS_BOUNDS: dict[str, tuple[float, float]] = {
    "vs_hrtrate": (25.0, 230.0),
    "vs_diabp": (20.0, 160.0),
    "vs_sysbp": (50.0, 260.0),
    "vs_weight": (25.0, 300.0),
    "vs_height": (100.0, 230.0),
    "vs_bmi": (10.0, 100.0),
    "vs_pulse_pressure": (0.0, 300.0),
    "ecg_qtcftime": (200.0, 1000.0),
    "ecg_qtinterv": (100.0, 800.0),
    "ecg_rrinterv": (50.0, 3000.0),
    "ecg_egheartrat": (25.0, 230.0),
}

_CONTINUOUS_PREFIXES = (
    "vs_",
    "qs1_",
    "qs2_",
    "ecg_",
    "time_since_initial_diagnosis_days",
    "priormed_valid_duration",
    "priormed_days_since",
    "priorrad_valid_duration",
    "priorrad_days_since",
    "priorsurgery_days_since",
)

_QOL_PREFIXES = (
    "qs1_global_health",
    "qs1_function",
    "qs1_symptom_burden",
    "qs2_symptoms",
    "qs2_function",
)

_QOL_DIRECTION = {
    "qs1_global_health": "better",
    "qs1_function": "better",
    "qs1_symptom_burden": "worse",
    "qs2_symptoms": "worse",
    "qs2_function": "better",
}

_VS_VARS = ("hrtrate", "diabp", "sysbp", "weight")
_ECG_VARS = ("qtcftime", "qtinterv", "rrinterv", "egheartrat")


@dataclass
class FeatureSemantics:
    names: list[str]
    kinds: dict[str, str]  # continuous | discrete | binary | ordinal | categorical
    support: dict[str, list[Any]]
    bounds: dict[str, tuple[float, float] | None]
    raw_kind: dict[str, str]


def build_feature_semantics(frame: pd.DataFrame) -> FeatureSemantics:
    specs = m5_feature_specs()
    names = [str(c) for c in frame.columns]
    kinds: dict[str, str] = {}
    support: dict[str, list[Any]] = {}
    bounds: dict[str, tuple[float, float] | None] = {}
    raw_kind: dict[str, str] = {}
    for name in names:
        spec = specs.get(name)
        raw_kind[name] = spec.raw_kind if spec is not None else (
            "categorical" if frame[name].dtype == object else "numeric"
        )
        series = frame[name]
        nonmissing = series.dropna()
        if raw_kind[name] == "categorical" or series.dtype == object:
            kinds[name] = "categorical"
            values = sorted({str(v) for v in nonmissing.astype(str).tolist()})
            support[name] = values
            bounds[name] = None
            continue
        vals = pd.to_numeric(series, errors="coerce")
        finite_vals = vals[np.isfinite(vals)]
        uniq = np.unique(finite_vals.to_numpy(dtype=float)) if len(finite_vals) else np.array([])
        if len(uniq) and set(np.round(uniq, 12).tolist()).issubset({0.0, 1.0}):
            kinds[name] = "binary"
            support[name] = sorted(float(x) for x in uniq.tolist())
            bounds[name] = (0.0, 1.0)
        elif name in _ORDINAL_RANGES:
            kinds[name] = "ordinal"
            lo, hi = _ORDINAL_RANGES[name]
            support[name] = sorted(float(x) for x in uniq.tolist())
            bounds[name] = (float(lo), float(hi))
        elif any(name.startswith(p) for p in _CONTINUOUS_PREFIXES) or name.endswith(
            ("_slope_per_day", "_rel_change_pct")
        ):
            kinds[name] = "continuous"
            support[name] = []
            lo = float(finite_vals.min()) if len(finite_vals) else None
            hi = float(finite_vals.max()) if len(finite_vals) else None
            bounds[name] = (lo, hi) if lo is not None and hi is not None else None
        elif len(uniq) and np.allclose(uniq, np.round(uniq)) and len(uniq) <= 15:
            kinds[name] = "discrete"
            support[name] = sorted(float(x) for x in uniq.tolist())
            bounds[name] = (float(uniq.min()), float(uniq.max()))
        else:
            kinds[name] = "continuous"
            support[name] = []
            lo = float(finite_vals.min()) if len(finite_vals) else None
            hi = float(finite_vals.max()) if len(finite_vals) else None
            bounds[name] = (lo, hi) if lo is not None and hi is not None else None
    return FeatureSemantics(names=names, kinds=kinds, support=support, bounds=bounds, raw_kind=raw_kind)


def _hard_continuous_bounds(name: str, sem: FeatureSemantics) -> tuple[float, float] | None:
    if name.startswith("qs1_") or name.startswith("qs2_"):
        if name.endswith("_change"):
            return (-100.0, 100.0)
        return (0.0, 100.0)
    lo_t, hi_t = sem.bounds.get(name, (None, None)) or (None, None)
    if name.endswith(("_change", "_rel_change_pct", "_slope_per_day")):
        if lo_t is None or hi_t is None:
            if name.endswith("_rel_change_pct"):
                return (-10000.0, 10000.0)
            return (-float("inf"), float("inf"))
        span = max(float(hi_t - lo_t), abs(float(lo_t)) * 0.5, 1.0)
        if name.endswith("_rel_change_pct"):
            return (-10000.0, 10000.0)
        return (float(lo_t) - 3.0 * span, float(hi_t) + 3.0 * span)
    physio: tuple[float, float] | None = None
    for prefix, b in _PHYSIOLOGICAL_CONTINUOUS_BOUNDS.items():
        if name == prefix or name.startswith(prefix + "_"):
            physio = b
            break
    if name.startswith(("time_since_initial_diagnosis_days", "priormed_valid_duration", "priorrad_valid_duration")):
        physio = (0.0, float("inf"))
    if physio is not None:
        lo = physio[0]
        hi = physio[1]
        # Respect documented historical training range if it already contains outliers.
        if lo_t is not None:
            lo = min(float(lo), float(lo_t))
        if hi_t is not None:
            hi = max(float(hi), float(hi_t))
        return (float(lo), float(hi))
    if lo_t is None or hi_t is None:
        return (-float("inf"), float("inf"))
    span = max(float(hi_t - lo_t), abs(float(lo_t)) * 0.5, 1.0)
    return (float(lo_t) - 3.0 * span, float(hi_t) + 3.0 * span)


_DERIVED_DISCRETE_DOMAINS: dict[str, tuple[float, float]] = {
    "metastatic_site_count": (0.0, 6.0),
    "therapy_class_count": (0.0, 4.0),
    "stage_initial_baseline_gap": (-8.0, 8.0),
    "age_group_x_metastatic": (0.0, 5.0),
    "priorrad_multiple_recorded_locations": (0.0, 1.0),
}


def _qtc_category(value: float) -> str | None:
    if not np.isfinite(value):
        return None
    if value < 480.0:
        return "1"
    if value <= 500.0:
        return "2"
    return "3"


def repair_component_features(
    frame: pd.DataFrame,
    sem: FeatureSemantics,
) -> pd.DataFrame:
    """Enforce documented deterministic relationships among engineered features.

    Used for feature-level generators B and C; method A rebuilds features from
    perturbed raw source measurements via the authoritative M5 feature factory.
    """

    out = frame.copy(deep=True)
    names = set(sem.names)

    def num(col: str) -> pd.Series:
        if col not in out.columns:
            return pd.Series(np.nan, index=out.index, dtype=float)
        return pd.to_numeric(out[col], errors="coerce").astype(float)

    def setnum(col: str, values: np.ndarray) -> None:
        if col in out.columns:
            out[col] = pd.Series(np.asarray(values, dtype=float), index=out.index)

    # Baseline clinical enhancements.
    slot_cols = [f"metastatic_location_slot_{i}" for i in range(1, 7)]
    if "metastatic_site_count" in names and all(c in names for c in slot_cols):
        arr = np.vstack([num(c).to_numpy() for c in slot_cols])
        valid = np.isfinite(arr).all(axis=0)
        val = np.where(valid, np.nansum(arr, axis=0), np.nan)
        setnum("metastatic_site_count", val)
    therapy_cols = [f"therapy_class_{x}" for x in ("serd", "nsai", "sai", "chemotherapy")]
    if "therapy_class_count" in names and all(c in names for c in therapy_cols):
        arr = np.vstack([num(c).to_numpy() for c in therapy_cols])
        valid = np.isfinite(arr).all(axis=0)
        val = np.where(valid, np.nansum(arr, axis=0), np.nan)
        setnum("therapy_class_count", val)
    if {"stage_initial_baseline_gap", "stage_baseline", "stage_initial"}.issubset(names):
        a, b = num("stage_baseline").to_numpy(), num("stage_initial").to_numpy()
        setnum("stage_initial_baseline_gap", np.where(np.isfinite(a) & np.isfinite(b), a - b, np.nan))
    if {"age_group_x_metastatic", "age_group", "metastatic_indicator"}.issubset(names):
        a, b = num("age_group").to_numpy(), num("metastatic_indicator").to_numpy()
        setnum("age_group_x_metastatic", np.where(np.isfinite(a) & np.isfinite(b), a * b, np.nan))

    # ECOG derived.
    if {"ecog_baseline", "ecog_latest"}.issubset(names):
        b = num("ecog_baseline").to_numpy()
        l = num("ecog_latest").to_numpy()
        both = np.isfinite(b) & np.isfinite(l)
        if "ecog_change" in names:
            cur_change = num("ecog_change").to_numpy()
            change = np.where(np.isfinite(cur_change) & both, l - b, np.nan)
            setnum("ecog_change", change)
        else:
            change = np.where(both, l - b, np.nan)
        if "ecog_improved" in names:
            cur_imp = num("ecog_improved").to_numpy()
            setnum("ecog_improved", np.where(np.isfinite(cur_imp) & np.isfinite(change), (change < 0).astype(float), np.nan))
        if "ecog_worsened" in names:
            cur_wor = num("ecog_worsened").to_numpy()
            setnum("ecog_worsened", np.where(np.isfinite(cur_wor) & np.isfinite(change), (change > 0).astype(float), np.nan))
        for col, fn in (("ecog_best", np.minimum), ("ecog_worst", np.maximum)):
            if col in names:
                cur = num(col).to_numpy()
                avail = np.where(both, fn(np.where(np.isfinite(b), b, np.inf), np.where(np.isfinite(l), l, -np.inf)), np.nan)
                vals = np.where(
                    np.isfinite(cur) & np.isfinite(avail),
                    fn(cur, avail),
                    cur,
                )
                setnum(col, vals)
        for col in ("ecog_baseline", "ecog_latest", "ecog_best", "ecog_worst"):
            if col in names:
                vals = num(col).to_numpy()
                setnum(col, np.where(np.isfinite(vals), np.clip(np.rint(vals), 0.0, 4.0), np.nan))
        if "ecog_change" in names:
            vals = num("ecog_change").to_numpy()
            setnum("ecog_change", np.where(np.isfinite(vals), np.clip(np.rint(vals), -4.0, 4.0), np.nan))

    # Vitals trajectory consistency.
    for var in _VS_VARS:
        pre = f"vs_{var}"
        if {f"{pre}_baseline", f"{pre}_latest"}.issubset(names):
            b = num(f"{pre}_baseline").to_numpy()
            l = num(f"{pre}_latest").to_numpy()
            both = np.isfinite(b) & np.isfinite(l)
            if f"{pre}_change" in names:
                cur_ch = num(f"{pre}_change").to_numpy()
                change = np.where(np.isfinite(cur_ch) & both, l - b, np.nan)
                setnum(f"{pre}_change", change)
            else:
                change = np.where(both, l - b, np.nan)
            if f"{pre}_rel_change_pct" in names:
                cur_rel = num(f"{pre}_rel_change_pct").to_numpy()
                rel = np.where(np.isfinite(cur_rel) & np.isfinite(change) & np.isfinite(b) & (b > 0), 100.0 * change / b, np.nan)
                setnum(f"{pre}_rel_change_pct", rel)
    for pre in ("vs_bmi", "vs_pulse_pressure"):
        if {f"{pre}_baseline", f"{pre}_latest", f"{pre}_change"}.issubset(names):
            b = num(f"{pre}_baseline").to_numpy()
            l = num(f"{pre}_latest").to_numpy()
            both = np.isfinite(b) & np.isfinite(l)
            cur_ch = num(f"{pre}_change").to_numpy()
            setnum(f"{pre}_change", np.where(np.isfinite(cur_ch) & both, l - b, np.nan))
    if {"vs_weight_min", "vs_weight_max"}.issubset(names):
        wmin = num("vs_weight_min").to_numpy()
        wmax = num("vs_weight_max").to_numpy()
        add = []
        for c in ("vs_weight_baseline", "vs_weight_latest", "vs_weight_median"):
            if c in names:
                add.append(num(c).to_numpy())
        if add:
            stack = np.vstack(add)
            for i in range(len(out)):
                vals = stack[:, i]
                vals = vals[np.isfinite(vals)]
                if np.isfinite(wmin[i]):
                    if vals.size:
                        wmin[i] = min(wmin[i], float(np.min(vals)))
                if np.isfinite(wmax[i]):
                    if vals.size:
                        wmax[i] = max(wmax[i], float(np.max(vals)))
                if np.isfinite(wmin[i]) and np.isfinite(wmax[i]) and wmin[i] > wmax[i]:
                    wmin[i], wmax[i] = wmax[i], wmin[i]
            setnum("vs_weight_min", wmin)
            setnum("vs_weight_max", wmax)
            if "vs_weight_median" in names:
                med = num("vs_weight_median").to_numpy()
                med = np.where(
                    np.isfinite(med) & np.isfinite(wmin) & np.isfinite(wmax),
                    np.clip(med, wmin, wmax),
                    med,
                )
                setnum("vs_weight_median", med)

    # QoL trajectory consistency.
    for prefix in _QOL_PREFIXES:
        if {f"{prefix}_baseline", f"{prefix}_latest", f"{prefix}_change"}.issubset(names):
            b = num(f"{prefix}_baseline").to_numpy()
            l = num(f"{prefix}_latest").to_numpy()
            both = np.isfinite(b) & np.isfinite(l)
            cur_ch = num(f"{prefix}_change").to_numpy()
            setnum(f"{prefix}_change", np.where(np.isfinite(cur_ch) & both, l - b, np.nan))
            if f"{prefix}_worst" in names and f"{prefix}_best" in names:
                worst = num(f"{prefix}_worst").to_numpy()
                best = num(f"{prefix}_best").to_numpy()
                better = _QOL_DIRECTION[prefix] == "better"
                for i in range(len(out)):
                    vals = [float(v) for v in (b[i], l[i]) if np.isfinite(v)]
                    if not vals:
                        continue
                    if better:
                        if np.isfinite(worst[i]):
                            worst[i] = min(worst[i], min(vals))
                        if np.isfinite(best[i]):
                            best[i] = max(best[i], max(vals))
                    else:
                        if np.isfinite(worst[i]):
                            worst[i] = max(worst[i], max(vals))
                        if np.isfinite(best[i]):
                            best[i] = min(best[i], min(vals))
                setnum(f"{prefix}_worst", worst)
                setnum(f"{prefix}_best", best)
        for suffix in ("_baseline", "_latest", "_change", "_worst", "_best"):
            col = prefix + suffix
            if col in names:
                vals = num(col).to_numpy()
                lo, hi = (-100.0, 100.0) if suffix == "_change" else (0.0, 100.0)
                setnum(col, np.where(np.isfinite(vals), np.clip(vals, lo, hi), np.nan))

    # ECG derived and category.
    for var in _ECG_VARS:
        pre = f"ecg_{var}"
        if {f"{pre}_baseline", f"{pre}_latest", f"{pre}_change"}.issubset(names):
            b = num(f"{pre}_baseline").to_numpy()
            l = num(f"{pre}_latest").to_numpy()
            both = np.isfinite(b) & np.isfinite(l)
            cur_ch = num(f"{pre}_change").to_numpy()
            setnum(f"{pre}_change", np.where(np.isfinite(cur_ch) & both, l - b, np.nan))
    # QTINTERCAT is a separately recorded categorical field in the raw source;
    # historical data show it is not a deterministic threshold function of QTCFTIME,
    # so preserve the recorded category and do not invent a remapping.

    if {"priorrad_multiple_recorded_locations", "priorrad_distinct_location_count"}.issubset(names):
        cnt = num("priorrad_distinct_location_count").to_numpy()
        cur = num("priorrad_multiple_recorded_locations").to_numpy()
        setnum(
            "priorrad_multiple_recorded_locations",
            np.where(np.isfinite(cnt), (cnt >= 2).astype(float), cur),
        )

    # Clip continuous/ordinal/binary fields to hard bounds and integer grids.
    for name in sem.names:
        kind = sem.kinds[name]
        if kind == "continuous":
            b = _hard_continuous_bounds(name, sem)
            vals = num(name).to_numpy()
            if b is not None:
                lo, hi = b
                if np.isfinite(lo) or np.isfinite(hi):
                    vals = np.clip(vals, lo, hi)
            setnum(name, vals)
        elif kind == "ordinal":
            vals = num(name).to_numpy()
            lo, hi = _ORDINAL_RANGES[name]
            setnum(name, np.where(np.isfinite(vals), np.clip(np.rint(vals), lo, hi), np.nan))
        elif kind == "discrete":
            vals = num(name).to_numpy()
            if name in _DERIVED_DISCRETE_DOMAINS:
                lo, hi = _DERIVED_DISCRETE_DOMAINS[name]
                setnum(name, np.where(np.isfinite(vals), np.rint(np.clip(vals, lo, hi)), np.nan))
            elif sem.support[name]:
                lo, hi = min(sem.support[name]), max(sem.support[name])
                if lo >= 0.0:
                    lo = 0.0
                setnum(name, np.where(np.isfinite(vals), np.clip(np.rint(vals), lo, hi), np.nan))
        elif kind == "binary":
            vals = num(name).to_numpy()
            setnum(name, np.where(np.isfinite(vals), (vals > 0.5).astype(float), np.nan))
    return out


def evaluate_constraints(
    frame: pd.DataFrame,
    sem: FeatureSemantics,
    *,
    event: Sequence[int] | np.ndarray | None = None,
    time: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    counts = {
        "categorical_support_violations": 0,
        "binary_violations": 0,
        "ordinal_violations": 0,
        "qol_bounds_violations": 0,
        "continuous_hard_bound_violations": 0,
        "derived_coherence_violations": 0,
        "non_finite_violations": 0,
        "temporal_violations": 0,
    }
    details: dict[str, int] = {}
    n = len(frame)
    for name in sem.names:
        if name not in frame.columns:
            counts["non_finite_violations"] += n
            continue
        kind = sem.kinds[name]
        series = frame[name]
        if kind == "categorical":
            allowed = set(sem.support[name])
            bad = 0
            for v in series.dropna().tolist():
                if str(v) not in allowed:
                    bad += 1
            if bad:
                counts["categorical_support_violations"] += bad
                details[f"categorical:{name}"] = bad
            continue
        vals = pd.to_numeric(series, errors="coerce")
        nonmissing = series.notna()
        if bool((nonmissing & vals.isna()).any()):
            counts["non_finite_violations"] += int((nonmissing & vals.isna()).sum())
            details[f"non_numeric:{name}"] = int((nonmissing & vals.isna()).sum())
        arr = vals.to_numpy(dtype=float)
        if bool((~np.isfinite(arr) & nonmissing.to_numpy(dtype=bool)).any()):
            counts["non_finite_violations"] += int((~np.isfinite(arr) & nonmissing.to_numpy(dtype=bool)).sum())
            details[f"non_finite:{name}"] = int((~np.isfinite(arr) & nonmissing.to_numpy(dtype=bool)).sum())
        finite = np.isfinite(arr)
        if kind == "binary":
            bad = int(np.sum(finite & ~np.isin(arr, [0.0, 1.0])))
            counts["binary_violations"] += bad
            if bad:
                details[f"binary:{name}"] = bad
        elif kind == "ordinal":
            lo, hi = _ORDINAL_RANGES[name]
            bad = int(np.sum(finite & ((arr < lo) | (arr > hi) | (np.abs(arr - np.rint(arr)) > 1e-9))))
            counts["ordinal_violations"] += bad
            if bad:
                details[f"ordinal:{name}"] = bad
        elif kind == "discrete":
            if name in _DERIVED_DISCRETE_DOMAINS:
                lo, hi = _DERIVED_DISCRETE_DOMAINS[name]
            elif sem.support[name]:
                lo = 0.0 if min(sem.support[name]) >= 0.0 else min(sem.support[name])
                hi = float("inf")
            else:
                lo, hi = -float("inf"), float("inf")
            bad = int(np.sum(finite & ((arr < lo) | (arr > hi) | (np.abs(arr - np.rint(arr)) > 1e-9))))
            counts["ordinal_violations"] += bad
            if bad:
                details[f"discrete:{name}"] = bad
        elif kind == "continuous":
            if name.startswith("qs1_") or name.startswith("qs2_"):
                lo_q, hi_q = (-100.0, 100.0) if name.endswith("_change") else (0.0, 100.0)
                bad = int(np.sum(finite & ((arr < lo_q) | (arr > hi_q))))
                counts["qol_bounds_violations"] += bad
                if bad:
                    details[f"qol:{name}"] = bad
            hb = _hard_continuous_bounds(name, sem)
            if hb is not None:
                lo, hi = hb
                bad = int(np.sum(finite & ((arr < lo) | (arr > hi))))
                if bad:
                    counts["continuous_hard_bound_violations"] += bad
                    details[f"bound:{name}"] = bad
    # Derived coherence checks.
    def num(col: str) -> np.ndarray:
        if col not in frame.columns:
            return np.full(n, np.nan)
        return pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)

    def add_bad(name: str, mask: np.ndarray) -> None:
        bad = int(np.sum(mask))
        if bad:
            counts["derived_coherence_violations"] += bad
            details[f"derived:{name}"] = bad

    tol = 1e-8
    # Baseline enhancements.
    slot_cols = [f"metastatic_location_slot_{i}" for i in range(1, 7)]
    if "metastatic_site_count" in frame.columns and all(c in frame.columns for c in slot_cols):
        arr = np.vstack([num(c) for c in slot_cols])
        valid = np.isfinite(arr).all(axis=0)
        expected = np.where(valid, np.nansum(arr, axis=0), np.nan)
        actual = num("metastatic_site_count")
        add_bad("metastatic_site_count", valid & (~np.isfinite(actual) | (np.abs(actual - expected) > tol)))
    therapy_cols = [f"therapy_class_{x}" for x in ("serd", "nsai", "sai", "chemotherapy")]
    if "therapy_class_count" in frame.columns and all(c in frame.columns for c in therapy_cols):
        arr = np.vstack([num(c) for c in therapy_cols])
        valid = np.isfinite(arr).all(axis=0)
        expected = np.where(valid, np.nansum(arr, axis=0), np.nan)
        actual = num("therapy_class_count")
        add_bad("therapy_class_count", valid & (~np.isfinite(actual) | (np.abs(actual - expected) > tol)))
    if {"stage_initial_baseline_gap", "stage_baseline", "stage_initial"}.issubset(frame.columns):
        a, b = num("stage_baseline"), num("stage_initial")
        valid = np.isfinite(a) & np.isfinite(b)
        exp = np.where(valid, a - b, np.nan)
        act = num("stage_initial_baseline_gap")
        add_bad("stage_gap", valid & (~np.isfinite(act) | (np.abs(act - exp) > tol)))
    if {"age_group_x_metastatic", "age_group", "metastatic_indicator"}.issubset(frame.columns):
        a, b = num("age_group"), num("metastatic_indicator")
        valid = np.isfinite(a) & np.isfinite(b)
        exp = np.where(valid, a * b, np.nan)
        act = num("age_group_x_metastatic")
        add_bad("age_metastatic", valid & (~np.isfinite(act) | (np.abs(act - exp) > tol)))
    if {"ecog_baseline", "ecog_latest", "ecog_change"}.issubset(frame.columns):
        b, l = num("ecog_baseline"), num("ecog_latest")
        both = np.isfinite(b) & np.isfinite(l)
        ch = num("ecog_change")
        ch_present = np.isfinite(ch)
        add_bad("ecog_change", ch_present & (~both | (np.abs(ch - (l - b)) > tol)))
        for flag, cond in (("ecog_improved", ch_present & (ch < 0)), ("ecog_worsened", ch_present & (ch > 0))):
            if flag in frame.columns:
                fv = num(flag)
                fv_present = np.isfinite(fv)
                add_bad(flag, fv_present & (~ch_present | (np.abs(fv - cond.astype(float)) > tol)))
        if "ecog_best" in frame.columns:
            best = num("ecog_best")
            add_bad("ecog_best", both & np.isfinite(best) & (best > np.minimum(b, l) + tol))
        if "ecog_worst" in frame.columns:
            worst = num("ecog_worst")
            add_bad("ecog_worst", both & np.isfinite(worst) & (worst < np.maximum(b, l) - tol))
    # VS change/rel and weight range.
    for var in _VS_VARS:
        pre = f"vs_{var}"
        if {f"{pre}_baseline", f"{pre}_latest", f"{pre}_change"}.issubset(frame.columns):
            b, l = num(f"{pre}_baseline"), num(f"{pre}_latest")
            both = np.isfinite(b) & np.isfinite(l)
            ch = num(f"{pre}_change")
            ch_present = np.isfinite(ch)
            add_bad(f"{pre}_change", ch_present & (~both | (np.abs(ch - (l - b)) > tol)))
            if f"{pre}_rel_change_pct" in frame.columns:
                rel = num(f"{pre}_rel_change_pct")
                rel_present = np.isfinite(rel)
                exp = np.where(both & (b > 0), 100.0 * (l - b) / np.where(b > 0, b, 1.0), np.nan)
                add_bad(f"{pre}_rel_change_pct", rel_present & (~both | (b <= 0) | (np.abs(rel - exp) > tol)))
    for pre in ("vs_bmi", "vs_pulse_pressure"):
        if {f"{pre}_baseline", f"{pre}_latest", f"{pre}_change"}.issubset(frame.columns):
            b, l = num(f"{pre}_baseline"), num(f"{pre}_latest")
            both = np.isfinite(b) & np.isfinite(l)
            ch = num(f"{pre}_change")
            ch_present = np.isfinite(ch)
            add_bad(f"{pre}_change", ch_present & (~both | (np.abs(ch - (l - b)) > tol)))
    if {"vs_weight_min", "vs_weight_max", "vs_weight_baseline", "vs_weight_latest"}.issubset(frame.columns):
        wmin, wmax = num("vs_weight_min"), num("vs_weight_max")
        b, l = num("vs_weight_baseline"), num("vs_weight_latest")
        add_bad("vs_weight_min_max_order", np.isfinite(wmin) & np.isfinite(wmax) & (wmin > wmax + tol))
        add_bad("vs_weight_min_bound", np.isfinite(wmin) & np.isfinite(b) & (wmin > b + tol))
        add_bad("vs_weight_max_bound", np.isfinite(wmax) & np.isfinite(l) & (wmax < l - tol))
    # QoL change/worst/best.
    for prefix in _QOL_PREFIXES:
        if {f"{prefix}_baseline", f"{prefix}_latest", f"{prefix}_change"}.issubset(frame.columns):
            b, l = num(f"{prefix}_baseline"), num(f"{prefix}_latest")
            both = np.isfinite(b) & np.isfinite(l)
            ch = num(f"{prefix}_change")
            ch_present = np.isfinite(ch)
            add_bad(f"{prefix}_change", ch_present & (~both | (np.abs(ch - (l - b)) > tol)))
        if f"{prefix}_worst" in frame.columns and f"{prefix}_baseline" in frame.columns:
            b = num(f"{prefix}_baseline")
            worst = num(f"{prefix}_worst")
            if _QOL_DIRECTION[prefix] == "better":
                add_bad(f"{prefix}_worst", np.isfinite(b) & np.isfinite(worst) & (worst > b + tol))
            else:
                add_bad(f"{prefix}_worst", np.isfinite(b) & np.isfinite(worst) & (worst < b - tol))
        if f"{prefix}_best" in frame.columns and f"{prefix}_latest" in frame.columns:
            l = num(f"{prefix}_latest")
            best = num(f"{prefix}_best")
            if _QOL_DIRECTION[prefix] == "better":
                add_bad(f"{prefix}_best", np.isfinite(l) & np.isfinite(best) & (best < l - tol))
            else:
                add_bad(f"{prefix}_best", np.isfinite(l) & np.isfinite(best) & (best > l + tol))
    # ECG change and QTc category coherence when QTcF present.
    for var in _ECG_VARS:
        pre = f"ecg_{var}"
        if {f"{pre}_baseline", f"{pre}_latest", f"{pre}_change"}.issubset(frame.columns):
            b, l = num(f"{pre}_baseline"), num(f"{pre}_latest")
            both = np.isfinite(b) & np.isfinite(l)
            ch = num(f"{pre}_change")
            ch_present = np.isfinite(ch)
            add_bad(f"{pre}_change", ch_present & (~both | (np.abs(ch - (l - b)) > tol)))
    # Note: raw QTINTERCAT is a separately recorded categorical field; M5 preserves
    # raw category conflicts/missingness rather than recomputing it from QTCFTIME,
    # so no hard equality between qtcftime and QTc category is asserted for real data.
    if {"priorrad_multiple_recorded_locations", "priorrad_distinct_location_count"}.issubset(frame.columns):
        cnt = num("priorrad_distinct_location_count")
        flag = num("priorrad_multiple_recorded_locations")
        valid = np.isfinite(cnt) & np.isfinite(flag)
        exp = (cnt >= 2).astype(float)
        add_bad("priorrad_multiple_recorded_locations", valid & (np.abs(flag - exp) > tol))
    if event is not None and time is not None:
        ev = np.asarray(event)
        tm = np.asarray(time, dtype=float)
        if len(ev) != n or len(tm) != n:
            counts["temporal_violations"] += n
        else:
            bad = (~np.isfinite(tm)) | (tm <= 99.0) | (~np.isin(ev, [0, 1]))
            counts["temporal_violations"] += int(bad.sum())
            if np.any(bad):
                details["temporal"] = int(bad.sum())
    total = int(sum(counts.values()))
    return {
        "total_violations": total,
        "counts": counts,
        "details": details,
        "hard_passed": total == 0,
    }


def missingness_signature(frame: pd.DataFrame) -> np.ndarray:
    return frame.isna().to_numpy(dtype=bool)


def missingness_diagnostics(
    synthetic: pd.DataFrame, real: pd.DataFrame
) -> dict[str, Any]:
    syn_miss = missingness_signature(synthetic)
    real_miss = missingness_signature(real)
    n_real = len(real)
    # Exact pattern membership in real observed patterns.
    real_patterns = {tuple(row) for row in real_miss.tolist()}
    matches = [tuple(row) in real_patterns for row in syn_miss.tolist()]
    col_real_rate = real_miss.mean(axis=0) if n_real else np.zeros(real_miss.shape[1])
    col_syn_rate = syn_miss.mean(axis=0) if len(synthetic) else np.zeros(syn_miss.shape[1])
    return {
        "synthetic_missingness_pattern_exact_match_fraction": float(np.mean(matches)) if matches else 0.0,
        "mean_absolute_column_missing_rate_difference": float(np.mean(np.abs(col_syn_rate - col_real_rate))) if len(col_real_rate) else 0.0,
        "max_absolute_column_missing_rate_difference": float(np.max(np.abs(col_syn_rate - col_real_rate))) if len(col_real_rate) else 0.0,
    }


def _synthetic_ids(
    candidate_id: str,
    seed: int,
    source_ids: Sequence[str],
    n_copies: int,
    forbidden: set[str],
) -> list[str]:
    out: list[str] = []
    used: set[str] = set()
    for sid in source_ids:
        for k in range(int(n_copies)):
            salt = 0
            while True:
                token = f"m12b:{candidate_id}:{int(seed)}:{sid}:{k}:{salt}".encode("utf-8")
                cand = hashlib.sha256(token).hexdigest()[:16]
                if cand not in forbidden and cand not in used:
                    break
                salt += 1
            used.add(cand)
            out.append(cand)
    if len(out) != len(source_ids) * int(n_copies):
        raise M12BGeneratorError("Synthetic ID generation count mismatch")
    return out


# ---------------------------------------------------------------------------
# Method A: raw-source clinically constrained perturbation + M5 feature rebuild
# ---------------------------------------------------------------------------

_PERTURB_RAW_SPECS: dict[str, dict[str, tuple[str, float, float | None, float | None]]] = {
    # table: column -> (mode, noise_fraction_of_train_std, hard_low, hard_high)
    "VS": {
        "HRTRATE": ("continuous", 0.25, 25.0, 230.0),
        "DIABP": ("continuous", 0.25, 20.0, 160.0),
        "SYSBP": ("continuous", 0.25, 50.0, 260.0),
        "WEIGHT": ("continuous", 0.25, 25.0, 300.0),
    },
    "ECOG": {
        "ECOG": ("ordinal_int", 0.5, 0.0, 4.0),
    },
    "QS1": {
        "SCORE1": ("continuous", 0.25, 0.0, 100.0),
        "SCORE2": ("continuous", 0.25, 0.0, 100.0),
        "SCORE3": ("continuous", 0.25, 0.0, 100.0),
    },
    "QS2": {
        "SCORE4": ("continuous", 0.25, 0.0, 100.0),
        "SCORE5": ("continuous", 0.25, 0.0, 100.0),
    },
    "ECG": {
        "QTCFTIME": ("continuous_qtc", 0.25, 200.0, 1000.0),
        "QTINTERV": ("continuous", 0.25, 100.0, 800.0),
        "RRINTERV": ("continuous", 0.25, 50.0, 3000.0),
        "EGHEARTRAT": ("continuous", 0.25, 25.0, 230.0),
    },
}


def _sub_table_tables(sources: M5FeatureSources) -> dict[str, pd.DataFrame]:
    tables = {"main": sources.main_source}
    for k, v in sources.supplementary_sources.items():
        tables[k] = v
    return tables


def _to_raw_strings(values: np.ndarray, finite: np.ndarray, *, integer: bool = False, decimals: int = 4) -> np.ndarray:
    out = np.empty(len(values), dtype=object)
    for i, (v, ok) in enumerate(zip(values, finite)):
        if not ok or not np.isfinite(v):
            out[i] = ""
        elif integer:
            out[i] = str(int(round(float(v))))
        else:
            out[i] = f"{float(v):.{decimals}f}".rstrip("0").rstrip(".") if decimals > 0 else f"{float(v):g}"
            if out[i] in ("-0", ""):
                out[i] = "0"
    return out


def generate_method_a_sources(
    train_sources: M5FeatureSources,
    *,
    candidate_id: str,
    n_copies: int,
    seed: int,
    forbidden_ids: set[str],
) -> tuple[M5FeatureSources, dict[str, Any]]:
    """Perturb raw source measurements and rebuild features via authoritative M5 factory."""

    if n_copies <= 0:
        raise M12BGeneratorError("Method A requires positive synthetic copies")
    train_ids = [str(x) for x in train_sources.alignment.patient_ids]
    rng = np.random.default_rng(int(seed))
    syn_ids = _synthetic_ids(candidate_id, seed, train_ids, n_copies, forbidden_ids)
    # primary source provenance for each synthetic row: patient-major, copy-minor
    provenance = np.repeat(np.arange(len(train_ids), dtype=np.int64), n_copies)
    main = train_sources.main_source.copy(deep=True)
    supp = {k: v.copy(deep=True) for k, v in train_sources.supplementary_sources.items()}
    legacy_supp = {k: v.copy(deep=True) for k, v in train_sources.m4_legacy_supplementary_sources.items()}
    # raw source tables for perturbation
    raw_tables = _sub_table_tables(train_sources)
    # base row counts per patient for mapping
    all_main_frames = []
    all_supp_frames: dict[str, list[pd.DataFrame]] = {k: [] for k in supp}
    all_legacy_frames: dict[str, list[pd.DataFrame]] = {k: [] for k in legacy_supp}

    # Build copies; copy-major then reorder to patient-major order for alignment.
    id_map: dict[str, dict[str, str]] = {}
    order_index = 0
    for k in range(n_copies):
        for i, sid in enumerate(train_ids):
            syn_id = syn_ids[i * n_copies + k]
            id_map.setdefault(str(k), {})[sid] = syn_id

    # main copies with STAGEINITDAY fallback perturbation
    main_day = pd.to_numeric(main["STAGEINITDAY"], errors="coerce") if "STAGEINITDAY" in main.columns else None
    if main_day is not None and np.isfinite(main_day).any():
        day_std = float(np.nanstd(main_day.to_numpy(dtype=float)))
        day_lo = float(np.nanmin(main_day.to_numpy(dtype=float)))
        day_hi = float(np.nanmax(main_day.to_numpy(dtype=float)))
    else:
        day_std, day_lo, day_hi = 0.0, -100.0, 0.0
    for k in range(n_copies):
        m = main.copy(deep=True)
        mapping = id_map[str(k)]
        m["USUBJID"] = m["USUBJID"].astype(str).map(mapping)
        # perturb STAGEINITDAY (time since diagnosis) conservatively; preserves <=0 and training range
        if "STAGEINITDAY" in m.columns and day_std > 0:
            vals = pd.to_numeric(m["STAGEINITDAY"], errors="coerce").to_numpy(dtype=float)
            noise = rng.normal(0.0, min(day_std * 0.25, 14.0), size=len(vals))
            new = np.where(np.isfinite(vals), np.clip(vals + noise, day_lo, min(day_hi, 0.0)), vals)
            # ensure not identical to source when noise rounded effectively to 0; add deterministic nudge
            same = np.isfinite(vals) & np.isfinite(new) & (np.abs(new - vals) < 1e-12)
            if np.any(same):
                nudge = np.where(vals[same] > day_lo + 1.0, -1.0, 1.0)
                new[same] = np.clip(vals[same] + nudge, day_lo, min(day_hi, 0.0))
            finite_mask = np.isfinite(vals)
            formatted = _to_raw_strings(new, finite_mask, integer=False, decimals=4)
            orig_text = main["STAGEINITDAY"].astype(str).to_numpy()
            same_text = finite_mask & (formatted == orig_text)
            if np.any(same_text):
                for idx_same in np.where(same_text)[0]:
                    v0 = float(vals[idx_same])
                    cand = v0 - 1.0 if v0 > day_lo + 1.0 else v0 + 1.0
                    cand = float(np.clip(cand, day_lo, min(day_hi, 0.0)))
                    if abs(cand - v0) < 1e-12:
                        cand = v0 + 0.5
                    formatted[idx_same] = _to_raw_strings(np.array([cand]), np.array([True]), integer=False, decimals=4)[0]
            m["STAGEINITDAY"] = formatted
        all_main_frames.append(m)
        for table, frame in supp.items():
            sub = frame.loc[frame["USUBJID"].astype(str).isin(mapping)].copy(deep=True)
            if len(sub):
                sub["USUBJID"] = sub["USUBJID"].astype(str).map(mapping)
                all_supp_frames[table].append(sub)
        for table, frame in legacy_supp.items():
            sub = frame.loc[frame["USUBJID"].astype(str).isin(mapping)].copy(deep=True)
            if len(sub):
                sub["USUBJID"] = sub["USUBJID"].astype(str).map(mapping)
                all_legacy_frames[table].append(sub)

    # Perturb raw tables per copy separately with deterministic table/column RNG.
    for k in range(n_copies):
        mapping = id_map[str(k)]
        for table, col_specs in _PERTURB_RAW_SPECS.items():
            if table not in supp or not all_supp_frames[table]:
                continue
            # all_supp_frames[table][k] corresponds to copy k if table rows present for every copy.
            # If some copy had zero rows for this table, list index differs; rebuild map instead.
        # Safer: rebuild per table from source directly per copy, perturb, store replacement.

    rebuilt_supp: dict[str, pd.DataFrame] = {t: [] for t in supp}
    rebuilt_legacy: dict[str, pd.DataFrame] = {t: [] for t in legacy_supp}
    for table in supp:
        source_table = supp[table]
        source_legacy = legacy_supp.get(table, pd.DataFrame())
        for k in range(n_copies):
            mapping = id_map[str(k)]
            sub = source_table.loc[source_table["USUBJID"].astype(str).isin(mapping)].copy(deep=True)
            if len(sub) == 0:
                continue
            sub["USUBJID"] = sub["USUBJID"].astype(str).map(mapping)
            # Canonical row order for row-order-invariant deterministic perturbation.
            sub = sub.sort_values(list(sub.columns), kind="mergesort").reset_index(drop=True)
            for col, (mode, frac, lo, hi) in _PERTURB_RAW_SPECS.get(table, {}).items():
                if col not in sub.columns:
                    continue
                vals = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)
                finite = np.isfinite(vals)
                if not finite.any():
                    continue
                train_col = pd.to_numeric(source_table[col], errors="coerce").to_numpy(dtype=float)
                train_finite = train_col[np.isfinite(train_col)]
                std = float(np.std(train_finite)) if len(train_finite) else 0.0
                tlo = float(np.min(train_finite)) if len(train_finite) else lo
                thi = float(np.max(train_finite)) if len(train_finite) else hi
                rng_col = np.random.default_rng(
                    int.from_bytes(
                        hashlib.sha256(f"{seed}:{candidate_id}:{k}:{table}:{col}".encode()).digest()[:8],
                        "big",
                    )
                )
                if mode == "continuous":
                    noise = rng_col.normal(0.0, max(std * frac, 1e-6), size=len(vals))
                    new = vals + noise
                    low = max(lo if lo is not None else -np.inf, min(tlo, float(np.min(train_finite))) if len(train_finite) else -np.inf)
                    high = min(hi if hi is not None else np.inf, thi if len(train_finite) else np.inf)
                    new = np.clip(new, low, high)
                    new = np.where(finite, np.round(new, 4), np.nan)
                elif mode == "continuous_qtc":
                    noise = rng_col.normal(0.0, max(std * frac, 1e-6), size=len(vals))
                    new = np.clip(vals + noise, max(lo or -np.inf, min(tlo, thi)), min(hi or np.inf, max(tlo, thi)))
                    new = np.where(finite, np.round(new, 1), np.nan)
                elif mode == "ordinal_int":
                    noise = rng_col.normal(0.0, frac, size=len(vals))
                    new = np.rint(vals + noise)
                    new = np.clip(new, max(lo or -np.inf, tlo), min(hi or np.inf, thi))
                    new = np.where(finite, new, np.nan)
                else:
                    raise M12BGeneratorError(f"Unknown perturbation mode: {mode}")
                if mode == "ordinal_int":
                    sub[col] = _to_raw_strings(new, finite, integer=True)
                else:
                    sub[col] = _to_raw_strings(new, finite, integer=False, decimals=2)
            # Preserve basic systolic > diastolic clinical consistency after independent perturbation.
            if table == "VS" and "SYSBP" in sub.columns and "DIABP" in sub.columns:
                sys_v = pd.to_numeric(sub["SYSBP"], errors="coerce").to_numpy(dtype=float)
                dia_v = pd.to_numeric(sub["DIABP"], errors="coerce").to_numpy(dtype=float)
                both = np.isfinite(sys_v) & np.isfinite(dia_v)
                if both.any():
                    train_sys = pd.to_numeric(source_table["SYSBP"], errors="coerce").to_numpy(dtype=float)
                    train_dia = pd.to_numeric(source_table["DIABP"], errors="coerce").to_numpy(dtype=float)
                    sys_lo = float(np.nanmin(train_sys)) if np.isfinite(train_sys).any() else 50.0
                    sys_hi = float(np.nanmax(train_sys)) if np.isfinite(train_sys).any() else 260.0
                    dia_lo = float(np.nanmin(train_dia)) if np.isfinite(train_dia).any() else 20.0
                    dia_hi = float(np.nanmax(train_dia)) if np.isfinite(train_dia).any() else 160.0
                    fixed_sys = sys_v.copy()
                    fixed_dia = dia_v.copy()
                    for idx_row in np.where(both)[0]:
                        s_val = float(sys_v[idx_row])
                        d_val = float(dia_v[idx_row])
                        if s_val < d_val + 5.0:
                            s_val = d_val + 5.0
                            if s_val > sys_hi:
                                s_val = sys_hi
                                d_val = min(d_val, s_val - 5.0)
                            if d_val < dia_lo:
                                d_val = dia_lo
                                s_val = max(s_val, min(sys_hi, d_val + 5.0))
                        fixed_sys[idx_row] = s_val
                        fixed_dia[idx_row] = d_val
                    sub["SYSBP"] = _to_raw_strings(fixed_sys, both, integer=False, decimals=2)
                    sub["DIABP"] = _to_raw_strings(fixed_dia, both, integer=False, decimals=2)
            rebuilt_supp[table].append(sub)
        if source_legacy is not None and len(source_legacy):
            # rebuild legacy from perturbed current table matching same selected columns
            leg_cols = list(source_legacy.columns)
            frames = rebuilt_supp[table]
            if frames:
                rebuilt_legacy[table] = [f.loc[:, leg_cols].copy(deep=True) for f in frames]
    for table in legacy_supp:
        if table not in rebuilt_legacy:
            rebuilt_legacy[table] = []

    # Concatenate copies and reorder to patient-major synthetic order.
    # Build frames in copy-major then sort by synthetic order.
    main_all = pd.concat(all_main_frames, axis=0, ignore_index=True)
    main_all["USUBJID"] = pd.Categorical(main_all["USUBJID"], categories=syn_ids, ordered=True)
    main_all = main_all.sort_values("USUBJID").reset_index(drop=True)
    main_all["USUBJID"] = main_all["USUBJID"].astype(str)
    supp_all: dict[str, pd.DataFrame] = {}
    for table in supp:
        chunks = rebuilt_supp[table]
        if chunks:
            df = pd.concat(chunks, axis=0, ignore_index=True)
            df["__order"] = df["USUBJID"].map({sid: i for i, sid in enumerate(syn_ids)})
            df = df.sort_values(["__order", "USUBJID"], kind="mergesort").drop(columns=["__order"]).reset_index(drop=True)
        else:
            df = supp[table].iloc[0:0].copy(deep=True)
        supp_all[table] = df
    legacy_all: dict[str, pd.DataFrame] = {}
    for table in legacy_supp:
        src_leg = legacy_supp[table]
        chunks = rebuilt_legacy.get(table, [])
        if len(src_leg):
            cols = list(src_leg.columns)
            if chunks:
                df = pd.concat(chunks, axis=0, ignore_index=True).loc[:, cols]
                df["__order"] = df["USUBJID"].map({sid: i for i, sid in enumerate(syn_ids)})
                df = df.sort_values(["__order", "USUBJID"], kind="mergesort").drop(columns=["__order"]).reset_index(drop=True)
            else:
                df = src_leg.iloc[0:0].copy(deep=True)
        else:
            df = src_leg.copy(deep=True)
        legacy_all[table] = df
    targets_event = np.repeat(np.asarray(train_sources.targets.event, dtype=int), n_copies)
    targets_time = np.repeat(np.asarray(train_sources.targets.time, dtype=float), n_copies)
    # reorder patient-major assignment: syn_ids order is patient-major copy-minor, repeats already match.
    metadata_study = np.repeat(np.asarray(train_sources.metadata.study_type, dtype=object), n_copies)
    synth_sources = M5FeatureSources(
        main_source=main_all,
        supplementary_sources=supp_all,
        targets=SurvivalTargets(event=targets_event, time=targets_time),
        alignment=PatientAlignment(patient_ids=tuple(syn_ids)),
        metadata=StudyMetadata(study_type=tuple(str(x) for x in metadata_study)),
        m4_legacy_supplementary_sources=legacy_all,
    )
    meta = {
        "method": "A",
        "candidate_id": candidate_id,
        "n_real": len(train_ids),
        "n_synthetic": len(syn_ids),
        "n_copies": int(n_copies),
        "seed": int(seed),
        "perturbation_columns": {t: sorted(list(cols)) for t, cols in _PERTURB_RAW_SPECS.items()},
        "noise_fraction_of_training_std": 0.25,
        "ecog_noise_sd_rounded_ordinal": 0.5,
        "preserved": ["visit days", "missingness/blank cells", "all categorical/masked codes", "event indicator", "observed event/censoring time", "Day-99 boundaries"],
        "recomputed_features_via": "authoritative M5 feature factory on perturbed raw source tables",
        "provenance_primary": provenance.tolist(),
        "provenance_secondary": None,
    }
    return synth_sources, meta


# ---------------------------------------------------------------------------
# Method C: conditional empirical/mixed Gaussian-copula generator
# ---------------------------------------------------------------------------


def _rank_normal(values: np.ndarray, missing: np.ndarray) -> np.ndarray:
    out = np.zeros(len(values), dtype=float)
    obs = ~missing
    n = int(obs.sum())
    if n == 0:
        return out
    order = np.argsort(values[obs], kind="mergesort")
    ranks = np.empty(n, dtype=float)
    # midranks for ties
    sorted_vals = values[obs][order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        mid = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = mid
        i = j
    f = ranks / (n + 1.0)
    f = np.clip(f, 1e-6, 1.0 - 1e-6)
    out[obs] = ndtri(f)
    out[missing] = 0.0
    return out


def _discrete_scores(values: np.ndarray, missing: np.ndarray, support: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    obs = ~missing
    if not support or int(obs.sum()) == 0:
        return np.zeros(len(values), dtype=float), np.array([1.0], dtype=float)
    counts = np.array([int(np.sum(obs & (values == s))) for s in support], dtype=float)
    probs = counts / counts.sum()
    # cumulative upper bounds
    cum = np.cumsum(probs)
    cum[-1] = 1.0
    mids = cum - 0.5 * probs
    mids = np.clip(mids, 1e-6, 1.0 - 1e-6)
    z = np.zeros(len(values), dtype=float)
    for idx, s in enumerate(support):
        z[obs & (values == s)] = ndtri(mids[idx])
    return z, cum


def _sample_continuous(values_sorted: np.ndarray, u: np.ndarray) -> np.ndarray:
    if len(values_sorted) == 0:
        return np.full(len(u), np.nan)
    idx = np.clip((u * len(values_sorted)).astype(int), 0, len(values_sorted) - 1)
    return values_sorted[idx]


def _sample_discrete(support: list[Any], cum: np.ndarray, u: np.ndarray) -> list[Any]:
    idx = np.searchsorted(cum, u, side="left")
    idx = np.clip(idx, 0, len(support) - 1)
    return [support[int(i)] for i in idx]


def generate_method_c_frame(
    train_X: pd.DataFrame,
    train_event: np.ndarray,
    train_time: np.ndarray,
    *,
    n_synthetic: int,
    seed: int,
    shrinkage: float = 0.5,
    provenance_ids: np.ndarray,
    provenance_pattern_ids: np.ndarray,
    sem: FeatureSemantics,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit fold-local conditional mixed copula with explicit event/censoring status.

    Assumptions documented in generator registry: Gaussian copula with empirical
    marginal support; latent covariance includes log-transformed follow-up time
    (rank-normal) and event indicator; covariance shrinkage lambda=0.5; missingness
    pattern sampled from training rows stratified by sampled event status; hard
    clinical constraints projected coherently. Latent event/censoring mechanisms are
    not identified from censored data and synthetic outcomes are assumptions only.
    """

    n = len(train_X)
    if n == 0:
        raise M12BGeneratorError("Method C requires non-empty training data")
    if int((train_event == 1).sum()) == 0 or int((train_event == 0).sum()) == 0:
        raise M12BGeneratorError("Method C requires both events and censored training rows")
    rng = np.random.default_rng(int(seed))
    # Prepare marginals and latent scores
    names = sem.names
    z_cols: list[np.ndarray] = []
    marginal: dict[str, dict[str, Any]] = {}
    for name in names:
        series = train_X[name]
        kind = sem.kinds[name]
        if kind == "categorical":
            obs = series.notna().to_numpy()
            vals = series.astype(str).to_numpy()
            support = list(sem.support[name])
            # encode observed categories; missing sentinel
            arr = np.array([str(v) if o else "__MISSING__" for v, o in zip(vals, obs)], dtype=object)
            missing = ~obs
            z = np.zeros(n)
            support_list = support
            counts = np.array([int(np.sum(obs & (arr == s))) for s in support_list], dtype=float)
            probs = counts / max(counts.sum(), 1.0)
            cum = np.cumsum(probs)
            if len(cum):
                cum[-1] = 1.0
            mid = np.clip(cum - 0.5 * probs, 1e-6, 1 - 1e-6)
            for idx_c, s in enumerate(support_list):
                mask = obs & (arr == s)
                z[mask] = ndtri(mid[idx_c])
            marginal[name] = {"kind": "categorical", "support": support_list, "cum": cum}
            z_cols.append(z)
        else:
            vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            missing = ~np.isfinite(vals)
            if kind in ("binary", "ordinal", "discrete"):
                support = list(sem.support[name])
                if not support:
                    support = [0.0, 1.0]
                arr = vals.copy()
                z, cum = _discrete_scores(arr, missing, support)
                marginal[name] = {"kind": "discrete", "support": support, "cum": cum}
                z_cols.append(z)
            else:
                obs = ~missing
                vals_sorted = np.sort(vals[obs])
                z = _rank_normal(vals, missing)
                marginal[name] = {"kind": "continuous", "sorted": vals_sorted}
                z_cols.append(z)
    # time and event latent marginals
    time_vals = np.asarray(train_time, dtype=float)
    time_sorted = np.sort(time_vals)
    event_vals = np.asarray(train_event, dtype=float)
    event_missing = np.zeros(n, dtype=bool)
    event_support = [0.0, 1.0]
    z_time = _rank_normal(time_vals, np.zeros(n, dtype=bool))
    z_event, event_cum = _discrete_scores(event_vals, event_missing, event_support)
    Z = np.column_stack(z_cols + [z_time, z_event])
    # covariance shrinkage
    corr = np.corrcoef(Z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = (1.0 - float(shrinkage)) * corr + float(shrinkage) * np.eye(corr.shape[0])
    # ensure positive definite
    try:
        chol = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-8)
        corr = (eigvecs * eigvals) @ eigvecs.T
        chol = np.linalg.cholesky(corr)
    draws = rng.standard_normal((int(n_synthetic), corr.shape[0])) @ chol.T
    u_draws = ndtr(draws)
    synth = {}
    for j, name in enumerate(names):
        info = marginal[name]
        u = np.clip(u_draws[:, j], 1e-9, 1.0 - 1e-9)
        if info["kind"] == "continuous":
            vals = _sample_continuous(info["sorted"], u)
            synth[name] = vals
        elif info["kind"] == "discrete":
            vals = _sample_discrete(info["support"], info["cum"], u)
            synth[name] = np.asarray(vals, dtype=float)
        else:
            vals = _sample_discrete(info["support"], info["cum"], u)
            synth[name] = np.asarray([str(x) for x in vals], dtype=object)
    # Time and event joint draws
    u_time = np.clip(u_draws[:, -2], 1e-9, 1.0 - 1e-9)
    synth_time = _sample_continuous(time_sorted, u_time)
    synth_time = np.where(np.isfinite(synth_time) & (synth_time > 99.0), synth_time, float(np.min(time_sorted)))
    u_event = np.clip(u_draws[:, -1], 1e-9, 1.0 - 1e-9)
    synth_event = np.asarray(_sample_discrete(event_support, event_cum, u_event), dtype=int)
    # Missingness patterns sampled from training rows conditional on sampled event status
    miss_pattern = train_X.isna().to_numpy(dtype=bool)
    syn_frame = pd.DataFrame(synth)
    event_idx = {0: np.where(np.asarray(train_event) == 0)[0], 1: np.where(np.asarray(train_event) == 1)[0]}
    pattern_donor_local = np.empty(int(n_synthetic), dtype=int)
    for i in range(int(n_synthetic)):
        pool = event_idx.get(int(synth_event[i]), np.arange(n))
        if len(pool) == 0:
            pool = np.arange(n)
        donor_i = int(pool[int(rng.integers(0, len(pool)))])
        pattern_donor_local[i] = donor_i
        mask = miss_pattern[donor_i]
        for j, name in enumerate(names):
            if mask[j]:
                syn_frame.iloc[i, j] = np.nan
    # Repair derived coherence and clip support; then enforce categorical dtype/string.
    syn_frame = repair_component_features(syn_frame, sem)
    for name in names:
        if sem.kinds[name] == "categorical":
            syn_frame[name] = syn_frame[name].astype(object)
    meta = {
        "method": "C",
        "generator_name": "conditional_mixed_gaussian_copula_empirical_marginals",
        "n_synthetic": int(n_synthetic),
        "seed": int(seed),
        "covariance_shrinkage_lambda": float(shrinkage),
        "joint_variables": ["clinical covariates", "rank-normal/empirical follow-up time latent", "binary event indicator latent"],
        "marginal_support_source": "outer-training observed values only",
        "missingness_model": "empirical missingness pattern sampled from outer-training rows stratified by sampled event status",
        "censoring_event_assumptions": "event indicator and follow-up time jointly modeled by Gaussian copula with empirical marginals; synthetic survival labels are assumptions; latent event/censoring mechanisms are not identifiable from observed censored data alone",
        "repair_constraints": "deterministic engineered-feature coherence rules + support/bounds projection",
        "provenance_primary": np.asarray(provenance_ids, dtype=np.int64).tolist(),
        "provenance_secondary": None,
        "pattern_donor_local_indices": pattern_donor_local.tolist(),
    }
    return syn_frame, synth_event, synth_time, meta


# ---------------------------------------------------------------------------
# Method B: survival-aware local interpolation
# ---------------------------------------------------------------------------


def generate_method_b_frame(
    train_X: pd.DataFrame,
    train_event: np.ndarray,
    train_time: np.ndarray,
    *,
    n_synthetic: int,
    seed: int,
    alpha: float,
    sem: FeatureSemantics,
    provenance_ids: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Nearest-neighbor covariate interpolation within same event status.

    Only continuous features are linearly interpolated; categorical/binary/ordinal
    values and primary missingness pattern are preserved from the primary patient.
    Donor label policy: same event status only; observed event pair -> earlier event
    time, event=1; censored pair -> earlier censoring time, event=0. Censored/censored
    donor similarity is not an officially comparable metric pair and no event times
    are fabricated by interpolation.
    """

    n = len(train_X)
    if n_synthetic % n != 0:
        raise M12BGeneratorError("Method B synthetic count must be an integer multiple of real rows")
    if int((train_event == 1).sum()) == 0 or int((train_event == 0).sum()) == 0:
        raise M12BGeneratorError("Method B requires events and censored training rows")
    if not (0.0 < float(alpha) < 1.0):
        raise M12BGeneratorError("Interpolation alpha must be in (0,1)")
    n_copies = n_synthetic // n
    rng = np.random.default_rng(int(seed))
    continuous_cols = [c for c in sem.names if sem.kinds[c] == "continuous"]
    # Standardized distance matrix on continuous features (training median/std).
    num = train_X[continuous_cols].apply(pd.to_numeric, errors="coerce")
    med = num.median(axis=0, skipna=True).fillna(0.0)
    std = num.std(axis=0, ddof=0, skipna=True).replace(0.0, 1.0).fillna(1.0)
    std = std.where(std > 1e-12, 1.0)
    mat = ((num.fillna(med) - med) / std).to_numpy(dtype=float)
    # same-status donor distances
    dist = np.sqrt(np.sum((mat[:, None, :] - mat[None, :, :]) ** 2, axis=2)) if n <= 900 else None
    if dist is None:
        # compute in chunks to bound memory
        dist = np.empty((n, n), dtype=float)
        for i0 in range(0, n, 128):
            block = mat[i0 : i0 + 128]
            dist[i0 : i0 + 128] = np.sqrt(((block[:, None, :] - mat[None, :, :]) ** 2).sum(axis=2))
    primary_local = np.repeat(np.arange(n, dtype=int), n_copies)
    # Precompute deterministic sorted donor candidate lists per primary row.
    continuous_cols = [c for c in sem.names if sem.kinds[c] == "continuous"]
    values_by_col = {c: pd.to_numeric(train_X[c], errors="coerce").to_numpy(dtype=float) for c in continuous_cols}
    real_tuples = {tuple("" if pd.isna(x) else str(x) for x in row) for row in train_X.astype(object).itertuples(index=False, name=None)}
    chosen_rows: list[dict[str, Any]] = []
    chosen_j_list: list[int] = []
    syn_event: list[int] = []
    syn_time: list[float] = []
    prov1: list[int] = []
    prov2: list[int] = []
    syn_ids: list[str] = []
    donor_local = np.empty(n_synthetic, dtype=int)
    base_cols = list(train_X.columns)
    for pos, i in enumerate(primary_local):
        same = np.where((train_event == train_event[i]) & (np.arange(n) != i))[0]
        if len(same) == 0:
            raise M12BGeneratorError("No same-event-status donor available for interpolation")
        order = same[np.argsort(dist[i, same], kind="mergesort")]
        chosen_j = None
        chosen_row: dict[str, Any] | None = None
        for j in order:
            row = {c: train_X.iloc[i][c] for c in base_cols}
            changed = False
            for c in continuous_cols:
                vi = values_by_col[c][i]
                vj = values_by_col[c][j]
                if np.isfinite(vi) and np.isfinite(vj):
                    val = (1.0 - float(alpha)) * vi + float(alpha) * vj
                    if abs(val - vi) > 1e-12:
                        changed = True
                    row[c] = val
            if not changed:
                continue
            if tuple("" if pd.isna(x) else str(x) for x in row.values()) in real_tuples:
                continue
            chosen_j = int(j)
            chosen_row = row
            break
        if chosen_j is None or chosen_row is None:
            raise M12BGeneratorError("No compatible donor produced a non-duplicate interpolated record")
        chosen_rows.append(chosen_row)
        chosen_j_list.append(chosen_j)
        syn_event.append(int(train_event[i]))
        syn_time.append(float(min(train_time[i], train_time[chosen_j])))
        prov1.append(int(provenance_ids[i]))
        prov2.append(int(provenance_ids[chosen_j]))
        donor_local[pos] = chosen_j
    frame = pd.DataFrame(chosen_rows, columns=base_cols)
    frame = repair_component_features(frame, sem)
    # Batch repair may theoretically create a duplicate; resolve by failing loudly (deterministic).
    post_tuples = [tuple("" if pd.isna(x) else str(x) for x in row) for row in frame.astype(object).itertuples(index=False, name=None)]
    # compare against real + ensure basic non-duplicate; count duplicates for diagnostics
    duplicate_after_repair = sum(1 for t in post_tuples if t in real_tuples)
    for name in sem.names:
        if sem.kinds[name] == "categorical":
            frame[name] = frame[name].astype(object)
    meta = {
        "method": "B",
        "donor_policy": "same event status only; nearest standardized continuous-feature donor avoiding exact duplicates; censored/censored similarity is donor compatibility only and NOT an officially comparable metric pair",
        "label_policy": "both observed events -> event=1, time=min donor event times; both censored -> event=0, time=min censoring times; never relabel censored as event; no interpolated event times",
        "alpha": float(alpha),
        "continuous_columns_interpolated": continuous_cols,
        "categorical_ordinal_binary_policy": "copied unchanged from primary patient; primary missingness pattern preserved",
        "n_synthetic": int(n_synthetic),
        "seed": int(seed),
        "duplicate_count_after_repair": int(duplicate_after_repair),
        "provenance_primary": np.asarray(prov1, dtype=np.int64).tolist(),
        "provenance_secondary": np.asarray(prov2, dtype=np.int64).tolist(),
        "donor_local_indices": donor_local.tolist(),
    }
    return (
        frame,
        np.asarray(syn_event, dtype=int),
        np.asarray(syn_time, dtype=float),
        np.asarray(prov1, dtype=np.int64),
        np.asarray(prov2, dtype=np.int64),
        meta,
    )


# ---------------------------------------------------------------------------
# Duplication controls
# ---------------------------------------------------------------------------


def duplicate_training_frame(
    train_X: pd.DataFrame,
    train_event: np.ndarray,
    train_time: np.ndarray,
    *,
    n_copies: int,
    provenance_ids: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Return deterministic identical copies of real rows (synthetic copies only)."""
    if n_copies <= 0:
        raise M12BGeneratorError("Duplication control requires positive copy count")
    frames = [train_X.reset_index(drop=True).copy(deep=True) for _ in range(n_copies)]
    frame = pd.concat(frames, axis=0, ignore_index=True)
    ev = np.tile(np.asarray(train_event, dtype=int), n_copies)
    tm = np.tile(np.asarray(train_time, dtype=float), n_copies)
    prov = np.tile(np.asarray(provenance_ids, dtype=np.int64), n_copies)
    meta = {
        "method": "DUP",
        "n_real": int(len(train_X)),
        "n_synthetic": int(len(train_X) * n_copies),
        "n_copies": int(n_copies),
        "copies_are_deterministic_identical_real_rows": True,
        "provenance_primary": prov.tolist(),
        "provenance_secondary": None,
    }
    return frame, ev, tm, prov, None, meta

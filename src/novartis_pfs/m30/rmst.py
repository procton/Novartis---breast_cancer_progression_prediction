"""Pure NumPy/pandas RMST pseudo-observation targets and normalization primitives.

This module is intentionally independent of scikit-learn so it can be imported
both by the main campaign runtime and by the isolated existing CPU-compatible
worker runtime. It contains no third-party notebook code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

RMST_LANDMARK_DAY = 99.0
RMST_HORIZONS = (365.0, 730.0, 1095.0)
RMST_SUPPORT_THRESHOLD = 0.15
RMST_CLIP_QUANTILES = (0.01, 0.99)
PROBIT_EPSILON = 1e-4
REGRESSOR_NAMES = (
    "ridge",
    "extra_trees",
    "hist_gradient_boosting",
    "svr",
)
HORIZON_LABELS = ("h365", "h730", "h1095")


class RMSTError(ValueError):
    """Invalid RMST target, preprocessing or normalization input."""


def km_rmst_direct_oracle(
    times: np.ndarray,
    events: np.ndarray,
    horizon: float,
    *,
    landmark: float = RMST_LANDMARK_DAY,
) -> float:
    """Independent direct Kaplan-Meier integration oracle on [0, horizon]."""
    t = np.asarray(times, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    h = float(horizon)
    if len(t) == 0 or len(t) != len(e) or not np.isfinite(t).all() or not np.isfinite(h) or h <= 0.0:
        raise RMSTError("Invalid KM RMST oracle input")
    if not bool(np.isin(e, [0, 1]).all()):
        raise RMSTError("Events must be binary")
    tau = np.maximum(t - float(landmark), 0.0)
    if not np.isfinite(tau).all():
        raise RMSTError("Non-finite landmark-relative times")
    # Step function S(u) right-continuous with S(0)=1. Integrate over intervals
    # between event times strictly inside [0, horizon).
    event_times = np.unique(tau[e == 1])
    knots = [0.0] + [float(x) for x in event_times if 0.0 < float(x) < h] + [h]
    if len(knots) == 1:
        return h
    survival = 1.0
    area = 0.0
    for i in range(len(knots) - 1):
        left = knots[i]
        right = knots[i + 1]
        # Apply events at `left` (if >0) before integrating (left, right).
        if left > 0.0:
            at_risk = int(np.sum(tau >= left))
            deaths = int(np.sum((tau == left) & (e == 1)))
            if at_risk <= 0:
                raise RMSTError("Invalid risk set in KM oracle")
            survival *= 1.0 - deaths / float(at_risk)
        area += survival * (right - left)
    return float(area)


def rmst_targets_vectorized(
    times: np.ndarray,
    events: np.ndarray,
    horizons: Sequence[float] = RMST_HORIZONS,
    *,
    landmark: float = RMST_LANDMARK_DAY,
) -> list[np.ndarray]:
    """Kaplan-Meier jackknife RMST pseudo-observations, landmark-relative.

    Matches the verified public ProgressionFreeTime target formula:
        Y_i(h) = (n * RMST_full(h) - (n - 1) * RMST_without_i(h)) / h
    without arbitrary clipping. All outcomes passed must belong to the training
    fold only.
    """
    t_raw = np.asarray(times, dtype=float).reshape(-1)
    e_arr = np.asarray(events, dtype=int).reshape(-1)
    n = len(t_raw)
    if n == 0 or len(e_arr) != n or not np.isfinite(t_raw).all():
        raise RMSTError("Invalid RMST target input")
    if not bool(np.isin(e_arr, [0, 1]).all()):
        raise RMSTError("RMST event indicators must be binary")
    t = np.maximum(t_raw - float(landmark), 0.0)
    e = e_arr.astype(bool)
    when = np.unique(t[e])
    k_max = len(when)
    if k_max:
        at_risk = (t[:, None] >= when[None, :]).astype(float)
        fails = ((t[:, None] == when[None, :]) & e[:, None]).astype(float)
        risk = at_risk.sum(axis=0)
        events = fails.sum(axis=0)
        if bool((risk <= 0).any()):
            raise RMSTError("Empty risk set in RMST target construction")
        left = risk[None, :] - at_risk
        hazard_num = events[None, :] - fails
        hazard = np.divide(hazard_num, left, out=np.zeros(left.shape), where=left > 0.0)
        if not bool(np.isfinite(hazard).all()):
            raise RMSTError("Non-finite leave-one-out hazard")
    else:
        at_risk = np.zeros((n, 0), dtype=float)
        fails = np.zeros((n, 0), dtype=float)
        risk = np.zeros(0, dtype=float)
        events = np.zeros(0, dtype=float)
        hazard = np.zeros((n, 0), dtype=float)
    targets: list[np.ndarray] = []
    for h_raw in horizons:
        h = float(h_raw)
        if not np.isfinite(h) or h <= 0.0:
            raise RMSTError("RMST horizons must be finite positive")
        k = int(np.searchsorted(when, h, side="left"))
        width = np.diff(np.concatenate(([0.0], when[:k], [h])))
        if len(width) != k + 1 or bool((width < 0.0).any()):
            raise RMSTError("Invalid RMST horizon weights")
        if k:
            surv = np.cumprod(1.0 - events[:k] / risk[:k])
            everyone = float(np.concatenate(([1.0], surv)) @ width)
            without = np.concatenate(
                (np.ones((n, 1), dtype=float), np.cumprod(1.0 - hazard[:, :k], axis=1)),
                axis=1,
            ) @ width
        else:
            everyone = float(h)
            without = np.full(n, float(h), dtype=float)
        y = (float(n) * everyone - float(n - 1) * without) / h
        if len(y) != n or not bool(np.isfinite(y).all()):
            raise RMSTError("Non-finite RMST pseudo-observation")
        targets.append(np.asarray(y, dtype=float))
    return targets


def rmst_targets_naive(
    times: np.ndarray,
    events: np.ndarray,
    horizons: Sequence[float] = RMST_HORIZONS,
    *,
    landmark: float = RMST_LANDMARK_DAY,
) -> list[np.ndarray]:
    """Naive leave-one-out reference implementation for verification only."""
    t = np.asarray(times, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    n = len(t)
    if n == 0 or len(e) != n:
        raise RMSTError("Invalid naive RMST input")
    out = []
    for h in horizons:
        full = km_rmst_direct_oracle(t, e, float(h), landmark=landmark)
        y = np.empty(n, dtype=float)
        for i in range(n):
            keep = np.ones(n, dtype=bool)
            keep[i] = False
            if n == 1:
                without = float(h)
            else:
                without = km_rmst_direct_oracle(t[keep], e[keep], float(h), landmark=landmark)
            y[i] = (float(n) * full - float(n - 1) * without) / float(h)
        out.append(y)
    return out


@dataclass
class RMSTPreprocessor:
    """Training-only support/clip/median/standardize transform matching source contract."""

    support_threshold: float = RMST_SUPPORT_THRESHOLD
    clip_quantiles: tuple[float, float] = RMST_CLIP_QUANTILES

    def fit(self, frame: pd.DataFrame | np.ndarray, feature_names: Sequence[str]) -> "RMSTPreprocessor":
        names = [str(c) for c in feature_names]
        if isinstance(frame, pd.DataFrame):
            if [str(c) for c in frame.columns] != names:
                if set(str(c) for c in frame.columns) != set(names):
                    raise RMSTError("Preprocessor input feature names differ from contract")
            data = frame.loc[:, names].to_numpy(dtype=float, copy=True)
        else:
            data = np.asarray(frame, dtype=float).reshape(len(frame), len(names)).copy()
        if data.ndim != 2 or data.shape[1] == 0 or data.shape[0] == 0:
            raise RMSTError("Empty or invalid preprocessor training matrix")
        data[~np.isfinite(data)] = np.nan
        support_finite = np.isfinite(data)
        notna_fraction = support_finite.mean(axis=0)
        keep = np.zeros(len(names), dtype=bool)
        for j in range(len(names)):
            col = data[:, j]
            vals = col[support_finite[:, j]]
            if len(vals) == 0:
                continue
            unique_count = int(len(np.unique(vals)))
            if unique_count > 1 and float(notna_fraction[j]) >= float(self.support_threshold):
                keep[j] = True
        if not bool(keep.any()):
            raise RMSTError("No features survive 15% support and non-constant filter")
        kept_data = data[:, keep]
        q_lo = np.nanquantile(kept_data, float(self.clip_quantiles[0]), axis=0, method="linear")
        q_hi = np.nanquantile(kept_data, float(self.clip_quantiles[1]), axis=0, method="linear")
        med = np.nanmedian(kept_data, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        clipped = np.clip(kept_data, q_lo[None, :], q_hi[None, :])
        filled = np.where(np.isnan(clipped), med[None, :], clipped)
        mu = filled.mean(axis=0)
        sd = filled.std(axis=0, ddof=1)
        sd = np.where((~np.isfinite(sd)) | (sd == 0.0), 1.0, sd)
        if not (bool(np.isfinite(mu).all()) and bool(np.isfinite(sd).all())):
            raise RMSTError("Non-finite training statistics")
        self.feature_names = names
        self.kept_mask = keep
        self.kept_names = [names[j] for j in range(len(names)) if keep[j]]
        self.low = q_lo.astype(float)
        self.high = q_hi.astype(float)
        self.median = med.astype(float)
        self.mean = mu.astype(float)
        self.std = sd.astype(float)
        self.n_input_features = len(names)
        self.n_dropped_support_or_constant = int((~keep).sum())
        return self

    def transform(self, frame: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not hasattr(self, "kept_mask"):
            raise RMSTError("Preprocessor not fitted")
        names = self.feature_names
        if isinstance(frame, pd.DataFrame):
            if [str(c) for c in frame.columns] != names:
                raise RMSTError("Preprocessor transform feature name/order mismatch")
            data = frame.to_numpy(dtype=float, copy=True)
        else:
            data = np.asarray(frame, dtype=float)
            if data.ndim != 2 or data.shape[1] != len(names):
                raise RMSTError("Preprocessor transform matrix shape mismatch")
            data = data.copy()
        data[~np.isfinite(data)] = np.nan
        kept = data[:, self.kept_mask]
        clipped = np.clip(kept, self.low[None, :], self.high[None, :])
        filled = np.where(np.isnan(clipped), self.median[None, :], clipped)
        scaled = (filled - self.mean[None, :]) / self.std[None, :]
        if not bool(np.isfinite(scaled).all()):
            raise RMSTError("Non-finite preprocessed features after finite protection")
        return np.asarray(scaled, dtype=float)


def ecdf_fit(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise RMSTError("ECDF reference values must be non-empty finite")
    return np.sort(arr.copy())


def ecdf_transform(reference_sorted: np.ndarray, values: np.ndarray) -> np.ndarray:
    ref = np.asarray(reference_sorted, dtype=float).reshape(-1)
    vals = np.asarray(values, dtype=float).reshape(-1)
    if len(ref) == 0 or not bool(np.isfinite(ref).all()) or not bool(np.isfinite(vals).all()):
        raise RMSTError("Invalid ECDF transform input")
    left = np.searchsorted(ref, vals, side="left")
    right = np.searchsorted(ref, vals, side="right")
    out = (left.astype(float) + 0.5 * (right - left).astype(float)) / float(len(ref))
    if not bool(np.isfinite(out).all()) or bool((out < 0.0).any()) or bool((out > 1.0).any()):
        raise RMSTError("ECDF transform output invalid")
    return out


def probit_percentile_to_z(percentiles: np.ndarray, *, epsilon: float = PROBIT_EPSILON) -> np.ndarray:
    p = np.asarray(percentiles, dtype=float).reshape(-1)
    if not bool(np.isfinite(p).all()) or bool((p < 0.0).any()) or bool((p > 1.0).any()):
        raise RMSTError("Percentiles must be finite within [0,1]")
    if not (0.0 < float(epsilon) < 0.5):
        raise RMSTError("Invalid probit endpoint epsilon")
    clipped = np.clip(p, float(epsilon), 1.0 - float(epsilon))
    z = np.asarray(ndtri(clipped), dtype=float)
    if not bool(np.isfinite(z).all()):
        raise RMSTError("Non-finite probit score after endpoint protection")
    return z


def probit_z_to_percentile(z: np.ndarray) -> np.ndarray:
    vals = np.asarray(z, dtype=float).reshape(-1)
    if not bool(np.isfinite(vals).all()):
        raise RMSTError("Non-finite probit aggregate")
    out = np.asarray(ndtr(vals), dtype=float)
    if not bool(np.isfinite(out).all()):
        raise RMSTError("Non-finite probit aggregate percentile")
    return out


def aggregate_arithmetic(percentile_matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(percentile_matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] == 0 or m.shape[1] == 0 or not bool(np.isfinite(m).all()):
        raise RMSTError("Invalid arithmetic aggregation matrix")
    if bool((m < 0.0).any()) or bool((m > 1.0).any()):
        raise RMSTError("Normalized risk percentiles outside [0,1]")
    return m.mean(axis=1)


def aggregate_probit(percentile_matrix: np.ndarray, *, epsilon: float = PROBIT_EPSILON) -> np.ndarray:
    m = np.asarray(percentile_matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] == 0 or m.shape[1] == 0:
        raise RMSTError("Invalid probit aggregation matrix")
    z = np.column_stack([probit_percentile_to_z(m[:, j], epsilon=epsilon) for j in range(m.shape[1])])
    return probit_z_to_percentile(z.mean(axis=1))


def target_matrix(times: np.ndarray, events: np.ndarray, horizons: Sequence[float] = RMST_HORIZONS) -> np.ndarray:
    targets = rmst_targets_vectorized(times, events, horizons)
    mat = np.column_stack(targets)
    if mat.shape != (len(np.asarray(times).reshape(-1)), len(horizons)) or not bool(np.isfinite(mat).all()):
        raise RMSTError("Target matrix invalid")
    return mat

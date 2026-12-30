"""Continuous and step training-reference normalization for M31B."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np


class M31BReferenceNormalizationError(RuntimeError):
    """Invalid pseudo-observation risk alignment or reference normalization."""


def train_risk_alignment(train_raw_risk: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(train_raw_risk, dtype=float).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M31BReferenceNormalizationError("Invalid training raw risk for alignment")
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=0))
    if not np.isfinite(mean) or not np.isfinite(sd):
        raise M31BReferenceNormalizationError("Non-finite alignment statistics")
    if sd <= 1e-12:
        raise M31BReferenceNormalizationError("Zero-variance training raw risk cannot be aligned")
    return {"mean": mean, "sd_ddof0": sd, "n": int(len(arr))}


def apply_risk_alignment(raw_risk: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    arr = np.asarray(raw_risk, dtype=float).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M31BReferenceNormalizationError("Invalid raw risk for alignment apply")
    out = (arr - float(stats["mean"])) / float(stats["sd_ddof0"])
    if not bool(np.isfinite(out).all()):
        raise M31BReferenceNormalizationError("Non-finite aligned risk")
    return out


def reference_sorted_sha256(sorted_values: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(sorted_values, dtype="<f8"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


@dataclass(frozen=True)
class ContinuousReferenceNormalizer:
    """Monotone piecewise-linear interpolation of midrank percentiles at unique knots."""

    sorted_reference: np.ndarray
    knots: np.ndarray
    percentile_knots: np.ndarray
    reference_size: int
    unique_knot_count: int
    tied_fraction: float
    constant_reference: bool
    endpoint_policy: str = "clamp_outside_to_first_or_last_knot_percentile"

    @classmethod
    def fit(cls, scores: np.ndarray) -> "ContinuousReferenceNormalizer":
        arr = np.asarray(scores, dtype=float).reshape(-1)
        if len(arr) == 0 or not bool(np.isfinite(arr).all()):
            raise M31BReferenceNormalizationError("Continuous normalization requires non-empty finite reference")
        s = np.sort(arr.copy())
        unique, counts = np.unique(s, return_counts=True)
        n = len(s)
        starts = np.cumsum(np.concatenate(([0], counts[:-1])))
        pct = (starts.astype(float) + 0.5 * counts.astype(float)) / float(n)
        const = len(unique) == 1
        if const:
            pct = np.array([0.5], dtype=float)
        return cls(
            sorted_reference=s,
            knots=unique.astype(float),
            percentile_knots=pct.astype(float),
            reference_size=int(n),
            unique_knot_count=int(len(unique)),
            tied_fraction=float(1.0 - len(unique) / float(n)),
            constant_reference=bool(const),
        )

    def transform(self, scores: np.ndarray) -> np.ndarray:
        vals = np.asarray(scores, dtype=float).reshape(-1)
        if len(vals) == 0 or not bool(np.isfinite(vals).all()):
            raise M31BReferenceNormalizationError("Continuous normalization requires finite query scores")
        if self.constant_reference:
            out = np.full(len(vals), 0.5, dtype=float)
        else:
            out = np.interp(
                vals, self.knots, self.percentile_knots,
                left=float(self.percentile_knots[0]),
                right=float(self.percentile_knots[-1]),
            ).astype(float)
        if not bool(np.isfinite(out).all()) or bool((out < 0.0).any()) or bool((out > 1.0).any()):
            raise M31BReferenceNormalizationError("Continuous normalization output invalid")
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "method": "continuous_piecewise_linear_midrank_percentile",
            "reference_size": self.reference_size,
            "unique_knot_count": self.unique_knot_count,
            "tied_fraction": self.tied_fraction,
            "constant_reference": self.constant_reference,
            "endpoint_policy": self.endpoint_policy,
            "sorted_reference_sha256": reference_sorted_sha256(self.sorted_reference),
            "knots_sha256": hashlib.sha256(np.ascontiguousarray(self.knots, dtype="<f8").tobytes()).hexdigest(),
            "percentiles_sha256": hashlib.sha256(np.ascontiguousarray(self.percentile_knots, dtype="<f8").tobytes()).hexdigest(),
            "monotonic_nondecreasing": True,
            "fitted_on_training_oof_only": True,
        }

    def knot_ordering_ok(self) -> bool:
        return bool(self.constant_reference or (
            np.all(np.diff(self.knots) > 0.0)
            and np.all(np.diff(self.percentile_knots) >= 0.0)
            and np.all(self.percentile_knots >= 0.0)
            and np.all(self.percentile_knots <= 1.0)
        ))


@dataclass(frozen=True)
class StepReferenceNormalizer:
    """Step ECDF midrank normalizer using exactly the same reference array as continuous."""

    sorted_reference: np.ndarray
    reference_size: int
    tied_fraction: float
    unique_knot_count: int

    @classmethod
    def fit(cls, scores: np.ndarray) -> "StepReferenceNormalizer":
        arr = np.asarray(scores, dtype=float).reshape(-1)
        if len(arr) == 0 or not bool(np.isfinite(arr).all()):
            raise M31BReferenceNormalizationError("Step ECDF requires non-empty finite reference")
        s = np.sort(arr.copy())
        unique = np.unique(s)
        return cls(
            sorted_reference=s,
            reference_size=int(len(s)),
            tied_fraction=float(1.0 - len(unique) / float(len(s))),
            unique_knot_count=int(len(unique)),
        )

    def transform(self, scores: np.ndarray) -> np.ndarray:
        vals = np.asarray(scores, dtype=float).reshape(-1)
        if len(vals) == 0 or not bool(np.isfinite(vals).all()):
            raise M31BReferenceNormalizationError("Step ECDF requires finite query scores")
        left = np.searchsorted(self.sorted_reference, vals, side="left")
        right = np.searchsorted(self.sorted_reference, vals, side="right")
        out = (left.astype(float) + 0.5 * (right - left).astype(float)) / float(self.reference_size)
        if not bool(np.isfinite(out).all()) or bool((out < 0.0).any()) or bool((out > 1.0).any()):
            raise M31BReferenceNormalizationError("Step ECDF output invalid")
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "method": "training_reference_empirical_cdf_midrank_step",
            "formula": "F(x)=(count(ref<x)+0.5*count(ref==x))/n_ref",
            "reference_size": self.reference_size,
            "unique_knot_count": self.unique_knot_count,
            "tied_fraction": self.tied_fraction,
            "sorted_reference_sha256": reference_sorted_sha256(self.sorted_reference),
            "monotonic_nondecreasing": True,
            "fitted_on_training_oof_only": True,
        }


def verify_continuous_reference_invariants(scores: np.ndarray | None = None) -> dict[str, Any]:
    """Synthetic verification of monotonicity, ties, constant/endpoints, order/batch invariance."""
    if scores is None:
        scores = np.array([-2.0, -1.0, -1.0, 0.0, 0.5, 2.0, 5.0, 5.0, 5.0, 9.0], dtype=float)
    ref = np.asarray(scores, dtype=float)
    cont = ContinuousReferenceNormalizer.fit(ref)
    step = StepReferenceNormalizer.fit(ref)
    probe = np.array([-100.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.25, 1.0, 2.0, 5.0, 5.5, 9.0, 100.0, np.nan], dtype=float)
    finite = probe[:-1]
    c_out = cont.transform(finite)
    s_out = step.transform(finite)
    # monotone
    c_sorted = cont.transform(np.sort(finite))
    checks = {
        "continuous_monotonic_nondecreasing": bool(np.all(np.diff(c_out) >= -1e-15)),
        "continuous_sorted_probe_monotone": bool(np.all(np.diff(c_sorted) >= -1e-15)),
        "continuous_bounded_0_1": bool(np.all(c_out >= 0.0) and np.all(c_out <= 1.0)),
        "continuous_finite": bool(np.isfinite(c_out).all()),
        "continuous_knot_ordering": cont.knot_ordering_ok(),
        "continuous_constant_reference_returns_half": bool(np.allclose(ContinuousReferenceNormalizer.fit(np.array([3.0, 3.0, 3.0])).transform(np.array([-9.0, 3.0, 99.0])), 0.5)),
        "continuous_ties_grouped_at_midrank": bool(abs(float(cont.percentile_knots[1]) - 0.2) <= 1e-15),
        "step_uses_same_reference_array": bool(np.array_equal(cont.sorted_reference, step.sorted_reference)),
        "tied_fraction_matches": bool(abs(cont.tied_fraction - step.tied_fraction) <= 1e-15 and cont.unique_knot_count == step.unique_knot_count),
        "step_constant_reference_returns_half_at_equal": bool(np.allclose(StepReferenceNormalizer.fit(np.array([3.0, 3.0])).transform(np.array([3.0, 3.0])), 0.5)),
        "row_order_invariance": bool(np.allclose(cont.transform(finite[::-1])[::-1], c_out)),
        "batch_composition_invariance": bool(np.allclose(cont.transform(finite[:5]), c_out[:5]) and np.allclose(cont.transform(finite[5:]), c_out[5:])),
        "step_row_order_invariance": bool(np.allclose(step.transform(finite[::-1])[::-1], s_out)),
        "continuous_interpolates_midpoint_between_knots": bool(abs(float(ContinuousReferenceNormalizer.fit(ref).transform(np.array([-1.5]))[0]) - 0.125) <= 1e-12 and abs(float(ContinuousReferenceNormalizer.fit(ref).transform(np.array([0.25]))[0]) - 0.4) <= 1e-12),
        "endpoint_clamp_first_last": bool(c_out[0] == cont.percentile_knots[0] and c_out[-1] == cont.percentile_knots[-1]),
    }
    # NaN query rejection
    try:
        cont.transform(np.array([np.nan]))
        nan_rejected = False
    except M31BReferenceNormalizationError:
        nan_rejected = True
    checks["nonfinite_query_rejected"] = bool(nan_rejected)
    return {
        "checks": checks,
        "all_passed": bool(all(checks.values())),
        "continuous_metadata": cont.metadata(),
        "step_metadata": step.metadata(),
        "fraction_unique_continuous_probe": float(len(np.unique(c_out)) / len(c_out)),
        "fraction_unique_step_probe": float(len(np.unique(s_out)) / len(s_out)),
    }

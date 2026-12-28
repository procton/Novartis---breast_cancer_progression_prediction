"""Authoritative M23 score normalizations and fitted-state serialization.

All transformation parameters are fitted on permitted training-reference raw
score arrays only. Query transformation is pointwise or query-row independent;
no validation or query-cohort statistics enter any fitted state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import ndtri

IQR_TO_SIGMA = 1.3489795003921634
DEGENERATE_TOL = 1e-12

NORMALIZATION_IDS = (
    "N00", "N01", "N02", "N03", "N04", "N05", "N06", "N07", "N08", "N09",
)
NORMALIZATION_NAMES = {
    "N00": "N00_HISTORICAL_STEP_ECDF",
    "N01": "N01_CONTINUOUS_TRAINING_REFERENCE_ECDF",
    "N02": "N02_CROSSFIT_STEP_ECDF",
    "N03": "N03_CROSSFIT_CONTINUOUS_ECDF",
    "N04": "N04_GAUSSIAN_QUANTILE",
    "N05": "N05_STANDARD_Z_SCORE",
    "N06": "N06_ROBUST_Z_SCORE",
    "N07": "N07_RAW_C_SURROGATE",
    "N08": "N08_VARIANCE_MATCHED_RAW_C",
    "N09": "N09_VARIANCE_MATCHED_ECDF_C",
}


class M23NormalizationError(RuntimeError):
    """Invalid normalization input, degenerate reference or numerical failure."""


def _validate_reference(values: Sequence[float] | np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(arr) == 0:
        raise M23NormalizationError(f"Empty reference array for {label}")
    if not bool(np.isfinite(arr).all()):
        raise M23NormalizationError(f"Non-finite reference values for {label}")
    return arr


def validate_query(values: Sequence[float] | np.ndarray, label: str = "query") -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise M23NormalizationError(f"Query must be one-dimensional for {label}")
    if len(arr) > 0 and not bool(np.isfinite(arr).all()):
        raise M23NormalizationError(f"Non-finite query values for {label}")
    return arr


def _sha_state(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sorted_ref_payload(sorted_ref: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(sorted_ref, dtype=np.float64)]


@dataclass(frozen=True)
class StepECDF:
    """Historical step ECDF with exact midrank ties."""

    reference_sorted: np.ndarray
    reference_size: int

    @classmethod
    def fit(cls, reference: Sequence[float] | np.ndarray) -> "StepECDF":
        arr = _validate_reference(reference, "step_ecdf")
        return cls(reference_sorted=np.sort(arr.copy()), reference_size=int(len(arr)))

    def transform(self, scores: Sequence[float] | np.ndarray, label: str = "step_query") -> np.ndarray:
        q = validate_query(scores, label)
        if len(q) == 0:
            return np.zeros(0, dtype=np.float64)
        left = np.searchsorted(self.reference_sorted, q, side="left")
        right = np.searchsorted(self.reference_sorted, q, side="right")
        return (left.astype(np.float64) + 0.5 * (right - left).astype(np.float64)) / float(self.reference_size)

    def to_state(self) -> dict[str, Any]:
        return {
            "kind": "step_ecdf",
            "reference_size": int(self.reference_size),
            "reference_sorted": _sorted_ref_payload(self.reference_sorted),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "StepECDF":
        if state.get("kind") != "step_ecdf":
            raise M23NormalizationError("Invalid step ECDF state kind")
        arr = np.asarray(state["reference_sorted"], dtype=np.float64)
        _validate_reference(arr, "step_ecdf_state")
        if int(state["reference_size"]) != len(arr):
            raise M23NormalizationError("Step ECDF state reference size mismatch")
        return cls(reference_sorted=arr.copy(), reference_size=int(len(arr)))

    def fingerprint(self) -> str:
        return _sha_state(self.to_state())


@dataclass(frozen=True)
class ContinuousECDF:
    """Continuous strictly monotone training-reference ECDF interpolation."""

    knots: np.ndarray
    y_knots: np.ndarray
    tail_scale: float
    reference_size: int
    unique_knot_count: int

    @classmethod
    def fit(cls, reference: Sequence[float] | np.ndarray) -> "ContinuousECDF":
        arr = _validate_reference(reference, "continuous_ecdf")
        sorted_ref = np.sort(arr.copy())
        knots, counts = np.unique(sorted_ref, return_counts=True)
        if len(knots) < 2:
            raise M23NormalizationError("Continuous ECDF fails explicitly for constant reference")
        total = float(len(sorted_ref))
        cumulative_before = np.concatenate([[0.0], np.cumsum(counts[:-1], dtype=np.float64)])
        y = (cumulative_before + 0.5 * counts.astype(np.float64)) / total
        spacings = np.diff(knots)
        positive = spacings[spacings > 0.0]
        if len(positive) == 0 or not bool(np.isfinite(positive).all()):
            raise M23NormalizationError("Continuous ECDF requires positive adjacent unique-knot spacing")
        tail_scale = float(np.median(positive))
        if not np.isfinite(tail_scale) or tail_scale <= 0.0:
            raise M23NormalizationError("Invalid continuous ECDF tail scale")
        if not bool(np.isfinite(y).all()) or bool(np.any(y <= 0.0)) or bool(np.any(y >= 1.0)):
            raise M23NormalizationError("Continuous ECDF knots outside open unit interval")
        return cls(
            knots=np.asarray(knots, dtype=np.float64),
            y_knots=np.asarray(y, dtype=np.float64),
            tail_scale=tail_scale,
            reference_size=int(len(sorted_ref)),
            unique_knot_count=int(len(knots)),
        )

    def transform(self, scores: Sequence[float] | np.ndarray, label: str = "continuous_query") -> np.ndarray:
        q = validate_query(scores, label)
        if len(q) == 0:
            return np.zeros(0, dtype=np.float64)
        out = np.empty(len(q), dtype=np.float64)
        x0 = float(self.knots[0])
        xl = float(self.knots[-1])
        y0 = float(self.y_knots[0])
        yl = float(self.y_knots[-1])
        lower = q < x0
        upper = q > xl
        interior = ~(lower | upper)
        if lower.any():
            d = (q[lower] - x0) / self.tail_scale
            out[lower] = y0 * np.exp(d)
        if upper.any():
            d = (q[upper] - xl) / self.tail_scale
            # Stable equivalent of ylast + (1-ylast)*(1-exp(-d)).
            out[upper] = yl + (1.0 - yl) * (-np.expm1(-d))
        if interior.any():
            out[interior] = np.interp(q[interior], self.knots, self.y_knots)
        if not bool(np.isfinite(out).all()):
            raise M23NormalizationError("Continuous ECDF produced non-finite values")
        if bool((out < 0.0).any()) or bool((out > 1.0).any()):
            raise M23NormalizationError("Continuous ECDF produced values outside unit interval")
        return out

    def to_state(self) -> dict[str, Any]:
        return {
            "kind": "continuous_ecdf",
            "knots": [float(v) for v in self.knots],
            "y_knots": [float(v) for v in self.y_knots],
            "tail_scale": float(self.tail_scale),
            "tail_scale_definition": "median of positive adjacent unique-knot spacings",
            "reference_size": int(self.reference_size),
            "unique_knot_count": int(self.unique_knot_count),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "ContinuousECDF":
        if state.get("kind") != "continuous_ecdf":
            raise M23NormalizationError("Invalid continuous ECDF state kind")
        knots = np.asarray(state["knots"], dtype=np.float64)
        y = np.asarray(state["y_knots"], dtype=np.float64)
        if len(knots) < 2 or len(knots) != len(y):
            raise M23NormalizationError("Invalid continuous ECDF knots state")
        return cls(
            knots=knots.copy(), y_knots=y.copy(),
            tail_scale=float(state["tail_scale"]),
            reference_size=int(state["reference_size"]),
            unique_knot_count=int(state["unique_knot_count"]),
        )

    def fingerprint(self) -> str:
        return _sha_state(self.to_state())


@dataclass(frozen=True)
class GaussianQuantile:
    continuous: ContinuousECDF
    epsilon: float
    n_train: int

    @classmethod
    def fit(cls, reference: Sequence[float] | np.ndarray) -> "GaussianQuantile":
        arr = _validate_reference(reference, "gaussian_quantile")
        return cls(
            continuous=ContinuousECDF.fit(arr),
            epsilon=float(0.5 / (len(arr) + 1)),
            n_train=int(len(arr)),
        )

    def transform(self, scores: Sequence[float] | np.ndarray, label: str = "gaussian_query") -> np.ndarray:
        q = validate_query(scores, label)
        if len(q) == 0:
            return np.zeros(0, dtype=np.float64)
        u = self.continuous.transform(q, label)
        clipped = np.clip(u, self.epsilon, 1.0 - self.epsilon)
        z = ndtri(clipped)
        if not bool(np.isfinite(z).all()):
            raise M23NormalizationError("Gaussian quantile produced non-finite values")
        return np.asarray(z, dtype=np.float64)

    def to_state(self) -> dict[str, Any]:
        return {
            "kind": "gaussian_quantile",
            "continuous": self.continuous.to_state(),
            "epsilon": float(self.epsilon),
            "epsilon_formula": "0.5/(n_train+1)",
            "n_train": int(self.n_train),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "GaussianQuantile":
        if state.get("kind") != "gaussian_quantile":
            raise M23NormalizationError("Invalid Gaussian quantile state kind")
        return cls(
            continuous=ContinuousECDF.from_state(state["continuous"]),
            epsilon=float(state["epsilon"]),
            n_train=int(state["n_train"]),
        )

    def fingerprint(self) -> str:
        return _sha_state(self.to_state())


@dataclass(frozen=True)
class StandardZScore:
    mean: float
    std_ddof0: float

    @classmethod
    def fit(cls, reference: Sequence[float] | np.ndarray) -> "StandardZScore":
        arr = _validate_reference(reference, "zscore")
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=0))
        if not np.isfinite(mu) or not np.isfinite(sd) or sd <= DEGENERATE_TOL:
            raise M23NormalizationError(f"Degenerate or invalid standard Z-score scaling: std={sd}")
        return cls(mean=mu, std_ddof0=sd)

    def transform(self, scores: Sequence[float] | np.ndarray, label: str = "zscore_query") -> np.ndarray:
        q = validate_query(scores, label)
        if len(q) == 0:
            return np.zeros(0, dtype=np.float64)
        out = (q - self.mean) / self.std_ddof0
        if not bool(np.isfinite(out).all()):
            raise M23NormalizationError("Standard Z-score produced non-finite values")
        return out

    def to_state(self) -> dict[str, Any]:
        return {"kind": "standard_zscore", "mean": float(self.mean), "std_ddof0": float(self.std_ddof0), "ddof": 0}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "StandardZScore":
        if state.get("kind") != "standard_zscore":
            raise M23NormalizationError("Invalid standard Z-score state kind")
        return cls(mean=float(state["mean"]), std_ddof0=float(state["std_ddof0"]))

    def fingerprint(self) -> str:
        return _sha_state(self.to_state())


@dataclass(frozen=True)
class RobustZScore:
    center: float
    scale: float
    q25: float
    q75: float
    iqr: float

    @classmethod
    def fit(cls, reference: Sequence[float] | np.ndarray) -> "RobustZScore":
        arr = _validate_reference(reference, "robust_zscore")
        center = float(np.median(arr))
        q25 = float(np.quantile(arr, 0.25, method="linear"))
        q75 = float(np.quantile(arr, 0.75, method="linear"))
        iqr = float(q75 - q25)
        scale = float(iqr / IQR_TO_SIGMA)
        if not np.isfinite(center) or not np.isfinite(scale) or scale <= DEGENERATE_TOL or not np.isfinite(iqr):
            raise M23NormalizationError(f"Degenerate or invalid robust Z-score scaling: scale={scale}")
        return cls(center=center, scale=scale, q25=q25, q75=q75, iqr=iqr)

    def transform(self, scores: Sequence[float] | np.ndarray, label: str = "robust_zscore_query") -> np.ndarray:
        q = validate_query(scores, label)
        if len(q) == 0:
            return np.zeros(0, dtype=np.float64)
        out = (q - self.center) / self.scale
        if not bool(np.isfinite(out).all()):
            raise M23NormalizationError("Robust Z-score produced non-finite values")
        return out

    def to_state(self) -> dict[str, Any]:
        return {
            "kind": "robust_zscore",
            "center": float(self.center),
            "scale": float(self.scale),
            "q25": float(self.q25),
            "q75": float(self.q75),
            "iqr": float(self.iqr),
            "iqr_to_sigma": IQR_TO_SIGMA,
            "quantile_method": "numpy.quantile method=linear",
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "RobustZScore":
        if state.get("kind") != "robust_zscore":
            raise M23NormalizationError("Invalid robust Z-score state kind")
        return cls(
            center=float(state["center"]), scale=float(state["scale"]),
            q25=float(state["q25"]), q75=float(state["q75"]), iqr=float(state["iqr"]),
        )

    def fingerprint(self) -> str:
        return _sha_state(self.to_state())


@dataclass(frozen=True)
class IdentityRaw:
    reference_size: int
    reference_fingerprint: str

    @classmethod
    def fit(cls, reference: Sequence[float] | np.ndarray) -> "IdentityRaw":
        arr = _validate_reference(reference, "raw_c_reference")
        # Reference is required only to validate the C training reference; raw C is
        # not transformed or clipped. Store size/fingerprint of training reference raw.
        return cls(
            reference_size=int(len(arr)),
            reference_fingerprint=_sha_state({"raw_reference": [float(v) for v in arr]}),
        )

    def transform(self, scores: Sequence[float] | np.ndarray, label: str = "raw_c_query") -> np.ndarray:
        q = validate_query(scores, label)
        if len(q) == 0:
            return np.zeros(0, dtype=np.float64)
        return q.copy()

    def to_state(self) -> dict[str, Any]:
        return {"kind": "identity_raw", "reference_size": int(self.reference_size), "reference_fingerprint": self.reference_fingerprint}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "IdentityRaw":
        if state.get("kind") != "identity_raw":
            raise M23NormalizationError("Invalid identity raw state kind")
        return cls(int(state["reference_size"]), str(state["reference_fingerprint"]))

    def fingerprint(self) -> str:
        return _sha_state(self.to_state())


@dataclass(frozen=True)
class MomentAffine:
    """Affine moment-matched transform with either raw or step-ECDF geometry."""

    geometry: str  # "raw" or "ecdf"
    mu_c: float
    sd_c: float
    mu_u: float
    sd_u: float
    step: StepECDF | None
    reference_size: int

    @classmethod
    def fit(cls, reference: Sequence[float] | np.ndarray, *, geometry: str) -> "MomentAffine":
        arr = _validate_reference(reference, "moment_affine")
        step = StepECDF.fit(arr)
        u_tr = step.transform(arr, "moment_affine_train")
        mu_c = float(np.mean(arr))
        sd_c = float(np.std(arr, ddof=0))
        mu_u = float(np.mean(u_tr))
        sd_u = float(np.std(u_tr, ddof=0))
        if not all(np.isfinite(v) for v in (mu_c, sd_c, mu_u, sd_u)):
            raise M23NormalizationError("Non-finite moments in variance matching")
        if sd_c <= DEGENERATE_TOL or sd_u <= DEGENERATE_TOL:
            raise M23NormalizationError(f"Degenerate variance matching scale: sd_c={sd_c}, sd_u={sd_u}")
        if geometry not in ("raw", "ecdf"):
            raise M23NormalizationError(f"Unknown moment matching geometry: {geometry}")
        return cls(
            geometry=geometry, mu_c=mu_c, sd_c=sd_c, mu_u=mu_u, sd_u=sd_u,
            step=step if geometry == "ecdf" else None,
            reference_size=int(len(arr)),
        )

    def transform(self, scores: Sequence[float] | np.ndarray, label: str = "moment_affine_query") -> np.ndarray:
        q = validate_query(scores, label)
        if len(q) == 0:
            return np.zeros(0, dtype=np.float64)
        if self.geometry == "raw":
            out = self.mu_u + (q - self.mu_c) * (self.sd_u / self.sd_c)
        else:
            assert self.step is not None
            out = self.mu_c + (self.step.transform(q, label) - self.mu_u) * (self.sd_c / self.sd_u)
        if not bool(np.isfinite(out).all()):
            raise M23NormalizationError("Variance-matched transform produced non-finite values")
        return out

    def transform_training_reference(self, reference: Sequence[float] | np.ndarray, label: str = "moment_train") -> np.ndarray:
        # Used only for moment matching verification on training reference; same
        # exact pointwise query transform.
        return self.transform(reference, label)

    def to_state(self) -> dict[str, Any]:
        return {
            "kind": "moment_affine",
            "geometry": self.geometry,
            "mu_c": float(self.mu_c),
            "sd_c": float(self.sd_c),
            "mu_u": float(self.mu_u),
            "sd_u": float(self.sd_u),
            "step": self.step.to_state() if self.step is not None else None,
            "reference_size": int(self.reference_size),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "MomentAffine":
        if state.get("kind") != "moment_affine":
            raise M23NormalizationError("Invalid moment affine state kind")
        geometry = str(state["geometry"])
        step = StepECDF.from_state(state["step"]) if state.get("step") is not None else None
        return cls(
            geometry=geometry,
            mu_c=float(state["mu_c"]), sd_c=float(state["sd_c"]),
            mu_u=float(state["mu_u"]), sd_u=float(state["sd_u"]),
            step=step, reference_size=int(state["reference_size"]),
        )

    def fingerprint(self) -> str:
        return _sha_state(self.to_state())


def _transform_to_state(obj: Any) -> dict[str, Any]:
    return obj.to_state()


def _transform_from_state(state: Mapping[str, Any]) -> Any:
    kind = state.get("kind")
    mapping = {
        "step_ecdf": StepECDF,
        "continuous_ecdf": ContinuousECDF,
        "gaussian_quantile": GaussianQuantile,
        "standard_zscore": StandardZScore,
        "robust_zscore": RobustZScore,
        "identity_raw": IdentityRaw,
        "moment_affine": MomentAffine,
    }
    if kind not in mapping:
        raise M23NormalizationError(f"Unknown transform state kind: {kind}")
    return mapping[kind].from_state(state)


@dataclass(frozen=True)
class NormalizationState:
    """Fitted A/B/C contribution transforms for one configuration."""

    norm_id: str
    transforms: dict[str, Any]
    reference_sizes: dict[str, int]
    reference_fingerprints: dict[str, str]

    def transform_component(self, component: str, raw: Sequence[float] | np.ndarray) -> np.ndarray:
        if component not in self.transforms:
            raise M23NormalizationError(f"Component missing in normalization state: {component}")
        arr = validate_query(raw, f"{self.norm_id}:{component}")
        if len(arr) == 0:
            return np.zeros(0, dtype=np.float64)
        out = self.transforms[component].transform(arr, f"{self.norm_id}:{component}")
        if not bool(np.isfinite(out).all()):
            raise M23NormalizationError(f"Non-finite transformed component {component}:{self.norm_id}")
        return np.asarray(out, dtype=np.float64)

    def transform_components(self, raws: Mapping[str, Sequence[float] | np.ndarray]) -> dict[str, np.ndarray]:
        required = ("A", "B", "C")
        if any(k not in raws for k in required):
            raise M23NormalizationError("Raw components A, B, C required")
        lengths = {len(validate_query(raws[k], k)) for k in required}
        if len(lengths) != 1:
            raise M23NormalizationError("Component query length mismatch")
        return {k: self.transform_component(k, raws[k]) for k in required}

    def ensemble(self, raws: Mapping[str, Sequence[float] | np.ndarray]) -> np.ndarray:
        z = self.transform_components(raws)
        if len(z["A"]) == 0:
            return np.zeros(0, dtype=np.float64)
        out = (z["A"] + z["B"] + z["C"]) / 3.0
        if not bool(np.isfinite(out).all()):
            raise M23NormalizationError(f"Non-finite ensemble prediction for {self.norm_id}")
        return out

    def transform_with_ensemble(self, raws: Mapping[str, Sequence[float] | np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        z = self.transform_components(raws)
        if len(z["A"]) == 0:
            return z, np.zeros(0, dtype=np.float64)
        s = (z["A"] + z["B"] + z["C"]) / 3.0
        return z, s

    def informational_diagnostics(self, raws: Mapping[str, Sequence[float] | np.ndarray]) -> dict[str, Any]:
        """Descriptive clipping and tie diagnostics for a query (never used to fit)."""
        q = validate_query(raws.get("C", []), "diag_C") if "C" in raws else np.zeros(0)
        out: dict[str, Any] = {}
        for comp, tr in self.transforms.items():
            raw = validate_query(raws[comp], f"diag_{comp}")
            if len(raw) == 0:
                out[comp] = {"empty_query": True}
                continue
            z = self.transform_component(comp, raw)
            info: dict[str, Any] = {
                "query_n": int(len(raw)),
                "raw_unique_count": int(len(np.unique(raw))),
                "transformed_unique_count": int(len(np.unique(z))),
                "raw_tie_count": int(len(raw) - len(np.unique(raw))),
                "transformed_tie_count": int(len(z) - len(np.unique(z))),
                "transform_kind": type(tr).__name__,
            }
            if isinstance(tr, ContinuousECDF):
                u = tr.transform(raw)
                ref_min = float(tr.knots[0]); ref_max = float(tr.knots[-1])
                info.update({
                    "out_of_range_fraction": float(np.mean((raw < ref_min) | (raw > ref_max))),
                    "lower_tail_fraction": float(np.mean(raw < ref_min)),
                    "upper_tail_fraction": float(np.mean(raw > ref_max)),
                    "at_or_below_reference_min_fraction": float(np.mean(raw <= ref_min)),
                    "at_or_above_reference_max_fraction": float(np.mean(raw >= ref_max)),
                })
            if isinstance(tr, GaussianQuantile):
                u = tr.continuous.transform(raw)
                eps = tr.epsilon
                clipped = (u < eps) | (u > 1.0 - eps)
                info.update({
                    "epsilon": float(eps),
                    "clipping_fraction": float(np.mean(clipped)),
                    "clipping_count": int(clipped.sum()),
                    "below_epsilon_fraction": float(np.mean(u < eps)),
                    "above_one_minus_epsilon_fraction": float(np.mean(u > 1.0 - eps)),
                    "gaussian_unique_count": info["transformed_unique_count"],
                })
            out[comp] = info
        return out

    def to_state(self) -> dict[str, Any]:
        return {
            "kind": "normalization_state",
            "norm_id": self.norm_id,
            "transforms": {k: _transform_to_state(v) for k, v in sorted(self.transforms.items())},
            "reference_sizes": {k: int(v) for k, v in sorted(self.reference_sizes.items())},
            "reference_fingerprints": {k: str(v) for k, v in sorted(self.reference_fingerprints.items())},
            "training_only_fit": True,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "NormalizationState":
        if state.get("kind") != "normalization_state":
            raise M23NormalizationError("Invalid normalization state kind")
        transforms = {k: _transform_from_state(v) for k, v in state["transforms"].items()}
        return cls(
            norm_id=str(state["norm_id"]), transforms=transforms,
            reference_sizes={k: int(v) for k, v in state["reference_sizes"].items()},
            reference_fingerprints={k: str(v) for k, v in state["reference_fingerprints"].items()},
        )

    def fingerprint(self) -> str:
        return _sha_state(self.to_state())

    def metadata(self) -> dict[str, Any]:
        return {
            "norm_id": self.norm_id,
            "normalization_name": NORMALIZATION_NAMES.get(self.norm_id, self.norm_id),
            "state_fingerprint": self.fingerprint(),
            "reference_sizes": dict(self.reference_sizes),
            "reference_fingerprints": dict(self.reference_fingerprints),
            "transform_kinds": {k: type(v).__name__ for k, v in sorted(self.transforms.items())},
            "training_only_fit": True,
        }


def fit_normalization_state(
    norm_id: str,
    references: Mapping[str, Sequence[float] | np.ndarray],
    *,
    crossfit: bool = False,
) -> NormalizationState:
    """Fit both component transform states using only supplied reference arrays.

    references must contain A, B and C training-reference raw arrays. For N02/N03
    these arrays must be raw cross-fitted inner-validation scores. For N07/N08/N09
    the C reference is raw C training predictions; A/B are training-reference raw.
    """
    if norm_id not in NORMALIZATION_IDS:
        raise M23NormalizationError(f"Unknown normalization id: {norm_id}")
    if crossfit and norm_id not in ("N02", "N03"):
        raise M23NormalizationError("crossfit=True only valid for N02/N03")
    if not crossfit and norm_id in ("N02", "N03"):
        raise M23NormalizationError("N02/N03 require raw cross-fitted reference arrays")
    keys = ("A", "B", "C")
    refs = {k: _validate_reference(references[k], f"{norm_id}:{k}") for k in keys}
    ref_sizes = {k: int(len(refs[k])) for k in keys}
    ref_fps = {k: hashlib.sha256(np.ascontiguousarray(np.sort(refs[k]), dtype=np.float64).tobytes()).hexdigest() for k in keys}
    transforms: dict[str, Any] = {}
    if norm_id == "N00":
        transforms = {k: StepECDF.fit(refs[k]) for k in keys}
    elif norm_id == "N01":
        transforms = {k: ContinuousECDF.fit(refs[k]) for k in keys}
    elif norm_id == "N02":
        transforms = {k: StepECDF.fit(refs[k]) for k in keys}
    elif norm_id == "N03":
        transforms = {k: ContinuousECDF.fit(refs[k]) for k in keys}
    elif norm_id == "N04":
        transforms = {k: GaussianQuantile.fit(refs[k]) for k in keys}
    elif norm_id == "N05":
        transforms = {k: StandardZScore.fit(refs[k]) for k in keys}
    elif norm_id == "N06":
        transforms = {k: RobustZScore.fit(refs[k]) for k in keys}
    elif norm_id == "N07":
        transforms = {
            "A": StepECDF.fit(refs["A"]),
            "B": StepECDF.fit(refs["B"]),
            "C": IdentityRaw.fit(refs["C"]),
        }
    elif norm_id == "N08":
        transforms = {
            "A": StepECDF.fit(refs["A"]),
            "B": StepECDF.fit(refs["B"]),
            "C": MomentAffine.fit(refs["C"], geometry="raw"),
        }
    elif norm_id == "N09":
        transforms = {
            "A": StepECDF.fit(refs["A"]),
            "B": StepECDF.fit(refs["B"]),
            "C": MomentAffine.fit(refs["C"], geometry="ecdf"),
        }
    return NormalizationState(
        norm_id=norm_id, transforms=transforms,
        reference_sizes=ref_sizes, reference_fingerprints=ref_fps,
    )


def moment_matching_diagnostics(norm_id: str, state: NormalizationState, references: Mapping[str, Sequence[float] | np.ndarray]) -> dict[str, Any]:
    """Verify N08/N09 exact training-reference moment matching."""
    if norm_id not in ("N08", "N09"):
        return {}
    c_ref = _validate_reference(references["C"], f"{norm_id}:moments")
    c_tr = state.transforms["C"].transform(c_ref, "moment_matching_train")
    if norm_id == "N08":
        target_mean = float(np.mean(state.transform_component("C", c_ref)))
        # Compute expected target moments from C step-ECDF of training raw.
        u = StepECDF.fit(c_ref).transform(c_ref)
        target_mean = float(np.mean(u)); target_sd = float(np.std(u, ddof=0))
    else:
        # N09 maps ECDF geometry into raw training moments.
        target_mean = float(np.mean(c_ref)); target_sd = float(np.std(c_ref, ddof=0))
    actual_mean = float(np.mean(c_tr)); actual_sd = float(np.std(c_tr, ddof=0))
    return {
        "training_reference_mean_target": target_mean,
        "training_reference_mean_actual": actual_mean,
        "training_reference_population_sd_target": target_sd,
        "training_reference_population_sd_actual": actual_sd,
        "mean_abs_error": abs(actual_mean - target_mean),
        "sd_abs_error": abs(actual_sd - target_sd),
    }

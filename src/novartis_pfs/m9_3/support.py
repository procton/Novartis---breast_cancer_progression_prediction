"""Pure support functions for M9.3 complementary native survival research."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m9.support import (
    M9SupportError,
    assess_candidate_routes,
    fit_and_apply_ecdf,
    pair_complementarity_metrics,
    paired_fold_delta_summary,
    within_fold_spearman,
)
from novartis_pfs.m9_3.config import M93_CPU_CANDIDATE_IDS, M93_PANEL_IDS, M93_REFERENCE_IDS


class M93SupportError(ValueError):
    """Invalid M9.3 calculation or contract."""


def fixed_panel_predictions(
    panel_specs: Mapping[str, Mapping[str, Any]],
    component_predictions: Mapping[str, Sequence[float] | np.ndarray],
) -> dict[str, np.ndarray]:
    """Evaluate locked 26-row M9.3 panel via explicit fixed formulas without re-normalization."""

    keys_expected = {"K03", "T730", *M93_CPU_CANDIDATE_IDS}
    if set(component_predictions) != keys_expected:
        raise M93SupportError("M9.3 component prediction key set mismatch")
    arrays: dict[str, np.ndarray] = {}
    length: int | None = None
    for key, vals in component_predictions.items():
        arr = np.asarray(vals, dtype=float).reshape(-1)
        if arr.size == 0 or not bool(np.isfinite(arr).all()):
            raise M93SupportError(f"M9.3 component prediction invalid: {key}")
        if length is None:
            length = len(arr)
        elif len(arr) != length:
            raise M93SupportError("M9.3 component prediction lengths differ")
        arrays[str(key)] = arr
    for cid, spec in panel_specs.items():
        w = {str(k): float(v) for k, v in spec["component_weights"].items()}
        if set(w) != keys_expected:
            raise M93SupportError(f"M9.3 panel weights keys mismatch: {cid}")
        if any(v < 0.0 or v > 1.0 + 1e-15 for v in w.values()) or abs(sum(w.values()) - 1.0) > 1e-12:
            raise M93SupportError(f"M9.3 invalid panel weights: {cid}")
    if tuple(panel_specs) != M93_PANEL_IDS:
        raise M93SupportError("M9.3 panel specification order mismatch")
    k03 = arrays["K03"]
    t730 = arrays["T730"]
    out: dict[str, np.ndarray] = {
        "REF_K03": k03,
        "REF_M9_1_W10": 0.90 * k03 + 0.10 * t730,
    }
    for cid in M93_CPU_CANDIDATE_IDS:
        p = arrays[cid]
        out[cid] = p
        out[f"M9_3_A15_{cid}"] = 0.85 * k03 + 0.15 * p
        out[f"M9_3_B15_{cid}"] = 0.75 * k03 + 0.10 * t730 + 0.15 * p
    if tuple(out) != M93_PANEL_IDS and set(out) != set(M93_PANEL_IDS):
        raise M93SupportError("M9.3 panel output ID set mismatch")
    ordered = {cid: out[cid] for cid in M93_PANEL_IDS}
    for cid, arr in ordered.items():
        if len(arr) != (length or 0) or not bool(np.isfinite(arr).all()):
            raise M93SupportError(f"M9.3 panel prediction invalid: {cid}")
    return ordered


def validate_panel_weights(panel_specs: Mapping[str, Mapping[str, Any]]) -> None:
    expected_keys = {"K03", "T730", *M93_CPU_CANDIDATE_IDS}
    if tuple(panel_specs) != M93_PANEL_IDS:
        raise M93SupportError("M9.3 panel candidate IDs/order mismatch")
    for cid, spec in panel_specs.items():
        w = {str(k): float(v) for k, v in spec["component_weights"].items()}
        if set(w) != expected_keys or abs(sum(w.values()) - 1.0) > 1e-12:
            raise M93SupportError(f"M9.3 panel weight contract invalid: {cid}")
        if any(v < -1e-15 or v > 1.0 + 1e-15 for v in w.values()):
            raise M93SupportError(f"M9.3 panel weight out of range: {cid}")


def verify_reference_component_reconstruction(
    *,
    k03: Sequence[float] | np.ndarray,
    t730: Sequence[float] | np.ndarray,
    w10: Sequence[float] | np.ndarray,
) -> float:
    k = np.asarray(k03, dtype=float).reshape(-1)
    t = np.asarray(t730, dtype=float).reshape(-1)
    w = np.asarray(w10, dtype=float).reshape(-1)
    if not (len(k) == len(t) == len(w)) or len(k) == 0:
        raise M93SupportError("M9.3 reference component reconstruction length mismatch")
    expected = 0.90 * k + 0.10 * t
    diff = float(np.max(np.abs(expected - w)))
    if not math.isfinite(diff):
        raise M93SupportError("M9.3 reference component reconstruction non-finite")
    return diff


__all__ = [
    "M9SupportError",
    "M93SupportError",
    "assess_candidate_routes",
    "fit_and_apply_ecdf",
    "fixed_panel_predictions",
    "pair_complementarity_metrics",
    "paired_fold_delta_summary",
    "validate_panel_weights",
    "verify_reference_component_reconstruction",
    "within_fold_spearman",
]

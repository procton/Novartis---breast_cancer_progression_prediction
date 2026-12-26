"""Prospective registry-specialization routing assessment helpers for M15.

STUDYTYPE is routing metadata only and is never a predictor, preprocessing input,
stacking meta-feature or objective variable. No production routing path is
implemented here; these are pure routing evaluation helpers used for synthetic
feasibility verification and reporting only.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


class M15RoutingError(ValueError):
    """Invalid routing assessment input."""


def route_predictions_by_study_type(
    study_types: Sequence[Any],
    *,
    registry_predictions: Sequence[float] | np.ndarray,
    trial_reference_predictions: Sequence[float] | np.ndarray,
    registry_study_code: str = "2",
    trial_study_code: str = "1",
) -> np.ndarray:
    """Route registry patients to candidate predictions and trial patients unchanged.

    Pure metadata routing after prediction; no model sees STUDYTYPE. Unknown codes or
    length/shape issues fail loudly. Returns scalar risk per patient.
    """

    types = np.asarray([str(v).strip() for v in study_types], dtype=object).reshape(-1)
    reg = np.asarray(registry_predictions, dtype=float).reshape(-1)
    tri = np.asarray(trial_reference_predictions, dtype=float).reshape(-1)
    n = len(types)
    if not (len(reg) == len(tri) == n):
        raise M15RoutingError("Routing input lengths differ")
    if not bool(np.isfinite(reg).all()) or not bool(np.isfinite(tri).all()):
        raise M15RoutingError("Routing predictions must be finite")
    valid = np.isin(types, [str(registry_study_code), str(trial_study_code)])
    if not bool(valid.all()):
        raise M15RoutingError("Unsupported or missing STUDYTYPE for routing")
    out = np.where(types == str(trial_study_code), tri, reg).astype(float)
    if not bool(np.isfinite(out).all()):
        raise M15RoutingError("Routing produced non-finite predictions")
    return out


def routing_identity_check(
    study_types: Sequence[Any] | None = None,
    *,
    registry_predictions: Sequence[float] | np.ndarray | None = None,
    trial_reference_predictions: Sequence[float] | np.ndarray | None = None,
    seed: int = 1616,
    n_fixture: int = 24,
    feature_columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Synthetic/prospective routing identity verification (aggregate only)."""

    if study_types is None:
        rng = np.random.default_rng(int(seed))
        # Deterministic synthetic fixture with both study types; synthetic values only.
        types = np.array(["2" if i % 2 == 0 else "1" for i in range(int(n_fixture))], dtype=object)
        reference = rng.uniform(0.0, 1.0, size=int(n_fixture))
        candidate = np.clip(reference + rng.normal(0.0, 0.05, size=int(n_fixture)), 0.0, 1.0)
    else:
        types = np.asarray([str(v).strip() for v in study_types], dtype=object).reshape(-1)
        if registry_predictions is None or trial_reference_predictions is None:
            raise M15RoutingError("Provide both prediction arrays with study_types")
        reference = np.asarray(trial_reference_predictions, dtype=float).reshape(-1)
        candidate = np.asarray(registry_predictions, dtype=float).reshape(-1)
    routed = route_predictions_by_study_type(
        types,
        registry_predictions=candidate,
        trial_reference_predictions=reference,
    )
    reg_mask = types == "2"
    trial_mask = types == "1"
    # Row-order equivariance check using a deterministic reversal.
    rev = np.arange(len(types))[::-1]
    routed_rev = route_predictions_by_study_type(
        types[rev],
        registry_predictions=candidate[rev],
        trial_reference_predictions=reference[rev],
    )
    trial_identity_diff = (
        float(np.max(np.abs(routed[trial_mask] - reference[trial_mask]))) if trial_mask.any() else 0.0
    )
    registry_identity_diff = (
        float(np.max(np.abs(routed[reg_mask] - candidate[reg_mask]))) if reg_mask.any() else 0.0
    )
    row_order_diff = float(np.max(np.abs(routed[rev] - routed_rev))) if len(routed) else 0.0
    feature_names = list(feature_columns or [])
    studtype_not_feature = not any(str(c).strip().upper() == "STUDYTYPE" for c in feature_names)
    passed = bool(
        trial_mask.any()
        and reg_mask.any()
        and trial_identity_diff == 0.0
        and registry_identity_diff == 0.0
        and row_order_diff == 0.0
    )
    return {
        "schema_version": "m15-routing-identity-check-v1",
        "synthetic_fixture_only": True,
        "synthetic_fixture_row_count": int(len(types)),
        "trial_rows": int(trial_mask.sum()),
        "registry_rows": int(reg_mask.sum()),
        "both_study_types_present": bool(trial_mask.any() and reg_mask.any()),
        "trial_branch_exact_prediction_identity_vs_accepted_reference": bool(trial_identity_diff == 0.0),
        "trial_branch_max_abs_prediction_diff": trial_identity_diff,
        "registry_branch_equals_candidate_predictions": bool(registry_identity_diff == 0.0),
        "registry_branch_max_abs_prediction_diff": registry_identity_diff,
        "row_order_equivariance_max_abs_diff": row_order_diff,
        "studtype_absent_from_model_feature_columns": studtype_not_feature,
        "prediction_outputs_finite_scalar_per_patient": bool(np.isfinite(routed).all() and routed.ndim == 1),
        "passed": passed,
    }

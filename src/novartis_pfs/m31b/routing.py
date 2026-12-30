"""Synthetic study-membership routing verification only (never used for real outcome evaluation)."""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np


class M31BRoutingError(RuntimeError):
    """Invalid, missing, unknown or ambiguous documented study-type routing input."""


REGISTRY_STUDY_TYPE = "2"
TRIAL_STUDY_TYPE = "1"


def _normalize_study_type(value: Any) -> str:
    if value is None:
        raise M31BRoutingError("Missing STUDYTPE value")
    if isinstance(value, bool):
        raise M31BRoutingError("Boolean STUDYTPE value rejected")
    if isinstance(value, (int, np.integer)):
        if int(value) in (1, 2):
            return str(int(value))
        raise M31BRoutingError(f"Unknown STUDYTPE value: {value!r}")
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and float(value) in (1.0, 2.0):
            return str(int(value))
        raise M31BRoutingError(f"Invalid STUDYTPE value: {value!r}")
    text = str(value).strip()
    if text in ("1", "1.0"):
        return "1"
    if text in ("2", "2.0"):
        return "2"
    raise M31BRoutingError(f"Unknown/missing STUDYTPE value: {value!r}")


def route_study_specialized(
    *,
    study_types: Sequence[Any],
    registry_branch_predictions: Sequence[float],
    trial_branch_predictions: Sequence[float],
) -> np.ndarray:
    """Deterministic documented metadata routing for synthetic verification only.

    STUDYTPE=2 (registry) selects the registry-rich branch; STUDYTPE=1 (trial)
    selects the trial-portable branch. Inputs are not mutated. Any missing,
    unknown or malformed study value fails closed for the whole request.
    """
    st = list(study_types)
    reg = np.asarray(registry_branch_predictions, dtype=float).reshape(-1)
    tri = np.asarray(trial_branch_predictions, dtype=float).reshape(-1)
    if not (len(st) == len(reg) == len(tri)):
        raise M31BRoutingError("Routing input lengths differ")
    if len(st) == 0:
        raise M31BRoutingError("Empty routing request")
    if not bool(np.isfinite(reg).all()) or not bool(np.isfinite(tri).all()):
        raise M31BRoutingError("Non-finite branch prediction")
    normalized = [_normalize_study_type(v) for v in st]
    out = np.empty(len(st), dtype=float)
    for i, code in enumerate(normalized):
        if code == REGISTRY_STUDY_TYPE:
            out[i] = reg[i]
        elif code == TRIAL_STUDY_TYPE:
            out[i] = tri[i]
        else:  # pragma: no cover - _normalize fails closed
            raise M31BRoutingError(f"Unhandled STUDYTPE: {code}")
    if not bool(np.isfinite(out).all()):
        raise M31BRoutingError("Non-finite routed output")
    return out


def run_synthetic_routing_verification() -> dict[str, Any]:
    reg = np.array([0.11, 0.22, 0.33, 0.44], dtype=float)
    tri = np.array([0.91, 0.82, 0.73, 0.64], dtype=float)
    fixtures = [
        {"name": "mixed_int_registry_trial", "study_types": [2, 1, 2, 1], "expected_indices": [1, 3]},
        {"name": "mixed_string_trial_registry", "study_types": ["1", "2", "1", "2"], "expected_indices": [0, 2]},
        {"name": "all_registry", "study_types": [2, 2, 2, 2], "expected_indices": []},
        {"name": "all_trial", "study_types": [1, 1, 1, 1], "expected_indices": [0, 1, 2, 3]},
    ]
    results = []
    reg_before = reg.copy()
    tri_before = tri.copy()
    for fx in fixtures:
        out = route_study_specialized(study_types=fx["study_types"], registry_branch_predictions=reg, trial_branch_predictions=tri)
        expected = np.array([tri[i] if i in fx["expected_indices"] else reg[i] for i in range(4)], dtype=float)
        ok = bool(np.array_equal(out, expected))
        results.append({
            "fixture": fx["name"], "study_types": fx["study_types"],
            "routed_predictions": [float(v) for v in out], "expected_predictions": [float(v) for v in expected],
            "passed": ok,
        })
    # Invalid routing fail-closed.
    invalid_cases = [
        {"name": "missing_none", "study_types": [2, None, 1, 2]},
        {"name": "unknown_3", "study_types": [2, 3, 1, 2]},
        {"name": "empty_string", "study_types": [2, "", 1, 2]},
        {"name": "boolean", "study_types": [2, True, 1, 2]},
        {"name": "nan", "study_types": [2, float("nan"), 1, 2]},
        {"name": "length_mismatch", "study_types": [2, 1]},
    ]
    invalid_results = []
    for case in invalid_cases:
        rejected = False
        err = None
        try:
            route_study_specialized(study_types=case["study_types"], registry_branch_predictions=reg, trial_branch_predictions=tri)
        except M31BRoutingError as exc:
            rejected = True
            err = str(exc)
        invalid_results.append({"case": case["name"], "rejected": rejected, "error": err})
    no_mutation = bool(np.array_equal(reg, reg_before) and np.array_equal(tri, tri_before))
    # Verify no other patient's prediction depends on a patient's study type: changing one study type changes only that row.
    base_types = [2, 1, 2, 1]
    base_out = route_study_specialized(study_types=base_types, registry_branch_predictions=reg, trial_branch_predictions=tri)
    modified_types = [2, 2, 2, 1]
    modified_out = route_study_specialized(study_types=modified_types, registry_branch_predictions=reg, trial_branch_predictions=tri)
    locality_ok = bool(modified_out[1] == reg[1] and all(modified_out[i] == base_out[i] for i in (0, 2, 3)))
    checks = {
        "synthetic_fixtures_pass": all(r["passed"] for r in results),
        "invalid_routing_fail_closed": all(r["rejected"] for r in invalid_results),
        "input_arrays_not_mutated": no_mutation,
        "routing_does_not_modify_other_patient_predictions": locality_ok,
        "no_real_patient_routing_score_computed": True,
    }
    return {
        "schema_version": "m31b-study-routing-verification-v1",
        "aggregate_only_no_patient_identifiers": True,
        "scope_statement": "Synthetic routing verification only. R1/R2/T1/T2 are evaluated independently on all 15 real registry folds; genuine local STUDYTPE=2 would always select R and cannot measure routing benefit. No routed score is computed on real patients or reported.",
        "contract": {
            "registry_study_type": "STUDYPE=2 -> registry-rich branch",
            "trial_study_type": "STUDYPE=1 -> trial-portable branch",
            "fail_closed": "missing/invalid/unknown/boolean/NaN -> fail closed for whole request",
            "feature_exclusion": "STUDYPE absent from every model/preprocessor/normalizer/feature matrix",
            "scope": "no production routing implemented and no hidden-test inference",
        },
        "fixtures": results,
        "invalid_cases": invalid_results,
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "status": "PASS" if all(checks.values()) else "FAIL",
    }

"""Official domain-stratified C-index, independent pairwise oracle, and diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from lifelines.utils import concordance_index

DEFAULT_TOLERANCE = 1e-12


class MetricError(ValueError):
    """Base error for metric and alignment contract failures."""


class MetricInputError(MetricError):
    """Invalid scoring inputs (shape, finiteness, event coding, identifiers)."""


class NoComparablePairsError(MetricError):
    """No admissible comparable pairs exist for the requested stratum."""


class DomainStratificationError(MetricError):
    """Official combined score cannot be evaluated for missing/invalid strata."""


class MetricInternalError(MetricError):
    """Authoritative lifelines score and independent pairwise oracle disagree."""


@dataclass(frozen=True)
class PairwiseDiagnostics:
    comparable_pairs: int
    concordant_pairs: int
    tied_pairs: int
    discordant_pairs: int
    c_index: float | None


@dataclass(frozen=True)
class WithinStudyScore:
    c_index: float
    comparable_pairs: int
    concordant_pairs: int
    tied_pairs: int
    discordant_pairs: int
    n: int
    events: int
    censored: int


@dataclass(frozen=True)
class DomainStratifiedScore:
    combined_score: float
    trial: WithinStudyScore
    registry: WithinStudyScore

    @property
    def trial_c_index(self) -> float:
        return self.trial.c_index

    @property
    def registry_c_index(self) -> float:
        return self.registry.c_index


def fold_registry_concordance(
    event_times: Sequence[Any],
    predictions: Sequence[Any],
    event_observed: Sequence[Any],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> WithinStudyScore:
    """Explicit fold-level registry C-index evaluation interface."""

    return registry_concordance_index(
        event_times,
        predictions,
        event_observed,
        require_landmark=True,
        tolerance=tolerance,
    )


def _to_float_array(
    values: Sequence[Any],
    name: str,
    *,
    allow_bool: bool = False,
) -> np.ndarray:
    """Convert one-dimensional numeric input while rejecting bool/complex leakage.

    Boolean values are rejected unless explicitly allowed for 0/1 event indicators.
    Complex values are always rejected rather than silently dropping imaginary parts.
    Original scalar types are inspected before numeric upcasting whenever observable.
    """

    if isinstance(values, (str, bytes)):
        raise MetricInputError(f"{name} must be a one-dimensional numeric sequence")
    if isinstance(values, np.ndarray):
        raw = values
        if raw.ndim != 1:
            raise MetricInputError(f"{name} must be one-dimensional")
        if np.issubdtype(raw.dtype, np.complexfloating) or raw.dtype.kind == "c":
            raise MetricInputError(f"{name} must not contain complex values")
        if raw.dtype == np.bool_ or raw.dtype.kind == "b":
            if not allow_bool:
                raise MetricInputError(f"{name} must not contain boolean values")
            arr = raw.astype(float)
        elif raw.dtype.kind == "O":
            arr = _convert_object_items(raw.tolist(), name, allow_bool=allow_bool)
        elif np.issubdtype(raw.dtype, np.number):
            arr = raw.astype(float, copy=False)
        else:
            arr = _convert_object_items(raw.tolist(), name, allow_bool=allow_bool)
        if not np.all(np.isfinite(arr)):
            raise MetricInputError(f"{name} contains NaN or non-finite values")
        return arr
    # Non-ndarray sequences (lists, tuples, pandas Series, etc.): materialize original
    # Python scalar objects before any numeric upcast can hide booleans/complex values.
    if hasattr(values, "tolist"):
        try:
            materialized = values.tolist()
        except Exception:
            materialized = list(values)
    else:
        materialized = list(values)
    if not isinstance(materialized, list):
        raise MetricInputError(f"{name} must be one-dimensional")
    arr = _convert_object_items(materialized, name, allow_bool=allow_bool)
    if not np.all(np.isfinite(arr)):
        raise MetricInputError(f"{name} contains NaN or non-finite values")
    return arr


def _convert_object_items(
    items: Sequence[Any],
    name: str,
    *,
    allow_bool: bool,
) -> np.ndarray:
    converted: list[float] = []
    for item in items:
        if isinstance(item, (list, tuple, dict, set, np.ndarray)):
            raise MetricInputError(f"{name} must be one-dimensional numeric values")
        if isinstance(item, (complex, np.complexfloating)):
            raise MetricInputError(f"{name} must not contain complex values")
        if isinstance(item, (bool, np.bool_)):
            if not allow_bool:
                raise MetricInputError(f"{name} must not contain boolean values")
            converted.append(float(item))
            continue
        try:
            numeric = float(item)
        except (TypeError, ValueError, OverflowError) as exc:
            raise MetricInputError(
                f"{name} must contain finite numeric values"
            ) from exc
        if isinstance(numeric, complex):
            raise MetricInputError(f"{name} must not contain complex values")
        converted.append(float(numeric))
    arr = np.asarray(converted, dtype=float)
    if arr.ndim != 1:
        raise MetricInputError(f"{name} must be one-dimensional")
    return arr


def _validate_core_inputs(
    event_times: Sequence[Any],
    predictions: Sequence[Any],
    event_observed: Sequence[Any],
    *,
    minimum_event_time: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = _to_float_array(event_times, "event_times", allow_bool=False)
    pred = _to_float_array(predictions, "predictions", allow_bool=False)
    observed = _to_float_array(event_observed, "event_observed", allow_bool=True)
    lengths = {len(times), len(pred), len(observed)}
    if len(lengths) != 1:
        raise MetricInputError(
            f"Input lengths differ: event_times={len(times)}, predictions={len(pred)}, "
            f"event_observed={len(observed)}"
        )
    if len(times) == 0:
        raise MetricInputError("Scoring inputs must be non-empty")
    if not np.all(times > minimum_event_time):
        raise MetricInputError(
            f"event_times must all be finite and > {minimum_event_time:g}"
        )
    if not np.all(np.isin(observed, [0.0, 1.0])):
        raise MetricInputError("event_observed must contain only valid 0/1 indicators")
    return times, pred, observed.astype(bool)


def _admissible_matrix(
    times: np.ndarray,
    observed: np.ndarray,
) -> np.ndarray:
    """Return ordered matrix where only admissible (earlier event, longer, other) pairs are True."""

    event_a = observed[:, None]
    event_b = observed[None, :]
    time_a = times[:, None]
    time_b = times[None, :]
    later_event = event_b & (time_b > time_a)
    longer_or_equal_censor = (~event_b) & (time_b >= time_a)
    return event_a & (later_event | longer_or_equal_censor)


def pairwise_diagnostics(
    event_times: Sequence[Any],
    predictions: Sequence[Any],
    event_observed: Sequence[Any],
    *,
    minimum_event_time: float = 0.0,
) -> PairwiseDiagnostics:
    """Independent O(n^2) Harrell pairwise reference implementation.

    Prediction convention: higher prediction means higher risk of earlier progression;
    therefore for an admissible pair (earlier event a, longer surviving observation b),
    concordance requires prediction_b < prediction_a (longer survival has lower risk).
    """

    times, pred, observed = _validate_core_inputs(
        event_times,
        predictions,
        event_observed,
        minimum_event_time=minimum_event_time,
    )
    admissible = _admissible_matrix(times, observed)
    pairs = int(admissible.sum())
    if pairs == 0:
        return PairwiseDiagnostics(0, 0, 0, 0, None)
    pred_a = pred[:, None]
    pred_b = pred[None, :]
    # Competition prediction is progression risk (higher = earlier progression).
    # For admissible pair (earlier event a, longer surviving b), concordance means
    # longer survival b has LOWER predicted risk: pred_b < pred_a.
    concordant = int((admissible & (pred_b < pred_a)).sum())
    tied = int((admissible & (pred_b == pred_a)).sum())
    discordant = pairs - concordant - tied
    c_index = (concordant + 0.5 * tied) / pairs
    return PairwiseDiagnostics(
        comparable_pairs=pairs,
        concordant_pairs=concordant,
        tied_pairs=tied,
        discordant_pairs=discordant,
        c_index=float(c_index),
    )


def comparable_pair_count(
    event_times: Sequence[Any],
    event_observed: Sequence[Any],
    *,
    minimum_event_time: float = 0.0,
) -> int:
    """Count admissible Harrell pairs without requiring predictions."""

    times = _to_float_array(event_times, "event_times")
    observed = _to_float_array(event_observed, "event_observed")
    if len(times) != len(observed):
        raise MetricInputError(
            f"Input lengths differ: event_times={len(times)}, event_observed={len(observed)}"
        )
    if len(times) == 0:
        raise MetricInputError("Scoring inputs must be non-empty")
    if not np.all(times > minimum_event_time):
        raise MetricInputError(
            f"event_times must all be finite and > {minimum_event_time:g}"
        )
    if not np.all(np.isin(observed, [0.0, 1.0])):
        raise MetricInputError("event_observed must contain only valid 0/1 indicators")
    return int(_admissible_matrix(times, observed.astype(bool)).sum())


def lifelines_concordance_index(
    event_times: Sequence[Any],
    predictions: Sequence[Any],
    event_observed: Sequence[Any],
    *,
    minimum_event_time: float = 0.0,
) -> float:
    """Authoritative lifelines Harrell C-index for risk predictions.

    Calls lifelines.utils.concordance_index(event_times, -prediction, event_observed), matching
    the competition requirement that higher prediction means earlier progression.
    """

    times, pred, observed = _validate_core_inputs(
        event_times,
        predictions,
        event_observed,
        minimum_event_time=minimum_event_time,
    )
    try:
        value = float(
            concordance_index(
                event_times=times,
                predicted_scores=-pred,
                event_observed=observed.astype(int),
            )
        )
    except ZeroDivisionError as exc:
        raise NoComparablePairsError(
            "No admissible comparable pairs in scoring stratum"
        ) from exc
    if not math.isfinite(value):
        raise MetricInternalError("lifelines returned a non-finite C-index")
    return value


def within_study_concordance(
    event_times: Sequence[Any],
    predictions: Sequence[Any],
    event_observed: Sequence[Any],
    *,
    minimum_event_time: float = 0.0,
    tolerance: float = DEFAULT_TOLERANCE,
    check_oracle: bool = True,
) -> WithinStudyScore:
    """Score one study stratum with lifelines and optionally cross-check the oracle."""

    times, pred, observed = _validate_core_inputs(
        event_times,
        predictions,
        event_observed,
        minimum_event_time=minimum_event_time,
    )
    diagnostics = pairwise_diagnostics(
        times,
        pred,
        observed,
        minimum_event_time=minimum_event_time,
    )
    if diagnostics.comparable_pairs == 0 or diagnostics.c_index is None:
        raise NoComparablePairsError(
            "No admissible comparable pairs in scoring stratum"
        )
    value = lifelines_concordance_index(
        times,
        pred,
        observed,
        minimum_event_time=minimum_event_time,
    )
    if check_oracle and abs(value - diagnostics.c_index) > tolerance:
        raise MetricInternalError(
            "lifelines C-index and independent pairwise oracle disagree beyond tolerance"
        )
    return WithinStudyScore(
        c_index=value,
        comparable_pairs=diagnostics.comparable_pairs,
        concordant_pairs=diagnostics.concordant_pairs,
        tied_pairs=diagnostics.tied_pairs,
        discordant_pairs=diagnostics.discordant_pairs,
        n=int(len(times)),
        events=int(observed.sum()),
        censored=int(len(times) - observed.sum()),
    )


def registry_concordance_index(
    event_times: Sequence[Any],
    predictions: Sequence[Any],
    event_observed: Sequence[Any],
    *,
    require_landmark: bool = True,
    tolerance: float = DEFAULT_TOLERANCE,
) -> WithinStudyScore:
    """Registry-only concordance score (never an official combined score)."""

    minimum = 99.0 if require_landmark else 0.0
    return within_study_concordance(
        event_times,
        predictions,
        event_observed,
        minimum_event_time=minimum,
        tolerance=tolerance,
    )


def domain_stratified_competition_score(
    study_types: Sequence[Any],
    event_times: Sequence[Any],
    predictions: Sequence[Any],
    event_observed: Sequence[Any],
    *,
    require_landmark: bool = True,
    tolerance: float = DEFAULT_TOLERANCE,
) -> DomainStratifiedScore:
    """Official equal-weight domain-stratified competition score.

    Requires both trial (1) and registry (2) strata to be present and have comparable
    pairs; otherwise raises DomainStratificationError explicitly. Never pools studies.
    """

    types_raw = np.asarray(study_types)
    if types_raw.ndim != 1:
        raise MetricInputError("study_types must be one-dimensional")
    if len(types_raw) == 0:
        raise MetricInputError("study_types must be non-empty")
    types = np.array([str(value).strip() for value in types_raw.tolist()])
    invalid_type_count = int((~np.isin(types, ["1", "2"])).sum())
    if invalid_type_count:
        raise DomainStratificationError(
            f"{invalid_type_count} observations have study type outside {{1, 2}}"
        )
    times, pred, observed = _validate_core_inputs(
        event_times,
        predictions,
        event_observed,
        minimum_event_time=99.0 if require_landmark else 0.0,
    )
    if len(types) != len(times):
        raise MetricInputError(
            f"Input lengths differ: study_types={len(types)}, event_times={len(times)}"
        )
    scores: dict[str, WithinStudyScore] = {}
    for code, label in (("1", "trial"), ("2", "registry")):
        mask = types == code
        if not bool(mask.any()):
            raise DomainStratificationError(
                f"Cannot compute official combined score: {label} study stratum is missing"
            )
        try:
            scores[label] = within_study_concordance(
                times[mask],
                pred[mask],
                observed[mask],
                minimum_event_time=99.0 if require_landmark else 0.0,
                tolerance=tolerance,
            )
        except NoComparablePairsError as exc:
            raise DomainStratificationError(
                f"Cannot compute official combined score: {label} study stratum has no comparable pairs"
            ) from exc
    trial = scores["trial"]
    registry = scores["registry"]
    combined = 0.5 * trial.c_index + 0.5 * registry.c_index
    return DomainStratifiedScore(
        combined_score=float(combined),
        trial=trial,
        registry=registry,
    )


def align_predictions_by_id(
    reference_ids: Sequence[str],
    prediction_ids: Sequence[str],
    predictions: Sequence[Any],
) -> np.ndarray:
    """Align predictions to reference ID order with exact uniqueness/completeness checks.

    Error messages report counts only; patient identifiers are never included.
    """

    ref = [str(value) for value in reference_ids]
    cand = [str(value) for value in prediction_ids]
    pred = _to_float_array(predictions, "predictions")
    if not (len(ref) == len(cand) == len(pred)):
        raise MetricInputError(
            f"Identifier/value lengths differ: reference={len(ref)}, "
            f"prediction_ids={len(cand)}, predictions={len(pred)}"
        )
    if len(ref) == 0:
        raise MetricInputError("Identifier alignment input must be non-empty")
    if any(value.strip() == "" for value in ref) or any(value.strip() == "" for value in cand):
        raise MetricInputError("Identifiers must be non-empty strings")
    ref_unique = len(set(ref)) == len(ref)
    cand_unique = len(set(cand)) == len(cand)
    if not ref_unique:
        raise MetricInputError(
            f"Reference identifiers contain {len(ref) - len(set(ref))} duplicates (IDs omitted)"
        )
    if not cand_unique:
        raise MetricInputError(
            f"Prediction identifiers contain {len(cand) - len(set(cand))} duplicates (IDs omitted)"
        )
    ref_set = set(ref)
    cand_set = set(cand)
    missing = len(ref_set - cand_set)
    extra = len(cand_set - ref_set)
    if missing or extra:
        raise MetricInputError(
            f"Identifier mismatch: {missing} reference IDs missing and {extra} unexpected IDs (IDs omitted)"
        )
    value_by_id = {identifier: float(value) for identifier, value in zip(cand, pred)}
    aligned = np.array([value_by_id[identifier] for identifier in ref], dtype=float)
    return aligned

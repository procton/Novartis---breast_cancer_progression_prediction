"""Deterministic and randomized metric-oracle verification evidence (synthetic data only)."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np

from .metric import (
    DEFAULT_TOLERANCE,
    DomainStratificationError,
    MetricInputError,
    NoComparablePairsError,
    align_predictions_by_id,
    comparable_pair_count,
    domain_stratified_competition_score,
    lifelines_concordance_index,
    pairwise_diagnostics,
    registry_concordance_index,
    within_study_concordance,
)


def _case(
    name: str,
    category: str,
    check: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    try:
        details = check()
        return {
            "name": name,
            "category": category,
            "passed": bool(details.pop("_passed", True)),
            "details": details,
        }
    except Exception as exc:  # verification records failures rather than hiding them
        return {
            "name": name,
            "category": category,
            "passed": False,
            "details": {"error_type": type(exc).__name__, "error": str(exc)},
        }


def _expect_error(fn: Callable[[], Any], error_type: type[Exception]) -> dict[str, Any]:
    try:
        result = fn()
    except error_type as exc:
        return {"raised": error_type.__name__, "message": str(exc)}
    raise AssertionError(f"Expected {error_type.__name__}, got result {result!r}")


def _approx_equal(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance


def deterministic_metric_cases(tolerance: float = DEFAULT_TOLERANCE) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def event_event_concordant() -> dict[str, Any]:
        score = within_study_concordance([10, 20], [2.0, 1.0], [1, 1])
        passes = (
            score.c_index == 1.0
            and score.comparable_pairs == 1
            and score.concordant_pairs == 1
            and score.discordant_pairs == 0
        )
        return {
            "_passed": passes,
            "c_index": score.c_index,
            "comparable_pairs": score.comparable_pairs,
            "expected": "Two observed events at different times: higher risk on earlier event -> 1.0",
        }

    cases.append(_case("two_events_different_times_concordant", "core_pairs", event_event_concordant))

    def event_event_discordant() -> dict[str, Any]:
        score = within_study_concordance([10, 20], [1.0, 2.0], [1, 1])
        passes = score.c_index == 0.0 and score.comparable_pairs == 1
        return {
            "_passed": passes,
            "c_index": score.c_index,
            "comparable_pairs": score.comparable_pairs,
            "expected": "Two observed events at different times: higher risk on later event -> 0.0",
        }

    cases.append(_case("two_events_different_times_discordant", "core_pairs", event_event_discordant))

    def earlier_event_later_censor() -> dict[str, Any]:
        score = within_study_concordance([10, 20], [2.0, 1.0], [1, 0])
        tie = within_study_concordance([10, 20], [1.0, 1.0], [1, 0])
        passes = (
            score.c_index == 1.0
            and score.comparable_pairs == 1
            and tie.c_index == 0.5
            and tie.tied_pairs == 1
        )
        return {
            "_passed": passes,
            "c_index": score.c_index,
            "tie_c_index": tie.c_index,
            "comparable_pairs": score.comparable_pairs,
            "expected": "Earlier event + later censor comparable; higher risk on event -> 1.0; tied risk -> 0.5",
        }

    cases.append(_case("earlier_event_later_censor", "censoring", earlier_event_later_censor))

    def earlier_censor_later_event() -> dict[str, Any]:
        # Pairwise diagnostics return zero pairs for this case; score raises explicitly.
        diagnostics = pairwise_diagnostics([10, 20], [2.0, 1.0], [0, 1])
        if diagnostics.comparable_pairs != 0 or diagnostics.c_index is not None:
            raise AssertionError("Earlier censor/later event should have no comparable pairs")
        score_error = _expect_error(
            lambda: within_study_concordance([10, 20], [2.0, 1.0], [0, 1]),
            NoComparablePairsError,
        )
        ll_error = _expect_error(
            lambda: lifelines_concordance_index([10, 20], [2.0, 1.0], [0, 1]),
            NoComparablePairsError,
        )
        return {
            "_passed": True,
            "comparable_pairs": diagnostics.comparable_pairs,
            "explicit_error": score_error["raised"],
            "lifelines_error_translated": ll_error["raised"],
            "expected": "Earlier censor and later event are not comparable; fail explicitly",
        }

    cases.append(_case("earlier_censor_later_event", "censoring", earlier_censor_later_event))

    def equal_time_event_censor() -> dict[str, Any]:
        concordant = within_study_concordance([10, 10], [2.0, 1.0], [1, 0])
        discordant = within_study_concordance([10, 10], [1.0, 2.0], [1, 0])
        tied = within_study_concordance([10, 10], [5.0, 5.0], [1, 0])
        passes = (
            concordant.c_index == 1.0
            and discordant.c_index == 0.0
            and tied.c_index == 0.5
            and concordant.comparable_pairs == 1
            and tied.tied_pairs == 1
        )
        return {
            "_passed": passes,
            "concordant_c_index": concordant.c_index,
            "discordant_c_index": discordant.c_index,
            "tied_c_index": tied.c_index,
            "comparable_pairs": concordant.comparable_pairs,
            "expected": "Equal-time observed event/censor is comparable; censor treated as longer survivor",
        }

    cases.append(_case("equal_time_event_and_censor", "ties", equal_time_event_censor))

    def equal_time_events() -> dict[str, Any]:
        diagnostics = pairwise_diagnostics([10, 10], [2.0, 1.0], [1, 1])
        if diagnostics.comparable_pairs != 0:
            raise AssertionError("Equal-time events should not be comparable")
        error = _expect_error(
            lambda: within_study_concordance([10, 10], [2.0, 1.0], [1, 1]),
            NoComparablePairsError,
        )
        return {
            "_passed": True,
            "comparable_pairs": diagnostics.comparable_pairs,
            "explicit_error": error["raised"],
            "expected": "Equal-time observed events excluded from comparable pairs; explicit failure",
        }

    cases.append(_case("equal_time_events_excluded", "ties", equal_time_events))

    def two_censored() -> dict[str, Any]:
        diagnostics = pairwise_diagnostics([10, 20], [2.0, 1.0], [0, 0])
        if diagnostics.comparable_pairs != 0:
            raise AssertionError("Two censored observations should have no comparable pairs")
        error = _expect_error(
            lambda: within_study_concordance([10, 20], [2.0, 1.0], [0, 0]),
            NoComparablePairsError,
        )
        return {
            "_passed": True,
            "comparable_pairs": diagnostics.comparable_pairs,
            "explicit_error": error["raised"],
            "expected": "Two censored observations have no comparable pairs",
        }

    cases.append(_case("two_censored_observations", "censoring", two_censored))

    def tied_predictions() -> dict[str, Any]:
        score = within_study_concordance([10, 20, 30], [5.0, 5.0, 5.0], [1, 1, 1])
        passes = score.c_index == 0.5 and score.comparable_pairs == 3 and score.tied_pairs == 3
        return {
            "_passed": passes,
            "c_index": score.c_index,
            "comparable_pairs": score.comparable_pairs,
            "tied_pairs": score.tied_pairs,
            "expected": "All tied predictions -> 0.5 when comparable pairs exist",
        }

    cases.append(_case("tied_predictions", "ties", tied_predictions))

    def perfect_and_reversed() -> dict[str, Any]:
        perfect = within_study_concordance([100, 110, 120], [3.0, 2.0, 1.0], [1, 1, 1])
        reversed_score = within_study_concordance([100, 110, 120], [1.0, 2.0, 3.0], [1, 1, 1])
        passes = perfect.c_index == 1.0 and reversed_score.c_index == 0.0
        return {
            "_passed": passes,
            "perfect_c_index": perfect.c_index,
            "reversed_c_index": reversed_score.c_index,
            "expected": "Higher risk on earlier events -> 1.0; reversed ranking -> 0.0",
        }

    cases.append(_case("perfect_and_reversed_ranking", "ranking", perfect_and_reversed))

    def constant_prediction() -> dict[str, Any]:
        score = within_study_concordance([10, 20, 30], [7.0, 7.0, 7.0], [1, 0, 1])
        passes = score.c_index == 0.5 and score.comparable_pairs == 2
        return {
            "_passed": passes,
            "c_index": score.c_index,
            "comparable_pairs": score.comparable_pairs,
            "expected": "Constant prediction with comparable pairs -> 0.5",
        }

    cases.append(_case("constant_prediction", "ranking", constant_prediction))

    def prediction_direction() -> dict[str, Any]:
        times = [10, 20, 30, 40]
        events = [1, 0, 1, 0]
        risk = [0.1, 0.5, 0.9, 0.2]
        forward = within_study_concordance(times, risk, events)
        inverse = within_study_concordance(times, [-value for value in risk], events)
        passes = _approx_equal(forward.c_index + inverse.c_index, 1.0, tolerance)
        return {
            "_passed": passes,
            "c_index_risk": forward.c_index,
            "c_index_negated_risk": inverse.c_index,
            "sum": forward.c_index + inverse.c_index,
            "expected": "Negating risk flips C-index (no ties -> sum 1.0)",
        }

    cases.append(_case("prediction_direction_sign", "direction", prediction_direction))

    def missing_study_stratum() -> dict[str, Any]:
        error = _expect_error(
            lambda: domain_stratified_competition_score(
                ["2", "2"], [101, 102], [2.0, 1.0], [1, 1]
            ),
            DomainStratificationError,
        )
        registry = registry_concordance_index([101, 102], [2.0, 1.0], [1, 1])
        passes = registry.c_index == 1.0
        return {
            "_passed": passes,
            "official_error": error["raised"],
            "registry_only_c_index": registry.c_index,
            "expected": "Official combined score fails when trial stratum missing; registry-only remains available",
        }

    cases.append(_case("missing_study_stratum", "domain_stratification", missing_study_stratum))

    def no_comparable_pairs_in_stratum() -> dict[str, Any]:
        error = _expect_error(
            lambda: domain_stratified_competition_score(
                ["1", "1", "2", "2", "2"],
                [101, 102, 103, 104, 105],
                [1.0, 2.0, 3.0, 2.0, 1.0],
                [0, 0, 1, 1, 1],
            ),
            DomainStratificationError,
        )
        registry = registry_concordance_index(
            [103, 104, 105], [3.0, 2.0, 1.0], [1, 1, 1]
        )
        passes = registry.c_index == 1.0
        return {
            "_passed": passes,
            "official_error": error["raised"],
            "registry_only_c_index": registry.c_index,
            "expected": "Combined score fails explicitly when trial stratum has no comparable pairs",
        }

    cases.append(_case("stratum_without_comparable_pairs", "domain_stratification", no_comparable_pairs_in_stratum))

    def invalid_event_indicators() -> dict[str, Any]:
        observed = {}
        for label, events in (
            ("value_2", [0, 2]),
            ("negative", [0, -1]),
            ("nan", [0, float("nan")]),
            ("blank_string", ["0", ""]),
        ):
            observed[label] = _expect_error(
                lambda events=events: within_study_concordance(
                    [10, 20], [2.0, 1.0], events
                ),
                MetricInputError,
            )["raised"]
        return {
            "_passed": True,
            "errors": observed,
            "expected": "Invalid event indicators rejected explicitly",
        }

    cases.append(_case("invalid_event_indicators", "input_validation", invalid_event_indicators))

    def non_finite_inputs() -> dict[str, Any]:
        observed = {
            "nan_time": _expect_error(
                lambda: within_study_concordance([10, float("nan")], [2.0, 1.0], [1, 1]),
                MetricInputError,
            )["raised"],
            "inf_time": _expect_error(
                lambda: within_study_concordance([10, float("inf")], [2.0, 1.0], [1, 1]),
                MetricInputError,
            )["raised"],
            "nan_prediction": _expect_error(
                lambda: within_study_concordance([10, 20], [float("nan"), 1.0], [1, 1]),
                MetricInputError,
            )["raised"],
            "inf_prediction": _expect_error(
                lambda: within_study_concordance([10, 20], [float("inf"), 1.0], [1, 1]),
                MetricInputError,
            )["raised"],
            "boolean_prediction": _expect_error(
                lambda: within_study_concordance([10, 20], [True, False], [1, 1]),
                MetricInputError,
            )["raised"],
        }
        return {"_passed": True, "errors": observed, "expected": "Non-finite times/predictions and boolean predictions rejected"}

    cases.append(_case("non_finite_and_boolean_inputs", "input_validation", non_finite_inputs))

    def identifier_alignment() -> dict[str, Any]:
        aligned = align_predictions_by_id(
            ["id-alpha", "id-beta", "id-gamma"],
            ["id-gamma", "id-alpha", "id-beta"],
            [0.3, 0.1, 0.2],
        )
        if aligned.tolist() != [0.1, 0.2, 0.3]:
            raise AssertionError("Aligned predictions do not match reference ID order")
        duplicate_error = _expect_error(
            lambda: align_predictions_by_id(
                ["id-alpha", "id-beta"], ["id-alpha", "id-alpha"], [0.1, 0.2]
            ),
            MetricInputError,
        )
        mismatch_error = _expect_error(
            lambda: align_predictions_by_id(
                ["id-alpha", "id-beta"], ["id-alpha", "id-omega"], [0.1, 0.2]
            ),
            MetricInputError,
        )
        reference_duplicate_error = _expect_error(
            lambda: align_predictions_by_id(
                ["id-alpha", "id-alpha"], ["id-alpha", "id-beta"], [0.1, 0.2]
            ),
            MetricInputError,
        )
        messages = [
            duplicate_error["message"],
            mismatch_error["message"],
            reference_duplicate_error["message"],
        ]
        if any("id-alpha" in message or "id-omega" in message for message in messages):
            raise AssertionError("Identifier values leaked into error messages")
        return {
            "_passed": True,
            "aligned_values": aligned.tolist(),
            "duplicate_error": duplicate_error["raised"],
            "mismatch_error": mismatch_error["raised"],
            "reference_duplicate_error": reference_duplicate_error["raised"],
            "ids_omitted_from_errors": True,
            "expected": "IDs aligned by string key; duplicates/mismatches fail with count-only messages",
        }

    cases.append(_case("duplicate_and_mismatched_identifiers", "identifier_alignment", identifier_alignment))

    def row_order_invariance() -> dict[str, Any]:
        times = [100, 110, 120, 130, 140, 150]
        events = [1, 0, 1, 1, 0, 1]
        risk = [2.0, 1.0, 0.8, 1.5, 0.4, 0.2]
        base = within_study_concordance(times, risk, events)
        permutation = [4, 0, 5, 2, 1, 3]
        permuted = within_study_concordance(
            [times[i] for i in permutation],
            [risk[i] for i in permutation],
            [events[i] for i in permutation],
        )
        passes = (
            base.c_index == permuted.c_index
            and base.comparable_pairs == permuted.comparable_pairs
            and base.concordant_pairs == permuted.concordant_pairs
        )
        return {
            "_passed": passes,
            "base_c_index": base.c_index,
            "permuted_c_index": permuted.c_index,
            "comparable_pairs": base.comparable_pairs,
            "expected": "Row-order permutation preserves C-index and pair diagnostics",
        }

    cases.append(_case("patient_row_order_invariance", "invariance", row_order_invariance))

    def within_study_monotonic_invariance() -> dict[str, Any]:
        study = ["1", "1", "1", "1", "2", "2", "2", "2", "2"]
        times = [101, 105, 112, 120, 102, 108, 115, 124, 135]
        events = [1, 1, 0, 1, 1, 0, 1, 1, 0]
        risk = [2.2, 1.4, 0.7, 1.8, 1.9, 1.1, 0.9, 0.5, 0.2]
        base = domain_stratified_competition_score(study, times, risk, events)
        transformed = list(risk)
        for idx, code in enumerate(study):
            if code == "1":
                transformed[idx] = math.exp(risk[idx])
            else:
                transformed[idx] = risk[idx] ** 3 + 0.01
        shifted = domain_stratified_competition_score(study, times, transformed, events)
        passes = (
            _approx_equal(base.trial.c_index, shifted.trial.c_index, tolerance)
            and _approx_equal(base.registry.c_index, shifted.registry.c_index, tolerance)
            and _approx_equal(base.combined_score, shifted.combined_score, tolerance)
        )
        return {
            "_passed": passes,
            "base": {
                "trial": base.trial.c_index,
                "registry": base.registry.c_index,
                "combined": base.combined_score,
            },
            "transformed": {
                "trial": shifted.trial.c_index,
                "registry": shifted.registry.c_index,
                "combined": shifted.combined_score,
            },
            "expected": "Strictly increasing transformations within each study preserve C-indices and combined score",
        }

    cases.append(_case("within_study_monotonic_transformation_invariance", "invariance", within_study_monotonic_invariance))

    def equal_domain_weighting() -> dict[str, Any]:
        trial_times = [101, 102]
        trial_risk = [2.0, 1.0]
        trial_events = [1, 1]
        registry_n = 20
        registry_times = [float(120 + idx * 5) for idx in range(registry_n)]
        registry_risk = [float(idx + 1) for idx in range(registry_n)]
        registry_events = [1] * registry_n
        result = domain_stratified_competition_score(
            ["1"] * 2 + ["2"] * registry_n,
            trial_times + registry_times,
            trial_risk + registry_risk,
            trial_events + registry_events,
        )
        passes = (
            result.trial_c_index == 1.0
            and result.registry_c_index == 0.0
            and _approx_equal(result.combined_score, 0.5, tolerance)
        )
        return {
            "_passed": passes,
            "n_trial": len(trial_times),
            "n_registry": registry_n,
            "trial_c_index": result.trial_c_index,
            "registry_c_index": result.registry_c_index,
            "combined_score": result.combined_score,
            "expected": "Equal 50/50 domain weighting independent of unequal population sizes",
        }

    cases.append(_case("equal_50_50_domain_weighting", "domain_stratification", equal_domain_weighting))

    def comparable_pair_diagnostics_known() -> dict[str, Any]:
        diagnostics = pairwise_diagnostics(
            [100, 110, 120], [0.9, 0.1, 0.5], [1, 1, 0]
        )
        expected = {
            "comparable_pairs": 3,
            "concordant_pairs": 2,
            "tied_pairs": 0,
            "discordant_pairs": 1,
            "c_index": 2.0 / 3.0,
        }
        passes = (
            diagnostics.comparable_pairs == expected["comparable_pairs"]
            and diagnostics.concordant_pairs == expected["concordant_pairs"]
            and diagnostics.tied_pairs == expected["tied_pairs"]
            and diagnostics.discordant_pairs == expected["discordant_pairs"]
            and diagnostics.c_index is not None
            and _approx_equal(diagnostics.c_index, expected["c_index"], tolerance)
        )
        return {
            "_passed": passes,
            "observed": {
                "comparable_pairs": diagnostics.comparable_pairs,
                "concordant_pairs": diagnostics.concordant_pairs,
                "tied_pairs": diagnostics.tied_pairs,
                "discordant_pairs": diagnostics.discordant_pairs,
                "c_index": diagnostics.c_index,
            },
            "expected": expected,
        }

    cases.append(_case("comparable_pair_diagnostics_known_example", "pair_diagnostics", comparable_pair_diagnostics_known))

    def landmar_time_contract() -> dict[str, Any]:
        error = _expect_error(
            lambda: domain_stratified_competition_score(
                ["1", "1", "2", "2"],
                [99, 101, 100, 102],
                [1.0, 0.5, 2.0, 1.0],
                [1, 1, 1, 1],
            ),
            MetricInputError,
        )
        return {
            "_passed": True,
            "error": error["raised"],
            "expected": "Official competition scorer rejects event times <=99 (requires landmark >99)",
        }

    cases.append(_case("official_landmark_time_requirement", "input_validation", landmar_time_contract))

    return cases


def randomized_differential_tests(
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    n_within_study: int = 200,
    n_domain: int = 80,
    within_study_seed_base: int = 4000,
    domain_seed_base: int = 5000,
) -> dict[str, Any]:
    within_max_diff = 0.0
    within_evaluated = 0
    within_no_pairs = 0
    within_failures = 0
    for trial in range(n_within_study):
        rng = np.random.default_rng(within_study_seed_base + trial)
        n = int(rng.integers(5, 61))
        time_pool = rng.integers(100, 112, size=n).astype(float)
        if bool(rng.integers(0, 1)):
            time_pool = time_pool + 0.5
        events = rng.integers(0, 2, size=n)
        if int(events.sum()) == 0:
            events[int(rng.integers(0, n))] = 1
        predictions = np.round(rng.normal(size=n), 1)
        diagnostics = pairwise_diagnostics(time_pool, predictions, events)
        if diagnostics.comparable_pairs == 0 or diagnostics.c_index is None:
            within_no_pairs += 1
            try:
                lifelines_concordance_index(time_pool, predictions, events)
            except NoComparablePairsError:
                continue
            within_failures += 1
            continue
        value = lifelines_concordance_index(time_pool, predictions, events)
        diff = abs(value - diagnostics.c_index)
        within_max_diff = max(within_max_diff, diff)
        within_evaluated += 1
        if diff > tolerance:
            within_failures += 1

    domain_max_diff = 0.0
    domain_evaluated = 0
    domain_no_pairs = 0
    domain_failures = 0
    for trial in range(n_domain):
        rng = np.random.default_rng(domain_seed_base + trial)
        n_trial = int(rng.integers(0, 16))
        n_registry = int(rng.integers(8, 41))
        n = n_trial + n_registry
        study = ["1"] * n_trial + ["2"] * n_registry
        times = rng.integers(100, 130, size=n).astype(float)
        events = rng.integers(0, 2, size=n)
        if int(events.sum()) == 0:
            events[int(rng.integers(0, n))] = 1
        predictions = np.round(rng.normal(size=n) * 2.0, 1)
        try:
            official = domain_stratified_competition_score(
                study, times, predictions, events
            )
        except DomainStratificationError:
            domain_no_pairs += 1
            continue
        trial_mask = np.array(study) == "1"
        registry_mask = np.array(study) == "2"
        trial_value = lifelines_concordance_index(
            times[trial_mask], predictions[trial_mask], events[trial_mask]
        )
        registry_value = lifelines_concordance_index(
            times[registry_mask], predictions[registry_mask], events[registry_mask]
        )
        manual = 0.5 * trial_value + 0.5 * registry_value
        diff = abs(manual - official.combined_score)
        domain_max_diff = max(domain_max_diff, diff)
        domain_evaluated += 1
        if diff > tolerance:
            domain_failures += 1

    return {
        "within_study_trials": n_within_study,
        "within_study_seed_range": [within_study_seed_base, within_study_seed_base + n_within_study - 1],
        "within_study_evaluated": within_evaluated,
        "within_study_no_comparable_pair_cases": within_no_pairs,
        "within_study_failures": within_failures,
        "within_study_max_abs_diff": within_max_diff,
        "within_study_passed": within_failures == 0,
        "domain_trials": n_domain,
        "domain_seed_range": [domain_seed_base, domain_seed_base + n_domain - 1],
        "domain_evaluated": domain_evaluated,
        "domain_missing_or_no_pair_cases": domain_no_pairs,
        "domain_failures": domain_failures,
        "domain_max_abs_diff": domain_max_diff,
        "domain_passed": domain_failures == 0,
    }


def build_metric_verification_report(
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    n_within_study: int = 200,
    n_domain: int = 80,
) -> dict[str, Any]:
    import lifelines
    import numpy
    import pandas
    import scipy

    cases = deterministic_metric_cases(tolerance=tolerance)
    randomized = randomized_differential_tests(
        tolerance=tolerance,
        n_within_study=n_within_study,
        n_domain=n_domain,
    )
    deterministic_passed = all(case["passed"] for case in cases)
    all_passed = deterministic_passed and randomized["within_study_passed"] and randomized["domain_passed"]
    return {
        "schema_version": "m3-metric-verification-v1",
        "status": "passed" if all_passed else "failed",
        "authoritative_reference": (
            "lifelines.utils.concordance_index(event_times=event_times, "
            "predicted_scores=-prediction, event_observed=event_observed)"
        ),
        "prediction_direction": "higher prediction means higher progression risk / earlier event",
        "floating_tolerance": tolerance,
        "dependencies": {
            "python": __import__("sys").version.split()[0],
            "lifelines": lifelines.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
        },
        "deterministic_case_count": len(cases),
        "deterministic_passed_count": sum(1 for case in cases if case["passed"]),
        "deterministic_all_passed": deterministic_passed,
        "deterministic_cases": cases,
        "randomized_differential": randomized,
        "oracle_scope_note": (
            "Independent O(n^2) pairwise oracle checked against lifelines on synthetic arrays only; "
            "official lifelines implementation remains authoritative for all reported metrics. "
            "No real patient identifiers or patient-level rows are included."
        ),
    }

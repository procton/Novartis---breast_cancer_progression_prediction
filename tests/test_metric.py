from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from lifelines.utils import concordance_index

from novartis_pfs.validation.aggregation import (
    AggregationError,
    paired_fold_deltas,
    summarize_repeated_cv,
)
from novartis_pfs.validation.metric import (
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


def test_official_metric_direction_and_reference_equality() -> None:
    times = [101.0, 102.0, 103.0, 104.0]
    events = [1, 0, 1, 1]
    risk = [3.0, 2.0, 1.5, 0.5]
    score = within_study_concordance(times, risk, events)
    reference = float(concordance_index(times, [-v for v in risk], events))
    assert score.c_index == reference
    assert score.events == 3
    assert score.censored == 1
    assert score.comparable_pairs > 0
    assert score.concordant_pairs + score.tied_pairs + score.discordant_pairs == score.comparable_pairs
    assert pytest.approx(score.c_index, abs=1e-12) == (
        score.concordant_pairs + 0.5 * score.tied_pairs
    ) / score.comparable_pairs


def test_prediction_sign_perfect_reversed_and_constant() -> None:
    times = [100, 110, 120]
    events = [1, 1, 1]
    assert within_study_concordance(times, [3.0, 2.0, 1.0], events).c_index == 1.0
    assert within_study_concordance(times, [1.0, 2.0, 3.0], events).c_index == 0.0
    constant = within_study_concordance(times, [7.0, 7.0, 7.0], events)
    assert constant.c_index == 0.5
    assert constant.tied_pairs == 3
    # Negating non-tied risk flips concordance.
    forward = within_study_concordance([100, 110, 120, 130], [0.9, 0.2, 0.7, 0.1], [1, 0, 1, 0])
    inverse = within_study_concordance([100, 110, 120, 130], [-0.9, -0.2, -0.7, -0.1], [1, 0, 1, 0])
    assert pytest.approx(forward.c_index + inverse.c_index, abs=1e-12) == 1.0


def test_censor_and_tie_conventions() -> None:
    # event vs later censor: comparable; higher risk on event -> concordant.
    score = within_study_concordance([10, 20], [2.0, 1.0], [1, 0])
    assert score.c_index == 1.0 and score.comparable_pairs == 1
    tied_risk = within_study_concordance([10, 20], [1.0, 1.0], [1, 0])
    assert tied_risk.c_index == 0.5 and tied_risk.tied_pairs == 1
    # censor earlier than event: no admissible pair.
    assert pairwise_diagnostics([10, 20], [2.0, 1.0], [0, 1]).comparable_pairs == 0
    with pytest.raises(NoComparablePairsError):
        within_study_concordance([10, 20], [2.0, 1.0], [0, 1])
    with pytest.raises(NoComparablePairsError):
        lifelines_concordance_index([10, 20], [2.0, 1.0], [0, 1])
    # equal-time event/censor comparable; censor considered longer survivor.
    same_time = within_study_concordance([10, 10], [2.0, 1.0], [1, 0])
    assert same_time.c_index == 1.0 and same_time.comparable_pairs == 1
    assert within_study_concordance([10, 10], [1.0, 2.0], [1, 0]).c_index == 0.0
    # equal-time events excluded.
    assert pairwise_diagnostics([10, 10], [2.0, 1.0], [1, 1]).comparable_pairs == 0
    with pytest.raises(NoComparablePairsError):
        within_study_concordance([10, 10], [2.0, 1.0], [1, 1])
    # two censored excluded.
    with pytest.raises(NoComparablePairsError):
        within_study_concordance([10, 20], [2.0, 1.0], [0, 0])
    # known pair diagnostics example.
    diag = pairwise_diagnostics([100, 110, 120], [0.9, 0.1, 0.5], [1, 1, 0])
    assert diag.comparable_pairs == 3
    assert diag.concordant_pairs == 2
    assert diag.tied_pairs == 0
    assert diag.discordant_pairs == 1
    assert pytest.approx(diag.c_index, abs=1e-12) == 2.0 / 3.0


def test_domain_stratified_scoring_and_equal_weighting() -> None:
    study = ["1", "1", "2", "2", "2"]
    times = [101, 102, 103, 104, 105]
    risk = [2.0, 1.0, 3.0, 2.0, 1.0]
    events = [1, 1, 1, 1, 1]
    result = domain_stratified_competition_score(study, times, risk, events)
    assert result.trial.c_index == 1.0
    assert result.registry.c_index == 1.0
    assert pytest.approx(result.combined_score, abs=1e-12) == 1.0
    assert pytest.approx(result.combined_score, abs=1e-12) == 0.5 * (
        result.trial_c_index + result.registry_c_index
    )
    # Unequal population sizes still yield equal 50/50 domain weight.
    trial_n, registry_n = 2, 20
    trial_times, trial_risk, trial_events = [101, 102], [2.0, 1.0], [1, 1]
    reg_times = [float(120 + i * 5) for i in range(registry_n)]
    reg_risk = [float(i + 1) for i in range(registry_n)]
    reg_events = [1] * registry_n
    mixed = domain_stratified_competition_score(
        ["1"] * trial_n + ["2"] * registry_n,
        trial_times + reg_times,
        trial_risk + reg_risk,
        trial_events + reg_events,
    )
    assert mixed.trial.c_index == 1.0
    assert mixed.registry.c_index == 0.0
    assert mixed.combined_score == 0.5
    assert mixed.trial.n != mixed.registry.n


def test_missing_stratum_and_no_comparable_pairs_fail_explicitly() -> None:
    with pytest.raises(DomainStratificationError):
        domain_stratified_competition_score(
            ["2", "2"], [101, 102], [2.0, 1.0], [1, 1]
        )
    with pytest.raises(DomainStratificationError):
        domain_stratified_competition_score(
            ["1", "1", "2", "2"], [101, 102, 103, 104], [2.0, 1.0, 2.0, 1.0], [0, 0, 1, 1]
        )
    # Registry-only scoring remains available and never claims official combined.
    registry = registry_concordance_index([101, 102], [2.0, 1.0], [1, 1])
    assert registry.c_index == 1.0
    assert registry.comparable_pairs == 1


def test_landmark_time_contract_and_input_validation() -> None:
    with pytest.raises(MetricInputError):
        domain_stratified_competition_score(
            ["1", "1", "2", "2"], [99, 101, 100, 102], [1.0, 0.5, 2.0, 1.0], [1, 1, 1, 1]
        )
    for events in ([0, 2], [0, -1], [0, float("nan")]):
        with pytest.raises(MetricInputError):
            within_study_concordance([10, 20], [2.0, 1.0], events)
    for times, risk in (
        ([10, float("nan")], [2.0, 1.0]),
        ([10, float("inf")], [2.0, 1.0]),
        ([10, 20], [float("nan"), 1.0]),
        ([10, 20], [float("inf"), 1.0]),
    ):
        with pytest.raises(MetricInputError):
            within_study_concordance(times, risk, [1, 1])
    with pytest.raises(MetricInputError):
        within_study_concordance([10, 20], [True, False], [1, 1])
    with pytest.raises(MetricInputError):
        within_study_concordance([10, 20], [2.0, 1.0], [1])
    with pytest.raises(MetricInputError):
        within_study_concordance([], [], [])


def test_id_alignment_exact_string_ids_and_id_free_errors() -> None:
    reference = ["0000000000000001", "000000000000000a", "00000000000000ff"]
    candidates = ["00000000000000ff", "0000000000000001", "000000000000000a"]
    aligned = align_predictions_by_id(reference, candidates, [0.3, 0.1, 0.2])
    assert aligned.tolist() == [0.1, 0.2, 0.3]
    bad_cases = [
        (reference, [reference[0], reference[0], reference[1]], [0.1, 0.2, 0.3]),
        (reference, [reference[0], reference[1], "ffffffffffffffff"], [0.1, 0.2, 0.3]),
        ([reference[0], reference[0]], [reference[0], reference[1]], [0.1, 0.2]),
        (reference, [reference[0], reference[1]], [0.1, 0.2, 0.3]),
    ]
    for ref, cand, pred in bad_cases:
        with pytest.raises(MetricInputError) as excinfo:
            align_predictions_by_id(ref, cand, pred)
        message = str(excinfo.value)
        for known_id in reference + candidates + ["ffffffffffffffff"]:
            assert known_id not in message


def test_row_order_and_within_study_monotonic_invariance() -> None:
    times = [101, 105, 112, 120, 102, 108, 115, 124, 135]
    events = [1, 1, 0, 1, 1, 0, 1, 1, 0]
    risk = [2.2, 1.4, 0.7, 1.8, 1.9, 1.1, 0.9, 0.5, 0.2]
    study = ["1", "1", "1", "1", "2", "2", "2", "2", "2"]
    base = domain_stratified_competition_score(study, times, risk, events)
    perm = [5, 0, 8, 2, 7, 1, 4, 6, 3]
    shuffled = domain_stratified_competition_score(
        [study[i] for i in perm],
        [times[i] for i in perm],
        [risk[i] for i in perm],
        [events[i] for i in perm],
    )
    assert base.combined_score == shuffled.combined_score
    assert base.trial.comparable_pairs == shuffled.trial.comparable_pairs
    assert base.registry.comparable_pairs == shuffled.registry.comparable_pairs
    transformed = list(risk)
    for idx, code in enumerate(study):
        transformed[idx] = np.exp(risk[idx]) if code == "1" else risk[idx] ** 3 + 0.01
    mono = domain_stratified_competition_score(study, times, transformed, events)
    assert pytest.approx(mono.trial.c_index, abs=1e-12) == base.trial.c_index
    assert pytest.approx(mono.registry.c_index, abs=1e-12) == base.registry.c_index
    assert pytest.approx(mono.combined_score, abs=1e-12) == base.combined_score


def test_randomized_differential_against_lifelines() -> None:
    max_diff = 0.0
    evaluated = 0
    for trial in range(50):
        rng = np.random.default_rng(9100 + trial)
        n = int(rng.integers(5, 45))
        times = rng.integers(100, 112, size=n).astype(float)
        if trial % 2:
            times += 0.5
        events = rng.integers(0, 2, size=n)
        if events.sum() == 0:
            events[0] = 1
        risk = np.round(rng.normal(size=n), 1)
        diag = pairwise_diagnostics(times, risk, events)
        if diag.comparable_pairs == 0:
            with pytest.raises(NoComparablePairsError):
                lifelines_concordance_index(times, risk, events)
            continue
        value = lifelines_concordance_index(times, risk, events)
        reference = float(concordance_index(times, -risk, events))
        assert value == reference
        diff = abs(value - diag.c_index)
        max_diff = max(max_diff, diff)
        evaluated += 1
        assert diff <= 1e-12
    assert evaluated >= 45
    assert max_diff <= 1e-12


def test_comparable_pair_count_matches_diagnostics() -> None:
    times = [101, 105, 112, 120, 130]
    events = [1, 0, 1, 1, 0]
    risk = [2.0, 1.0, 0.8, 1.5, 0.4]
    assert comparable_pair_count(times, events, minimum_event_time=99.0) == (
        pairwise_diagnostics(times, risk, events, minimum_event_time=99.0).comparable_pairs
    )


def test_repeated_cv_aggregation_and_paired_deltas() -> None:
    repeat_results = [
        {
            "repeat_index": 0,
            "repeat_seed": 2027,
            "folds": [
                {"outer_fold": 0, "c_index": 0.6, "comparable_pairs": 100, "n": 10, "events": 5, "censored": 5},
                {"outer_fold": 1, "c_index": 0.7, "comparable_pairs": 300, "n": 10, "events": 5, "censored": 5},
            ],
        },
        {
            "repeat_index": 1,
            "repeat_seed": 2028,
            "folds": [
                {"outer_fold": 0, "c_index": 0.8, "comparable_pairs": 100, "n": 10, "events": 5, "censored": 5},
                {"outer_fold": 1, "c_index": 0.9, "comparable_pairs": 300, "n": 10, "events": 5, "censored": 5},
            ],
        },
    ]
    summary = summarize_repeated_cv(repeat_results)
    assert summary["primary_mean_outer_fold_c_index"] == pytest.approx(0.75)
    assert summary["fold_count"] == 4
    assert summary["total_comparable_pairs"] == 800
    assert summary["pair_count_weighted_within_fold_c_index"] == pytest.approx(
        (100 * 0.6 + 300 * 0.7 + 100 * 0.8 + 300 * 0.9) / 800
    )
    assert summary["pooled_global_oof_c_index_computed"] is False
    assert [r["mean_outer_fold_c_index"] for r in summary["per_repeat"]] == [0.65, 0.85]

    champion = repeat_results
    candidate = [
        {
            **repeat,
            "folds": [
                {**fold, "c_index": min(1.0, fold["c_index"] + 0.05)}
                for fold in repeat["folds"]
            ],
        }
        for repeat in repeat_results
    ]
    deltas = paired_fold_deltas(candidate, champion)
    assert deltas["fold_count"] == 4
    assert deltas["mean_paired_fold_delta"] == pytest.approx(0.05)
    assert all(item["delta_candidate_minus_champion"] == pytest.approx(0.05) for item in deltas["per_fold"])
    with pytest.raises(AggregationError):
        paired_fold_deltas(candidate, champion[:1])


def test_aggregation_rejects_invalid_scores() -> None:
    with pytest.raises(AggregationError):
        summarize_repeated_cv([])
    invalid = [
        {
            "repeat_index": 0,
            "repeat_seed": 2027,
            "folds": [
                {"outer_fold": 0, "c_index": 0.5, "comparable_pairs": 0, "n": 4, "events": 2, "censored": 2}
            ],
        }
    ]
    with pytest.raises(AggregationError):
        summarize_repeated_cv(invalid)
    bad_n = [
        {
            "repeat_index": 0,
            "repeat_seed": 2027,
            "folds": [
                {"outer_fold": 0, "c_index": 0.5, "comparable_pairs": 2, "n": 4, "events": 1, "censored": 1}
            ],
        }
    ]
    with pytest.raises(AggregationError):
        summarize_repeated_cv(bad_n)


def test_f01_boolean_and_complex_predictions_rejected() -> None:
    times = [10.0, 20.0]
    events = [1, 1]
    invalid_predictions = [
        [0.1, True],
        [True, False],
        np.array([True, False]),
        np.array([0.1, True], dtype=object),
        np.array([0.1, np.bool_(True)], dtype=object),
        pd.Series([0.1, True], dtype=object),
        pd.Series([True, False]),
        [1 + 2j, 0.5],
        np.array([1 + 2j, 0.5]),
        np.array([1 + 2j, 0.5], dtype=object),
        pd.Series([1 + 2j, 0.5], dtype=object),
    ]
    for predictions in invalid_predictions:
        with pytest.raises(MetricInputError):
            within_study_concordance(times, predictions, events)
        with pytest.raises(MetricInputError):
            lifelines_concordance_index(times, predictions, events)
        with pytest.raises(MetricInputError):
            domain_stratified_competition_score(
                ["1", "2"], [101.0, 102.0], predictions, [1, 1]
            )
    # Complex-valued event times are also rejected rather than silently truncated.
    with pytest.raises(MetricInputError):
        within_study_concordance([10 + 1j, 20.0], [0.1, 0.2], [1, 1])
    # Error messages must not echo patient/values data.
    with pytest.raises(MetricInputError) as excinfo:
        within_study_concordance(times, [0.1, True], events)
    assert "True" not in str(excinfo.value)
    # Valid numeric/object-numeric inputs still match lifelines exactly.
    assert within_study_concordance(
        times, np.array([0.1, 0.2], dtype=object), events
    ).c_index == lifelines_concordance_index(times, [0.1, 0.2], events)

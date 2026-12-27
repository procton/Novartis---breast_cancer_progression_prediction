from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m19r.diagnostics import (
    M19RDiagnosticError,
    _category_summaries,
    admissible_pair_units,
    build_ecdf_summary,
    load_review_config,
)
from novartis_pfs.validation.metric import pairwise_diagnostics


def test_pair_units_match_authoritative_oracle_and_tie_conventions() -> None:
    times = np.array([100.0, 100.0, 100.0, 200.0, 250.0])
    events = np.array([1, 1, 0, 1, 0])
    predictions = np.array([0.9, 0.9, 0.4, 0.7, 0.2])
    admissible, units, later_event, equal_time = admissible_pair_units(times, events, predictions)
    oracle = pairwise_diagnostics(times, predictions, events)
    assert int(admissible.sum()) == oracle.comparable_pairs
    assert float(units.sum()) == oracle.concordant_pairs + 0.5 * oracle.tied_pairs
    assert int((admissible & equal_time).sum()) == 2  # two event anchors vs equal-day censor
    assert int((admissible & later_event).sum()) == 2  # event 1/2 -> event 4; event 4 has no later event
    assert int((admissible & ~later_event).sum()) == 5


def test_pair_categories_are_complete_and_prediction_direction_is_correct() -> None:
    times = np.array([100.0, 160.0, 300.0, 800.0])
    events = np.array([1, 0, 1, 0])
    groups = {"toy": np.array(["a", "a", "b", "b"])}
    good = _category_summaries(times, events, np.array([0.9, 0.1, 0.8, 0.2]), groups, [180, 365, 730])
    bad = _category_summaries(times, events, np.array([0.1, 0.9, 0.2, 0.8]), groups, [180, 365, 730])
    assert good["all"][0] == 4
    assert good["event_event"][0] == 1
    assert good["event_censor"][0] == 3
    assert good["all"][1] == 4.0
    assert bad["all"][1] == 0.0
    assert good["toy__same_group"][0] + good["toy__cross_group"][0] == good["all"][0]
    gap_total = sum(value[0] for key, value in good.items() if key.startswith("gap_"))
    assert gap_total == good["all"][0]


def test_ecdf_summary_quantifies_step_normalized_tie_creation() -> None:
    folds = {
        (2027, 0): {
            "ecdf_diagnostics": {
                "component": {
                    "training_n": 10,
                    "training_tie_excess_fraction": 0.0,
                    "validation_normalized_tie_excess_fraction": 0.5,
                    "validation_outside_training_range_fraction": 0.25,
                    "validation_normalized_mean": 0.4,
                    "validation_normalized_median": 0.45,
                    "training_reference_in_sample_c_index": 0.7,
                    "validation_component_c_index": 0.6,
                    "training_minus_validation_c_index": 0.1,
                    "validation_normalized_tie_excess": 2,
                    "validation_raw_tie_excess": 0,
                    "validation_outside_training_range_count": 1,
                    "validation_comparable_raw_prediction_tie_pairs": 0,
                    "validation_comparable_normalized_prediction_tie_pairs": 3,
                    "validation_comparable_tie_pairs_created_by_ecdf": 3,
                }
            }
        }
    }
    summary = build_ecdf_summary(folds)["components"]["component"]
    assert summary["validation_normalized_tie_excess_total"] == 2
    assert summary["validation_raw_tie_excess_total"] == 0
    assert summary["training_reference_sizes"] == {"min": 10, "max": 10}
    assert summary["validation_normalized_tie_excess_fraction"]["mean"] == 0.5


def test_review_config_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    payload = {
        "schema_version": "m19r-independent-review-v1",
        "authorized_population": "frozen_974_development_only",
        "execution_policy": {"cpu_only": True, "new_model_training": False},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_review_config(path)["authorized_population"] == "frozen_974_development_only"
    payload["execution_policy"]["new_model_training"] = True
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(M19RDiagnosticError, match="diagnostic-only"):
        load_review_config(path)
    payload["execution_policy"]["new_model_training"] = False
    payload["authorized_population"] = "all_1146"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(M19RDiagnosticError, match="development"):
        load_review_config(path)

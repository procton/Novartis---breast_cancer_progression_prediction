from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m20.config import EXPECTED_OBJECTIVE_WEIGHTS, load_m20_config
from novartis_pfs.m20.objective import (
    build_objective_pair_data,
    component_pair_counts,
    normalize_stage_classes,
    pair_weight_vector,
)
from novartis_pfs.m20.verification import run_synthetic_objective_verification


ROOT = Path(__file__).resolve().parents[1]


def test_stage_f_synthetic_verification_all_pass() -> None:
    result = run_synthetic_objective_verification(ROOT)
    assert result["all_checks_passed"] is True
    assert len(result["checks"]) >= 23
    for name, item in result["checks"].items():
        assert item["passed"] is True, name


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("8", "IV"),
        ("0", "below_IV"),
        ("3", "below_IV"),
        ("7", "below_IV"),
        ("", "missing"),
        (None, "missing"),
        ("nan", "missing"),
        ("9", "missing"),
        ("-1", "missing"),
    ],
)
def test_initial_stage_mapping_never_assigns_missing_to_below(raw: object, expected: str) -> None:
    assert normalize_stage_classes([raw])[0] == expected


def test_short_gap_boundary_and_stage_unclassified() -> None:
    # Event anchor at 100; event survivors at 465 (gap365) and 466 (gap366); censor at 300.
    event = np.asarray([1, 1, 1, 0])
    time = np.asarray([100.0, 465.0, 466.0, 300.0])
    stages = np.asarray(["IV", "IV", "below_IV", "missing"], dtype=object)
    p = build_objective_pair_data(event, time, stages)
    pairs = {(int(a), int(b)): (float(g), bool(short), bool(ee)) for a, b, g, short, ee in zip(p.a_idx, p.b_idx, p.time_gap, p.masks.short_observed, p.masks.short_event_event)}
    assert pairs[(0, 1)] == (365.0, True, True)
    assert pairs[(0, 2)] == (366.0, False, False)
    assert pairs[(0, 3)][0] == 200.0 and pairs[(0, 3)][1] is True
    # Pair (3,... ) cannot anchor because patient 3 is censored; missing stage pair is unclassified.
    assert int(p.masks.within_initial_stage_supported.sum()) == 1  # (0,1) both IV
    assert int(p.masks.initial_stage_unclassified.sum()) == 1  # only admissible pair (0,3), not (1,3)/(2,3)
    assert int(np.sum((p.stage_a == "missing") | (p.stage_b == "missing"))) == 1


def test_locked_weights_sum_one_and_conditional_normalization() -> None:
    cfg, _ = load_m20_config(ROOT / "configs/m20_pair_stratified_ranking.json")
    assert tuple(cfg["objective_panel"][0]["ranker_id"] for _ in [0]) == ("R0_UNIFORM",)
    for ranker_id, weights in EXPECTED_OBJECTIVE_WEIGHTS.items():
        assert abs(sum(weights.values()) - 1.0) <= 1e-12
        assert min(weights.values()) >= 0.0
    # R4 overlapping pair receives contributions from global+short+within but total pair weights still sum to one.
    event = np.asarray([1, 1, 0, 1, 0])
    time = np.asarray([100.0, 150.0, 200.0, 300.0, 400.0])
    stages = np.asarray(["IV", "IV", "IV", "below_IV", "below_IV"], dtype=object)
    p = build_objective_pair_data(event, time, stages)
    w_r4 = pair_weight_vector(p, EXPECTED_OBJECTIVE_WEIGHTS["R4_JOINT_OBSERVED"])
    assert np.all(w_r4 >= 0.0)
    assert w_r4.sum() == pytest.approx(1.0, abs=1e-12)
    counts = component_pair_counts(p)
    assert counts["global"] == len(p.a_idx)
    assert counts["short_observed"] <= counts["global"]
    assert counts["short_event_event"] <= counts["short_observed"]
    assert counts["within_initial_stage_supported"] <= counts["global"]
    overlap = p.masks.short_observed & p.masks.within_initial_stage_supported
    if overlap.any():
        idx = int(np.where(overlap)[0][0])
        expected = 0.50 / counts["global"] + 0.25 / counts["short_observed"] + 0.25 / counts["within_initial_stage_supported"]
        assert w_r4[idx] == pytest.approx(expected, abs=1e-12)


def test_empty_conditional_stratum_fails_closed() -> None:
    p = build_objective_pair_data(np.asarray([1, 0]), np.asarray([100.0, 200.0]), np.asarray(["missing", "missing"]))
    with pytest.raises(Exception):
        pair_weight_vector(p, EXPECTED_OBJECTIVE_WEIGHTS["R3_WITHIN_STAGE"])
    p2 = build_objective_pair_data(np.asarray([1, 0]), np.asarray([100.0, 500.0]), np.asarray(["IV", "IV"]))
    with pytest.raises(Exception):
        pair_weight_vector(p2, EXPECTED_OBJECTIVE_WEIGHTS["R1_SHORT_OBSERVED"])


def test_real_campaign_objective_verification_report() -> None:
    report = json.loads((ROOT / "reports/m20_objective_verification.json").read_text(encoding="utf-8"))
    assert report["all_checks_passed"] is True
    real = report["real_development_outer_fold_parity"]
    assert real["folds"] == 15
    assert real["all_passed"] is True
    assert real["max_r0_clean_raw_diff_vs_m7"] == 0.0
    assert real["max_r0_scenario_normalized_diff_vs_m12c_component_c"] == 0.0
    assert real["max_e0_clean_diff_vs_accepted_k03"] == 0.0
    assert real["max_e0_scenario_diff_vs_accepted_k03"] == 0.0

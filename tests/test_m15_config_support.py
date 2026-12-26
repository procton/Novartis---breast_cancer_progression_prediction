from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m14b.runner import protected_evidence_counts_from_runtime
from novartis_pfs.m15.config import (
    ALL_SCENARIOS,
    EXPECTED_DELIVERABLES,
    K03_COMPONENTS,
    LEARNED_CANDIDATES,
    PANEL_ORDER,
    ROBUST_STRESS_SCENARIOS,
    M15ConfigError,
    load_m15_config,
    validate_m15_config,
)
from novartis_pfs.m15.routing import M15RoutingError, route_predictions_by_study_type, routing_identity_check
from novartis_pfs.m15.stacking import build_profile_indicator

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m15_concordance_stacking.json"


def test_m15_config_locked_contract_and_sha() -> None:
    config, sha = load_m15_config(CONFIG_PATH)
    assert sha == "7fc371aca1854967b2d19f9d4d6f4cf38b7995ebb9829e546100dc61950e3b32"
    assert config["milestone"] == "M15"
    assert config["starting_checkpoint"] == "6d5304b984184a14af01198cbf8328833782c006"
    assert tuple(c["candidate_id"] for c in config["candidate_panel"]) == PANEL_ORDER
    assert PANEL_ORDER == (
        "REF_K03",
        "M15_GLOBAL_STACK",
        "M15_GLOBAL_ROBUST_STACK",
        "M15_CONDITIONAL_STACK",
        "M15_CONDITIONAL_ROBUST_STACK",
    )
    assert config["stacking"]["components"] == list(K03_COMPONENTS)
    assert config["stacking"]["temperature"] == 0.1
    assert config["stacking"]["l2_shrinkage_to_equal_weights"] == 0.1
    assert config["stacking"]["profile_between_l2_shrinkage"] == 0.1
    assert config["stacking"]["weight_bounds"] == [1.0 / 6.0, 0.5]
    assert config["stacking"]["robust_inner_validation_stresses"] == list(ROBUST_STRESS_SCENARIOS)
    assert config["resource_policy"]["initial_campaign_wall_budget_seconds"] == 3600
    assert config["resource_policy"]["process_tree_memory_target_gib"] == 2.0
    assert config["resource_policy"]["hard_process_tree_ceiling_gib"] == 10.0
    assert config["evaluation"]["bootstrap"]["n_resamples"] == 2000
    assert config["evaluation"]["bootstrap"]["seed"] == 3201
    assert len(config["scenarios"]["frozen_robustness"]) == 13
    assert len(config["scenarios"]["schedule"]) == 7
    assert len(config["scenarios"]["feature_block_dropout"]) == 6
    assert tuple(config["expected_deliverables"]) == EXPECTED_DELIVERABLES
    integ = config["integrity_requirements"]
    assert len(integ["preserved_tracked_files_sha256"]) >= 600
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert len(integ["m14b_reports_sha256"]) == 14
    assert len(integ["private_reference_artifacts_sha256"]) == 4
    assert integ["m14b_runner_pre_fix_sha256"] == "8fd05acebfb53834656d80ea01430f6f32e84fafc565497fabb4d2edeb697c0b"
    assert "src/novartis_pfs/m14b/runner.py" not in integ["preserved_tracked_files_sha256"]
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    canonical = json.dumps(json.loads(raw), indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert raw == canonical


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c["candidate_panel"][1].__setitem__("candidate_id", "BAD"),
        lambda c: c["candidate_panel"][2].__setitem__("robust", False),
        lambda c: c["stacking"].__setitem__("temperature", 0.2),
        lambda c: c["stacking"].__setitem__("l2_shrinkage_to_equal_weights", 0.2),
        lambda c: c["stacking"].__setitem__("profile_between_l2_shrinkage", 0.0),
        lambda c: c["stacking"].__setitem__("weight_bounds", [0.0, 1.0]),
        lambda c: c["stacking"].__setitem__("weight_sum", 2.0),
        lambda c: c["stacking"].__setitem__("cross_fitted_only_meta_training", False),
        lambda c: c["stacking"].__setitem__("no_insample_base_predictions_as_meta_training", False),
        lambda c: c["stacking"].__setitem__("ecog_unavailable_or_unsupported_uses_arithmetic_mean_profile_fallback", False),
        lambda c: c["evaluation"]["stage_c1_rules"]["clean_route"].__setitem__("clean_delta_vs_k03_min", 0.0005),
        lambda c: c["evaluation"]["stage_c1_rules"]["robustness_route"].__setitem__("worst_frozen_robustness_delta_vs_k03_min", 0.01),
        lambda c: c["evaluation"]["stage_c2_rules"]["route_a"].__setitem__("clean_delta_vs_k03_min", 0.001),
        lambda c: c["evaluation"]["bootstrap"].__setitem__("seed", 1),
        lambda c: c["evaluation"].__setitem__("disclose_accumulated_development_selection_uncertainty", False),
        lambda c: c["registry_specialization"].__setitem__("mode", "PRODUCTION_ROUTING"),
        lambda c: c["registry_specialization"].__setitem__("studytype_never_predictor_or_preprocessing_or_objective_input", False),
        lambda c: c["decision_contract"]["allowed_stop_conditions"].append("M15_EXTRA"),
        lambda c: c["expected_deliverables"].pop(),
        lambda c: c["scope_and_constraints"].__setitem__("cpu_only", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_production_routing_implementation", False),
        lambda c: c["scenarios"].__setitem__("outcomes_unchanged", False),
        lambda c: c["resource_policy"].__setitem__("initial_campaign_wall_budget_seconds", 7200),
    ],
)
def test_m15_config_rejects_tampering(mutator) -> None:
    config, _ = load_m15_config(CONFIG_PATH)
    tampered = copy.deepcopy(config)
    mutator(tampered)
    with pytest.raises(M15ConfigError):
        validate_m15_config(tampered)


def test_profile_indicator_conditional_and_fallback() -> None:
    global_ind = build_profile_indicator([0, 1, np.nan, 2], conditional=False)
    assert global_ind.shape == (4, 1)
    assert np.all(global_ind == 1.0)
    vals = [0.0, 1.0, 2.0, 4.0, np.nan, 5.0, -1.0, "bad"]
    ind = build_profile_indicator(vals, conditional=True)
    assert ind.shape == (8, 2)
    assert np.allclose(ind.sum(axis=1), 1.0)
    assert ind[0].tolist() == [1.0, 0.0]
    assert ind[1].tolist() == [0.0, 1.0]
    assert ind[2].tolist() == [0.0, 1.0]
    assert ind[3].tolist() == [0.0, 1.0]
    for idx in (4, 5, 6, 7):
        assert ind[idx].tolist() == [0.5, 0.5]
    assert build_profile_indicator([], conditional=True).shape == (0, 2)


def test_routing_helpers_and_identity_check() -> None:
    types = ["2", "1", "2", "1"]
    reg = [0.1, 0.9, 0.4, 0.7]
    tri = [0.8, 0.2, 0.6, 0.3]
    routed = route_predictions_by_study_type(types, registry_predictions=reg, trial_reference_predictions=tri)
    assert routed.tolist() == [0.1, 0.2, 0.4, 0.3]
    check = routing_identity_check(types, registry_predictions=reg, trial_reference_predictions=tri)
    assert check["passed"] is True
    assert check["trial_branch_max_abs_prediction_diff"] == 0.0
    assert check["registry_branch_max_abs_prediction_diff"] == 0.0
    assert check["row_order_equivariance_max_abs_diff"] == 0.0
    assert check["studtype_absent_from_model_feature_columns"] is True
    assert check["both_study_types_present"] is True
    synthetic = routing_identity_check(seed=99, n_fixture=20, feature_columns=["component_a", "component_b", "component_c"])
    assert synthetic["passed"] is True
    assert synthetic["trial_rows"] == 10 and synthetic["registry_rows"] == 10
    with pytest.raises(M15RoutingError):
        route_predictions_by_study_type(["1", "2", "3"], registry_predictions=[0.1, 0.2, 0.3], trial_reference_predictions=[0.3, 0.2, 0.1])
    with pytest.raises(M15RoutingError):
        route_predictions_by_study_type(["1", "2"], registry_predictions=[0.1], trial_reference_predictions=[0.2, 0.3])


def test_m14b_reporting_defect_fix_accessor_and_historical_counts() -> None:
    runtime = json.loads((REPO_ROOT / "reports/m14b_runtime_resources.json").read_text(encoding="utf-8"))
    counts = protected_evidence_counts_from_runtime(runtime)
    assert counts == {
        "protected_files_verified": 586,
        "raw_csvs_verified": 19,
        "m14a_reports_verified": 9,
        "private_reference_artifacts_verified": 4,
    }
    # Backwards-compatible flat mapping also supported.
    flat = {
        "protected_files_verified": 2,
        "raw_csvs_verified": 3,
        "m14a_reports_verified": 4,
        "private_reference_artifacts_verified": 5,
    }
    assert protected_evidence_counts_from_runtime(flat) == {
        "protected_files_verified": 2,
        "raw_csvs_verified": 3,
        "m14a_reports_verified": 4,
        "private_reference_artifacts_verified": 5,
    }
    assert protected_evidence_counts_from_runtime({}) == {
        "protected_files_verified": 0,
        "raw_csvs_verified": 0,
        "m14a_reports_verified": 0,
        "private_reference_artifacts_verified": 0,
    }
    md = (REPO_ROOT / "reports/M14B_external_supervised_survival_transfer.md").read_text(encoding="utf-8")
    assert "0 tracked files, 0 raw CSVs, 0 M14A reports and 0 private reference artifacts" in md

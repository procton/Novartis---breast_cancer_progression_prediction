from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m16_1.config import (
    ALLOWED_STOP_CONDITIONS,
    CHANNELS,
    EXPECTED_DELIVERABLES,
    INDEPENDENT_BASIS,
    INDEPENDENT_CANDIDATE,
    LEGACY_CONTROL_CANDIDATE,
    PANEL_ORDER,
    M16_1ConfigError,
    load_m16_1_config,
    validate_m16_1_config,
)
from novartis_pfs.m16_1.features import (
    build_candidate_preprocessor,
    build_feature_manifest,
    compute_eb_feature_frame,
    group_observations_by_patient,
)
from novartis_pfs.m16_1.qualification import verify_and_qualify_independent_representation
from novartis_pfs.m16_1.runner import assess_routes, compute_candidate_fold
from novartis_pfs.m16.eb import IndependentEBModel
from novartis_pfs.m16.verify import _synthetic_observations

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m16_1_independent_eb_survival.json"


def test_m16_1_config_locked_contract_and_sha() -> None:
    config, sha = load_m16_1_config(CONFIG_PATH)
    assert sha == "cc2e35f688b7d2b20031f8f7db6ce105d549d6d1e75c1c8d3443d7b098ac2fa7"
    assert config["milestone"] == "M16.1"
    assert config["starting_checkpoint"] == "ba7423e9ba8f3afbbeda2bc040775c139d54dd67"
    assert tuple(c["candidate_id"] for c in config["candidate_panel"]) == PANEL_ORDER
    assert PANEL_ORDER == ("REF_K03", "M16_1_LEGACY_QOL_CONTROL", "M16_1_INDEPENDENT_EB")
    assert config["measurement_qualification"]["source_m16_config_sha256"] == "f6ff1fb6e4e6b71fafa0153913d4e31824ad95143947263909c7799010760a50"
    assert config["measurement_qualification"]["min_relative_rmse_improvement"] == 0.02
    assert config["measurement_qualification"]["min_improved_folds"] == 3
    assert config["measurement_qualification"]["max_ecog_standardized_rmse_degradation"] == 0.02
    assert config["measurement_qualification"]["max_ecog_ordinal_rmse_degradation"] == 0.05
    assert config["measurement_qualification"]["outcomes_used_for_qualification"] is False
    assert "before evaluating any survival outcomes" in config["measurement_qualification"]["qualification_basis"]
    assert config["independent_representation"]["downstream_basis"] == list(INDEPENDENT_BASIS)
    assert config["independent_representation"]["redundant_day99_linear_combination_excluded"] is True
    assert config["independent_representation"]["no_additional_latent_dimensions"] is True
    assert config["independent_representation"]["regularization"]["cov_shrinkage"] == 0.30
    assert config["independent_representation"]["regularization"]["max_em_iterations"] == 300
    assert len(config["survival_modeling"]["legacy_qol_control_features"]) == 25
    assert config["survival_modeling"]["independent_eb_feature_names"] == list(INDEPENDENT_BASIS)
    assert config["evaluation"]["stage_b_rules"]["clean_route"]["clean_delta_vs_k03_min"] == 0.001
    assert config["evaluation"]["stage_b_rules"]["robustness_route"]["worst_frozen_robustness_delta_vs_k03_min"] == 0.005
    assert config["evaluation"]["stage_c_rules"]["route_a"]["clean_delta_vs_k03_min"] == 0.003
    assert config["evaluation"]["bootstrap"]["n_resamples"] == 2000
    assert config["evaluation"]["bootstrap"]["seed"] == 3201
    assert config["resource_policy"]["initial_campaign_wall_budget_seconds"] == 1800
    assert config["resource_policy"]["max_total_compute_threads"] == 4
    assert config["resource_policy"]["process_tree_memory_target_gib"] == 2.0
    assert config["resource_policy"]["hard_process_tree_ceiling_gib"] == 10.0
    assert tuple(config["decision_contract"]["allowed_stop_conditions"]) == ALLOWED_STOP_CONDITIONS
    assert tuple(config["expected_deliverables"]) == EXPECTED_DELIVERABLES
    integ = config["integrity_requirements"]
    assert len(integ["preserved_tracked_files_sha256"]) == 656
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert len(integ["m16_reports_sha256"]) == 13
    assert len(integ["private_reference_artifacts_sha256"]) == 4
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    canonical = json.dumps(json.loads(raw), indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert raw == canonical


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c["scope_and_constraints"].__setitem__("cpu_only", False),
        lambda c: c["scope_and_constraints"].__setitem__("preserve_m16_negative_gate", False),
        lambda c: c["scope_and_constraints"].__setitem__("joint_empirical_bayes_branch_remains_closed", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_parameter_search", False),
        lambda c: c["resource_policy"].__setitem__("initial_campaign_wall_budget_seconds", 3600),
        lambda c: c["measurement_qualification"].__setitem__("min_relative_rmse_improvement", 0.01),
        lambda c: c["measurement_qualification"].__setitem__("max_ecog_ordinal_rmse_degradation", 0.10),
        lambda c: c["independent_representation"].__setitem__("downstream_basis", ["indep_day0_level", "indep_change_through_day99", "indep_day99_level"]),
        lambda c: c["independent_representation"].__setitem__("no_additional_latent_dimensions", False),
        lambda c: c["independent_representation"]["regularization"].__setitem__("cov_shrinkage", 0.1),
        lambda c: c["candidate_panel"].pop(),
        lambda c: c["candidate_panel"][2].__setitem__("candidate_id", "BAD"),
        lambda c: c["candidate_panel"][1].__setitem__("matched_control", "REF_K03_WRONG"),
        lambda c: c["survival_modeling"].__setitem__("component_c_policy", "modified"),
        lambda c: c["survival_modeling"]["component_a_params"].__setitem__("eta", 0.1),
        lambda c: c["evaluation"]["stage_b_rules"]["clean_route"].__setitem__("clean_delta_vs_k03_min", 0.0005),
        lambda c: c["evaluation"]["stage_b_rules"]["robustness_route"].__setitem__("worst_frozen_robustness_delta_vs_k03_min", 0.01),
        lambda c: c["evaluation"]["stage_c_rules"]["route_a"].__setitem__("clean_delta_vs_k03_min", 0.001),
        lambda c: c["evaluation"]["bootstrap"].__setitem__("seed", 1),
        lambda c: c["scenarios"].__setitem__("outcomes_unchanged", False),
        lambda c: c["decision_contract"]["allowed_stop_conditions"].pop(),
        lambda c: c["expected_deliverables"].pop(),
    ],
)
def test_m16_1_config_rejects_tampering(mutator) -> None:
    config, _ = load_m16_1_config(CONFIG_PATH)
    tampered = copy.deepcopy(config)
    mutator(tampered)
    with pytest.raises(M16_1ConfigError):
        validate_m16_1_config(tampered)


def test_eb_feature_computation_and_candidate_preprocessing_contract() -> None:
    obs, true_b, _meta = _synthetic_observations(seed=101, n_patients=60)
    ids = [f"p{i:03d}" for i in range(60)]
    train_ids = ids[:42]
    val_ids = ids[42:]
    train_obs = obs.loc[obs.USUBJID.isin(train_ids)].reset_index(drop=True)
    model = IndependentEBModel.fit(train_obs, train_ids)
    grouped = group_observations_by_patient(obs)
    frame = compute_eb_feature_frame(model, grouped, val_ids)
    assert list(frame.columns) == list(INDEPENDENT_BASIS)
    assert frame.shape == (len(val_ids), 2)
    assert bool(np.isfinite(frame.to_numpy(dtype=float)).all())
    # Missing/empty history deterministic population expectation.
    empty = compute_eb_feature_frame(model, {}, ["missing_patient"])
    expected0 = float(np.mean(list(model.alpha.values())))
    expected_change = float(np.mean(list(model.beta.values())))
    assert np.allclose(empty.to_numpy(dtype=float)[0], [expected0, expected_change], atol=1e-12)
    assert compute_eb_feature_frame(model, {}, ["missing_patient"]).equals(empty)
    # No forbidden predictors or extra basis columns.
    assert "indep_day99_level" not in frame.columns
    # Candidate preprocessor includes only numeric EB additions and training-only fit.
    blocks = {c: "clinical_baseline" for c in frame.columns}
    pre = build_candidate_preprocessor(list(INDEPENDENT_BASIS), blocks, candidate_label="test_eb")
    tr = frame.iloc[:10].reset_index(drop=True)
    va = frame.iloc[10:].reset_index(drop=True)
    pre.fit(tr)
    Xtr = pre.transform(tr)
    Xva = pre.transform(va)
    assert list(Xtr.columns) == list(Xva.columns)
    assert pre.describe()["fit_uses_validation_or_test"] is False
    assert pre.describe()["contains_patient_ids_or_targets"] is False
    # Feature manifest has locked 30 base + 25 QoL + 2 EB features and zero-forbidden list.
    # Real manifest from campaign evidence has exact locked counts.
    real_manifest = json.loads((REPO_ROOT / "reports/m16_1_feature_manifest.json").read_text(encoding="utf-8"))
    assert real_manifest["base_k03_compact_features"]["count"] == 30
    assert real_manifest["legacy_qol_control_features"]["count"] == 25
    assert real_manifest["independent_eb_features"]["count"] == 2
    assert real_manifest["independent_eb_features"]["columns"] == list(INDEPENDENT_BASIS)
    assert real_manifest["candidate_feature_maps"]["M16_1_LEGACY_QOL_CONTROL"]["raw_feature_count"] == 55
    assert real_manifest["candidate_feature_maps"]["M16_1_INDEPENDENT_EB"]["raw_feature_count"] == 32
    assert all(real_manifest["forbidden_predictors_verified_absent"].values())


def test_independent_qualification_recalculates_m16_evidence() -> None:
    config, _ = load_m16_1_config(CONFIG_PATH)
    report = verify_and_qualify_independent_representation(
        repo_root=REPO_ROOT, config=config, data_root=REPO_ROOT / "data"
    )
    assert report["status"] == "PASS"
    assert report["independent_model_qualified"] is True
    assert report["m16_negative_gate_preserved"] is True
    assert report["joint_empirical_bayes_branch_closed"] is True
    assert report["no_survival_outcomes_used"] is True
    assert report["outcomes_used_for_qualification"] is False
    assert "before evaluating any survival outcomes" in report["qualification_basis"]
    assert report["retrospective_rule_explicitly_disclosed"] is True
    assert all(report["checks"].values())
    assert all(report["report_consistency_checks"].values())
    cal = report["recalculated"]
    assert cal["best_fixed_simple_comparator_pooled"] == "last_available_earlier_measurement"
    assert cal["best_fixed_simple_patient_balanced_standardized_rmse"] == pytest.approx(0.746138121138834, abs=1e-12)
    assert cal["independent_eb_patient_balanced_standardized_rmse"] == pytest.approx(0.685343669399432, abs=1e-12)
    assert cal["pooled_relative_rmse_improvement"] == pytest.approx(0.08147881741601831, abs=1e-12)
    assert cal["improved_folds_count"] == 5
    assert cal["all_six_channels_improved"] is True
    for ch in CHANNELS:
        assert cal["per_channel"][ch]["improved"] is True
    assert cal["ecog_standardized_rmse"]["relative_improvement_percent"] == pytest.approx(2.5704883671896925, abs=1e-9)
    assert cal["ecog_standardized_rmse"]["guardrail_passed"] is True
    assert cal["ecog_ordinal_rmse"]["relative_degradation"] == pytest.approx(0.040502103841781614, abs=1e-12)
    assert cal["ecog_ordinal_rmse"]["guardrail_passed"] is True
    assert cal["secondary_mae"]["relative_change"] == pytest.approx(0.096429813308955, abs=1e-12)
    assert cal["secondary_mae"]["contradictory_secondary_evidence"] is True
    assert cal["secondary_mae"]["used_as_qualification_threshold"] is False
    assert cal["support"]["total_eligible_forecasts"] == 2670
    assert cal["support"]["ecog_forecasts"] == 784
    assert len(cal["support"]["qol_channels_with_support"]) == 5
    assert cal["pooled_models"]["population_trend"]["patient_balanced_standardized_rmse"] == pytest.approx(1.0321697019872431, abs=1e-12)
    assert cal["pooled_models"]["joint_eb"]["patient_balanced_standardized_rmse"] == pytest.approx(0.7740787870460115, abs=1e-12)


def test_route_assessment_formulas_match_locked_guardrails() -> None:
    config, _ = load_m16_1_config(CONFIG_PATH)
    screening = json.loads((REPO_ROOT / "reports/m16_1_screening_results.json").read_text(encoding="utf-8"))
    agg = copy.deepcopy({"aggregates": screening["aggregates"]})
    routes = assess_routes(config, agg, "stage_b")
    assert routes[INDEPENDENT_CANDIDATE]["passed_any_route"] is False
    assert routes[LEGACY_CONTROL_CANDIDATE]["passed_any_route"] is False
    assert routes["independent_candidate_passed"] is False
    # Force clean-route pass on synthetic copy.
    a = agg["aggregates"][INDEPENDENT_CANDIDATE]
    a["delta_vs_k03_clean"] = 0.002
    a["nonnegative_fold_count_vs_k03"] = 4
    a["delta_vs_matched_control_clean"] = 0.001
    a["worst_robustness_delta_vs_k03"] = -0.002
    a["mean_robustness_delta_vs_k03"] = 0.0
    a["worst_schedule_delta_vs_k03"] = -0.003
    a["mean_schedule_delta_vs_k03"] = 0.0
    routes2 = assess_routes(config, agg, "stage_b")
    assert routes2[INDEPENDENT_CANDIDATE]["clean_route"]["passed"] is True
    assert routes2[INDEPENDENT_CANDIDATE]["passed_any_route"] is True
    # Boundary strictness: zero matched-control delta is not positive.
    a["delta_vs_matched_control_clean"] = 0.0
    routes3 = assess_routes(config, agg, "stage_b")
    assert routes3[INDEPENDENT_CANDIDATE]["clean_route"]["passed"] is False
    # Stage C Route A and Route B formulas.
    a["delta_vs_k03_clean"] = 0.003
    a["delta_vs_matched_control_clean"] = 0.001
    routes_c = assess_routes(config, agg, "stage_c")
    assert routes_c[INDEPENDENT_CANDIDATE]["route_a"]["passed"] is True
    a["delta_vs_k03_clean"] = -0.001
    a["worst_frozen_delta_vs_k03"] = 0.005
    a["worst_frozen_delta_vs_matched_control"] = 0.001
    a["mean_schedule_delta_vs_k03"] = 0.0
    routes_c2 = assess_routes(config, agg, "stage_c")
    assert routes_c2[INDEPENDENT_CANDIDATE]["route_b"]["passed"] is True
    a["worst_frozen_delta_vs_matched_control"] = 0.0
    routes_c3 = assess_routes(config, agg, "stage_c")
    assert routes_c3[INDEPENDENT_CANDIDATE]["route_b"]["passed"] is False

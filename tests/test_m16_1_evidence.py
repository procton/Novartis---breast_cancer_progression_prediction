from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m16_1.config import (
    ALLOWED_STOP_CONDITIONS,
    EXPECTED_DELIVERABLES,
    INDEPENDENT_BASIS,
    INDEPENDENT_CANDIDATE,
    LEGACY_CONTROL_CANDIDATE,
    PANEL_ORDER,
    load_m16_1_config,
    sha256_file,
)
from novartis_pfs.m16_1.runner import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m16_1_independent_eb_survival.json"

EXPECTED_HASHES = {
    "configs/m16_1_independent_eb_survival.json": "cc2e35f688b7d2b20031f8f7db6ce105d549d6d1e75c1c8d3443d7b098ac2fa7",
    "reports/m16_1_measurement_gate.json": "a6ca54e014dda47da2bbc1124dc7e1c271ac13dc21ac79fc5f44f4a85b67e2ed",
    "reports/m16_1_feature_manifest.json": "e6983a26c930b37c881ad2236e0f8ae7caedf211514c54cacd48f7b8678aef54",
    "reports/m16_1_screening_results.json": "20b3c55a378d5c1cdc92b5e92dc3f9c8235fe8e6d940020cba646438893e8df8",
    "reports/m16_1_cv_results.json": "dd7932548e4a4aae86f342fb7683e0e04a4defd2bca9fb17f8a5fc996ef7bb0a",
    "reports/m16_1_paired_comparisons.json": "7d07d00fbb119c218dea0951d2741f3ae49aa90ee9ad0aa97513f6da081e8ba1",
    "reports/m16_1_robustness_results.json": "aec9f104baf32fa09733cea3e81e5e489838f85149395b0a764ac32803c5afa8",
    "reports/m16_1_runtime_resources.json": "a87f1b172d597241abee612e1962c6a8a433b0ea3bd500961eedf562a5727eb8",
    "reports/M16_1_independent_eb_survival_screening.md": "4862ca56309fc95b448a14f7b1ed1d0c58a1428025aefd1d2b72e5d85da79cd8",
}
JSON_REPORTS = tuple(k for k in EXPECTED_HASHES if k.endswith(".json"))


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m16_1_deliverables_hashes_canonical_and_environment_preserved() -> None:
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        p = REPO_ROOT / rel
        assert p.is_file(), rel
        assert sha256_file(p) == expected, rel
    config, sha = load_m16_1_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m16_1_independent_eb_survival.json"]
    for rel in JSON_REPORTS:
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        canonical = json.dumps(json.loads(raw), indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == [
        "k01_ecog_calibration.ipynb", "k02_xgb_aft_ecog.ipynb", "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb", "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    assert sorted(p.name for p in (REPO_ROOT / "notebooks/research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]
    # M16 negative gate evidence preserved byte-unchanged by M16.1.
    integ = config["integrity_requirements"]
    assert len(integ["preserved_tracked_files_sha256"]) == 656
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert len(integ["m16_reports_sha256"]) == 13
    assert sha256_file(REPO_ROOT / "reports/m16_stage_c_gate.json") == integ["m16_reports_sha256"]["reports/m16_stage_c_gate.json"]
    m16_gate = _load("reports/m16_stage_c_gate.json")
    assert m16_gate["gate_passed"] is False
    assert m16_gate["decision"] == "STAGE_C_GATE_FAILED_STOP_NO_SURVIVAL_EXPERIMENTS"


def test_m16_1_reports_aggregate_only_no_patient_ids() -> None:
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in EXPECTED_HASHES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if rel != "configs/m16_1_independent_eb_survival.json":
            assert '"USUBJID":' not in text, rel
            assert '"PROGRESSDAY":' not in text, rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel
        if rel != "configs/m16_1_independent_eb_survival.json":
            assert not re.search(r"\bCDK\d{2,}\b", text), rel


def test_m16_1_measurement_gate_and_feature_manifest_evidence() -> None:
    gate = _load("reports/m16_1_measurement_gate.json")
    assert gate["status"] == "PASS"
    assert gate["independent_model_qualified"] is True
    assert gate["m16_negative_gate_preserved"] is True
    assert gate["joint_empirical_bayes_branch_closed"] is True
    assert gate["no_survival_outcomes_used"] is True
    assert gate["outcomes_used_for_qualification"] is False
    assert gate["retrospective_rule_explicitly_disclosed"] is True
    assert "after reviewing M16 measurement evidence and before evaluating any survival outcomes" in gate["qualification_basis"]
    assert gate["m16_checkpoints_verified"] == 5
    assert len(gate["m16_checkpoint_hashes"]) == 5
    assert all(bool(v) for v in gate["checks"].values())
    cal = gate["recalculated"]
    assert cal["pooled_relative_rmse_improvement_percent"] == pytest.approx(8.147881741601831, abs=1e-9)
    assert cal["improved_folds_count"] == 5
    assert cal["all_six_channels_improved"] is True
    assert cal["ecog_standardized_rmse"]["relative_improvement_percent"] == pytest.approx(2.5704883671896925, abs=1e-9)
    assert cal["ecog_ordinal_rmse"]["relative_degradation"] == pytest.approx(0.040502103841781614, abs=1e-12)
    assert cal["ecog_ordinal_rmse"]["guardrail_passed"] is True
    assert cal["secondary_mae"]["relative_change"] == pytest.approx(0.096429813308955, abs=1e-12)
    assert cal["secondary_mae"]["contradictory_secondary_evidence"] is True
    assert cal["secondary_mae"]["used_as_qualification_threshold"] is False
    assert gate["thresholds"]["min_relative_rmse_improvement"] == 0.02
    assert gate["thresholds"]["min_improved_folds"] == 3
    assert gate["thresholds"]["max_ecog_standardized_rmse_degradation"] == 0.02
    assert gate["thresholds"]["max_ecog_ordinal_rmse_degradation"] == 0.05
    fm = _load("reports/m16_1_feature_manifest.json")
    assert fm["status"] == "LOCKED_BEFORE_SURVIVAL_EVALUATION"
    assert fm["base_k03_compact_features"]["count"] == 30
    assert fm["legacy_qol_control_features"]["count"] == 25
    assert fm["independent_eb_features"]["count"] == 2
    assert fm["independent_eb_features"]["columns"] == list(INDEPENDENT_BASIS)
    assert len(fm["candidate_feature_maps"]["M16_1_LEGACY_QOL_CONTROL"]["raw_columns"]) == 55
    assert len(fm["candidate_feature_maps"]["M16_1_INDEPENDENT_EB"]["raw_columns"]) == 32
    assert fm["candidate_feature_maps"]["M16_1_INDEPENDENT_EB"]["raw_columns"][-2:] == list(INDEPENDENT_BASIS)
    assert fm["qualification_reference"]["independent_model_qualified"] is True
    assert fm["qualification_reference"]["qualified_after_m16_measurement_evidence_before_survival_outcomes"] is True


def test_m16_1_stage_b_negative_screening_and_stage_c_not_activated() -> None:
    sc = _load("reports/m16_1_screening_results.json")
    assert sc["status"] == "COMPLETE"
    assert sc["qualification_confirmed_before_survival_outcome_evaluation"] is True
    assert sc["repeat_seed"] == 2027 and sc["outer_folds"] == 5
    assert sc["reference"]["clean_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    ag = sc["aggregates"]
    assert ag["REF_K03"]["clean_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    leg = ag[LEGACY_CONTROL_CANDIDATE]
    ind = ag[INDEPENDENT_CANDIDATE]
    assert leg["clean_primary_c_index"] == pytest.approx(0.6413501036514753, abs=1e-12)
    assert leg["delta_vs_k03_clean"] == pytest.approx(-0.015162357558607842, abs=1e-12)
    assert leg["nonnegative_fold_count_vs_k03"] == 0
    assert ind["clean_primary_c_index"] == pytest.approx(0.6548679655186814, abs=1e-12)
    assert ind["delta_vs_k03_clean"] == pytest.approx(-0.0016444956914016817, abs=1e-12)
    assert ind["nonnegative_fold_count_vs_k03"] == 3
    assert ind["delta_vs_matched_control_clean"] == pytest.approx(0.01351786186720616, abs=1e-12)
    assert ind["worst_robustness_scenario"] == "M12C_S_PRIOR_MODALITIES_UNAVAILABLE"
    assert ind["worst_robustness_delta_vs_k03"] == pytest.approx(-0.0029234086540137483, abs=1e-12)
    assert ind["mean_robustness_delta_vs_k03"] == pytest.approx(-0.0012780206456575007, abs=1e-12)
    assert ind["worst_frozen_scenario"] == "S05e_prior_history_absent"
    assert ind["worst_frozen_delta_vs_k03"] == pytest.approx(-0.0029234086540137483, abs=1e-12)
    assert ind["worst_schedule_scenario"] == "SCHED_LATE_FOLLOWUP_RETAINED"
    assert ind["worst_schedule_delta_vs_k03"] == pytest.approx(-0.0024847030132055803, abs=1e-12)
    assert ind["mean_schedule_delta_vs_k03"] == pytest.approx(-0.001183, abs=1e-4)
    routes = sc["routes"]
    assert routes["independent_candidate_passed"] is False
    assert routes[INDEPENDENT_CANDIDATE]["clean_route"]["passed"] is False
    assert routes[INDEPENDENT_CANDIDATE]["robustness_route"]["passed"] is False
    clean_checks = {c["check"]: c for c in routes[INDEPENDENT_CANDIDATE]["clean_route"]["checks"]}
    assert clean_checks["clean_delta_vs_k03"]["passed"] is False
    assert clean_checks["nonnegative_folds_vs_k03"]["passed"] is False
    assert clean_checks["clean_delta_vs_matched_control"]["passed"] is True
    assert clean_checks["worst_robustness_delta_vs_k03"]["passed"] is True
    assert clean_checks["mean_robustness_delta_vs_k03"]["passed"] is False
    assert clean_checks["worst_schedule_delta_vs_k03"]["passed"] is True
    assert clean_checks["mean_schedule_delta_vs_k03"]["passed"] is False
    robust_checks = {c["check"]: c for c in routes[INDEPENDENT_CANDIDATE]["robustness_route"]["checks"]}
    assert robust_checks["worst_frozen_robustness_delta_vs_k03"]["passed"] is False
    assert robust_checks["clean_delta_vs_k03"]["passed"] is True
    assert robust_checks["worst_frozen_robustness_delta_vs_matched_control"]["passed"] is True
    assert robust_checks["worst_schedule_delta_vs_k03"]["passed"] is True
    assert robust_checks["mean_schedule_delta_vs_k03"]["passed"] is False
    assert sc["stage_c_activated"] is False
    # Paired bootstrap evidence stage B.
    paired = _load("reports/m16_1_paired_comparisons.json")
    stb = paired["stage_b"]
    assert stb["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert stb["bootstrap_protocol"]["valid_replicates"] == 2000
    assert stb["bootstrap_protocol"]["seed"] == 3201
    assert stb["bootstrap_protocol"]["common_weights_across_models_and_repeats"] is True
    assert stb["bootstrap_protocol"]["frequencies_not_posterior_probabilities"] is True
    comps = {(c["candidate"], c["champion"]): c for c in stb["comparisons"]}
    assert (INDEPENDENT_CANDIDATE, "REF_K03") in comps
    assert (INDEPENDENT_CANDIDATE, LEGACY_CONTROL_CANDIDATE) in comps
    c_ind = comps[(INDEPENDENT_CANDIDATE, "REF_K03")]
    assert c_ind["observed_primary_delta"] == pytest.approx(-0.0016444956914016817, abs=1e-12)
    assert c_ind["bootstrap_delta_ci_95_low"] < 0.0 < c_ind["bootstrap_delta_ci_95_high"]
    c_ctrl = comps[(INDEPENDENT_CANDIDATE, LEGACY_CONTROL_CANDIDATE)]
    assert c_ctrl["observed_primary_delta"] == pytest.approx(0.01351786186720616, abs=1e-12)
    assert c_ctrl["bootstrap_delta_ci_95_low"] > 0.0
    # Conditional Stage C explicitly NOT_ACTIVATED.
    cv = _load("reports/m16_1_cv_results.json")
    assert cv["status"] == "NOT_ACTIVATED"
    assert cv["activated"] is False
    assert cv["candidates_evaluated"] == []
    assert cv["stop_condition"] == "M16_1_NEGATIVE_SURVIVAL_SCREENING"
    assert paired["stage_c"]["status"] == "NOT_ACTIVATED"
    assert paired["stage_c"]["activated"] is False
    rob = _load("reports/m16_1_robustness_results.json")
    assert rob["stage_b"]["status"] == "COMPLETE"
    assert rob["stage_c"]["status"] == "NOT_ACTIVATED"
    assert len(rob["stage_b"]["scenario_contract"]["all_scenarios"]) == 26
    assert len(rob["stage_b"]["candidate_results"]) == 2
    latent = rob["stage_b"]["latent_feature_stability"]
    assert len(latent["per_scenario_aggregated_over_folds"]) == 26
    assert "S05d_longitudinal_absent" in latent["missing_modality_and_schedule_scenarios"]
    assert latent["per_scenario_aggregated_over_folds"]["S05a_ecg_absent"]["mean_abs_diff"] == 0.0
    assert latent["per_scenario_aggregated_over_folds"]["S05d_longitudinal_absent"]["mean_exact_unchanged_fraction"] < 0.1


def test_m16_1_runtime_markdown_and_protected_evidence() -> None:
    rt = _load("reports/m16_1_runtime_resources.json")
    assert rt["status"] == "NO_FURTHER_SURVIVAL_VALIDATION"
    assert rt["stop_condition"] == "M16_1_NEGATIVE_SURVIVAL_SCREENING"
    assert rt["cpu_only"] is True and rt["gpu_or_cuda_used"] is False
    assert rt["peak_rss_gib"] < 2.0
    assert rt["memory_targets_satisfied"] is True
    assert rt["hard_memory_ceiling_satisfied"] is True
    assert rt["wall_budget_seconds"] == 1800.0
    assert rt["wall_budget_satisfied"] is True
    assert rt["first_fold_runtime_seconds"] > 0.0
    assert rt["stage_b_runtime_seconds"] > 0.0
    assert rt["stage_c_activated"] is False
    assert rt["stage_c_runtime_seconds"] == 0.0
    assert rt["fresh_physical_folds"] == 5
    assert rt["fresh_candidate_fold_checkpoints"] == 15
    assert rt["m16_negative_gate_preserved"] is True
    assert rt["joint_branch_closed"] is True
    assert rt["protected_evidence"] == {
        "protected_tracked_files_verified": 656,
        "raw_csv_files_verified": 19,
        "m16_reports_verified": 13,
        "private_reference_artifacts_verified": 4,
        "m16_config_sha256_verified": True,
    }
    assert set(rt["deliverables_written"]) == set(EXPECTED_DELIVERABLES)
    md = (REPO_ROOT / "reports/M16_1_independent_eb_survival_screening.md").read_text(encoding="utf-8")
    assert "M16_1_NEGATIVE_SURVIVAL_SCREENING" in md
    assert "Qualification rule was explicitly applied **after** reviewing M16 measurement reconstruction evidence and **before** evaluating any survival outcomes" in md
    assert "**NOT ACTIVATED**" in md
    assert "joint empirical Bayes branch remains closed" in md
    assert "0.654868" in md and "0.641350" in md
    config, _ = load_m16_1_config(CONFIG_PATH)
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts["protected_tracked_files_verified"] == 656
    assert counts["raw_csv_files_verified"] == 19
    assert counts["m16_reports_verified"] == 13
    assert counts["private_reference_artifacts_verified"] == 4
    assert "M16_1_NEGATIVE_SURVIVAL_SCREENING" in ALLOWED_STOP_CONDITIONS

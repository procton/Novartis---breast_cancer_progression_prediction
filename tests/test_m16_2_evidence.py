from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m16_2.config import (
    ALLOWED_STOP_CONDITIONS,
    EXPECTED_DELIVERABLES,
    PANEL_ORDER,
    PROMOTION_CANDIDATE_IDS,
    load_m16_2_config,
    sha256_file,
)
from novartis_pfs.m16_2.runner import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m16_2_kernel_multiview_survival.json"

EXPECTED_HASHES = {
    "configs/m16_2_kernel_multiview_survival.json": "7a199bfed0e6256fbe4dc1ed2a59b422567230017b96be79e76263540a8a03df",
    "reports/m16_2_public_notebook_methodology_audit.json": "6c21280e7a5d8466ab2f6b15c02149e5235674f6ed422b6750ef37302820e691",
    "reports/m16_2_objective_verification.json": "88248abb5670f376f30bce0ea4a671da0346faa67771677a94c8ab8d46ffba18",
    "reports/m16_2_kernel_diagnostics.json": "8d814b962890d32e40b8d1f75990c6ff2bbb778772047dbea34d1c7b716563d0",
    "reports/m16_2_pair_weight_diagnostics.json": "6d0fef7058cccb7608b281df4ed7bc01373278061b1b6425933bb42d56ad570a",
    "reports/m16_2_multiview_diagnostics.json": "89746ca83d4c8dbf64918f0a99c9f602a21fd98d05d3dd0357cdf36c372892a1",
    "reports/m16_2_stage_c1_screening.json": "9c06253c5cb955645a5bb6f97bee743647459958691362b34f3f562984f4fda1",
    "reports/m16_2_cv_results.json": "5246140e7e8a196778117b2721401fb6dd31c0979c2ff3df646df5d70e2eb543",
    "reports/m16_2_paired_comparisons.json": "f259ebd03aca5408a06f01ff44aad1694257c09b5b212c8649350f7cfdb357ea",
    "reports/m16_2_robustness_results.json": "cac3f20823e61473b25b3f9c725b8c67c7ef9b7f80d580ed6f554bc65e1afaef",
    "reports/m16_2_complementarity.json": "40d99a072df219b7d8bf0527cedc12eabe3b8ad385de1a7c3c4ed57403b91a0c",
    "reports/m16_2_candidate_comparison.csv": "a227f0fd27aaf98078349866146457f66f7ef3af29c155f1eafc3edd9f810884",
    "reports/m16_2_runtime_resources.json": "fad91bb45cd7e31140d7bf7acb5414516d56e6636f3cb4b3fa1abd24d2fefc93",
    "reports/M16_2_kernel_multiview_survival.md": "03f500fb7d51a3d7045eeaf9a813db7ce36729b46ddc4d0d71bd2f6b4efb9e26",
}
JSON_REPORTS = tuple(k for k in EXPECTED_HASHES if k.endswith(".json"))


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m16_2_deliverables_hashes_canonical_and_historical_preservation() -> None:
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        p = REPO_ROOT / rel
        assert p.is_file(), rel
        assert sha256_file(p) == expected, rel
    config, sha = load_m16_2_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m16_2_kernel_multiview_survival.json"]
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
    integ = config["integrity_requirements"]
    assert len(integ["preserved_tracked_files_sha256"]) == 674
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert len(integ["m16_1_reports_sha256"]) == 9
    # M16.1 negative screening evidence preserved byte-unchanged.
    assert sha256_file(REPO_ROOT / "reports/m16_1_screening_results.json") == integ["m16_1_reports_sha256"]["reports/m16_1_screening_results.json"]
    assert _load("reports/m16_1_screening_results.json")["routes"]["independent_candidate_passed"] is False
    assert _load("reports/m16_stage_c_gate.json")["gate_passed"] is False


def test_m16_2_reports_aggregate_only_no_patient_ids() -> None:
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in EXPECTED_HASHES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if rel != "configs/m16_2_kernel_multiview_survival.json":
            assert '"USUBJID":' not in text, rel
            assert '"PROGRESSDAY":' not in text, rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel
        if rel != "configs/m16_2_kernel_multiview_survival.json":
            assert not re.search(r"\bCDK\d{2,}\b", text), rel


def test_m16_2_stage_a_methodology_reference_and_verification_evidence() -> None:
    aud = _load("reports/m16_2_public_notebook_methodology_audit.json")
    assert aud["status"] == "COMPLETE_LOCKED_BEFORE_SURVIVAL_EVALUATION"
    prov = aud["public_notebook_provenance"]
    assert prov["filename"] == "day-99-a-second-opinion-beyond-0-73.ipynb"
    assert prov["reported_sha256"] == "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"
    assert prov["execution_status"] == "NOT_EXECUTED"
    assert prov["leaderboard_score_never_drives_candidate_selection_or_weights"] is True
    rej = aud["rejected_leaderboard_or_unsafe_mechanisms"]
    assert all(v is False for v in rej.values())
    assert len(aud["relevance_and_novelty_audit"]) == 5
    assert aud["masked_competition_variable_policy"]["no_mapping_of_masked_METALOC_RECSTATUS_PriorMED_MedDRA_ATC_codes"] is True
    rr = aud["reference_reconstruction"]
    assert rr["status"] == "PASS" and all(rr["checks"].values())
    assert rr["reconstructed_clean_primary"] == pytest.approx(0.649927529242, abs=1e-9)
    assert rr["reconstructed_repeat_means"]["2027"] == pytest.approx(0.656512461210, abs=1e-9)
    assert rr["reconstructed_worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert rr["reconstructed_worst_frozen_primary"] == pytest.approx(0.642222758886, abs=1e-9)
    assert rr["reconstructed_mean_frozen_primary"] == pytest.approx(0.647185483631, abs=1e-9)
    assert rr["reconstructed_worst_schedule_primary"] == pytest.approx(0.645894920163, abs=1e-9)
    assert rr["reconstructed_mean_schedule_primary"] == pytest.approx(0.648129485001, abs=1e-9)
    ver = _load("reports/m16_2_objective_verification.json")
    assert ver["all_checks_passed"] is True
    assert all(ver["locked_threshold_verification"].values())
    for k, v in ver["checks"].items():
        assert v["passed"] is True, k
    assert ver["checks"]["linear_kernel_equivalence_explicit_feature_space"]["cox_prediction_max_abs_diff"] < 1e-4
    assert ver["checks"]["nelson_aalen_martingale_targets"]["computed_H"] == pytest.approx([1/3, 1/3, 4/3], abs=1e-12)


def test_m16_2_stage_c1_negative_screening_and_stage_c2_not_activated() -> None:
    sc = _load("reports/m16_2_stage_c1_screening.json")
    assert sc["status"] == "COMPLETE"
    assert sc["reference"]["clean_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert sc["fold_keys"] == ["2027:0", "2027:1", "2027:2", "2027:3", "2027:4"]
    assert set(sc["aggregates"]) == set(PANEL_ORDER)
    expected_clean = {
        "REF_K03": 0.6565124612100831,
        "CTRL_LINEAR_COX_STANDARD": 0.6362375824308257,
        "CTRL_LINEAR_COX_GAUSSIAN": 0.6360655177052015,
        "CTRL_LINEAR_RANK_STANDARD": 0.639191074967246,
        "CTRL_LINEAR_RANK_GAUSSIAN": 0.6378306791244026,
        "M16_2_KERNEL_COX": 0.6344157384162508,
        "M16_2_KERNEL_RANK": 0.6376463683520213,
        "M16_2_BALANCED_RANK": 0.6385096291121489,
        "M16_2_OPPONENT_COX": 0.6401691257229768,
        "M16_2_MULTIVIEW_K03": 0.6560220312805407,
        "M16_2_MARTINGALE_XGB": 0.6462258829201847,
        "M16_2_ENS_K03_KERNEL_COX": 0.6555778995976429,
        "M16_2_ENS_K03_KERNEL_RANK": 0.6552911515320045,
        "M16_2_ENS_K03_BALANCED_RANK": 0.6547146354470543,
        "M16_2_ENS_K03_OPPONENT_COX": 0.6554739669415734,
        "M16_2_ENS_K03_MARTINGALE_XGB": 0.6556621708381526,
    }
    for cid, val in expected_clean.items():
        assert sc["aggregates"][cid]["clean_primary_c_index"] == pytest.approx(val, abs=1e-12), cid
    assert sc["aggregates"]["M16_2_OPPONENT_COX"]["delta_vs_matched_control_clean"] == pytest.approx(0.003931543292151063, abs=1e-12)
    assert sc["aggregates"]["M16_2_KERNEL_COX"]["delta_vs_matched_control_clean"] == pytest.approx(-0.0016497792889507146, abs=1e-12)
    assert sc["aggregates"]["M16_2_KERNEL_RANK"]["delta_vs_matched_control_clean"] == pytest.approx(-0.0001843107723413464, abs=1e-12)
    assert sc["aggregates"]["M16_2_BALANCED_RANK"]["delta_vs_matched_control_clean"] == pytest.approx(-0.000681445855097107, abs=1e-12)
    assert sc["aggregates"]["M16_2_MULTIVIEW_K03"]["clean_primary_c_index"] == pytest.approx(0.6560220312805407, abs=1e-12)
    routes = sc["routes"]
    assert routes["eligible_promotion_candidates"] == list(PROMOTION_CANDIDATE_IDS)
    assert routes["qualified_candidates"] == []
    assert routes["any_candidate_passed"] is False
    for cid in PROMOTION_CANDIDATE_IDS:
        assert routes[cid]["passed_any_route"] is False, cid
    assert routes["M16_2_MULTIVIEW_K03"]["clean_route"]["passed"] is False
    assert routes["M16_2_MULTIVIEW_K03"]["robustness_route"]["passed"] is False
    assert sc["stage_c2_activated"] is False
    # Paired bootstrap Stage C1.
    paired = _load("reports/m16_2_paired_comparisons.json")
    st = paired["stage_c1"]
    assert st["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert st["bootstrap_protocol"]["valid_replicates"] == 2000
    assert st["bootstrap_protocol"]["seed"] == 3201
    assert st["bootstrap_protocol"]["common_weights_across_models_and_repeats"] is True
    assert st["bootstrap_protocol"]["frequencies_not_posterior_probabilities"] is True
    comps = {(c["candidate"], c["champion"]): c for c in st["comparisons"]}
    ind_mv = comps[("M16_2_MULTIVIEW_K03", "REF_K03")]
    assert ind_mv["observed_primary_delta"] == pytest.approx(-0.0004904299295424019, abs=1e-12)
    assert ind_mv["bootstrap_delta_ci_95_low"] < 0.0 < ind_mv["bootstrap_delta_ci_95_high"]
    assert paired["stage_c2"]["status"] == "NOT_ACTIVATED"
    # CV / robustness / complementarity conditional Stage C2 explicitly NOT_ACTIVATED.
    cv = _load("reports/m16_2_cv_results.json")
    assert cv["status"] == "COMPLETE"
    assert cv["final_stop_condition"] == "M16_2_NEGATIVE_SCREENING_RESULT"
    assert cv["stage_c2"]["status"] == "NOT_ACTIVATED"
    assert cv["stage_c2"]["activated"] is False
    rob = _load("reports/m16_2_robustness_results.json")
    assert rob["stage_c1"]["status"] == "COMPLETE"
    assert len(rob["stage_c1"]["scenario_contract"]["all_scenarios"]) == 26
    assert len(rob["stage_c1"]["candidate_results"]) == 15
    assert rob["stage_c2"]["status"] == "NOT_ACTIVATED"
    comp = _load("reports/m16_2_complementarity.json")
    assert comp["stage_c1"]["status"] == "COMPLETE"
    assert len(comp["stage_c1"]["vs_reference_k03"]) == 15
    assert len(comp["stage_c1"]["pseudo_domain_diagnostics"]["eligible_domains"]) == 15
    assert comp["stage_c1"]["pseudo_domain_diagnostics"]["inadequate_domains_descriptive_only"] == ["chemotherapy_class_yes"]
    assert comp["stage_c2"]["status"] == "NOT_ACTIVATED"
    # CSV 16 Stage C1 rows matching complete panel.
    with (REPO_ROOT / "reports/m16_2_candidate_comparison.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 16
    assert tuple(r["candidate_id"] for r in rows) == PANEL_ORDER
    assert all(r["stage"] == "stage_c1" for r in rows)


def test_m16_2_kernel_pairweight_multiview_and_runtime_evidence() -> None:
    kd = _load("reports/m16_2_kernel_diagnostics.json")
    assert kd["status"] == "COMPLETE"
    assert kd["stage_c2"]["status"] == "NOT_ACTIVATED"
    c1 = kd["stage_c1"]
    assert len(c1["per_fold_model_entries"]) == 30
    assert set(c1["aggregate_by_candidate"]) == {
        "CTRL_LINEAR_COX_STANDARD", "CTRL_LINEAR_COX_GAUSSIAN", "CTRL_LINEAR_RANK_GAUSSIAN",
        "M16_2_KERNEL_COX", "M16_2_KERNEL_RANK", "M16_2_OPPONENT_COX",
    }
    for cid, rec in c1["aggregate_by_candidate"].items():
        assert rec["evaluated_folds"] == 5
        assert rec["all_optimizer_success"] is True
        assert rec["basis_fit_seconds_mean"] > 0.0
        assert rec["optimization_fit_seconds_mean"] > 0.0
        assert rec["inference_seconds_all_27_labels_mean"] > 0.0
        assert rec["kernel_matrix_bytes_max"] > 1_000_000
        assert rec["spectral_rank_max"] > 0
    assert c1["aggregate_by_candidate"]["M16_2_KERNEL_COX"]["kernel_type"] == "polynomial"
    assert c1["aggregate_by_candidate"]["M16_2_KERNEL_COX"]["l2_values"] == [0.015]
    assert c1["aggregate_by_candidate"]["CTRL_LINEAR_COX_STANDARD"]["kernel_type"] == "linear"

    pw_report = _load("reports/m16_2_pair_weight_diagnostics.json")
    assert pw_report["status"] == "COMPLETE"
    pw = pw_report["stage_c1"]
    assert len(pw["per_fold_diagnostics"]) == 5
    summary = pw["summary"]
    assert summary["all_balanced_rank_converged"] is True
    assert 0.0 <= summary["mean_ess_fraction_of_uniform_pairs"] <= 1.0
    assert summary["mean_effective_sample_size"] <= 185000
    assert summary["mean_patient_weight_gini_nonzero"] >= 0.0
    assert summary["mean_patient_weight_gini_nonzero"] == pytest.approx(0.1897010767351505, abs=1e-9)
    assert summary["mean_event_event_weight_fraction"] + summary["mean_event_censor_weight_fraction"] == pytest.approx(1.0, abs=1e-12)
    assert pw["balanced_vs_uniform_control_performance"]["delta_balanced_minus_uniform_control_clean"] == pytest.approx(-0.000681445855097107, abs=1e-12)
    assert pw_report["stage_c2"]["status"] == "NOT_ACTIVATED"
    for e in pw["per_fold_diagnostics"]:
        b = e["balanced_rank_model"]
        assert 0.0 <= b["effective_sample_size"] <= b["uniform_pair_ess"]
        assert b["pair_weight_distribution"]["sum"] == pytest.approx(1.0, abs=1e-12)
        assert b["pair_type_contributions"]["event_event_weight_fraction"] + b["pair_type_contributions"]["event_censor_weight_fraction"] == pytest.approx(1.0, abs=1e-12)

    mv = _load("reports/m16_2_multiview_diagnostics.json")
    assert mv["status"] == "COMPLETE"
    m1 = mv["stage_c1"]
    assert set(m1["primary_clean_performance_by_view"]) == {
        "clean", "omit_VS", "omit_ECG", "omit_QS1", "omit_QS2", "multiview", "reference_k03_clean",
    }
    assert m1["primary_clean_performance_by_view"]["reference_k03_clean"]["mean_c_index"] == pytest.approx(0.6565124612100831, abs=1e-12)
    assert m1["primary_clean_performance_by_view"]["multiview"]["mean_c_index"] == pytest.approx(0.6560220312805407, abs=1e-12)
    assert m1["primary_clean_performance_by_view"]["multiview"]["delta_vs_reference_k03_clean"] == pytest.approx(-0.0004904299295424019, abs=1e-12)
    inv = m1["unused_modality_invariance"]
    assert inv["n_checks"] == 60
    assert inv["all_exact_equal"] is True
    assert inv["max_abs_diff"] == 0.0
    fp = m1["model_fingerprint_checks"]
    assert fp["all_identical_before_after"] is True
    assert fp["retraining_occurred"] is False
    assert len(fp["per_fold"]) == 5
    assert len(m1["pairwise_view_complementarity"]) == 10
    assert set(m1["prediction_shift_vs_clean_view"]) == {"omit_VS", "omit_ECG", "omit_QS1", "omit_QS2"}
    assert mv["stage_c2"]["status"] == "NOT_ACTIVATED"

    rt = _load("reports/m16_2_runtime_resources.json")
    assert rt["status"] == "NEGATIVE_SCREENING_RESULT"
    assert rt["stop_condition"] == "M16_2_NEGATIVE_SCREENING_RESULT"
    assert rt["cpu_only"] is True and rt["gpu_or_cuda_used"] is False
    assert rt["peak_rss_gib"] < 2.0
    assert rt["memory_targets_satisfied"] is True and rt["hard_memory_ceiling_satisfied"] is True
    assert rt["wall_budget_seconds"] == 3600.0 and rt["wall_budget_satisfied"] is True
    assert rt["first_complete_outer_fold_runtime_seconds"] > 0.0
    assert rt["first_complete_outer_fold_runtime_measured_fresh"] is True
    assert rt["fresh_physical_folds_stage_c1"] == 5
    assert rt["stage_c2_activated"] is False
    assert len(rt["fold_timings_stage_c1"]) == 5
    assert rt["kernel_resource_summary"]["max_kernel_matrix_bytes"] == 4892192
    assert rt["kernel_resource_summary"]["max_spectral_rank_retained"] == 781
    assert rt["protected_evidence"] == {
        "protected_tracked_files_verified": 674,
        "raw_csv_files_verified": 19,
        "m16_1_reports_verified": 9,
        "private_reference_artifacts_verified": 4,
    }
    assert rt["m16_1_negative_screening_preserved"] is True
    assert rt["joint_and_independent_eb_branches_closed"] is True
    assert rt["m17a_deferred"] is True
    assert set(rt["deliverables_written"]) == set(EXPECTED_DELIVERABLES)
    md = (REPO_ROOT / "reports/M16_2_kernel_multiview_survival.md").read_text(encoding="utf-8")
    assert "M16_2_NEGATIVE_SCREENING_RESULT" in md
    assert "NOT ACTIVATED" in md
    assert "REF_K03" in md and "M16_2_MULTIVIEW_K03" in md
    config, _ = load_m16_2_config(CONFIG_PATH)
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts["protected_tracked_files_verified"] == 674
    assert counts["raw_csv_files_verified"] == 19
    assert counts["m16_1_reports_verified"] == 9
    assert counts["private_reference_artifacts_verified"] == 4
    assert "M16_2_NEGATIVE_SCREENING_RESULT" in ALLOWED_STOP_CONDITIONS

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m23_1.config import M23_1_CONFIG_PATH, canonical_json, load_m23_1_config, sha256_file

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_stage_a_reference_and_pair_margin_evidence() -> None:
    ref = _load("m23_1_reference_audit.json")
    assert ref["status"] == "PASS"
    assert ref["checksum_verified_m23_checkpoints"] == 15
    exp = {
        "V0_N00": 0.6499275292421289,
        "V0_N07": 0.6512145457912127,
        "V0_N08": 0.6512091611449796,
        "V1_N08": 0.651930000882775,
        "V4_N07": 0.6524739556571552,
        "V4_N08": 0.6522793713904805,
        "V5_N08": 0.652003182073047,
    }
    for cid, v in exp.items():
        assert ref["clean_primary_by_configuration"][cid] == pytest.approx(v, abs=1e-12)
        assert ref["aggregates"][cid]["fold_count"] == 15
        assert set(ref["aggregates"][cid]["repeat_means"]) == {"2027", "2028", "2029"}
    assert ref["accepted_qualification_reconstruction"]["principal_status_from_accepted_M23"] == "M23_NORMALIZATION_AND_INTEGRATION_PROMISING"
    assert ref["accepted_qualification_reconstruction"]["route_passed_candidates"] == []
    pair = _load("m23_1_pair_margin_stability.json")
    assert pair["status"] == "PASS"
    s = pair["stage_a_historical_K03_AB_margin_analysis"]
    assert s["total_comparable_pair_instances_15fold"] == 183536
    assert s["net_equivalent_pairs"] == pytest.approx(425.0)
    assert s["low_AB_margin_lt_0_10_pair_instances"] == 35111
    assert s["low_AB_margin_lt_0_10_net_equivalent_pairs"] == pytest.approx(331.5)
    assert s["low_AB_margin_share_of_total_net"] == pytest.approx(331.5 / 425.0)
    assert s["concentration_stable_across_folds_and_repeats"] is True
    assert s["low_margin_positive_net_fold_count"] == 14
    assert s["repeat_low_margin_net_equivalent_pairs"] == {"2027": 94.5, "2028": 138.0, "2029": 99.0}
    assert s["independent_recomputation_matches_accepted_report"] is True
    # Scenario stability report includes clean + all 36 scenarios and synthetic combos.
    assert len(pair["scenario_pair_margin_stability"]) == 37
    arch = _load("m23_1_architecture_shift_sensitivity.json")
    assert arch["status"] == "PASS"
    assert len(arch["configuration_summaries"]) == 6
    for cid, cs in arch["configuration_summaries"].items():
        assert len(cs["scenario_primaries"]) == 36
    assert len(arch["synthetic_component_composed_combinations"]) == 4
    assert arch["least_sensitive_architecture_by_worst_frozen_delta"] == "V4_N08"


def test_stage_b_reports_and_b5_questions() -> None:
    alg = _load("m23_1_leaderboard_algebra.json")
    assert alg["status"] == "PASS"
    assert alg["metric_verification"]["all_checks_passed"] is True
    assert alg["feasible_combination_count"] == 79 and alg["impossible_combination_count"] == 2
    emp = _load("m23_1_empirical_sampling_sensitivity.json")
    assert emp["scope"]["primary_min_valid_replicates"] >= 5000
    assert len(emp["scenarios"]) == 20
    assert all(s["status"] in ("COMPLETE", "NOT_SUPPORTED_BY_FOLD_SIZES") for s in emp["scenarios"])
    assert emp["scope"]["registry_resampling_is_not_empirical_trial_performance_distribution"] is True
    synth = _load("m23_1_synthetic_survival_simulation.json")
    assert synth["scope"]["synthetic_only_no_competition_patients_or_hidden_records"] is True
    assert len(synth["main_grid"]) == 336
    assert len(synth["focused_high_resolution_results"]) == 12
    assert len(synth["informative_censoring_sensitivity_results"]) == 8
    assert synth["scope"]["no_universal_c_to_hazard_ratio_conversion"] is True
    sel = _load("m23_1_selection_optimism.json")
    assert sel["scope"]["offline_synthetic_only_no_leaderboard_probing_or_strategy_recommendation"] is True
    assert len(sel["results"]) == 4
    md = (REPORTS / "m23_1_leaderboard_plausibility.md").read_text()
    low = md.lower()
    for phrase in ("empirical patient-level resampling", "no universal one-to-one c-index", "distinguish legitimate superiority", "no accusation is justified"):
        assert phrase in low


def test_temporal_registry_and_actual_development_findings() -> None:
    reg = _load("m23_1_temporal_integrity_registry.json")
    assert reg["status"] == "PASS_WITH_FINDINGS"
    es = reg["evidence_status_summary"]
    assert es["actual_observed_future_information_violation_in_authorized_development"] is False
    assert es["actual_observed_blank_timing_documentation_dependence"] is True
    assert "stageinitday_future_value_not_rejected" in es["synthetic_implementation_vulnerabilities_identified"]
    dev = reg["development_974_aggregate_audit"]
    assert dev["any_authorized_row_day_gt_99"] is False
    for tbl in ("ECOG", "VS", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"):
        t = dev["table_aggregates"][tbl]
        assert t["gt99_day_rows"] == 0
    assert dev["table_aggregates"]["PriorMED"]["blank_start_rows"] == 18
    assert dev["table_aggregates"]["PriorRAD"]["blank_start_rows"] == 20
    assert dev["table_aggregates"]["PriorSUR"]["blank_day_rows"] == 5
    dep = dev["blank_timing_feature_dependence"]
    assert dep["blank_rows_removed"] == {"PriorMED": 18, "PriorRAD": 20, "PriorSUR": 5}
    assert dep["compact_features_affected"]["changed_feature_count"] == 0
    assert dep["transfer_features_affected"]["changed_feature_count"] == 30
    assert dep["transfer_features_affected"]["changed_patient_count"] == 30
    assert dev["ecg_qrs_pr_support_dev_974"]["QRSINTERV"]["loaded_into_accepted_M5_ECG_columns"] is False
    assert dev["ecg_qrs_pr_support_dev_974"]["QRSINTERV"]["patients_dev"] == 746
    assert dev["ecg_qrs_pr_support_dev_974"]["PRINTERV"]["patients_dev"] == 695
    corr = _load("m23_1_defensive_correction_assessment.json")
    assert corr["actual_authorized_development_contamination_established"] is False
    assert corr["proposed_defensive_correction"]["implemented_in_M23_1"] is False
    assert len(corr["proposed_defensive_correction"]["rules"]) == 6


def test_domain_metric_historical_and_m24_protocol_evidence() -> None:
    d = _load("m23_1_domain_shift_registry.json")
    assert d["status"] == "PASS_WITH_UNCERTAINTY_DOCUMENTED"
    assert len(d["modalities"]) == 9
    csv_text = (REPORTS / "m23_1_modality_transfer_assessment.csv").read_text()
    assert len(csv_text.strip().splitlines()) == 10
    e = _load("m23_1_historical_selection_audit.json")
    assert e["status"] == "PASS_WITH_RETROSPECTIVE_LIMITATIONS"
    assert len(e["families"]) == 25
    assert "explicit transfer" in e["five_transfer_questions"]["did_registry_optimization_penalize_legitimate_transfer_architectures"]
    g = _load("m23_1_metric_domain_analysis.json")
    assert g["status"] == "PASS_WITH_ROUTING_COMPLIANCE_UNCERTAINTY"
    assert g["scope"]["roles"]["STUDYTYPE_direct_predictive_feature"]["status"] == "PROHIBITED"
    assert g["scope"]["roles"]["STUDYTYPE_deterministic_routing_variable"]["status"] == "MATHEMATICALLY_COMPATIBLE_BUT_NOT_AUTHORIZED_IN_M23_1"
    assert g["scope"]["no_production_routing_implemented"] is True
    h = _load("m24_proposed_domain_specialization_protocol.json")
    assert h["status"] == "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED"
    assert h["hypothesis_id"] == "H5_QRS_PR_REGISTRY_SPECIALIST_UNCHANGED_TRIAL_FALLBACK"
    assert h["no_execution_in_M23_1"] is True
    assert h["requires_separate_owner_and_architect_authorization"] is True
    assert h["routing_precondition"]["mandatory_gate"] == "ROUTING_COMPLIANCE_APPROVAL"
    assert len(h["qualification_criteria"]["pass_all_required"]) >= 5
    assert len(h["stop_conditions"]) >= 6
    r = _load("m23_1_prospective_hypothesis_ranking.json")
    assert len(r["ranked_hypotheses"]) == 5
    assert r["ranked_hypotheses"][0]["hypothesis_id"] == h["hypothesis_id"]
    main = (REPORTS / "M23_1_leaderboard_temporal_domain_audit.md").read_text()
    assert "M23_1_DISTINCT_TRANSFER_HYPOTHESIS_IDENTIFIED" in main
    dec = _load("m23_1_decision_summary.json")
    assert dec["principal_status"] == "M23_1_DISTINCT_TRANSFER_HYPOTHESIS_IDENTIFIED"
    assert dec["evidence_statuses"]["leaderboard_plausibility"] == "UNSUPPORTED_OR_UNIDENTIFIED"
    assert dec["M24_protocol"]["authorized_in_M23_1"] is False


def test_protected_evidence_and_runtime_report_consistency() -> None:
    prot = _load("m23_1_protected_evidence_audit.json")
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_files_verified"] == 19 and prot["raw_csv_count"] == 19
    assert prot["changed_protected_tracked_files"] == []
    assert prot["missing_protected_tracked_files"] == []
    assert prot["private_artifact_contents_parsed"] is False
    assert prot["historical_confirmation_arrays_or_outcomes_parsed"] is False
    assert len(prot["private_M9_4B_artifacts_verified_hash_only"]) == 4
    for rel, rec in prot["private_M9_4B_artifacts_verified_hash_only"].items():
        assert rec["match"] is True
        assert sha256_file(REPO / rel) == rec["expected"]
    for rel, rec in prot["explicit_reference_hashes_verified"].items():
        assert rec["match"] is True and sha256_file(REPO / rel) == rec["expected"]
    for rel, rec in prot["M23_report_hashes_verified"].items():
        assert rec["match"] is True and sha256_file(REPO / rel) == rec["expected"]
    for rel, h in prot["raw_csv_sha256"].items():
        assert sha256_file(REPO / rel) == h
    assert prot["repository_root_submission_csv_absent"] is True
    assert prot["hash_locked_readme_architecture_validation_preserved"] is True
    rt = _load("m23_1_runtime_resources.json")
    assert rt["execution_status"] == "COMPLETE"
    assert rt["cpu_only"] is True and rt["gpu_or_cuda_used"] is False and rt["torch_or_tensorflow_used"] is False
    assert rt["new_dependencies_installed"] is False and rt["kaggle_install_dependencies"] == []
    assert rt["principal_status"] == "M23_1_DISTINCT_TRANSFER_HYPOTHESIS_IDENTIFIED"
    assert rt["peak_rss_gib"] < 2.0 and rt["peak_rss_gib"] < 10.0
    assert rt["total_wall_seconds_before_runtime_report"] < 3600
    assert rt["budget_utilized_fraction"] < 1.0
    assert rt["n_reports_hashed"] == len(rt["report_hashes_sha256"])
    for rel, h in rt["report_hashes_sha256"].items():
        assert sha256_file(REPO / rel) == h, rel
    # Config hash in runtime + every report identity matches locked config.
    cfg, sha = load_m23_1_config(REPO / M23_1_CONFIG_PATH)
    assert rt["config_sha256"] == sha
    for name in ("m23_1_reference_audit.json", "m23_1_leaderboard_algebra.json", "m23_1_temporal_integrity_registry.json", "m23_1_domain_shift_registry.json", "m23_1_historical_selection_audit.json", "m23_1_architecture_shift_sensitivity.json", "m23_1_pair_margin_stability.json", "m23_1_metric_domain_analysis.json", "m24_proposed_domain_specialization_protocol.json"):
        d = _load(name)
        assert d["config_sha256"] == sha
        assert d["experiment_fingerprint"] == rt["experiment_fingerprint"]
        assert d["aggregate_only_no_patient_identifiers"] is True


def test_aggregate_only_privacy_no_patient_identifiers_or_root_submission() -> None:
    assert not (REPO / "submission.csv").exists()
    # Collect all authorized USUBJIDs from raw training main table.
    raw_ids = set()
    with (REPO / "data/train.csv").open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(",")
        idx = header.index("USUBJID")
        for line in f:
            cols = line.rstrip("\n").split(",")
            if len(cols) > idx:
                raw_ids.add(cols[idx].strip('"'))
    assert len(raw_ids) == 1146
    files = list(REPORTS.glob("m23_1_*")) + [REPORTS / "m24_proposed_domain_specialization_protocol.json", REPORTS / "M23_1_leaderboard_temporal_domain_audit.md"]
    for p in files:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        # No patient identifier appears in committed reports.
        for pid in raw_ids:
            if pid in text:
                raise AssertionError(f"Patient identifier leaked in {p.name}")
        # No 16-char lowercase hex token (ID format) present.
        tokens = set(re.findall(r"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])", text))
        assert not (tokens & raw_ids), p.name


def test_deterministic_report_regeneration_contract() -> None:
    # Report hashes recorded in runtime manifest match current deterministic reports.
    rt = _load("m23_1_runtime_resources.json")
    for rel, h in rt["report_hashes_sha256"].items():
        assert sha256_file(REPO / rel) == h
    # Pure synthesis functions reproduce identical canonical JSON across calls.
    from types import SimpleNamespace
    from novartis_pfs.m23_1.config import config_fingerprint
    from novartis_pfs.m23_1.stage_c import _adversarial_tests
    from novartis_pfs.m23_1.stage_h import build_stage_h
    cfg, sha = load_m23_1_config(REPO / M23_1_CONFIG_PATH)
    ctx = SimpleNamespace(config=cfg, config_sha=sha, fingerprint=config_fingerprint(sha))
    a1 = canonical_json(_adversarial_tests())
    a2 = canonical_json(_adversarial_tests())
    assert a1 == a2
    h1 = canonical_json(build_stage_h(ctx)[1])
    h2 = canonical_json(build_stage_h(ctx)[1])
    assert h1 == h2

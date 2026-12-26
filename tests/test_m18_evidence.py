from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from novartis_pfs.m18.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALLOWED_STOP_CONDITIONS,
    FROZEN_ROBUSTNESS,
    M18B_IDS,
    M18C_IDS,
    SCHEDULE_STRESSES,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/m18_strategic_reset.json"
RUNTIME_PATH = ROOT / "reports/m18_runtime_resources.json"


def _load(name: str) -> dict:
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def test_all_expected_m18_deliverables_exist_and_config_hash_consistent() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config_sha = sha256_file(CONFIG_PATH)
    for rel in config["expected_deliverables"]:
        assert (ROOT / rel).is_file(), rel
    strategic = _load("m18_strategic_audit.json")
    runtime = _load("m18_runtime_resources.json")
    assert strategic["config_sha256"] == config_sha == runtime["config_sha256"]
    assert runtime["cpu_only"] is True and runtime["gpu_used"] is False and runtime["cuda_used"] is False
    assert runtime["kaggle_install_dependencies_empty"] is True
    assert runtime["new_dependencies_installed"] is False
    assert runtime["third_party_notebook_executed"] is False
    assert runtime["private_patient_level_artifacts_committed"] is False
    assert runtime["protected_evidence_verification"]["status"] == "PASS"
    assert runtime["protected_evidence_verification"]["preserved_tracked_files_checked"] == 326
    assert runtime["protected_evidence_verification"]["raw_csv_files_checked"] == 19
    assert runtime["protected_evidence_verification"]["private_m9_4b_artifacts_present_and_hash_verified"] == 4
    assert runtime["protected_evidence_verification"]["private_artifacts_hash_only_no_patient_content_parsed"] is True
    assert runtime["wall_seconds"] > 0
    assert runtime["peak_rss_kib"] > 0
    assert runtime["fresh_fit_run"]["wall_seconds"] > 0
    assert runtime["first_fold_runtime_seconds"]["M18B"] > 0
    assert runtime["first_fold_runtime_seconds"]["M18C"] > 0
    assert runtime["checkpoint_count"] >= 195


def test_reference_reconstruction_and_strategic_audit_fields() -> None:
    strategic = _load("m18_strategic_audit.json")
    ref = strategic["m18a_reference_reconstruction"]
    assert ref["status"] == "PASS"
    assert ref["all_reference_checks_passed"] is True
    assert ref["checks"] == {k: True for k in ref["checks"]}
    assert ref["m7_component_checkpoints_verified"] == 45
    assert ref["k03_schedule_caches_verified"] == 15
    assert abs(ref["reconstructed_clean_primary"] - 0.649927529242) <= 1e-9
    assert abs(ref["reconstructed_clean_repeat_means"]["2027"] - 0.656512461210) <= 1e-9
    assert ref["reconstructed_worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert abs(ref["reconstructed_worst_frozen_primary"] - 0.642222758886) <= 1e-9
    assert abs(ref["reconstructed_mean_frozen_primary"] - 0.647185483631) <= 1e-9
    assert ref["reconstructed_worst_schedule_scenario"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert abs(ref["reconstructed_worst_schedule_primary"] - 0.645894920163) <= 1e-8
    assert abs(ref["reconstructed_mean_schedule_primary"] - 0.648129485001) <= 1e-8
    assert strategic["m18a_validation_objective_reconsideration"]["historical_decisions_not_rewritten"] is True
    assert len(strategic["m18a_validation_objective_reconsideration"]["five_levels"]) == 5
    assert strategic["m18a_historical_opportunity_audit"]["summary"]["rows"] > 50


def test_validation_gap_opportunity_matrix_and_m17a_reconciliation() -> None:
    gap = _load("m18_validation_gap_analysis.json")
    assert len(gap["objective_levels"]) == 5
    assert gap["objective_levels"][-1]["observable_locally"] is False
    assert len(gap["historical_selection_gates_and_transfer_blind_spots"]) == 5
    assert gap["no_retroactive_rewrite"] is True
    with (ROOT / "reports/m18_historical_opportunity_matrix.csv").open(newline="", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    assert len(rows) > 100
    assert all("milestone" in r and "candidate_id" in r for r in rows)
    assert {"M7", "M8C.1-2", "M8C.3", "M8C.4", "M12C", "M13", "M14B", "M16.2"}.issubset(
        {r["milestone"] for r in rows}
    )
    md = (ROOT / "reports/M17A_1_protocol_reconciliation.md").read_text(encoding="utf-8")
    assert "E13" in md and "M17A_NOT_FEASIBLE_OR_BLOCKED" in md
    assert "at least five" in md and "not ten" in md
    assert "Partial public cohort availability is not automatically disqualifying" in md
    assert "10055012" in md and "10.17632/6xhbthd425.1" in md
    assert md.count("NOT_EVALUATED") >= 2
    assert "death-to-progression recoding is prohibited" in md


def test_adaptation_protocol_overlap_domain_results_and_bootstrap_evidence() -> None:
    protocol = _load("m18_adaptation_protocol.json")
    assert protocol["config_sha256"] == sha256_file(CONFIG_PATH)
    assert len(protocol["ordered_domains"]) == 10
    assert protocol["frozen_development_only"] is True
    assert protocol["no_actual_kaggle_target_data"] is True
    overlap = _load("m18_overlap_diagnostics.json")
    assert overlap["summary"]["ordered_domain_count"] == 10
    assert overlap["summary"]["domains_all_folds_adaptation_eligible"] == 8
    assert overlap["summary"]["global_least_ess_fraction"] is not None
    assert overlap["summary"]["global_least_ess_fraction"] < 0.5
    for dom, rec in overlap["domains"].items():
        assert rec["fold_count"] == 15
        assert "ess_fraction_min" in rec and "inadequate_folds" in rec
        for fd in rec["fold_diagnostics"]:
            q = fd["normalized_weights_quantiles"]
            assert q["min"] > 0.0 and q["max"] > 0.0
            assert fd["discriminator_all_folds_converged"] is True
            assert "covariate_columns_used" in fd
            assert fd["normalized_weights_quantiles"]["mean"] == pytest.approx(1.0)
    assert overlap["domains"]["nsai_class_yes__to__nsai_class_no"]["all_folds_adaptation_eligible"] is False
    assert overlap["domains"]["initial_stage_below_IV__to__initial_stage_IV"]["all_folds_adaptation_eligible"] is False
    results = _load("m18_domain_transfer_results.json")
    assert results["domain_count"] == 10
    assert len(results["reference_models"]) == len(M18B_IDS) == 7
    assert set(results["qualifications"]) == {"B_ADAPT1_WEIGHTED_AFT", "B_ADAPT2_WEIGHTED_RANK"}
    for cand, q in results["qualifications"].items():
        assert q["qualified"] is False
        assert q["overlap_and_numerical_safeguards_passed"] is True
        assert q["equal_domain_macro_average_improvement"] < 0.0
        assert q["worst_eligible_domain_improvement"] < -0.015
        assert len(q["eligible_ordered_domains"]) == 8
    for dom, rec in results["domains"].items():
        assert rec["folds_expected"] == 15
        assert rec["support_adequate_all_folds"] is True
        assert len(rec["fold_metrics"]) == 15
    boot = _load("m18_adaptation_paired_comparisons.json")
    assert boot["bootstrap_resamples"] == 2000 and boot["bootstrap_seed"] == 3201
    assert boot["valid_macro_replicates"] if "valid_macro_replicates" in boot else True
    assert len(boot["comparisons"]) == 10
    for comp in boot["comparisons"]:
        assert comp["valid_replicates"] > 0
        assert comp["bootstrap_ci95_low"] <= comp["bootstrap_ci95_high"]
    assert "bootstrap_probability_delta_gt_zero_not_posterior" in boot["comparisons"][0]


def test_robust_ranking_objective_and_environment_results() -> None:
    verification = _load("m18_robust_objective_verification.json")
    assert verification["all_checks_passed"] is True
    assert all(v["passed"] for v in verification["gradient_checks"].values())
    env = _load("m18_environment_learning_results.json")
    assert env["objective_verification_all_checks_passed"] is True
    assert env["panel"] == list(M18C_IDS)
    assert set(env["candidate_assessments"]) == set(M18C_IDS)
    ref = env["candidate_assessments"]["REF_K03"]
    assert abs(ref["clean_primary_c_index"] - 0.649927529242) <= 1e-9
    assert ref["qualified_any_route"] is False
    for cid, a in env["candidate_assessments"].items():
        if cid in ("REF_K03", "CTRL_UNIFORM_RANK_TRANSFER"):
            continue
        assert a["qualified_any_route"] is False, cid
        assert a["route_A_general_discrimination"]["passed"] is False
        assert a["route_B_population_shift_robustness"]["passed"] is False
    # K03-replacement candidates have tiny improvements but below prospective thresholds.
    bal = env["candidate_assessments"]["M18_K03_BALANCED_COMPONENT_C"]
    assert abs(bal["clean_delta_vs_k03"]) < 0.001
    assert abs(bal["macro_domain_delta_vs_k03"]) < 0.001
    assert len(env["environment_results"]) == 6
    for cid in M18C_IDS:
        assert env["environment_results"][cid]["environment_count"] == 10
        assert len(env["environment_results"][cid]["environment_primaries"]) == 10
    assert env["environment_training_diagnostics"]["summary_by_objective"]["balanced"]["environment_count_min"] == 10
    assert env["environment_training_diagnostics"]["summary_by_objective"]["worst_env"]["environment_count_max"] == 10
    for kind in ("uniform", "balanced", "worst_env"):
        per_env = env["environment_training_diagnostics"]["summary_by_objective"][kind]["per_environment"]
        assert len(per_env) == 10
        assert all(v["min_comparable_pairs"] >= 100 for v in per_env.values())


def test_c_robustness_paired_and_complementarity_reports() -> None:
    robust = _load("m18_robustness_results.json")
    assert tuple(robust["frozen_robustness_scenarios"]) == tuple(FROZEN_ROBUSTNESS)
    assert tuple(robust["schedule_stress_scenarios"]) == tuple(SCHEDULE_STRESSES)
    assert robust["frozen_robustness_scenarios"] == list(FROZEN_ROBUSTNESS) and len(FROZEN_ROBUSTNESS) == 13
    assert len(robust["all_robustness_scenarios"]) == 19
    assert len(ALL_ROBUSTNESS_SCENARIOS) == 19
    for cid in M18C_IDS:
        rec = robust["scenario_results_by_candidate"][cid]
        assert len(rec["scenario_primaries"]) == 26
        assert len(rec["scenario_deltas_vs_k03"]) == 26
        assert "frozen_13_worst_delta" in rec["category_deltas_vs_k03"]
        assert "schedule_7_mean_delta" in rec["category_deltas_vs_k03"]
    paired = _load("m18_paired_comparisons.json")
    clean_boot = paired["clean_primary_bootstrap"]
    assert clean_boot["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert clean_boot["bootstrap_protocol"]["seed"] == 3201
    assert clean_boot["bootstrap_protocol"]["valid_replicates"] == 2000
    assert len(clean_boot["comparisons"]) == 9
    for comp in clean_boot["comparisons"]:
        assert comp["bootstrap_delta_ci_95_low"] <= comp["bootstrap_delta_ci_95_high"]
    assert paired["macro_domain_bootstrap"]["bootstrap_resamples"] == 2000
    assert paired["macro_domain_bootstrap"]["domain_count"] == 10
    comp = _load("m18_complementarity.json")
    assert comp["primary_reference"] == "REF_K03"
    assert set(comp["by_candidate"]) == set(M18C_IDS) - {"REF_K03"}
    for rec in comp["by_candidate"].values():
        assert rec["fold_count"] == 15
        assert rec["total_comparable_pairs"] > 0


def test_public_notebook_integrated_audit_and_proposal() -> None:
    audit = _load("m18_public_notebook_integrated_audit.json")
    src = audit["source_availability"]
    assert src["available_locally"] is True
    assert src["status"] == "AVAILABLE_LOCAL_VERIFIED"
    assert src["observed_sha256"] == src["expected_sha256"] == "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"
    assert src["hash_discrepancy"] is False
    assert src["executed_by_executor"] is False and src["file_unmodified"] is True
    assert src["prior_detailed_audit_sha256"] == sha256_file(ROOT / "reports/m18d_static_methodology_audit.json")
    assert audit["audit_decision"]["not_adopted"] is True
    assert audit["audit_decision"]["notebook_executed"] is False
    assert len(audit["interactions_never_evaluated_in_project"]) >= 4
    proposal = _load("m18_public_notebook_benchmark_proposal.json")
    assert proposal["status"] == "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED"
    contract = proposal["dependency_contract"]
    assert contract["cpu_only"] is True
    assert contract["kaggle_install_dependencies"] == []
    assert contract["allowed_runtime_packages"] == ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]
    assert contract["no_external_checkpoints_weights_or_downloads"] is True
    assert proposal["authorization_required"]
    excluded = " ".join(proposal["excluded_ranking_list_confirmed"])
    assert "leaderboard_optimized_constants" in excluded
    assert "hidden_score_inference" in excluded
    assert "runtime_package_installations" in excluded
    assert proposal["proposed_evaluation_protocol_if_authorized"]["fail_closed"] is True
    assert len(proposal["clean_architecture_specification"]["matched_controls"]) >= 5


def test_candidate_comparison_csv_decision_and_future_roadmap() -> None:
    with (ROOT / "reports/m18_candidate_comparison.csv").open(newline="", encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    ids = {r["candidate_id"] for r in rows}
    assert set(M18B_IDS).issubset(ids)
    assert set(M18C_IDS).issubset(ids)
    assert any(r["panel"] == "M18B" for r in rows)
    assert any(r["panel"] == "M18C" for r in rows)
    strategic = _load("m18_strategic_audit.json")
    decision = strategic["m18e_decision"]
    assert decision["principal_final_status"] == "M18_NO_QUALIFIED_RESEARCH_DIRECTION"
    assert decision["principal_final_status"] in ALLOWED_STOP_CONDITIONS
    assert decision["M18B_qualified_adaptation_candidates"] == []
    assert decision["M18C_qualified_robust_models"] == []
    assert decision["source_availability_status"] == "AVAILABLE_LOCAL_VERIFIED"
    ev = decision["evidence_classification"]
    for key in (
        "confirmed_negative_results", "inadequate_statistical_support",
        "insufficient_covariate_overlap", "positive_matched_control_evidence",
        "positive_registry_wide_evidence", "positive_population_shift_proxy_evidence",
        "untested_hypotheses",
    ):
        assert key in ev and isinstance(ev[key], list)
    assert decision["no_proxy_domain_to_trial_claim"] is True
    assert decision["no_automatic_promotion_or_next_milestone"] is True
    assert len(decision["future_direction_evaluation"]) == 5
    md = (ROOT / "reports/M18_strategic_reset_and_domain_shift.md").read_text(encoding="utf-8")
    assert "M18_NO_QUALIFIED_RESEARCH_DIRECTION" in md
    assert "AVAILABLE_LOCAL_VERIFIED" in md
    assert "M18D_SOURCE_NOT_AVAILABLE_OWNER_ACTION_REQUIRED" in md  # recorded as not triggered


def test_committed_m18_reports_have_no_patient_level_identifiers_or_predictions() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    files = [p for p in (ROOT / "reports").glob("m18_*") if p.is_file()]
    files += [ROOT / "reports" / "M18_strategic_reset_and_domain_shift.md", ROOT / "reports" / "M17A_1_protocol_reconciliation.md"]
    assert len(files) >= 17
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert '"target_validation_ids"' not in text, path.name
        assert '"val_ids"' not in text, path.name
        assert '"USUBJID":' not in text, path.name
        assert '"clean_predictions":' not in text, path.name
        assert '"predictions": {' not in text or path.name in ("m18_public_notebook_integrated_audit.json",), path.name
    # Third-party notebook remains unmodified/uncommitted and .gitignore unchanged.
    notebook = ROOT / config["m18d"]["local_path"]
    assert sha256_file(notebook) == config["m18d"]["expected_sha256"]
    assert sha256_file(ROOT / ".gitignore") == "ec86260c826a35ae4e65b90b85d60f6cf44b5251548fd290b40989e323165e86"
    import subprocess
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", config["m18d"]["local_path"]],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert tracked.returncode != 0

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m26.config import (
    ALL_SCENARIOS_30,
    ENSEMBLE_NEW_COMPONENTS,
    EXPERIMENTAL_IDS,
    M26_CONFIG_FILE_SHA256,
    M26_CONFIG_PATH,
    M26_STARTING_CHECKPOINT,
    PANEL_IDS,
    PRIMARY_CANDIDATE,
    PRIMARY_REFERENCE,
    SECONDARY_REFERENCE,
    load_m26_config,
)
from novartis_pfs.governance.release_registry import verify_release_registry

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REQUIRED_REPORTS = (
    "reports/m26_novelty_audit.json",
    "reports/m26_reference_verification.json",
    "reports/m26_mathematical_specification.md",
    "reports/m26_numerical_verification.json",
    "reports/m26_interval_support.json",
    "reports/m26_hazard_diagnostics.json",
    "reports/m26_pairwise_functional_diagnostics.json",
    "reports/m26_time_bin_decomposition.json",
    "reports/m26_tail_sensitivity.json",
    "reports/m26_censoring_sensitivity.json",
    "reports/m26_cv_results.json",
    "reports/m26_paired_comparisons.json",
    "reports/m26_complementarity.json",
    "reports/m26_robustness_results.json",
    "reports/m26_runtime_resources.json",
    "reports/m26_candidate_comparison.csv",
    "reports/M26_time_dependent_integrated_pairwise_ranking.md",
    "reports/m26_protected_evidence.json",
)


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_required_deliverables_exist_and_config_identity_locked() -> None:
    cfg, sha = load_m26_config(ROOT / M26_CONFIG_PATH)
    assert sha == M26_CONFIG_FILE_SHA256
    assert cfg["starting_checkpoint"] == M26_STARTING_CHECKPOINT
    assert cfg["milestone"] == "M26"
    for rel in REQUIRED_REPORTS:
        assert (ROOT / rel).is_file(), rel
    for rel in (
        "src/novartis_pfs/m26/__init__.py",
        "src/novartis_pfs/m26/config.py",
        "src/novartis_pfs/m26/exposure.py",
        "src/novartis_pfs/m26/hazards.py",
        "src/novartis_pfs/m26/pairwise.py",
        "src/novartis_pfs/m26/normalization.py",
        "src/novartis_pfs/m26/verification.py",
        "src/novartis_pfs/m26/diagnostics.py",
        "src/novartis_pfs/m26/reference.py",
        "src/novartis_pfs/m26/store.py",
        "src/novartis_pfs/m26/runner.py",
        "scripts/run_m26_campaign.py",
    ):
        assert (ROOT / rel).is_file(), rel
    novelty = _load("m26_novelty_audit.json")
    assert novelty["duplication_assessment"]["equivalent_full_mechanism_previously_tested"] is False
    assert novelty["duplication_assessment"]["duplication_launch_decision"] == "PROCEED_WITH_M26_LOCKED_CAMPAIGN"
    assert "m13_misrepresentation_warning" in novelty["duplication_assessment"]
    math_spec = (REPORTS / "m26_mathematical_specification.md").read_text(encoding="utf-8")
    assert sha in math_spec
    assert "tanh((x_i' beta - x_j' beta)/2)" in math_spec
    assert "zero-sum" in math_spec


def test_reference_verification_and_numerical_verification_evidence() -> None:
    ref = _load("m26_reference_verification.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    k03 = ref["verified_reconstructions"]["REF_K03"]
    p3 = ref["verified_reconstructions"]["REF_K05_P3"]
    assert abs(k03["reconstructed_clean_primary"] - 0.6499275292421289) <= 1e-12
    assert k03["abs_diff"] == 0.0 and k03["max_abs_fold_score_diff_vs_accepted"] == 0.0
    assert abs(k03["worst_frozen_primary"] - 0.642222758886) <= 1e-9
    assert abs(k03["mean_frozen_primary"] - 0.647185483631) <= 1e-9
    assert abs(k03["worst_schedule_primary"] - 0.645894920163) <= 1e-9
    assert abs(k03["mean_schedule_primary"] - 0.648129485001) <= 1e-9
    assert abs(p3["reconstructed_clean_primary"] - 0.6521840059161509) <= 1e-9
    assert p3["abs_diff"] <= 1e-9
    assert p3["max_abs_prediction_diff_vs_M25R2_artifacts_24_scenarios"] <= 1e-9
    assert p3["m25r2_artifact_folds_compared"] == 15
    num = _load("m26_numerical_verification.json")
    assert num["all_checks_passed"] is True
    assert num["check_count"] == 28 and num["failed_checks"] == []
    assert num["checks"]["04_analytical_gradient_finite_difference"]["max_scale_aware_error"] <= 1e-6
    assert num["checks"]["08_ph_analytic_identity"]["max_abs_general_vs_tanh"] <= 1e-10
    assert num["checks"]["14_exact_rmst_vs_quadrature"]["max_abs_error_vs_quad"] <= 1e-10
    assert num["checks"]["15_exact_pair_functional_vs_quadrature"]["max_abs_error_infinite_vs_quad"] <= 1e-10
    assert num["extra_diagnostics"]["permuted_time_interaction_negative_control"]["permuted_interaction_eliminated"] is True
    assert num["extra_diagnostics"]["permuted_time_interaction_negative_control"]["used_for_hyperparameter_optimization"] is False
    ints = _load("m26_interval_support.json")
    assert ints["all_folds_supported"] is True and ints["fold_count"] == 15
    assert all(v["supported"] for v in ints["folds"].values())
    assert all(v >= 20 for v in ints["min_events_by_interval_across_folds"].values())


def test_clean_cv_panel_all_15_folds_and_paired_bootstrap_evidence() -> None:
    cfg, sha = load_m26_config(ROOT / M26_CONFIG_PATH)
    cv = _load("m26_cv_results.json")
    assert cv["all_15_outer_folds_complete"] is True and cv["fold_count"] == 15
    assert len(cv["rows"]) == 11
    assert [r["candidate_id"] for r in cv["rows"]] == list(PANEL_IDS)
    assert [r["panel_row"] for r in cv["rows"]] == list(range(1, 12))
    for row in cv["rows"]:
        assert row["fold_count"] == 15 and row["repeat_count"] == 3
        assert len(row["fold_scores"]) == 15
        assert sum(1 for k in row["fold_scores"] if k.startswith("2027:")) == 5
        assert np.isfinite(row["clean_primary"])
        assert row["clean_primary"] == pytest.approx(float(np.mean([row["fold_scores"][k] for k in row["fold_scores"]])), abs=1e-12)
        assert 0.0 <= row["prediction_tie_statistics_clean"]["prediction_tie_fraction"]["mean"] <= 1.0
        assert row["prediction_tie_statistics_clean"]["normalization_induced_tie_fraction_comparable"]["mean"] >= 0.0
    by_id = {r["candidate_id"]: r for r in cv["rows"]}
    assert by_id["REF_K03"]["clean_primary"] == 0.6499275292421289
    assert by_id["REF_K05_P3"]["clean_primary"] == 0.6521840059161509
    assert by_id[PRIMARY_CANDIDATE]["clean_primary"] == pytest.approx(0.649974906060, abs=1e-9)
    assert by_id[PRIMARY_CANDIDATE]["paired_vs_REF_K05_P3"]["observed_primary_delta"] < 0.0
    paired = _load("m26_paired_comparisons.json")
    assert len(paired["comparisons"]) == 24
    keys = {f"{c['candidate']}__vs__{c['comparator']}" for c in paired["comparisons"]}
    for cid in EXPERIMENTAL_IDS:
        assert f"{cid}__vs__{PRIMARY_REFERENCE}" in keys
        assert f"{cid}__vs__{SECONDARY_REFERENCE}" in keys
    for cand, ref in (
        ("M26_TV_PAIR_FINITE", "M26_TV_RMST"),
        ("M26_TV_PAIR", "M26_PH_PAIR"),
        ("M26_TV_PAIR", "M26_TV_PAIR_FINITE"),
        ("M26_ENS_TV_PAIR", "M26_ENS_PH_PAIR"),
        ("M26_ENS_TV_PAIR_FINITE", "M26_ENS_TV_RMST"),
        ("M26_PH_RISK", "M26_PH_PAIR"),
    ):
        assert f"{cand}__vs__{ref}" in keys
    boot = paired["bootstrap"]
    assert boot["replicates"] == 2000 and boot["seed"] == 3201
    assert boot["valid_replicates"] == 2000 and boot["invalid_or_skipped_replicates"] == 0
    assert boot["common_weights_across_candidates_folds_repeats"] is True
    assert boot["fixed_oof_no_refit"] is True
    assert boot["frequencies_not_posterior_probabilities"] is True
    for cmp_entry in paired["comparisons"]:
        b = cmp_entry["bootstrap"]
        assert b["valid_replicates"] == 2000
        assert b["bootstrap_two_sided_95ci_low"] <= b["bootstrap_two_sided_95ci_high"]
        assert cmp_entry["comparable_pair_instances_total"] == 183536
        assert "recovered_equivalent_pairs" in cmp_entry and "lost_equivalent_pairs" in cmp_entry
        assert "within_fold_spearman_mean" in cmp_entry and "within_fold_kendall_tau_b_mean" in cmp_entry
        assert "pair_ranking_disagreement_fraction" in cmp_entry
        assert "prediction_tie_fraction" in cmp_entry["candidate_clean_tie_statistics"]
        assert "normalization_induced_tie_fraction_comparable" in cmp_entry["candidate_clean_tie_statistics"]
    ph = paired["ph_ordering_identity"]
    assert ph["all_folds_passed"] is True
    assert ph["max_abs_matrix_diff"] <= 1e-9 and ph["max_abs_score_diff"] <= 1e-9
    assert len(ph["fold_records"]) == 15
    assert all(not r["ordering"]["material_discrepancy"] for r in ph["fold_records"])
    assert all(r["ordering"]["lp_pair_rank_inversions"] == 0 for r in ph["fold_records"])
    assert by_id["M26_PH_RISK"]["clean_primary"] == by_id["M26_PH_PAIR"]["clean_primary"]


def test_mechanistic_decision_robustness_and_diagnostics_evidence() -> None:
    paired = _load("m26_paired_comparisons.json")
    dec = paired["decision"]
    assert dec["principal_status"] == "M26_NEGATIVE_OR_INCONCLUSIVE_RESULT"
    assert dec["route_pass_qualifies_only_for_architect_review_not_promotion"] is True
    assert dec["automatic_promotion"] is False
    routes = dec["primary_candidate_routes"]
    assert routes["route_a_pass"] is False and routes["route_b_pass"] is False
    assert routes["failed_route_a_gates"]
    assert routes["failed_route_b_gates"]
    mech = dec["mechanistic_evidence"]
    assert mech["finite_horizon_pair_vs_matched_rmst"]["passed"] is False
    assert mech["time_dependent_vs_proportional"]["passed"] is False
    assert mech["time_dependent_vs_proportional"]["stable_departure_from_proportionality"] is True
    assert mech["exploratory_when_bootstrap_ci_includes_zero"] is True
    assert "secondary_comparisons" in mech
    rob = _load("m26_robustness_results.json")
    assert rob["declared_scenario_count"] == 30
    assert set(rob["declared_scenario_sets"]["frozen_robustness_13"]) == {
        "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
        "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
        "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    }
    assert rob["unique_effective_scenario_count"] == 23
    mism = rob["predeclaration_classification_mismatches"]
    assert mism["locked_unique_frozen_equals_actual"] is True
    assert mism["locked_unique_schedule_equals_actual"] is True
    assert mism["locked_unique_m12c_equals_actual"] is False
    assert rob["structural_no_op_scenarios"] == [
        "M12C_S_CM_DETAIL_ABSENT", "M12C_S_MH_DETAIL_ABSENT", "M12C_S_TOX_DETAIL_UNAVAILABLE", "S01", "S04"
    ]
    assert rob["duplicate_scenarios"] == {
        "M12C_S_PRIOR_MODALITIES_UNAVAILABLE": "S05e_prior_history_absent",
        "SCHED_COMPLETE_QOL_DROPOUT": "S05b_qol_absent",
    }
    assert set(rob["effective_scenarios"]) == set(ALL_SCENARIOS_30) - set(rob["structural_no_op_scenarios"]) - set(rob["duplicate_scenarios"])
    assert len(rob["scenario_primaries_by_panel_row"]) == 11
    for rid in PANEL_IDS:
        assert len(rob["scenario_primaries_by_panel_row"][rid]) == 31
        assert np.isfinite(rob["scenario_primaries_by_panel_row"][rid]["clean"])
    hz = _load("m26_hazard_diagnostics.json")
    assert hz["model_convergence"]["all_ph_and_tv_converged"] is True
    assert hz["model_convergence"]["max_ph_gradient_abs"] <= 1e-4
    assert hz["model_convergence"]["max_tv_gradient_abs"] <= 1e-4
    assert hz["negative_control_permuted_time_interaction_real_folds"]["used_for_hyperparameter_optimization"] is False
    assert "ecog_worst" in hz["time_dependent_effects_summary"]
    assert "metastatic_site_count" in hz["time_dependent_effects_summary"]
    pd = _load("m26_pairwise_functional_diagnostics.json")
    assert pd["ph_identity"]["all_folds_passed"] is True
    cross = pd["survival_crossing_and_hazard_order_aggregate"]
    assert cross["query_reference_pair_instances_15fold"] > 0
    assert 0.0 <= cross["crossing_within_supported_followup_fraction"] <= 1.0
    assert 0.0 <= cross["model_extrapolated_crossing_fraction"] <= 1.0
    nt = pd["non_transitivity_aggregate"]
    assert nt["sampled_triple_instances_total"] > 0
    assert 0.0 <= nt["cyclic_fraction_pooled_fold_instances"] <= 1.0
    assert 0.0 <= nt["pair_direct_vs_scalar_disagreement_fraction_weighted"] <= 1.0
    tail = _load("m26_tail_sensitivity.json")
    assert tail["aggregate_over_folds"]["mean_abs_tail_delta"]["mean_over_folds"] > 0.0
    assert 0.0 <= tail["aggregate_over_folds"]["mean_unresolved_pair_mass_at_631"]["mean_over_folds"] <= 1.0
    cens = _load("m26_censoring_sensitivity.json")
    assert cens["support_limitations"]["censoring_KM_min_over_training_censor_times_observed_zero"] is True
    assert cens["aggregate_over_folds"]["infinite_pair_weight_ess_fraction"]["mean_over_folds"] < 0.1
    assert cens["distinction"]["observed_comparable_pair_concordance"].startswith("Official C-index")
    tb = _load("m26_time_bin_decomposition.json")
    assert "M26_TV_PAIR_FINITE__vs__M26_TV_RMST" in tb["comparisons"]
    for bin_name in ("all_bins", "early_le_365", "intermediate_366_730", "late_gt_730"):
        assert bin_name in tb["comparisons"]["M26_TV_PAIR_FINITE__vs__M26_TV_RMST"]["aggregate_over_15_fold_instances"]
    comp = _load("m26_complementarity.json")
    for ens in ENSEMBLE_NEW_COMPONENTS:
        assert ens in comp["ensemble_contribution_diagnostics_aggregate"]
        agg = comp["ensemble_contribution_diagnostics_aggregate"][ens]
        assert "covariance_share_base_term_with_ensemble" in agg
        assert "covariance_share_new_term_with_ensemble" in agg
    assert comp["within_fold_rank_agreement_summary"]["TV_RMST_vs_TV_PAIR"]["mean_spearman"] > 0.9
    assert comp["within_fold_rank_agreement_summary"]["TV_PAIR_vs_TV_PAIR_FINITE"]["mean_spearman"] > 0.9
    rt = _load("m26_runtime_resources.json")
    assert rt["status"] == "PASS" and rt["environment"]["cpu_only"] is True
    assert rt["environment"]["no_gpu_used"] is True
    assert rt["campaign_wall_seconds"] <= 3600
    assert rt["peak_rss_gib"] <= 3.0
    assert rt["budget_used_fraction"] <= 1.0
    assert rt["folds_executed"] == 15
    with (REPORTS / "m26_candidate_comparison.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 11
    assert [r["candidate_id"] for r in rows] == list(PANEL_IDS)
    assert rows[9]["candidate_id"] == PRIMARY_CANDIDATE
    assert float(rows[9]["delta_vs_REF_K05_P3"]) == pytest.approx(-0.002209099856, abs=1e-9)
    assert float(rows[9]["bootstrap_ci_low_vs_REF_K05_P3"]) <= 0.0 <= float(rows[9]["bootstrap_ci_high_vs_REF_K05_P3"])


def test_reports_aggregate_only_no_patient_identifiers_and_protected_evidence() -> None:
    # Read local IDs only for privacy scanning; IDs are never written to reports.
    ids: set[str] = set()
    for rel in ("data/train.csv", "data/test.csv"):
        p = ROOT / rel
        if p.is_file():
            with p.open(encoding="utf-8", newline="") as fh:
                header = fh.readline().rstrip("\n").split(",")
                idx = header.index("USUBJID") if "USUBJID" in header else None
                if idx is not None:
                    for line in fh:
                        parts = line.rstrip("\n").split(",")
                        if len(parts) > idx:
                            ids.add(parts[idx].strip('"'))
    assert len(ids) >= 974
    m26_report_paths = sorted(REPORTS.glob("m26_*")) + sorted(REPORTS.glob("M26_*"))
    assert m26_report_paths
    for p in m26_report_paths:
        text = p.read_text(encoding="utf-8", errors="ignore")
        hits = [x for x in ids if x in text]
        assert hits == [], p.name
        # Aggregate reports should not expose patient-keyed identifier fields.
        if p.suffix == ".json":
            payload = json.loads(text)
            flat = json.dumps(payload)
            assert '"USUBJID"' not in flat
    prot = _load("m26_protected_evidence.json")
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_files_present_unchanged"] is True
    assert prot["raw_csv_file_count"] == 19
    assert prot["third_party_notebook_unchanged"] is True
    assert prot["no_root_submission_csv"] is True
    assert prot["private_m9_4b_contents_parsed"] is False
    assert prot["unauthorized_changed_paths"] == []
    assert not (ROOT / "submission.csv").exists()
    # Live notebook registry unchanged and valid; no M26 notebook was produced.
    registry = verify_release_registry(ROOT)
    assert registry["status"] == "PASS" and registry["registered_entry_count"] == 16
    assert registry["tracked_notebook_count"] == 13
    assert not list(ROOT.glob("notebooks/**/*m26*"))
    # Raw CSVs count unchanged and no new dependencies declared in M26 config/runner.
    raw_csvs = sorted((ROOT / "data").rglob("*.csv"))
    assert len(raw_csvs) == 19
    # Dedicated governance verification command passes end-to-end.
    proc = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/verify_project_governance.py"), "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1000:] + proc.stdout[-1000:]
    payload = json.loads(proc.stdout)
    assert payload["status"] == "PASS" and payload["all_checks_passed"] is True
    assert payload["summary"]["migration_entries"] == 24
    assert payload["summary"]["registered_notebooks"] == 16
    assert payload["summary"]["onboarding_questions_answered"] == 20


def test_documentation_current_state_and_adr_updates() -> None:
    status = (ROOT / "docs/STATUS.md").read_text(encoding="utf-8")
    assert "M26" in status and "M26_NEGATIVE_OR_INCONCLUSIVE_RESULT" in status
    assert "245b94a2a69a4fa5017cf3d090fd8c6663e35ebda4dbfe437ade9286e946f991" in status
    assert "not authorized" in status.lower()
    decisions = (ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "### ADR-094 — M26" in decisions
    exp = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    assert "## M26 — Time-Dependent Integrated Pairwise Survival Ranking" in exp
    roadmap = (ROOT / "docs/ROADMAP.md").read_text(encoding="utf-8")
    assert "M26 note (2026-12-29)" in roadmap
    agents = (ROOT / "AGENTS.md").read_bytes()
    assert 12000 <= len(agents) <= 20000
    assert b"At present no M26 work is authorized" not in agents
    assert b"docs/STATUS.md" in agents
    md = (REPORTS / "M26_time_dependent_integrated_pairwise_ranking.md").read_text(encoding="utf-8")
    assert "M26_NEGATIVE_OR_INCONCLUSIVE_RESULT" in md
    assert "Route A" in md and "Route B" in md
    for token in ("REF_K05_P3", "M26_ENS_TV_PAIR", "M26_TV_PAIR_FINITE", "M26_TV_RMST"):
        assert token in md

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m33b.config import PANEL_IDS, REPORT_PATHS, STRESS_STATES, load_config, sha256_file
from novartis_pfs.m33b.evaluation import _h_unit_average

ROOT = Path(__file__).resolve().parents[1]
PATIENT_HEX_RE = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _load(name: str):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def test_all_required_reports_are_aggregate_only_and_privacy_clean():
    cfg, cfg_sha = load_config(repo_root=ROOT)
    assert cfg_sha == sha256_file(ROOT / "configs/m33b_temporal_survival_correction.json")
    assert len(REPORT_PATHS) == 10
    for rel in REPORT_PATHS:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
        text = p.read_text(encoding="utf-8")
        assert "USUBJID" not in text, rel
        assert PATIENT_HEX_RE.search(text) is None, rel
        assert all(ord(ch) >= 32 or ch in "\t\n\r" for ch in text), rel
    assert cfg["scope"]["aggregate_only_committed_reports"] is True
    assert cfg["scope"]["no_confirmation_access"] is True
    assert cfg["scope"]["no_hidden_test_access"] is True
    assert cfg["scope"]["no_submission"] is True
    assert cfg["scope"]["no_notebook_generation"] is True
    assert cfg["scope"]["no_m34_advancement"] is True


def test_candidate_comparison_csv_and_robustness_internal_consistency():
    import csv

    with (ROOT / "reports/m33b_candidate_comparison.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert [r["Candidate"] for r in rows] == list(PANEL_IDS)
    assert [r["Row"] for r in rows] == list("ABCDEFGH")
    robust = _load("m33b_robustness.json")
    assert robust["all_45_evaluated_states"] == list(STRESS_STATES)
    sp = robust["scenario_primaries_by_row"]
    assert len(sp) == 8 and all(len(sp[r]) == 45 for r in PANEL_IDS)
    # Independent aggregation oracle: primary = mean over 3 repeats of mean of 5 fold C-indices.
    for row in rows:
        rid = row["Candidate"]
        fs = robust["fold_scores_by_scenario"]["clean"][rid]
        assert len(fs) == 15
        rep_means = []
        for rep in (2027, 2028, 2029):
            vals = [v for k, v in fs.items() if int(k.split(":")[0]) == rep]
            assert len(vals) == 5
            rep_means.append(float(np.mean(vals)))
        independent = float(np.mean(rep_means))
        assert float(row["Clean C"]) == pytest.approx(independent, abs=5e-13)
        assert sp[rid]["clean"] == pytest.approx(independent, abs=5e-13)
        assert robust["row_summaries"][rid]["clean_primary"] == pytest.approx(independent, abs=5e-13)
        assert float(row["Clean delta vs REF_K06"]) == pytest.approx(
            independent - sp["REF_K06"]["clean"], abs=5e-13
        )
        transfer_obs = float(np.mean([sp[rid][s] - sp["REF_K06"][s] for s in robust["scenario_groups"]["transfer_proxy_8"]]))
        assert float(row["Transfer mean delta vs REF_K06"]) == pytest.approx(transfer_obs, abs=5e-13)
        schedule_obs = float(np.mean([sp[rid][s] - sp["REF_K06"][s] for s in robust["scenario_groups"]["schedule_7"]]))
        assert float(row["Mean schedule delta vs REF_K06"]) == pytest.approx(schedule_obs, abs=5e-13)
        assert float(row["Worst schedule delta vs REF_K06"]) == pytest.approx(
            min(sp[rid][s] - sp["REF_K06"][s] for s in robust["scenario_groups"]["schedule_7"]), abs=5e-13
        )
        frozen = robust["scenario_groups"]["frozen_13"]
        wf = min(sp[rid][s] for s in frozen) - min(sp["REF_K06"][s] for s in frozen)
        assert float(row["Worst frozen delta vs REF_K06"]) == pytest.approx(wf, abs=5e-13)


def test_paired_bootstrap_observed_consistency_and_h_mean_realizations_arithmetic():
    paired = _load("m33b_paired_comparisons.json")
    robust = _load("m33b_robustness.json")
    td = _load("m33b_temporal_destruction.json")
    rt = _load("m33b_runtime_integrity.json")
    boot = paired["bootstrap"]
    assert boot["replicates"] == 2000 and boot["valid_replicates"] == 2000
    assert boot["invalid_or_skipped_replicates"] == 0
    assert boot["common_weights_across_all_models_scenarios_folds_repeats"] is True
    sp = robust["scenario_primaries_by_row"]
    h_primary = sp["CTRL_TEMPORAL_DESTRUCTION"]["clean"]
    h_list = td["correction_control_performance"]["h_clean_realization_primaries"]
    assert len(h_list) == 20
    assert float(np.mean(h_list)) == pytest.approx(h_primary, abs=5e-13)
    assert paired["h_clean_realization_primaries"] == pytest.approx(h_list, abs=5e-13)
    summ = td["correction_control_performance"]["h_clean_summary"]
    assert summ["n"] == 20
    assert summ["mean"] == pytest.approx(float(np.mean(h_list)), abs=5e-13)
    assert summ["min"] == pytest.approx(float(np.min(h_list)), abs=5e-13)
    assert summ["max"] == pytest.approx(float(np.max(h_list)), abs=5e-13)
    assert summ["median"] == pytest.approx(float(np.median(h_list)), abs=5e-13)
    assert summ["iqr"] == pytest.approx(float(np.quantile(h_list, 0.75) - np.quantile(h_list, 0.25)), abs=5e-13)
    assert td["correction_control_performance"]["F_clean_primary"] == pytest.approx(sp["TEMPORAL_COMBINED"]["clean"], abs=5e-13)
    assert td["correction_control_performance"]["F_minus_mean_H"] == pytest.approx(
        sp["TEMPORAL_COMBINED"]["clean"] - float(np.mean(h_list)), abs=5e-13
    )
    assert td["correction_control_performance"]["F_realizations_exceeded"] == int(
        np.sum(sp["TEMPORAL_COMBINED"]["clean"] > np.asarray(h_list))
    )
    # Every required paired comparison and bootstrap interval matches scenario-wide observed values.
    by_interval = {(i["comparison_type"], i["candidate"], i.get("comparator")): i for i in boot["intervals"]}
    assert len(paired["comparisons"]) == 16
    for comp in paired["comparisons"]:
        cand, ref = comp["candidate"], comp["comparator"]
        obs = comp["candidate_clean_primary"] - comp["comparator_clean_primary"]
        assert comp["observed_primary_delta"] == pytest.approx(obs, abs=5e-13)
        assert comp["candidate_clean_primary"] == pytest.approx(sp[cand]["clean"], abs=5e-13)
        if ref in sp:
            assert comp["comparator_clean_primary"] == pytest.approx(sp[ref]["clean"], abs=5e-13)
            assert obs == pytest.approx(sp[cand]["clean"] - sp[ref]["clean"], abs=5e-13)
        iv = by_interval[("clean_delta", cand, ref)]
        assert iv["observed"] == pytest.approx(obs, abs=5e-13)
        assert iv["requested_replicates"] == 2000 and iv["valid_replicates"] == 2000
        assert iv["invalid_or_skipped_replicates"] == 0
        assert iv["bootstrap_ci_95_low"] <= iv["bootstrap_ci_95_high"]
        if ref in sp:
            tr_obs = float(np.mean([sp[cand][s] - sp[ref][s] for s in robust["scenario_groups"]["transfer_proxy_8"]]))
            assert comp["transfer_proxy_mean_delta_observed"] == pytest.approx(tr_obs, abs=5e-13)
            assert comp["bootstrap_transfer_mean_delta"]["observed"] == pytest.approx(tr_obs, abs=5e-13)
        else:
            assert comp["bootstrap_transfer_mean_delta"]["observed"] == pytest.approx(
                comp["transfer_proxy_mean_delta_observed"], abs=5e-13
            )
    h_iv = by_interval[("clean_primary_absolute", "CTRL_TEMPORAL_DESTRUCTION", None)]
    assert h_iv["observed"] == pytest.approx(h_primary, abs=5e-13)
    fh = next(c for c in paired["comparisons"] if c["candidate"] == "TEMPORAL_COMBINED" and c["comparator"] == "CTRL_TEMPORAL_DESTRUCTION")
    assert fh["temporal_destruction_comparison"]["control_mean"] == pytest.approx(float(np.mean(h_list)), abs=5e-13)
    assert fh["temporal_destruction_comparison"]["difference_against_mean_disrupted_control"] == pytest.approx(
        sp["TEMPORAL_COMBINED"]["clean"] - float(np.mean(h_list)), abs=5e-13
    )
    # Mean-over-realizations bootstrap unit arithmetic equals per-realization concordance mean.
    a_idx = np.array([0, 0, 1, 1, 2])
    b_idx = np.array([1, 2, 2, 3, 3])
    harr = np.array([
        [0.9, 0.8, 0.7, 0.6],
        [0.2, 0.4, 0.1, 0.5],
    ])
    units = _h_unit_average(harr, a_idx, b_idx)
    avg_units = []
    for k in range(harr.shape[0]):
        diff = harr[k, a_idx] - harr[k, b_idx]
        avg_units.append((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float))
    assert np.array_equal(units, np.mean(np.stack(avg_units), axis=0))
    assert rt["temporal_destruction_reporting_arithmetic"]["bootstrap_h_observed_matches_primary"] is True
    assert rt["temporal_destruction_reporting_arithmetic"]["F_minus_mean_H_matches_arithmetic"] is True


def test_qualification_decision_matches_locked_precedence_and_checks():
    cfg, _ = load_config(repo_root=ROOT)
    dec = _load("m33b_qualification_decision.json")
    rt = _load("m33b_runtime_integrity.json")
    sup = _load("m33b_feature_support.json")
    assert dec["status_token"] == dec["final_scientific_status"] == rt["status_token"] == rt["final_status"]
    assert dec["final_scientific_status"] in {
        "M33B_TEMPORAL_PREDICTIVE_SIGNAL_IDENTIFIED",
        "M33B_SECONDARY_TEMPORAL_SIGNAL_REQUIRES_REVIEW",
        "M33B_DISTINCT_INFORMATION_WITHOUT_COMPETITIVE_GAIN",
        "M33B_TEMPORAL_SIGNAL_EXPLAINED_BY_CONTROLS",
        "M33B_PARTIAL_CAMPAIGN_RESUMABLE",
        "M33B_BLOCKED_INTEGRITY_OR_RUNTIME",
    }
    assert dec["status_precedence"] == cfg["status_precedence"]
    assert dec["G_available"] == sup["excess_support_gate"]["passes"] is True
    assert dec["integrity_failures"] == [] and rt["integrity_failures"] == []
    assert dec["primary_candidate_all_checks_pass"] is bool(all(v["passed"] for v in dec["primary_candidate_checks"].values()))
    assert dec["secondary_candidates_passing"] == [
        k for k in ("TEMPORAL_P07", "TEMPORAL_P01", "TEMPORAL_EXCESS")
        if dec["secondary_candidates"][k]["passed"]
    ]
    # Expected locked empirical outcome under the predeclared precedence.
    assert dec["final_scientific_status"] == "M33B_DISTINCT_INFORMATION_WITHOUT_COMPETITIVE_GAIN"
    assert dec["primary_candidate_all_checks_pass"] is False
    assert dec["secondary_candidates_passing"] == []
    assert dec["temporal_signal_explained_by_controls"] is False
    assert dec["no_automatic_promotion"] is True and dec["automatic_k07_authorization"] is False
    assert dec["no_notebook_or_submission"] is True
    assert dec["negative_result_not_proof_of_equivalence"] is True


def test_runtime_integrity_reports_all_mandatory_checks_and_resource_budgets():
    rt = _load("m33b_runtime_integrity.json")
    assert rt["integrity_failures"] == []
    assert rt["privacy_scan"]["clean"] is True and rt["privacy_scan"]["standalone_16hex_identifier_hits"] == 0
    assert rt["protected_evidence"]["status"] == "PASS"
    assert rt["protected_evidence"]["raw_csv_unchanged"] is True
    assert rt["protected_evidence"]["raw_csv_count"] == 19
    assert rt["protected_evidence"]["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert rt["protected_evidence"]["root_submission_csv_absent"] is True
    assert rt["protected_evidence"]["third_party_notebook_unchanged"] is True
    run = rt["runtime"]
    assert run["cpu_only"] if "cpu_only" in run else rt["cpu_only"] is True
    assert rt["cpu_only"] is True and rt["no_gpu"] is True and rt["no_new_dependencies"] is True
    assert rt["environment_modified"] is False
    assert rt["no_confirmation_or_hidden_access"] is True and rt["no_full_data_refit"] is True
    assert rt["no_notebook_or_submission"] is True
    assert run["wall_seconds"] <= run["wall_budget_seconds"] == 2400
    assert run["peak_rss_gib"] <= run["hard_rss_gib"] == 10.0
    assert run["within_wall_budget"] is True and run["within_hard_rss_limit"] is True and run["within_target_rss"] is True
    assert run["max_cpu_threads"] == 4
    assert len(run["per_fold_timings"]) == 15
    assert all(not x["loaded_from_checkpoint"] for x in run["per_fold_timings"])
    synth = rt["synthetic_numerical_verification"]
    assert synth["status"] == "PASS" and synth["all_checks_passed"] is True
    assert all(v["status"] == "PASS" and v["all_checks_passed"] is True for v in synth["parts"].values())
    assert all(rt["stress_specific_checks"].values())
    assert all(rt["invariance_checks"].values())
    for key in ("DIAG_REMOVE_VS", "DIAG_REMOVE_ECOG", "DIAG_REMOVE_ECG"):
        checks = rt["modality_removal_checks"][key]
        bools = [v for v in checks.values() if isinstance(v, bool)]
        assert bools and all(bools), key
    assert rt["modality_removal_checks"]["DIAG_REMOVE_VS"]["max_abs_correction"] == 0.0

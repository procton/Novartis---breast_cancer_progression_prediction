from __future__ import annotations

import json
import math
import re
from pathlib import Path

from novartis_pfs.m23_1a.config import load_config, sha256_file

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_historical_correction_integrity_and_reports() -> None:
    cfg, sha = load_config(REPO / "configs/m23_1a_statistical_temporal_corrections.json")
    integ = _load("m23_1a_correction_integrity.json")
    assert integ["status"] == "PASS"
    assert integ["historical_files_byte_preserved"] is True
    assert integ["all_protected_historical_hashes_match"] is True
    for rel, rec in integ["protected_historical_hashes_verified"].items():
        assert rec["match"] is True
        assert sha256_file(REPO / rel) == rec["expected"]
    inv = integ["affected_historical_fields_and_code"]
    assert inv["historical_field_trial_sensitivity_to_registry_plus_minus_0_01_wrong_entries"] == 81
    assert inv["historical_markdown_wrong_sentence_present"] is True
    assert inv["historical_scope_rounding_interpretation_wrong"] is True
    assert inv["historical_stage_b_code_wrong_plus_minus_0_02"] is True
    assert inv["historical_reporting_code_wrong_sentence"] is True
    assert inv["example_historical_vs_correct"]["correct_registry_only_interval"] == [0.97, 0.99] or abs(inv["example_historical_vs_correct"]["correct_registry_only_interval"][0] - 0.97) < 1e-9
    alg = _load("m23_1a_corrected_leaderboard_algebra.json")
    assert alg["status"] == "PASS" and all(alg["checks"].values())
    assert alg["grid_counts"]["point_feasible"] == 79 and alg["grid_counts"]["point_impossible"] == 2
    md = (REPORTS / "M23_1a_statistical_erratum.md").read_text()
    for phrase in ("∓0.01", "±0.010", "2*0.005+0.01 = 0.02", "illustrative rounded", "no interpretation/status changes materially"):
        assert phrase.lower() in md.lower()


def test_joint_simulation_report_primary_complete_and_threshold_bounds() -> None:
    j = _load("m23_1a_joint_leaderboard_simulation.json")
    assert j["status"] == "PASS"
    cells = j["cells"]
    assert len(cells) == 100
    primary = [c for c in cells if c["group"] == "primary"]
    assert len(primary) == 24
    for c in primary:
        assert c["valid_replicates"] == 5000
        assert c["n_replicates_requested"] == 5000
        assert c["combined_score"]["mean_mc_se"] is not None
        for th, ev in c["threshold_exceedance_raw_strict_greater"].items():
            if ev["count"] == 0:
                assert ev["zero_exceedance_one_sided_95_upper_bound"] == abs(0.0) or math.isclose(ev["zero_exceedance_one_sided_95_upper_bound"], 1 - 0.05 ** (1 / 5000), abs_tol=1e-12)
        for th, ev in c["threshold_exceedance_rounded_display_half_up_2dp"].items():
            assert "rule" in ev
    for t, rec in j["scope"]["latent_theory_and_reference"].items():
        assert rec["verified_within_0.005"]
    # Important: high combinations can exceed .80 under stated synthetic assumptions
    c = next(x for x in primary if x["scenario_id"] == "PRIMARY_R0.70_T0.90")
    assert c["combined_score"]["mean"] > 0.78
    assert c["threshold_exceedance_raw_strict_greater"]["0.80"]["frequency"] > 0.1


def test_controlled_selection_report_checks() -> None:
    s = _load("m23_1a_controlled_selection_optimism.json")
    assert s["status"] == "PASS"
    assert s["scope"]["offline_synthetic_only_no_leaderboard_probing"] is True
    assert s["scope"]["fixed_a_b_across_correlation_settings"] is True
    # All requested correlations feasible or fallback recorded
    feas = s["scope"]["requested_feasibility_table"]
    assert len(feas) == 8
    assert all(x["feasibility"] in ("FEASIBLE", "INFEASIBLE_AT_FIXED_MARGINAL_SIGNAL") for x in feas)
    assert s["scope"]["simulated_correlation_grid"] == ([0.80, 0.90, 0.97, 0.99] if s["scope"]["any_requested_infeasible"] else [0.70, 0.90, 0.97, 0.99])
    # Calibrated signals fixed and feasible min corr < .70
    for k, cal in s["signal_calibrations"].items():
        assert 0.0 < cal["w_signal_variance_fraction"] < 0.70
        assert cal["b"] == 1.0
    assert len(s["settings"]) == 8
    for st in s["settings"]:
        assert st["valid_replicates"] == 500
        assert abs(st["achieved_total_prediction_correlations"]["registry_public_mean"] - st["requested_total_correlation"]) <= 0.03
        assert abs(st["achieved_total_prediction_correlations"]["trial_public_mean"] - st["requested_total_correlation"]) <= 0.03
        # marginal quality roughly target for both primary and secondary scenarios
        tgt = st["target_marginal_candidate_c_index"]
        assert abs(st["achieved_marginal_candidate_quality_public"]["registry_c_mean"] - tgt["registry"]) < 0.025
        assert abs(st["achieved_marginal_candidate_quality_public"]["trial_c_mean"] - tgt["trial"]) < 0.025
        for k, b in st["by_candidate_count"].items():
            # selection optimism grows with k; k=1 MC noise around 0
            if k == "k=1":
                assert abs(b["selection_optimism_public_minus_selected_eval_mean"]) < 0.02
            else:
                assert b["selection_optimism_public_minus_selected_eval_mean"] > 0.0
            for th, ev in b["threshold_exceedance"]["best_public_like_combined"].items():
                if ev["raw_exceedance_count"] == 0:
                    assert math.isclose(ev["raw_zero_exceedance_one_sided_95_upper_bound"], 1 - 0.05 ** (1 / 500), abs_tol=1e-12)


def test_temporal_policy_reports_and_actual_no_future_contamination() -> None:
    pol = _load("m23_1a_temporal_policy.json")
    assert len(pol["policies"]) == 6 and pol["production_code_modified"] is False
    imp = _load("m23_1a_temporal_policy_impact.json")
    assert imp["status"] == "PASS_WITH_DOCUMENTED_AMBIGUITY"
    assert imp["actual_development_future_information_rows"]["any_authorized_development_future_start_or_surgery_gt99"] is False
    assert imp["actual_development_future_information_rows"]["DT01_validation_passed"] is True
    assert imp["STAGEINITDAY_DT04"]["justified_bound"] == "<=99"
    assert imp["STAGEINITDAY_DT04"]["gt99_count"] == 0
    assert imp["STAGEINITDAY_DT04"]["positive_1_to_99_rejected"] is False
    assert imp["encoded_and_prediction_impact_status"].startswith("NOT_EVALUATED")
    pi = imp["policy_impact"]
    assert pi["A_strict_future_rejection"]["transfer_feature_impact"]["changed_feature_count"] == 0
    assert pi["B_missing_timing_unknown_start_exclusion"]["transfer_feature_impact"]["changed_feature_count"] == 34
    assert pi["B_missing_timing_unknown_start_exclusion"]["transfer_feature_impact"]["changed_patient_count"] == 34
    assert pi["C_response_reason_conservative_exclusion"]["transfer_feature_impact"]["changed_feature_count"] == 4
    assert pi["D_combined_conservative_sensitivity"]["transfer_feature_impact"]["changed_feature_count"] == 34
    for k, v in pi.items():
        assert v["transfer_feature_impact"]["prediction_rank_concordance_impact"] == "NOT_EVALUATED_NO_REFITTING_AUTHORIZED"
    adv = _load("m23_1a_temporal_adversarial_verification.json")
    assert adv["status"] == "PASS" and all(t["passed"] for t in adv["tests"].values())
    rt = _load("m23_1a_runtime_resources.json")
    assert rt["cpu_only"] is True and rt["gpu_used"] is False and rt["new_dependencies"] is False
    assert rt["peak_rss_gib"] < 2.0 and rt["wall_seconds"] < 1800
    assert rt["budget_utilized_fraction"] < 1.0
    for rel, h in rt["report_hashes_sha256"].items():
        assert sha256_file(REPO / rel) == h


def test_m23_1a_privacy_and_no_patient_ids() -> None:
    raw_ids = set()
    with (REPO / "data/train.csv").open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(","); idx = header.index("USUBJID")
        for line in f:
            cols = line.rstrip("\n").split(",")
            if len(cols) > idx: raw_ids.add(cols[idx].strip('"'))
    files = list(REPORTS.glob("m23_1a_*")) + [REPORTS / "M23_1a_statistical_erratum.md", REPORTS / "M23_1a_statistical_temporal_corrections.md"]
    for p in files:
        if not p.is_file(): continue
        txt = p.read_text(encoding="utf-8")
        assert not (set(re.findall(r"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])", txt)) & raw_ids), p.name

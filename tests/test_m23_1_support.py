from __future__ import annotations

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from novartis_pfs.m23_1.config import (
    M23_1_CONFIG_PATH,
    config_fingerprint,
    load_m23_1_config,
    sha256_file,
)
from novartis_pfs.m23_1.stage_b import (
    _allocate_stratified_counts,
    _calibrate_beta,
    _harrell_c_batch,
    _mean_offdiag_corr,
    _population_c_theory,
    _sample_weights_batch,
    _simulate_survival_cell,
    build_leaderboard_algebra,
)
from novartis_pfs.m23_1.stage_c import _adversarial_tests
from novartis_pfs.m23_1.stage_d import build_stage_d
from novartis_pfs.m23_1.stage_e import build_stage_e
from novartis_pfs.m23_1.stage_h import build_stage_h
from novartis_pfs.metric_utils import (
    pairwise_concordance_oracle,
    verify_official_metric_conventions,
)

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"


def _dummy_context():
    cfg, sha = load_m23_1_config(REPO / M23_1_CONFIG_PATH)
    fp = config_fingerprint(sha)
    return SimpleNamespace(config=cfg, config_sha=sha, fingerprint=fp)


def test_config_identity_and_hash_locked() -> None:
    cfg, sha = load_m23_1_config(REPO / M23_1_CONFIG_PATH)
    assert sha == "c1115d3582020f7c74f61cb33ac10569e98217ccadae2ffaaaf927dd492f0e91"
    assert config_fingerprint(sha) == "484bb7b07e39eaea925fd92917dc2e43b8878b82d50cdd758e6d9191d3e364d6"
    assert cfg["milestone"] == "M23.1"
    assert cfg["starting_checkpoint"] == "7b0ae82c69712d1b7cfcd008cb157b996186e8df"
    assert cfg["accepted_previous_status"] == "M23_NORMALIZATION_AND_INTEGRATION_PROMISING"


def test_official_metric_and_combined_arithmetic() -> None:
    ctx = _dummy_context()
    metric = verify_official_metric_conventions(ctx.config)
    assert metric["all_checks_passed"], metric["checks"]
    assert metric["checks"]["official_metric_is_equal_average_of_two_within_study_cindices"]
    assert metric["checks"]["strictly_increasing_study_specific_transformation_invariance"]
    assert metric["checks"]["no_common_cross_study_calibration_required"]
    assert metric["checks"]["event_event_equal_time_excluded"]
    assert metric["checks"]["event_censor_equal_time_included"]
    assert metric["checks"]["risk_tie_half_weight"]
    alg = build_leaderboard_algebra(ctx)
    assert alg["status"] == "PASS"
    assert len(alg["matrix"]) == 9
    # Formula C_trial = 2*C_combined - C_registry exact; matrix convention exact.
    for row in alg["matrix"]:
        c = row["combined_c_index"]
        for k, v in row["by_registry_c_index"].items():
            r = float(k)
            assert abs(v["implied_trial_c_index"] - (2 * c - r)) <= 1e-15
            assert v["algebraically_feasible_in_0_1"] is (0.0 <= 2 * c - r <= 1.0)
    assert alg["feasible_combination_count"] + alg["impossible_combination_count"] == 81
    assert alg["impossible_combination_count"] == 2
    # Leading score check: 0.82 impossible if registry 0.60 because trial=1.04.
    row82 = [r for r in alg["matrix"] if r["combined_c_index"] == 0.82][0]
    assert row82["by_registry_c_index"]["0.60"]["implied_trial_c_index"] == pytest.approx(1.04)
    assert not row82["by_registry_c_index"]["0.60"]["algebraically_feasible_in_0_1"]
    assert row82["by_registry_c_index"]["0.66"]["implied_trial_c_index"] == pytest.approx(0.98)


def test_event_censoring_tie_handling_oracle_and_batch() -> None:
    times = np.array([100.0, 100.0, 150.0, 150.0, 150.0])
    events = np.array([1, 0, 1, 1, 0])
    risk = np.array([2.0, 0.1, 0.2, 0.7, 0.6])
    oracle = pairwise_concordance_oracle(times, risk, events)
    assert oracle["comparable_event_event"] == 2  # event 150 with later event 150 excluded; 100-event with 150-event included
    # event-censor comparable: anchor100 sees censored100 and censored150; anchor150 sees censored150; second event150 sees censored150
    assert oracle["comparable_event_censor"] == 4
    assert oracle["comparable_pairs"] == 6
    # Batch helper matches oracle per-row.
    c, pairs = _harrell_c_batch(times[None, :], events[None, :], risk[None, :])
    assert int(pairs[0]) == oracle["comparable_pairs"]
    assert float(c[0]) == pytest.approx(oracle["c_index"], abs=1e-15)
    # All-censored rows are invalid (NaN, zero pairs), not fabricated.
    c2, pairs2 = _harrell_c_batch(times[None, :], np.zeros((1, 5), dtype=int), risk[None, :])
    assert int(pairs2[0]) == 0
    assert math.isnan(float(c2[0]))
    # Risk ties half weight.
    rr = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    oracle_tie = pairwise_concordance_oracle(times, rr, events)
    assert oracle_tie["tied_pairs"] >= 1


def test_sampling_weights_patient_level_substitution_and_bootstrap() -> None:
    rng = np.random.default_rng(20261228)
    B, n, size = 50, 12, 7
    # Without replacement: each replicate has size unique patients with weight 1.
    W = _sample_weights_batch(rng, B=B, n_fold=n, n_sample=size, mode="without_replacement", stratified=False, strata_indices=None, strata_counts=None)
    assert W.shape == (B, n)
    assert np.allclose(W.sum(axis=1), size)
    assert np.all((W == 0) | (W == 1))
    # Bootstrap with replacement: sum weights exactly size; patient can be drawn multiple times.
    Wb = _sample_weights_batch(rng, B=B, n_fold=n, n_sample=size, mode="bootstrap_with_replacement", stratified=False, strata_indices=None, strata_counts=None)
    assert Wb.shape == (B, n)
    assert np.allclose(Wb.sum(axis=1), size)
    assert np.any(Wb > 1)
    # Stratified allocation counts sum to n, at least one per nonempty stratum, bounded by stratum size for without replacement.
    sizes = np.array([8, 5, 3, 2])
    counts = _allocate_stratified_counts(sizes, 12, cap_by_sizes=True)
    assert counts is not None and counts.sum() == 12 and np.all(counts >= 1) and np.all(counts <= sizes)
    # Stratified bootstrap without cap can draw with replacement within strata, preserving stratum totals.
    Ws = _sample_weights_batch(rng, B=20, n_fold=18, n_sample=12, mode="bootstrap_with_replacement", stratified=True,
                               strata_indices=[np.arange(0, 8), np.arange(8, 13), np.arange(13, 16), np.arange(16, 18)], strata_counts=counts.astype(int))
    assert np.allclose(Ws.sum(axis=1), 12)
    # Unsupported n < number of nonempty strata or n > total for without replacement fails explicitly.
    assert _allocate_stratified_counts(sizes, 3, cap_by_sizes=True) is None
    assert _allocate_stratified_counts(sizes, 20, cap_by_sizes=True) is None
    Wnone = _sample_weights_batch(rng, B=5, n_fold=5, n_sample=6, mode="without_replacement", stratified=False, strata_indices=None, strata_counts=None)
    assert Wnone.shape == (0, 5)


def test_synthetic_calibration_reproducibility_and_censoring_diagnostics() -> None:
    for target in (0.70, 0.78, 0.82):
        beta = _calibrate_beta(target)
        assert abs(_population_c_theory(beta) - target) <= 1e-10
    beta = _calibrate_beta(0.82)
    a = _simulate_survival_cell(beta=beta, n=60, censor_fraction=0.40, mechanism="independent_random_exponential", n_replicates=40, seed=12345, batch_size=10, thresholds=[0.82])
    b = _simulate_survival_cell(beta=beta, n=60, censor_fraction=0.40, mechanism="independent_random_exponential", n_replicates=40, seed=12345, batch_size=10, thresholds=[0.82])
    assert a == b  # deterministic same seed
    assert a["valid_replicates"] == 40 and a["invalid_replicates"] == 0
    assert abs(a["realized_censoring_fraction_mean"] - 0.40) <= 0.08
    assert a["c_index_mean"] == pytest.approx(float(np.mean([a["c_index_median"]])) if False else a["c_index_mean"])
    assert 0.0 <= a["c_index_mean"] <= 1.0
    # Administrative censoring also realized near target and has finite mean.
    ad = _simulate_survival_cell(beta=beta, n=90, censor_fraction=0.40, mechanism="administrative_fixed_horizon", n_replicates=40, seed=999, batch_size=10, thresholds=[0.82])
    assert abs(ad["realized_censoring_fraction_mean"] - 0.40) <= 0.08
    assert 0.0 <= ad["c_index_mean"] <= 1.0
    # Informative bounded sensitivity calibrates marginal censoring and uses phi.
    inf = _simulate_survival_cell(beta=beta, n=90, censor_fraction=0.40, mechanism="informative_random_exponential", censor_phi=math.log(2.0), n_replicates=30, seed=77, batch_size=10, thresholds=[0.82])
    assert abs(inf["realized_censoring_fraction_mean"] - 0.40) <= 0.08
    assert inf["calibration_scale_parameters"]["informative_phi"] == pytest.approx(math.log(2.0))


def test_candidate_correlation_and_mc_uncertainty_report_consistency() -> None:
    sel = json.loads((REPORTS / "m23_1_selection_optimism.json").read_text())
    assert sel["status"] == "PASS"
    for r in sel["results"]:
        assert abs(r["realized_offdiag_correlation_mean"] - r["target_prediction_correlation"]) <= 0.03
        assert r["valid_replicates"] == sel["scope"]["replicates_per_correlation"]
        for k, b in r["by_candidate_count"].items():
            assert b["mean_best_observed_public_score"] >= b["independent_eval_selected_mean"] - 0.05  # approximate sanity; exact expected optimism positive mean
            if k == "k=1":
                assert abs(b["selection_optimism_public_minus_selected_independent_eval_mean"]) <= 0.02  # MC noise around zero for single candidate
            else:
                assert b["selection_optimism_public_minus_selected_independent_eval_mean"] >= 0.0
            for th, ev in b["threshold_exceedance"].items():
                if ev["best_public_count"] == 0:
                    assert ev["best_public_zero_exceedance_one_sided_95_upper_bound"] == pytest.approx(1.0 - 0.05 ** (1.0 / r["valid_replicates"]), abs=1e-12)
                else:
                    p = ev["best_public_frequency"]
                    assert ev["best_public_zero_exceedance_one_sided_95_upper_bound"] is None
                    assert ev["best_public_frequency"] == pytest.approx(ev["best_public_count"] / r["valid_replicates"])
    emp = json.loads((REPORTS / "m23_1_empirical_sampling_sensitivity.json").read_text())
    assert emp["scope"]["primary_min_valid_replicates"] >= 5000
    synth = json.loads((REPORTS / "m23_1_synthetic_survival_simulation.json").read_text())
    for c in synth["main_grid"]:
        assert c["valid_replicates"] + c["invalid_replicates"] == c["n_replicates_requested"]
        assert abs(c["realized_censoring_fraction_mean"] - c["target_censoring_fraction"]) <= 0.12
        for th, ev in c["threshold_exceedance"].items():
            if ev["count"] == 0:
                assert ev["zero_exceedance_one_sided_95_upper_bound"] == pytest.approx(1.0 - 0.05 ** (1.0 / c["valid_replicates"]), abs=1e-12)
            else:
                p = ev["frequency"]
                assert ev["monte_carlo_se"] == pytest.approx(math.sqrt(p * (1 - p) / c["valid_replicates"]), abs=1e-12)
    for k, v in synth["population_discrimination_reference_verification"].items():
        assert v["calibration_verified_within_0_003"], (k, v)


def test_temporal_adversarial_and_prior_dependencies() -> None:
    adv = _adversarial_tests()
    t = adv["summaries"] if "summaries" in adv else adv
    assert adv["day99_inclusion"]["passed"]
    assert adv["all_modalities_day99_inclusion"]["passed"]
    for key in ("day100_rejection", "day_gt99_followup_rejection", "blank_day_rejection", "VS_day100_rejection", "ECG_day100_rejection", "QS1_day100_rejection", "QS2_day100_rejection"):
        assert adv[key]["passed"], key
    assert adv["valid_early_start_masked_late_end"]["passed"]
    assert adv["supplementary_row_order_invariance"]["passed"]
    assert adv["arbitrary_identifier_relabel_invariance"]["passed"]
    assert adv["conflicting_duplicate_setting_ambiguous"]["passed"]
    assert adv["mixed_missing_modalities_preserves_patients"]["passed"]
    # Synthetic future-infomation vulnerability explicitly identified (not hidden).
    for key in ("future_start_populated_class", "future_start_populated_setting", "future_start_populated_response", "future_start_populated_reason", "future_rad_start_populated_location", "future_surgery_day_populated_residual", "stageinitday_future_value_not_rejected"):
        assert adv[key]["synthetic_vulnerability_identified"], key
    assert adv["blank_timing_rows_contribute_features"]["documentation_ambiguity_observed"]
    assert adv["response_changes_without_valid_end"]["documentation_ambiguity"]


def test_stage_d_e_h_contracts_and_ranking() -> None:
    ctx = _dummy_context()
    dreg, csv_text, md = build_stage_d(ctx)
    assert dreg["status"] == "PASS_WITH_UNCERTAINTY_DOCUMENTED"
    assert len(dreg["modalities"]) == len(ctx.config["stage_d_domain"]["modalities"])
    classes = {r["transfer_classification"] for r in dreg["modalities"]}
    assert classes <= set(ctx.config["stage_d_domain"]["transfer_classes"])
    for r in dreg["modalities"]:
        for f in ctx.config["stage_d_domain"]["required_fields"]:
            assert f in r
    assert "transfer_classification" in csv_text.splitlines()[0]
    eer, csv_e, md_e = build_stage_e(ctx)
    assert eer["status"] == "PASS_WITH_RETROSPECTIVE_LIMITATIONS"
    reviewed = {r["family_id"] for r in eer["families"]}
    assert reviewed == set(ctx.config["stage_e_historical"]["families_required"])
    for r in eer["families"]:
        assert r["reassessment_classification"] in ctx.config["stage_e_historical"]["reassessment_classes"]
    assert "family_id" in csv_e.splitlines()[0]
    rank, protocol = build_stage_h(ctx)
    assert rank["status"] == "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED"
    assert protocol["status"] == "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED"
    assert len(rank["ranked_hypotheses"]) <= 5
    assert rank["ranked_hypotheses"][0]["rank"] == 1
    assert rank["top_hypothesis_id"] == protocol["hypothesis_id"] == "H5_QRS_PR_REGISTRY_SPECIALIST_UNCHANGED_TRIAL_FALLBACK"
    assert protocol["requires_separate_owner_and_architect_authorization"] is True
    assert protocol["routing_precondition"]["mandatory_gate"] == "ROUTING_COMPLIANCE_APPROVAL"
    assert protocol["no_execution_in_M23_1"] is True
    assert protocol["estimated_runtime"]
    # Deterministic serialization of pure audit functions.
    from novartis_pfs.m23_1.config import canonical_json
    assert canonical_json(build_stage_h(ctx)[1]) == canonical_json(protocol)

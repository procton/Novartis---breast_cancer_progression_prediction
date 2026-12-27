from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m21_2.config import (
    M21_2_CONFIG_PATH,
    M21_2ConfigError,
    config_fingerprint,
    load_m21_2_config,
    sha256_file,
)
from novartis_pfs.m21_2.objective import (
    M21_2ObjectiveError,
    build_full_pair_set,
    build_within_group_pair_data,
    fit_explicit_complementarity_ranker,
    objective_and_gradient,
    permute_offsets_within_groups,
    run_synthetic_verification,
)
from novartis_pfs.m21_2.protected import verify_protected_evidence
from novartis_pfs.m21_2.store import M21_2CheckpointError, M21_2Store, compute_implementation_fingerprint

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_m21_2_config_locked_and_tamper_rejected(tmp_path: Path) -> None:
    cfg, sha = load_m21_2_config(ROOT / M21_2_CONFIG_PATH)
    assert sha == "941f12e833c988e78b2a0cb9f4d75f6cbc3c1a878ef08b9969f315d292927df0"
    assert cfg["starting_checkpoint"] == "890adc5bde11cac33d956ec30726cb585d82b95e"
    assert config_fingerprint(sha) == "259568497aa48ba92250b298b03517866e137e2ab2e6a8940094bca73eeeeeea"
    assert len(cfg["panel"]["ranker_ids"]) == 12
    assert len(cfg["panel"]["ensemble_ids"]) == 12
    assert cfg["panel"]["total_evaluation_rows"] == 24
    assert cfg["offset"]["permutation_seed"] == 20261228
    assert cfg["solver"]["offset_multiplier"] == 1.0 and cfg["solver"]["temperature"] == 1.0
    assert cfg["solver"]["max_iter"] == 400
    assert cfg["decision_rules"]["route_a"]["clean_delta_vs_E_F0_min"] == 0.003
    assert cfg["decision_rules"]["route_b"]["worst_frozen_score_delta_vs_E_F0_min"] == 0.005
    for mutate in (
        lambda c: c["panel"].__setitem__("total_evaluation_rows", 23),
        lambda c: c["solver"].__setitem__("max_iter", 401),
        lambda c: c["offset"].__setitem__("permutation_seed", 1),
        lambda c: c["decision_rules"]["mechanism_qualification"].__setitem__("clean_delta_vs_matched_min", 0.0),
        lambda c: c["scope_and_constraints"].__setitem__("no_ensemble_weight_optimization", False),
    ):
        bad = copy.deepcopy(cfg)
        mutate(bad)
        p = tmp_path / "bad.json"
        p.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(M21_2ConfigError):
            load_m21_2_config(p)


def test_synthetic_objective_verification_passes_all_checks() -> None:
    cfg, _ = load_m21_2_config(ROOT / M21_2_CONFIG_PATH)
    report = run_synthetic_verification(cfg)
    assert report["status"] == "PASS"
    assert report["all_checks_passed"] is True
    assert report["check_count"] == len(report["checks"])
    assert report["check_count"] >= 24
    for name, rec in report["checks"].items():
        assert rec["passed"] is True, name
    required = {
        "official_comparable_pair_event_censor_equal_time_and_tie_rules",
        "within_inner_group_pair_isolation_and_exact_union",
        "cross_inner_group_pairs_excluded_despite_comparability",
        "empty_comparable_group_failure_handling",
        "complete_crossfitted_offset_coverage_and_no_self_outcome_exposure",
        "no_pair_partner_outcome_exposure",
        "training_only_preprocessing_validation_mutation_invariance",
        "training_only_ecdf_normalization_validation_mutation_invariance",
        "analytical_gradient_finite_difference_all_penalties",
        "exact_zero_offset_reduction_and_full_pair_authoritative_parity",
        "constant_offset_cancellation_within_group",
        "offset_sign_correct_loss_and_gradient_magnitude_behavior",
        "numerical_stability_extreme_margins",
        "nonfinite_input_rejection_fail_closed",
        "convexity_all_three_penalties",
        "projected_geometry_equivalence_expanded_and_direct_penalty",
        "clinical_block_mapping_equivalence_diag_and_scaled_isotropic",
        "joint_AB_permutation_integrity_and_negative_control_determinism",
        "query_patient_id_and_row_order_invariance",
        "batch_composition_invariance",
        "fitted_state_immutability_and_serialization_reload_parity",
        "validation_outcome_mutation_invariance",
        "optimizer_convergence_and_gradient_norms_reported",
        "optimizer_nonfinite_input_rejection",
    }
    assert required <= set(report["checks"])


def test_within_group_pair_contract_and_wrong_group_fail_closed() -> None:
    rng = np.random.default_rng(7)
    n = 30
    group = np.repeat(np.arange(3), 10)
    event = np.array([1 if i % 4 != 3 else 0 for i in range(n)])
    time = 100.0 + np.arange(n) + 10.0 * group
    payload = build_within_group_pair_data(event, time, group)
    ps = payload["pair_set"]
    assert np.array_equal(group[ps.a_idx], group[ps.b_idx])
    assert np.allclose(ps.weights, 1.0 / ps.pair_count, atol=1e-15, rtol=0.0)
    assert payload["within_inner_group_comparable_pairs"] == ps.pair_count
    assert payload["full_outer_training_comparable_pairs"] - payload["excluded_cross_inner_group_pairs"] == ps.pair_count
    with pytest.raises(M21_2ObjectiveError):
        build_within_group_pair_data(event, time, group, n_groups=4)


def test_zero_offset_reduction_constant_cancellation_and_permutation_determinism() -> None:
    cfg, _ = load_m21_2_config(ROOT / M21_2_CONFIG_PATH)
    rng = np.random.default_rng(11)
    n = 24
    X = rng.normal(size=(n, 4))
    event = np.array([1 if i % 4 != 3 else 0 for i in range(n)])
    time = 50.0 + np.arange(n) + 0.01 * rng.normal(size=n)
    group = np.arange(n) % 3
    data = build_within_group_pair_data(event, time, group)
    ps = data["pair_set"]
    solver = dict(cfg["solver"])
    pen = {"kind": "scalar", "value": 1.0}
    f0 = fit_explicit_complementarity_ranker(X, ps, model_id="zero0", penalty=pen, offset=np.zeros(n), solver_options=solver)
    f1 = fit_explicit_complementarity_ranker(X, ps, model_id="zero1", penalty=pen, offset=None, solver_options=solver)
    assert np.max(np.abs(f0.coef_ - f1.coef_)) <= 1e-12
    a = rng.uniform(size=n)
    b = rng.uniform(size=n)
    offsets = a + b
    loss0, grad0 = objective_and_gradient(X, f0.coef_, ps, offset=offsets, penalty=pen)
    shifted = offsets.copy()
    for g in range(3):
        shifted[group == g] += 10.0 * (g + 1)
    loss1, grad1 = objective_and_gradient(X, f0.coef_, ps, offset=shifted, penalty=pen)
    assert abs(loss0 - loss1) <= 1e-13
    assert np.max(np.abs(grad0 - grad1)) <= 1e-13
    ids = [f"P{i:03d}" for i in range(n)]
    perm1 = permute_offsets_within_groups(a, b, group, ids, seed=20261228)
    perm2 = permute_offsets_within_groups(a, b, group, ids, seed=20261228)
    assert np.array_equal(perm1["a_perm"], perm2["a_perm"])
    assert np.array_equal(perm1["b_perm"], perm2["b_perm"])
    assert perm1["fingerprint"] == perm2["fingerprint"]
    assert np.array_equal(perm1["o_perm"], perm1["a_perm"] + perm1["b_perm"])
    # Joint A/B rows are preserved within each group.
    for g in range(3):
        idx = np.where(group == g)[0]
        assert sorted(zip(a[idx], b[idx])) == sorted(zip(perm1["a_perm"][idx], perm1["b_perm"][idx]))


def test_protected_evidence_recomputed_matches_committed_report() -> None:
    cfg, sha = load_m21_2_config(ROOT / M21_2_CONFIG_PATH)
    fp = config_fingerprint(sha)
    computed = verify_protected_evidence(
        ROOT, cfg, config_sha256=sha, experiment_fingerprint=fp
    )
    committed = json.loads((REPORTS / "m21_2_protected_evidence_audit.json").read_text(encoding="utf-8"))
    assert computed == committed
    assert computed["status"] == "PASS" and computed["all_checks_passed"] is True
    assert computed["config_sha256"] == sha
    assert computed["experiment_fingerprint"] == fp
    assert computed["raw_csv_files_verified"] == 19
    assert computed["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert computed["m21_1a_corrected_reports_verified"] == 4
    assert computed["repository_root_submission_csv_absent"] is True
    assert not (ROOT / "submission.csv").exists()


def test_store_tamper_and_identity_rejection(tmp_path: Path) -> None:
    cfg, sha = load_m21_2_config(ROOT / M21_2_CONFIG_PATH)
    fp = "f" * 64
    impl = compute_implementation_fingerprint(ROOT)
    store = M21_2Store(tmp_path, fp, sha, impl)
    payload = {"fold_key": [2027, 0], "all_checks_passed": True, "outer_train_n": 10}
    saved = store.save_fold((2027, 0), "split", payload)
    loaded = store.load_fold((2027, 0), "split")
    assert loaded is not None and loaded["checkpoint_sha256"] == saved["checkpoint_sha256"]
    with pytest.raises(M21_2CheckpointError):
        store.load_fold((2027, 0), "other-split")
    path = store._fold_path((2027, 0))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["outer_train_n"] = 11
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(M21_2CheckpointError):
        store.load_fold((2027, 0), "split")

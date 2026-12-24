from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from novartis_pfs.m8a.config import load_m8a_config
from novartis_pfs.m8a.pseudo import HorizonSupportPolicy, M8APseudoError, build_training_pseudo_targets
from novartis_pfs.m9.config import (
    EXPECTED_PANEL_IDS,
    EXPECTED_SCHEDULE_SCENARIOS,
    M9ConfigError,
    load_m9_config,
)
from novartis_pfs.m9.runner import (
    _build_fold_base,
    _fit_inner_compact_preprocessor,
    _load_inner_reference_cache,
    _save_inner_reference_cache,
    prepare_m9_context,
)
from novartis_pfs.m9.support import (
    M9SupportError,
    assess_candidate_routes,
    ecdf_reference_diagnostics,
    fit_and_apply_ecdf,
    fixed_panel_predictions,
    pair_complementarity_metrics,
    paired_fold_delta_summary,
    within_fold_spearman,
)
from novartis_pfs.modeling.types import SurvivalTargets

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m9_ensemble_research.json"
M8A_CONFIG_PATH = REPO_ROOT / "configs" / "m8a_foundation_models.json"
DATA_ROOT = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def m9_config_bundle():
    return load_m9_config(CONFIG_PATH)


def test_m9_config_locked_and_contract_mutations_rejected(m9_config_bundle, tmp_path) -> None:
    config, sha, specs = m9_config_bundle
    raw = CONFIG_PATH.read_bytes()
    assert sha == hashlib.sha256(raw).hexdigest()
    assert sha == "1c78a554e059989dff8b347e7c3f1f2d4dadef93f2552b11383de70b12ce4de4"
    assert config["schema_version"] == "m9-ensemble-research-config-v1"
    assert config["milestone"] == "M9.1"
    assert config["starting_checkpoint"] == "c305856b63b42f1f4d2a5a3a86435ebebf26d06a"
    assert tuple(specs) == EXPECTED_PANEL_IDS
    assert len(specs) == 8
    assert config["panel_freezing"]["fixed_before_execution"] is True
    assert config["panel_freezing"]["no_adaptive_weight_optimization"] is True
    assert config["panel_freezing"]["allowed_panel_size"] == 8
    assert config["assessment_criteria"]["route_a_clean_improvement"] == {
        "clean_delta_vs_k03_min": 0.003,
        "worst_frozen_stress_delta_vs_k03_min": -0.002,
        "mean_frozen_stress_delta_vs_k03_min": -0.002,
    }
    assert config["assessment_criteria"]["route_b_robustness_improvement"] == {
        "worst_frozen_stress_delta_vs_k03_min": 0.005,
        "mean_frozen_stress_delta_vs_k03_min": 0.0,
        "clean_delta_vs_k03_min": -0.002,
        "mean_schedule_stress_delta_vs_k03_min": -0.002,
        "mean_eligible_within_domain_delta_vs_k03_min": -0.003,
    }
    assert config["frozen_m3"]["development_partition_size"] == 974
    assert config["frozen_m3"]["confirmation_partition_size"] == 172
    assert config["frozen_m3"]["confirmation_partition_untouched"] is True
    assert config["k03_reference"]["candidate_id"] == "ENS_K02_XGBCOX_RANK"
    assert config["m8a_foundation_reference"]["horizons_days"] == [730, 1095]
    assert config["m8a_foundation_reference"]["checkpoint_sha256"] == "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
    assert config["m8a_foundation_reference"]["reuse_verified_2027_rmst1095_folds"] is True
    assert config["m8a_foundation_reference"]["register_1095_extension_as_m9_supplemental_only"] is True
    assert config["m8a_foundation_reference"]["do_not_modify_accepted_m8a_artifacts"] is True
    assert tuple(s["scenario_id"] for s in config["m8c4_schedule_reference"]["schedule_scenarios"]) == EXPECTED_SCHEDULE_SCENARIOS
    assert len(config["robustness"]["frozen_scenarios"]) == 13
    assert config["robustness"]["clean_fitted_pipeline_reused"] is True
    assert config["robustness"]["training_outcomes_unchanged"] is True
    assert config["robustness"]["training_derived_normalization_references_unchanged"] is True
    assert config["runtime_policy"]["allow_gpu_execution"] is False
    assert config["runtime_policy"]["max_parallel_worker_calls"] == 1
    assert config["integrity_requirements"]["no_m9_2_advancement"] is True
    assert config["integrity_requirements"]["no_kaggle_notebook_generation"] is True
    assert config["integrity_requirements"]["confirmation_partition_untouched"] is True
    # Only unchanged locked K03 component/panel weights were configured.
    assert specs["M9_1_TABICL730_W10"]["weights"] == {"K03": 0.9, "TABICL730": 0.1, "TABICL1095": 0.0}
    assert specs["M9_1_TABICL730_W33"]["weights"] == {
        "K03": 2.0 / 3.0, "TABICL730": 1.0 / 3.0, "TABICL1095": 0.0,
    }
    assert specs["M9_1_TABICLDUAL_W20"]["weights"] == {"K03": 0.8, "TABICL730": 0.1, "TABICL1095": 0.1}

    mutations = []
    c = copy.deepcopy(config); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(config); c["milestone"] = "M9.2"; mutations.append(c)
    c = copy.deepcopy(config); c["panel_candidates"][0]["weights"] = {"K03": 0.99, "TABICL730": 0.01, "TABICL1095": 0.0}; mutations.append(c)
    c = copy.deepcopy(config); c["panel_candidates"] = list(reversed(c["panel_candidates"])); mutations.append(c)
    c = copy.deepcopy(config); c["panel_freezing"]["no_stacking"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["assessment_criteria"]["route_a_clean_improvement"]["clean_delta_vs_k03_min"] = 0.001; mutations.append(c)
    c = copy.deepcopy(config); c["assessment_criteria"]["route_b_robustness_improvement"]["worst_frozen_stress_delta_vs_k03_min"] = 0.004; mutations.append(c)
    c = copy.deepcopy(config); c["robustness"]["clean_fitted_pipeline_reused"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["robustness"]["training_outcomes_unchanged"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["frozen_m3"]["confirmation_partition_untouched"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["runtime_policy"]["allow_gpu_execution"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["integrity_requirements"]["preserved_artifact_sha256"]["configs/k03_calibration.json"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(config); c["normalization_protocol"]["self_target_exposure_prohibited"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["normalization_protocol"]["outer_validation_or_test_reference_prohibited"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["m8a_foundation_reference"]["candidate_rmst1095"]["pseudo_horizon_days"] = 730; mutations.append(c)
    for i, mutated in enumerate(mutations):
        p = tmp_path / f"mutated_{i}.json"
        p.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(M9ConfigError):
            load_m9_config(p)


def test_foundation_checkpoint_config_and_horizon_semantics(m9_config_bundle) -> None:
    config, _, _ = m9_config_bundle
    m8a_cfg, m8a_sha = load_m8a_config(M8A_CONFIG_PATH)
    ref = config["m8a_foundation_reference"]
    assert m8a_sha == ref["config_sha256"]
    for key, cid in (("candidate_rmst730", "TABICL_V2_PSEUDO_RMST730_COMPACT"), ("candidate_rmst1095", "TABICL_V2_PSEUDO_RMST1095_COMPACT")):
        accepted = next(c for c in m8a_cfg["candidates"] if c["candidate_id"] == cid)
        assert ref[key] == accepted
        assert accepted["model_config"]["checkpoint_sha256"] == ref["checkpoint_sha256"]
        assert accepted["model_config"]["allow_auto_download"] is False
        assert accepted["model_config"]["device"] == "cpu"
        assert accepted["primary_risk_conversion"] == "neg_predicted_pseudo_rmst"
    ckpt = REPO_ROOT / ref["checkpoint_path"]
    assert ckpt.is_file()
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == ref["checkpoint_sha256"]
    assert int(ref["candidate_rmst730"]["pseudo_horizon_days"]) == 730
    assert int(ref["candidate_rmst1095"]["pseudo_horizon_days"]) == 1095
    assert ref["risk_direction"].startswith("higher normalized/raw risk indicates greater progression risk")
    assert ref["primary_conversion"] == "neg_predicted_pseudo_rmst"
    # RMST horizon semantics: training-only pseudo observations at fixed post-landmark horizons; never clipped.
    assert ref["pseudo_observation_policy"]["min_at_risk_at_horizon"] == 50
    assert ref["pseudo_observation_policy"]["min_observed_events_at_or_before_horizon"] == 20
    locked_policy = HorizonSupportPolicy.from_mapping(ref["pseudo_observation_policy"])
    with pytest.raises(M8APseudoError):
        build_training_pseudo_targets(np.arange(1.0, 10.0), np.ones(9, dtype=int), 730.0, locked_policy)
    policy = HorizonSupportPolicy(min_at_risk_at_horizon=2, min_observed_events_at_or_before_horizon=1)
    tau = np.array([120.0, 365.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0, 2200.0])
    event = np.array([1, 1, 1, 0, 1, 1, 0, 1])
    p730 = build_training_pseudo_targets(tau, event, 730.0, policy)
    p1095 = build_training_pseudo_targets(tau, event, 1095.0, policy)
    assert p730["pseudo_summary"]["horizon_days"] == 730.0
    assert p1095["pseudo_summary"]["horizon_days"] == 1095.0
    assert p730["pseudo_summary"]["clipped"] is False
    assert p1095["pseudo_summary"]["clipped"] is False
    assert p1095["pseudo_summary"]["mean"] > p730["pseudo_summary"]["mean"]
    assert not np.array_equal(p730["pseudo"], p1095["pseudo"])
    # Raw risk is negative predicted RMST pseudo target, so higher risk = worse survival.
    raw_risk_730 = -np.asarray(p730["pseudo"], dtype=float)
    assert np.all(np.isfinite(raw_risk_730))


def test_ecdf_tie_handling_finite_outputs_and_monotonicity() -> None:
    ref = np.array([1.0, 1.0, 2.0, 3.0])
    query = np.array([0.0, 1.0, 2.0, 2.5, 4.0])
    norm, normalizer, diag = fit_and_apply_ecdf(ref, query)
    assert np.allclose(norm, [0.0, 1.0 / 4.0, 2.5 / 4.0, 3.0 / 4.0, 1.0], atol=1e-15)
    assert bool(np.isfinite(norm).all())
    assert float(np.min(norm)) >= 0.0 and float(np.max(norm)) <= 1.0
    assert diag["unique_count"] == 3
    assert diag["exact_tie_entry_count_n_minus_unique"] == 1
    assert diag["exact_tie_fraction_of_reference_entries"] == pytest.approx(0.25)
    assert diag["monotonic_nondecreasing"] is True
    assert diag["numerical_stability_passed"] is True
    assert normalizer.metadata()["method"] == "training_reference_empirical_cdf_midrank"
    # Sorting query scores preserves monotonicity; duplicated queries map identically.
    q_sorted = np.array(sorted(query.tolist() + [1.0, 1.0]))
    norm_sorted = np.asarray(normalizer.transform(q_sorted), dtype=float)
    assert np.all(np.diff(norm_sorted) >= -1e-15)
    assert len(set(norm_sorted.tolist())) == 5
    # Constant reference ties all map to 0.5; constant predictions have undefined Spearman -> None.
    const_ref = np.array([5.0, 5.0, 5.0])
    c_norm, _, c_diag = fit_and_apply_ecdf(const_ref, np.array([4.0, 5.0, 6.0]))
    assert np.allclose(c_norm, [0.0, 0.5, 1.0], atol=1e-15)
    assert c_diag["exact_tie_fraction_of_reference_entries"] == pytest.approx(2.0 / 3.0)
    assert within_fold_spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert within_fold_spearman([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    # Non-finite inputs fail loudly.
    with pytest.raises(M9SupportError):
        fit_and_apply_ecdf([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(M9SupportError):
        fit_and_apply_ecdf([1.0, 2.0], [np.inf])
    with pytest.raises(M9SupportError):
        ecdf_reference_diagnostics([])
    with pytest.raises(M9SupportError):
        ecdf_reference_diagnostics([1.0, np.nan])


def test_fixed_ensemble_weight_arithmetic_panel_and_alignment(m9_config_bundle) -> None:
    _, _, specs = m9_config_bundle
    k03 = np.array([0.2, 0.4, 0.7])
    t730 = np.array([0.8, 0.1, 0.5])
    t1095 = np.array([0.1, 0.7, 0.3])
    preds = fixed_panel_predictions(specs, k03=k03, tabicl730=t730, tabicl1095=t1095)
    assert set(preds) == set(EXPECTED_PANEL_IDS)
    assert np.allclose(preds["REF_K03"], k03, atol=1e-15)
    assert np.allclose(preds["REF_TABICL730"], t730, atol=1e-15)
    assert np.allclose(preds["REF_TABICL1095"], t1095, atol=1e-15)
    assert np.allclose(preds["M9_1_TABICL730_W10"], 0.90 * k03 + 0.10 * t730, atol=1e-15)
    assert np.allclose(preds["M9_1_TABICL730_W20"], 0.80 * k03 + 0.20 * t730, atol=1e-15)
    assert np.allclose(preds["M9_1_TABICL730_W33"], (2.0 / 3.0) * k03 + (1.0 / 3.0) * t730, atol=1e-15)
    assert np.allclose(preds["M9_1_TABICL1095_W20"], 0.80 * k03 + 0.20 * t1095, atol=1e-15)
    tdual = 0.5 * (t730 + t1095)
    assert np.allclose(preds["M9_1_TABICLDUAL_W20"], 0.80 * k03 + 0.20 * tdual, atol=1e-15)
    assert np.allclose(preds["M9_1_TABICLDUAL_W20"], 0.80 * k03 + 0.10 * t730 + 0.10 * t1095, atol=1e-15)
    for cid, arr in preds.items():
        assert arr.shape == k03.shape
        assert bool(np.isfinite(arr).all())
    # Row order arbitrary but output aligns to input positions without sorting/reordering patients.
    perm = np.array([2, 0, 1])
    preds_perm = fixed_panel_predictions(specs, k03=k03[perm], tabicl730=t730[perm], tabicl1095=t1095[perm])
    assert np.allclose(preds_perm["M9_1_TABICLDUAL_W20"], preds["M9_1_TABICLDUAL_W20"][perm], atol=1e-15)
    # Non-finite component and mismatched lengths fail loudly rather than silently filling.
    bad = copy.deepcopy(specs)
    bad["M9_1_TABICL730_W10"]["weights"] = {"K03": 0.8, "TABICL730": 0.1, "TABICL1095": 0.0}
    with pytest.raises(M9SupportError):
        fixed_panel_predictions(bad, k03=k03, tabicl730=t730, tabicl1095=t1095)
    with pytest.raises(M9SupportError):
        fixed_panel_predictions(specs, k03=[0.1, np.nan], tabicl730=[0.1, 0.2], tabicl1095=[0.1, 0.2])
    with pytest.raises(M9SupportError):
        fixed_panel_predictions(specs, k03=[0.1], tabicl730=[0.1, 0.2], tabicl1095=[0.1])


def test_paired_fold_delta_and_complementarity_accounting() -> None:
    cand = {(2027, 0): 0.7, (2027, 1): 0.5, (2028, 0): 0.6, (2028, 1): 0.6}
    ref = {(2027, 0): 0.6, (2027, 1): 0.6, (2028, 0): 0.6, (2028, 1): 0.5}
    summary = paired_fold_delta_summary(cand, ref)
    assert summary["fold_count"] == 4
    assert summary["fold_wins"] == 2 and summary["fold_losses"] == 1 and summary["fold_ties"] == 1
    assert summary["mean_fold_delta"] == pytest.approx((0.1 - 0.1 + 0.0 + 0.1) / 4.0)
    assert summary["primary_paired_delta"] == pytest.approx((0.0 + 0.05) / 2.0)
    assert summary["repeat_means"][0]["repeat_seed"] == 2027
    with pytest.raises(M9SupportError):
        paired_fold_delta_summary({(2027, 0): 0.1}, {(2027, 1): 0.1})

    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([1, 1, 1, 1])
    ref_risk = np.array([4.0, 3.0, 2.0, 1.0])
    same = pair_complementarity_metrics(candidate=ref_risk, reference=ref_risk, event=events, time=times)
    assert same["total_comparable_pairs"] == 6
    assert same["candidate_c_index_comparable_pairs"] == 1.0
    assert same["pair_ranking_disagreement_count"] == 0
    assert same["concordant_pairs_recovered_equivalent"] == 0.0
    assert same["concordant_pairs_lost_equivalent"] == 0.0
    assert same["net_concordance_change_equivalent_pairs"] == 0.0
    # Candidate swaps the first two risk rows: one pair lost, others unchanged.
    cand_risk = np.array([3.0, 4.0, 2.0, 1.0])
    swapped = pair_complementarity_metrics(candidate=cand_risk, reference=ref_risk, event=events, time=times)
    assert swapped["total_comparable_pairs"] == 6
    assert swapped["candidate_c_index_comparable_pairs"] == pytest.approx(5.0 / 6.0)
    assert swapped["pair_ranking_disagreement_count"] == 1
    assert swapped["concordant_pairs_recovered_equivalent"] == 0.0
    assert swapped["concordant_pairs_lost_equivalent"] == 1.0
    assert swapped["strictly_lost_pairs"] == 1
    assert swapped["net_concordance_change_equivalent_pairs"] == -1.0
    assert swapped["reference_concordance_on_ranking_disagreement_pairs"] == 1.0
    assert swapped["candidate_concordance_on_ranking_disagreement_pairs"] == 0.0
    # Censoring excludes pairs whose earlier time is censored from core comparable pairs.
    censored = pair_complementarity_metrics(
        candidate=ref_risk, reference=ref_risk, event=np.array([0, 1, 1, 1]), time=times
    )
    assert censored["total_comparable_pairs"] == 3


def test_candidate_route_assessment_boundaries(m9_config_bundle) -> None:
    config, _, _ = m9_config_bundle
    criteria = config["assessment_criteria"]
    a_ok = assess_candidate_routes(
        clean_delta=0.003, worst_frozen_delta=-0.002, mean_frozen_delta=-0.002,
        schedule_mean_delta=-0.002, pseudo_domain_mean_delta=-0.003, criteria=criteria,
    )
    assert a_ok["route_a_clean_improvement"] is True
    b_any = assess_candidate_routes(
        clean_delta=-0.002, worst_frozen_delta=0.005, mean_frozen_delta=0.0,
        schedule_mean_delta=-0.002, pseudo_domain_mean_delta=-0.003, criteria=criteria,
    )
    assert b_any["route_b_robustness_improvement"] is True
    assert b_any["meets_either_route"] is True
    fail_a = assess_candidate_routes(
        clean_delta=0.002999, worst_frozen_delta=0.0, mean_frozen_delta=0.0,
        schedule_mean_delta=0.0, pseudo_domain_mean_delta=0.0, criteria=criteria,
    )
    assert fail_a["route_a_clean_improvement"] is False
    fail_b_schedule = assess_candidate_routes(
        clean_delta=0.0, worst_frozen_delta=0.005, mean_frozen_delta=0.001,
        schedule_mean_delta=-0.0021, pseudo_domain_mean_delta=0.0, criteria=criteria,
    )
    assert fail_b_schedule["route_b_robustness_improvement"] is False
    fail_b_pseudo = assess_candidate_routes(
        clean_delta=0.0, worst_frozen_delta=0.005, mean_frozen_delta=0.001,
        schedule_mean_delta=0.0, pseudo_domain_mean_delta=-0.0031, criteria=criteria,
    )
    assert fail_b_pseudo["route_b_robustness_improvement"] is False
    fail_b_clean = assess_candidate_routes(
        clean_delta=-0.0021, worst_frozen_delta=0.005, mean_frozen_delta=0.001,
        schedule_mean_delta=0.0, pseudo_domain_mean_delta=0.0, criteria=criteria,
    )
    assert fail_b_clean["route_b_robustness_improvement"] is False


def test_inner_reference_isolation_and_outer_validation_outcome_independence() -> None:
    ctx = prepare_m9_context()
    key = (2027, 0)
    info = ctx.fold_info[key]
    outer_train = info["training_ids"]
    outer_val = info["validation_ids"]
    assert len(ctx.dev_ids) == 974 and len(ctx.confirm_ids) == 172
    assert not (set(ctx.dev_ids) & set(ctx.confirm_ids))
    assert not (set(outer_train) & set(outer_val))
    assert not (set(outer_val) & set(ctx.confirm_ids))
    base_cache: dict = {}
    base = _build_fold_base(ctx.m8a_work, "compact", 2027, 0, base_cache)
    preps = [
        _fit_inner_compact_preprocessor(
            ctx=ctx, base=base, inner_fold=inner_fold, outer_val_ids=outer_val
        )
        for inner_fold in info["inner_folds"]
    ]
    prep1 = preps[0]
    all_inner_val = [pid for p in preps for pid in p["inner_val_ids"]]
    assert len(all_inner_val) == len(set(all_inner_val)) == len(outer_train)
    assert set(all_inner_val) == set(outer_train)
    for p in preps:
        assert set(p["inner_train_ids"]) | set(p["inner_val_ids"]) == set(outer_train)
        assert not (set(p["inner_train_ids"]) & set(p["inner_val_ids"]))
        assert not (set(p["inner_train_ids"]) & set(outer_val))
        assert not (set(p["inner_val_ids"]) & set(outer_val))
        assert not (set(p["inner_train_ids"]) & set(ctx.confirm_ids))
        assert not (set(p["inner_val_ids"]) & set(ctx.confirm_ids))
        assert p["fold_isolation"]["self_target_exposure_excluded"] is True
    fi = prep1["fold_isolation"]
    assert fi["inner_train_inner_val_disjoint"] is True
    assert fi["outer_validation_excluded_from_fit_and_target"] is True
    assert fi["confirmation_excluded_from_fit_and_target"] is True
    assert fi["self_target_exposure_excluded"] is True
    assert prep1["feature_metadata"]["preprocessing_fit_on_inner_training_only"] is True
    # Corrupt outer-validation outcomes on a copied fold base; inner preprocessing must be unchanged.
    fake_val_targets = SurvivalTargets(
        event=(1 - np.asarray(base.outer_val.targets.event, dtype=int)),
        time=np.asarray(base.outer_val.targets.time, dtype=float) + 777.0,
    )
    base_corrupted = replace(base, outer_val=replace(base.outer_val, targets=fake_val_targets))
    prep2 = _fit_inner_compact_preprocessor(
        ctx=ctx, base=base_corrupted, inner_fold=info["inner_folds"][0], outer_val_ids=outer_val
    )
    assert np.array_equal(prep1["X_train"], prep2["X_train"])
    assert np.array_equal(prep1["X_val"], prep2["X_val"])
    assert prep1["inner_train_ids"] == prep2["inner_train_ids"]
    assert prep1["inner_val_ids"] == prep2["inner_val_ids"]


def test_inner_reference_cache_deterministic_reuse_and_tamper_rejection(tmp_path) -> None:
    config, sha, _ = load_m9_config(CONFIG_PATH)
    ctx = SimpleNamespace(
        config_sha=sha,
        config={"m8a_foundation_reference": config["m8a_foundation_reference"]},
        artifacts_root=tmp_path,
    )
    artifact = {
        "inner_validation_ids": ["p_b", "p_a"],
        "prediction": np.array([-0.2, -0.1], dtype=float),
        "inner_training_count": 12,
        "feature_metadata": {"representation": "compact_encoded"},
        "pseudo_metadata": {"pseudo_horizon_days": 730.0},
        "worker_metadata": {"fit_seconds": 0.1},
        "worker_resources": {"wall_seconds": 1.0, "peak_rss_kb": 100},
        "fold_isolation": {"self_target_exposure_excluded": True},
    }
    saved = _save_inner_reference_cache(
        ctx=ctx, candidate_id="TABICL_V2_PSEUDO_RMST730_COMPACT",
        horizon_days=730.0, seed=2027, fold=0, inner_fold=0, artifact=artifact,
    )
    assert saved["from_cache"] is False
    loaded = _load_inner_reference_cache(
        ctx=ctx, candidate_id="TABICL_V2_PSEUDO_RMST730_COMPACT",
        horizon_days=730.0, seed=2027, fold=0, inner_fold=0,
    )
    assert loaded is not None and loaded["from_cache"] is True
    assert loaded["inner_validation_ids"] == ["p_b", "p_a"]
    assert np.array_equal(loaded["prediction"], artifact["prediction"])
    assert loaded["metadata"]["fold_isolation"]["self_target_exposure_excluded"] is True
    # Wrong config/horizon/fold keys must not be reused.
    assert _load_inner_reference_cache(
        ctx=SimpleNamespace(**{**ctx.__dict__, "config_sha": "0" * 64}),
        candidate_id="TABICL_V2_PSEUDO_RMST730_COMPACT", horizon_days=730.0, seed=2027, fold=0, inner_fold=0,
    ) is None
    assert _load_inner_reference_cache(
        ctx=ctx, candidate_id="TABICL_V2_PSEUDO_RMST730_COMPACT",
        horizon_days=1095.0, seed=2027, fold=0, inner_fold=0,
    ) is None
    # Tampered NPZ prediction bytes are rejected via checksum.
    npz_path = saved["npz_path"]
    data = np.load(npz_path, allow_pickle=False)
    ids, pred = data["ids"].copy(), data["prediction"].copy()
    data.close()
    pred = pred + np.array([1.0, 0.0])
    np.savez_compressed(npz_path, ids=ids, prediction=pred)
    assert _load_inner_reference_cache(
        ctx=ctx, candidate_id="TABICL_V2_PSEUDO_RMST730_COMPACT",
        horizon_days=730.0, seed=2027, fold=0, inner_fold=0,
    ) is None

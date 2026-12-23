from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m8a.config import M8AConfigError, load_m8a_config
from novartis_pfs.m8a.featurization import (
    M8AFeatureError,
    TrainingNumericStandardizer,
    TrainingPCA,
)
from novartis_pfs.m8a.pseudo import (
    HorizonSupportPolicy,
    M8APseudoError,
    build_training_pseudo_targets,
    horizon_support_summary,
    kaplan_meier_jackknife_pseudo,
    kaplan_meier_rmst,
    pseudo_summary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m8a_foundation_models.json"
REPORTS = REPO_ROOT / "reports"


def test_m8a_config_locks_k03_reference_candidates_and_external_evidence() -> None:
    cfg, sha = load_m8a_config(CONFIG_PATH)
    assert len(sha) == 64
    assert cfg["schema_version"] == "m8a-foundation-models-config-v1"
    assert cfg["starting_checkpoint"] == "a6969d8cb51f98f4151f03c0d5074cf3d2a70598"
    ext = cfg["owner_reported_external_evaluation"]
    assert ext["status"] == "supplementary_external_evidence_only_not_tuning_oracle"
    assert ext["k01_public_score"] == 0.66
    assert ext["k02_public_score"] == 0.66
    assert ext["k03_public_score"] == 0.70
    assert ext["k03_public_leaderboard_position"] == 2068
    assert ext["previously_reported_best_public_score"] == 0.72
    assert ext["k03_reference_deployment_champion"] is True
    assert ext["public_scores_never_used_for_hyperparameter_optimization"] is True
    k03 = cfg["k03_reference"]
    assert k03["candidate_id"] == "ENS_K02_XGBCOX_RANK"
    assert k03["config_sha256"] == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert k03["clean_primary_c_index_reference"] == 0.649927529242
    assert k03["worst_stressed_c_index_reference"] == 0.642222758886
    assert k03["mean_stressed_c_index_reference"] == 0.647185483631
    assert cfg["validation"]["development_partition_size"] == 974
    assert cfg["validation"]["confirmation_partition_size"] == 172
    reps = cfg["feature_representations"]
    assert len(reps["clin8_raw"]["columns"]) == 8
    assert reps["pca8_compact"]["n_components"] == reps["pca8_transfer"]["n_components"] == 8
    pp = cfg["pseudo_observation_adaptation"]
    assert pp["horizons_days"] == [365, 730, 1095]
    assert pp["primary_horizon_days"] == 730
    assert "never clip" in pp["clipping"]
    assert pp["support_policy"]["min_at_risk_at_horizon"] == 50
    assert pp["support_policy"]["min_observed_events_at_or_before_horizon"] == 20
    conv = cfg["risk_conversions"]
    assert conv["survivalpfn"]["primary"] == "neg_median"
    assert conv["survivalpfn"]["predeclared"] == [
        "neg_median",
        "neg_rmst_365",
        "neg_rmst_730",
        "neg_rmst_1095",
        "progression_prob_365",
        "progression_prob_730",
        "progression_prob_1095",
    ]
    assert conv["survpfn"]["predeclared"] == ["official_predict_risk"]
    assert conv["tabicl"]["predeclared"] == ["neg_predicted_pseudo_rmst"]
    candidates = {c["candidate_id"]: c for c in cfg["candidates"]}
    assert len(candidates) == 11
    assert candidates["SURVIVALPFN_V01_COMPACT"]["model_config"]["checkpoint_sha256"] == "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
    assert candidates["SURVPFN_NR_PCA8_COMPACT"]["model_config"]["checkpoint_sha256"] == "103e6d59a845b056d9cb6620388e8fcd0e11216c6bae322d09e38c7d2ee4de2d"
    assert candidates["TABICL_V2_PSEUDO_RMST730_COMPACT"]["model_config"]["checkpoint_sha256"] == "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
    assert candidates["TABICL_V2_PSEUDO_RMST730_COMPACT"]["model_config"]["allow_auto_download"] is False
    assert candidates["TABICL_V2_PSEUDO_RMST730_COMPACT"]["model_config"]["kv_cache"] is False
    assert candidates["TABICL_V2_PSEUDO_RMST730_COMPACT"]["pseudo_horizon_days"] == 730
    assert candidates["TABICL_V2_PSEUDO_RMST730_COMPACT"]["stage_c_planned"] is True
    assert candidates["TABICL_V2_PSEUDO_RMST365_COMPACT"]["stage_c_planned"] is False
    assert candidates["SURVPFN_NR_PCA8_TRANSFER"]["model_config"]["device"] == "cpu"
    assert cfg["stages"]["stage_b"]["repeat_seed"] == 2027
    assert cfg["stages"]["stage_b"]["outer_folds"] == [0, 1, 2, 3, 4]
    assert cfg["stages"]["stage_c"]["total_folds"] == 15
    assert cfg["stages"]["stage_d"]["outcomes_unchanged"] is True
    assert cfg["stages"]["stage_d"]["clean_fitted_pipeline_reused"] is True
    assert cfg["stages"]["stage_d"]["preprocessing_refit_on_stress"] is False
    assert cfg["m8b_gpu_preparation"]["no_notebook_generated_in_m8a"] is True


def test_m8a_config_loader_rejects_contract_mutations() -> None:
    cfg, _ = load_m8a_config(CONFIG_PATH)
    mutations = []
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["k03_reference"]["config_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["owner_reported_external_evaluation"]["public_scores_never_used_for_hyperparameter_optimization"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["development_partition_size"] = 973; mutations.append(c)
    c = copy.deepcopy(cfg); c["pseudo_observation_adaptation"]["horizons_days"] = [365, 730]; mutations.append(c)
    c = copy.deepcopy(cfg); c["pseudo_observation_adaptation"]["clipping"] = "clip"; mutations.append(c)
    c = copy.deepcopy(cfg); c["feature_representations"]["clin8_raw"]["n_features"] = 9; mutations.append(c)
    c = copy.deepcopy(cfg); c["candidates"][0]["model_config"]["checkpoint_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg)
    next(x for x in c["candidates"] if x["candidate_id"] == "TABICL_V2_PSEUDO_RMST730_COMPACT")["model_config"]["allow_auto_download"] = True
    mutations.append(c)
    c = copy.deepcopy(cfg)
    next(x for x in c["candidates"] if x["candidate_id"] == "TABICL_V2_PSEUDO_RMST730_COMPACT")["model_config"]["kv_cache"] = True
    mutations.append(c)
    c = copy.deepcopy(cfg); next(x for x in c["candidates"] if x["candidate_id"] == "SURVPFN_NR_CLIN8")["feature_representation"] = "compact_encoded"; mutations.append(c)
    c = copy.deepcopy(cfg); c["stages"]["stage_b"]["repeat_seed"] = 2028; mutations.append(c)
    c = copy.deepcopy(cfg); c["stages"]["stage_c"]["confirmation_used"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["stages"]["stage_d"]["scenarios"] = c["stages"]["stage_d"]["scenarios"][:-1]; mutations.append(c)
    c = copy.deepcopy(cfg); c["m8b_gpu_preparation"]["no_notebook_generated_in_m8a"] = False; mutations.append(c)
    for mutated in mutations:
        with pytest.raises(M8AConfigError):
            load_m8a_config(mutated)


def test_kaplan_meier_rmst_and_jackknife_pseudo_oracle() -> None:
    # Hand-checked no-censor RMST at H=3 with times [1,2,3]: 1 + 2/3 + 1/3 = 2.0.
    assert kaplan_meier_rmst([1.0, 2.0, 3.0], [1, 1, 1], 3.0) == pytest.approx(2.0, abs=1e-15)
    # Tied event times and horizon truncation.
    times = [1.0, 2.0, 2.0, 4.0, 5.0]
    events = [1, 1, 0, 1, 0]
    # Naive reference KM integral: unique event times <= H.
    def naive_rmst(t, e, h):
        et = sorted(set(x for x, y in zip(t, e) if y == 1 and x <= h))
        s = 1.0
        prev = 0.0
        total = 0.0
        for ut in et:
            total += s * (ut - prev)
            n_risk = sum(1 for x in t if x >= ut)
            d = sum(1 for x, y in zip(t, e) if x == ut and y == 1)
            s *= 1.0 - d / n_risk
            prev = ut
        total += s * (h - prev)
        return total
    for H in (0.5, 1.0, 2.5, 5.0, 10.0):
        assert kaplan_meier_rmst(times, events, H) == pytest.approx(naive_rmst(times, events, H), abs=1e-15)
    # Jackknife formula must match explicit leave-one-out at high precision.
    rng = np.random.default_rng(20261223)
    n = 14
    t = np.round(rng.uniform(0.5, 30.0, size=n), 2)
    e = rng.integers(0, 2, size=n)
    e[:3] = 1
    H = 18.0
    pseudo = kaplan_meier_jackknife_pseudo(t, e, H)
    full = kaplan_meier_rmst(t, e, H)
    brute = np.array([
        n * full - (n - 1) * kaplan_meier_rmst(np.delete(t, i), np.delete(e, i), H)
        for i in range(n)
    ])
    assert np.allclose(pseudo, brute, atol=1e-12, rtol=0.0)
    # Pseudo-observations may exceed H and must never be clipped.
    t_unclip = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    e_unclip = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    p_unclip = kaplan_meier_jackknife_pseudo(t_unclip, e_unclip, 8.0)
    assert float(np.max(p_unclip)) > 8.0
    summary = pseudo_summary(p_unclip, 8.0)
    assert summary["clipped"] is False
    assert summary["count_above_horizon"] >= 1
    assert summary["max"] == pytest.approx(float(np.max(p_unclip)), abs=1e-15)
    # Invalid contracts fail loudly.
    with pytest.raises(M8APseudoError):
        kaplan_meier_rmst([], [], 3.0)
    with pytest.raises(M8APseudoError):
        kaplan_meier_rmst([1.0, np.nan], [1, 0], 3.0)
    with pytest.raises(M8APseudoError):
        kaplan_meier_rmst([1.0, 2.0], [1, 2], 3.0)
    with pytest.raises(M8APseudoError):
        kaplan_meier_rmst([1.0, 2.0], [1, 0], 0.0)
    with pytest.raises(M8APseudoError):
        kaplan_meier_jackknife_pseudo([1.0, 2.0], [1, 0], 3.0)
    with pytest.raises(M8APseudoError):
        pseudo_summary([1.0, np.inf], 3.0)


def test_pseudo_horizon_support_policy_and_censoring_semantics() -> None:
    policy = HorizonSupportPolicy(min_at_risk_at_horizon=5, min_observed_events_at_or_before_horizon=2)
    t = [1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0]
    e = [1, 1, 0, 1, 0, 0, 0, 0]
    summary = horizon_support_summary(t, e, 8.0, policy)
    # Censored at time 3 before horizon 8 is not an observed event; events <=8 are at 1,2,4 = 3.
    assert summary["observed_events_at_or_before_horizon"] == 3
    assert summary["censored_strictly_before_horizon"] == 1
    assert summary["at_risk_at_horizon_ge"] == 4
    assert summary["supported"] is False
    with pytest.raises(M8APseudoError):
        build_training_pseudo_targets(t, e, 8.0, policy)
    relaxed = HorizonSupportPolicy(min_at_risk_at_horizon=4, min_observed_events_at_or_before_horizon=3)
    built = build_training_pseudo_targets(t, e, 8.0, relaxed)
    assert built["support"]["supported"] is True
    assert built["pseudo_summary"]["count"] == 8
    assert built["pseudo_summary"]["clipped"] is False
    # Predeclared policy cannot be weakened by config mutation (validated separately).
    assert built["horizon_days"] == 8.0


def test_training_only_numeric_standardizer_and_pca_do_not_leak_validation() -> None:
    train = pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0],
            "b": [5.0, 5.0, 5.0, 5.0],
            "c": [10.0, 20.0, 30.0, np.nan],
        }
    )
    val = pd.DataFrame(
        {
            "a": [100.0, np.nan],
            "b": [5.0, 999.0],
            "c": [-100.0, 30.0],
        }
    )
    std = TrainingNumericStandardizer.fit(train, ["a", "b", "c"])
    assert list(std.columns) == ["a", "b", "c"]
    assert std.medians_[0] == pytest.approx(2.0)
    assert std.stds_[1] == 1.0  # constant training column guarded against division by zero
    tr = std.transform(train)
    va = std.transform(val)
    assert tr.shape == (4, 3) and va.shape == (2, 3)
    assert np.isfinite(tr).all() and np.isfinite(va).all()
    # Validation values do not influence training statistics.
    assert std.means_[0] == pytest.approx(np.mean([1.0, 2.0, 2.0, 4.0]), abs=1e-15)
    meta = std.metadata()
    assert meta["fitted_on_training_only"] is True
    with pytest.raises(M8AFeatureError):
        TrainingNumericStandardizer.fit(train, ["a", "missing"])
    with pytest.raises(M8AFeatureError):
        TrainingNumericStandardizer.fit(pd.DataFrame({"x": [np.nan, np.nan]}), ["x"])

    rng = np.random.default_rng(7)
    X_train = rng.normal(size=(30, 12)).astype(float)
    X_val = rng.normal(loc=2.0, size=(8, 12)).astype(float)
    pca = TrainingPCA.fit(X_train, 8)
    tr_p = pca.transform(X_train)
    va_p = pca.transform(X_val)
    assert tr_p.shape == (30, 8) and va_p.shape == (8, 8)
    assert np.isfinite(tr_p).all() and np.isfinite(va_p).all()
    # Canonical sign convention and deterministic refit.
    pca2 = TrainingPCA.fit(X_train.copy(), 8)
    assert np.allclose(pca.components_, pca2.components_, atol=0.0, rtol=0.0)
    for row in pca.components_:
        idx = int(np.argmax(np.abs(row)))
        assert row[idx] > 0.0
    # Each component explanation is nonnegative and train-only metadata recorded.
    assert pca.metadata()["fitted_on_training_only"] is True
    assert pca.metadata()["canonical_sign_convention"] == "largest_absolute_loading_positive_per_component"
    assert sum(pca.metadata()["explained_variance_ratio"]) <= 1.0 + 1e-12
    with pytest.raises(M8AFeatureError):
        TrainingPCA.fit(X_train, 31)
    with pytest.raises(M8AFeatureError):
        pca.transform(np.zeros((2, 5)))
    with pytest.raises(M8AFeatureError):
        pca.transform(np.zeros((2, 12)) + np.nan)


def test_m8a_stage_a_synthetic_worker_smoke_if_isolated_env_present() -> None:
    venv_python = REPO_ROOT / "experiments" / "local" / "m8a" / "venv" / "bin" / "python"
    checkpoint = REPO_ROOT / "experiments" / "local" / "m8a" / "checkpoints" / "survivalpfn_v0.1.pt"
    if not venv_python.is_file() or not checkpoint.is_file():
        pytest.skip("isolated M8A research environment/checkpoints not present locally")
    if not (REPO_ROOT / "data" / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    from novartis_pfs.m8a.runner import prepare_context, run_stage_a_smoke

    ctx = prepare_context()
    smoke = run_stage_a_smoke(ctx, refresh=False)
    assert smoke["status"] == "PASS"
    assert smoke["synthetic_only"] is True
    assert smoke["no_outcomes_or_real_patient_records_in_smoke"] is True
    assert len(smoke["smoke_jobs"]) == 7
    for job in smoke["smoke_jobs"]:
        assert job["status"] == "PASS"
        assert job["invariance_tolerance"] == 1e-3
        for conv in job["invariance_and_reproducibility"].values():
            assert conv["passed"] is True
            assert conv["all_finite"] is True
            assert conv["row_order_reversed_max_abs_diff"] == 0.0
            assert conv["repeat_inference_max_abs_diff"] == 0.0


def test_m8a_context_uses_frozen_development_only_if_data_present() -> None:
    if not (REPO_ROOT / "data" / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    from novartis_pfs.m8a.runner import prepare_context

    ctx = prepare_context()
    assert len(ctx.dev_ids) == 974
    assert len(ctx.confirm_ids) == 172
    assert not (set(ctx.dev_ids) & set(ctx.confirm_ids))
    assert len(ctx.scenario_specs) == 13
    assert len(ctx.zero_support_columns) == 60
    assert set(ctx.base_datasets) == {"compact", "transfer"}
    assert len(ctx.base_datasets["compact"]["dataset"].X.columns) == 30
    assert len(ctx.base_datasets["transfer"]["dataset"].X.columns) == 146

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from novartis_pfs.features.m5_factory import build_m5_feature_dataset, load_m5_feature_sources
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.m16_2.config import (
    ALLOWED_STOP_CONDITIONS,
    EXPECTED_DELIVERABLES,
    MATCHED_CONTROL,
    M16_2ConfigError,
    PANEL_ORDER,
    PROMOTION_CANDIDATE_IDS,
    load_m16_2_config,
    validate_m16_2_config,
)
from novartis_pfs.m16_2.kernels import (
    BalancedLinearRankingModel,
    KernelCoxModel,
    KernelRankingModel,
    breslow_weighted_loss_gradient,
    fit_kernel_basis,
    kernel_matrix,
    make_opponent_event_weights,
    make_uniform_event_weights,
    pair_weight_diagnostics,
    pairwise_objective_gradient,
)
from novartis_pfs.m16_2.models import MartingaleXGBModel, martingale_residual_targets, nelson_aalen_cumulative_hazard, nelson_aalen_evaluate
from novartis_pfs.m16_2.multiview import aggregate_multiview_views, generate_view_source
from novartis_pfs.m16_2.preprocessing import RankGaussianPolicyPreprocessor, build_fold_encoded_matrices
from novartis_pfs.m16_2.verification import run_m16_2_verification

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m16_2_kernel_multiview_survival.json"


def test_m16_2_config_locked_contract_panel_and_sha() -> None:
    config, sha = load_m16_2_config(CONFIG_PATH)
    assert sha == "7a199bfed0e6256fbe4dc1ed2a59b422567230017b96be79e76263540a8a03df"
    assert config["milestone"] == "M16.2"
    assert config["starting_checkpoint"] == "a1af8ebd5e17903ec195cf71aa3292eaba823b9d"
    panel = config["candidate_panel"]
    assert len(panel) == 16
    assert tuple(r["candidate_id"] for r in panel) == PANEL_ORDER
    assert tuple(config["promotion_candidate_ids"]) == PROMOTION_CANDIDATE_IDS
    assert len(PROMOTION_CANDIDATE_IDS) == 11
    for r in panel:
        if r["candidate_id"] != "REF_K03" and r["role"] == "candidate":
            assert r["matched_control"] == MATCHED_CONTROL[r["candidate_id"]]
    # Exact accepted M15/M16.1 Stage C1 rules copied.
    c1 = config["evaluation"]["stage_c1_rules"]
    assert c1["clean_route"] == {
        "clean_delta_vs_k03_min": 0.001,
        "minimum_nonnegative_folds_vs_k03": 4,
        "worst_robustness_delta_vs_k03_min": -0.003,
        "mean_robustness_delta_vs_k03_min": -0.001,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    assert c1["robustness_route"] == {
        "worst_frozen_robustness_delta_vs_k03_min": 0.005,
        "clean_delta_vs_k03_min": -0.002,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    c2 = config["evaluation"]["stage_c2_rules"]
    assert c2["route_a"]["clean_delta_vs_k03_min"] == 0.003
    assert c2["route_b"]["worst_frozen_robustness_delta_vs_k03_min"] == 0.005
    assert config["kernel_models"]["polynomial_coefficient"] == 0.3
    assert config["kernel_models"]["cox_l2"] == 0.015
    assert config["kernel_models"]["ranking_l2"] == 0.015
    assert "maxiter=300" in config["kernel_models"]["optimizer"]
    assert config["preprocessing"]["rank_gaussian"]["probability_floor"] == 1e-6
    assert config["preprocessing"]["rank_gaussian"]["min_distinct_training_values_exclusive"] == 10
    assert config["balanced_ranking"]["l2"] == 1.0
    assert config["balanced_ranking"]["max_iter"] == 400
    assert config["opponent_weighted_cox"]["l2"] == 0.015
    assert config["martingale_regression"]["model_params"]["reg_lambda"] == 5.0
    assert config["martingale_regression"]["model_params"]["seed"] == 0
    assert [v["weight"] for v in config["multiview"]["view_definitions"]] == [0.50, 0.20, 0.10, 0.10, 0.10]
    assert config["ensembles"]["k03_weight"] == 2.0 / 3.0
    assert config["ensembles"]["new_model_weight"] == 1.0 / 3.0
    assert config["resource_policy"]["initial_campaign_wall_budget_seconds"] == 3600
    assert config["resource_policy"]["max_total_compute_threads"] == 4
    assert config["resource_policy"]["process_tree_memory_target_gib"] == 2.0
    assert config["resource_policy"]["hard_process_tree_ceiling_gib"] == 10.0
    assert tuple(config["decision_contract"]["allowed_stop_conditions"]) == ALLOWED_STOP_CONDITIONS
    assert tuple(config["expected_deliverables"]) == EXPECTED_DELIVERABLES
    integ = config["integrity_requirements"]
    assert len(integ["preserved_tracked_files_sha256"]) == 674
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert len(integ["m16_1_reports_sha256"]) == 9
    assert len(integ["private_reference_artifacts_sha256"]) == 4
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    canonical = json.dumps(json.loads(raw), indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert raw == canonical


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c["scope_and_constraints"].__setitem__("cpu_only", False),
        lambda c: c["scope_and_constraints"].__setitem__("public_notebook_never_executed", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_panel_expansion_beyond_16_rows", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_kernel_sweeps", False),
        lambda c: c["resource_policy"].__setitem__("initial_campaign_wall_budget_seconds", 7200),
        lambda c: c["preprocessing"]["rank_gaussian"].__setitem__("min_distinct_training_values_exclusive", 5),
        lambda c: c["preprocessing"]["rank_gaussian"].__setitem__("validation_or_test_reference_forbidden", False),
        lambda c: c["kernel_models"].__setitem__("polynomial_coefficient", 0.5),
        lambda c: c["kernel_models"].__setitem__("cox_l2", 0.1),
        lambda c: c["kernel_models"].__setitem__("ranking_l2", 0.1),
        lambda c: c["balanced_ranking"].__setitem__("l2", 0.015),
        lambda c: c["opponent_weighted_cox"].__setitem__("l2", 0.1),
        lambda c: c["martingale_regression"]["model_params"].__setitem__("seed", 7),
        lambda c: c["multiview"]["view_definitions"][0].__setitem__("weight", 0.4),
        lambda c: c["multiview"].__setitem__("no_ecog_omission_primary_panel", False),
        lambda c: c["ensembles"].__setitem__("k03_weight", 0.5),
        lambda c: c["candidate_panel"].pop(),
        lambda c: c["candidate_panel"][1].__setitem__("role", "candidate"),
        lambda c: c["candidate_panel"][5].__setitem__("matched_control", "REF_K03"),
        lambda c: c["evaluation"]["stage_c1_rules"]["clean_route"].__setitem__("clean_delta_vs_k03_min", 0.0005),
        lambda c: c["evaluation"]["stage_c1_rules"]["robustness_route"].__setitem__("worst_frozen_robustness_delta_vs_k03_min", 0.001),
        lambda c: c["evaluation"]["stage_c2_rules"]["route_a"].__setitem__("clean_delta_vs_k03_min", 0.001),
        lambda c: c["evaluation"]["bootstrap"].__setitem__("seed", 1),
        lambda c: c["scenarios"].__setitem__("no_retraining_during_validation_stress_evaluation", False),
        lambda c: c["decision_contract"]["allowed_stop_conditions"].pop(),
        lambda c: c["expected_deliverables"].pop(),
    ],
)
def test_m16_2_config_rejects_tampering(mutator) -> None:
    config, _ = load_m16_2_config(CONFIG_PATH)
    tampered = copy.deepcopy(config)
    mutator(tampered)
    with pytest.raises(M16_2ConfigError):
        validate_m16_2_config(tampered)


def test_mandatory_verification_suite_passes_with_required_checks() -> None:
    report = run_m16_2_verification()
    assert report["all_checks_passed"] is True
    required = {
        "kernel_symmetry_psd_centering_determinism",
        "objectives_pair_semantics_and_weight_parity",
        "linear_kernel_equivalence_explicit_feature_space",
        "nelson_aalen_martingale_targets",
        "risk_direction_synthetic_fixtures",
        "training_only_preprocessing_and_normalization",
        "multiview_identity_fingerprint_no_retraining",
        "validation_stress_no_retraining",
    }
    assert required.issubset(set(report["checks"]))
    for key in required:
        assert report["checks"][key]["passed"] is True, key
    k = report["checks"]["kernel_symmetry_psd_centering_determinism"]["details"]
    assert k["linear"]["symmetry_max_abs_diff"] <= 1e-10
    assert k["polynomial"]["out_of_sample_centering_reconstruction_max_abs_diff"] <= 1e-8
    assert k["polynomial"]["single_patient_finite"] is True
    lin = report["checks"]["linear_kernel_equivalence_explicit_feature_space"]
    assert lin["cox_prediction_max_abs_diff"] < 1e-4
    assert lin["pairwise_ranking_prediction_max_abs_diff"] < 1e-4
    na = report["checks"]["nelson_aalen_martingale_targets"]
    assert np.allclose(na["computed_H"], [1.0 / 3.0, 1.0 / 3.0, 4.0 / 3.0], atol=1e-12)
    assert np.allclose(na["computed_target"], [2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], atol=1e-12)
    assert report["checks"]["multiview_identity_fingerprint_no_retraining"]["fit_calls_during_view_inference"] == 0


def test_kernel_basis_and_objective_primitives() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(18, 4))
    for kt in ("linear", "polynomial"):
        b = fit_kernel_basis(X, kernel_type=kt)
        K = kernel_matrix(X, X, kernel_type=kt, p=4)
        cK = K - K.mean(axis=0)[None, :] - K.mean(axis=1)[:, None] + K.mean()
        assert np.allclose(b.Z_train @ b.Z_train.T, cK, atol=1e-8)
        Xq = rng.normal(size=(3, 4))
        Zq = b.transform(Xq)
        cross = kernel_matrix(Xq, X, kernel_type=kt, p=4)
        cross -= K.mean(axis=0)[None, :] + cross.mean(axis=1)[:, None] - K.mean()
        assert np.allclose(Zq @ b.Z_train.T, cross, atol=1e-8)
        assert b.transform(Xq[:1]).shape[0] == 1
    # Event/pair objectives and balanced ranking convergence on small deterministic fixture.
    event = np.array([1, 0, 1, 1, 0, 1, 0, 1], dtype=int)
    time = np.array([1.0, 2.0, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0])
    Xs = rng.normal(size=(8, 3))
    kc = KernelCoxModel.fit(Xs, event, time, kernel_type="linear", l2=0.05)
    kr = KernelRankingModel.fit(Xs, event, time, kernel_type="linear", l2=0.05)
    pred_c = kc.predict_raw(Xs)
    pred_r = kr.predict_raw(Xs)
    assert np.isfinite(pred_c).all() and np.isfinite(pred_r).all()
    assert kc.diagnostics["optimizer_success"] and kr.diagnostics["optimizer_success"]
    br = BalancedLinearRankingModel.fit(Xs, event, time, l2=0.05, max_iter=300)
    assert br.diagnostics["optimizer_success"]
    assert br.predict_raw(Xs).shape == (8,)
    opp_w, opp_c = make_opponent_event_weights(event, time)
    assert abs(float(opp_w.sum()) - 1.0) < 1e-12 and bool((opp_w[event == 0] == 0).all())
    assert opp_c[event == 0].sum() == 0
    uni = make_uniform_event_weights(event)
    assert abs(float(uni.sum()) - 1.0) < 1e-12
    # Martingale target fixture and risk-prediction finite.
    target, meta = martingale_residual_targets([1, 0, 1], [1.0, 2.0, 3.0])
    assert np.allclose(target, [2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], atol=1e-12)
    assert meta["formula"] == "target_i = event_i - H(time_i)"
    xg = MartingaleXGBModel.fit(rng.normal(size=(30, 2)), np.ones(30, dtype=int), np.linspace(1, 30, 30))
    assert xg.predict_raw(rng.normal(size=(4, 2))).shape == (4,)


def test_rank_gaussian_preprocessing_on_actual_m5_transfer_features() -> None:
    contract, bundle = verify_frozen_m3_framework(
        REPO_ROOT / "data", REPO_ROOT / "configs/m3_validation.json", REPO_ROOT / "reports/m3_fold_manifest.json"
    )
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    sources = load_m5_feature_sources(REPO_ROOT / "data", include_ids=dev_ids)
    ds = build_m5_feature_dataset(sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
    blocks = {str(k): str(v) for k, v in ds.manifest["feature_blocks"].items()}
    raw = ds.X.reset_index(drop=True)
    train_ids = [pid for pid in dev_ids[:160]]
    val_ids = [pid for pid in dev_ids[160:220]]
    probe_train = build_m5_feature_dataset(
        load_m5_feature_sources(REPO_ROOT / "data", include_ids=train_ids),
        feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True
    ) if False else None
    train_raw = raw.iloc[[dev_ids.index(p) for p in train_ids]].reset_index(drop=True)
    val_raw = raw.iloc[[dev_ids.index(p) for p in val_ids]].reset_index(drop=True)
    # Build standard and Gaussian encodings with one clean implementation path.
    pre_std, Xtr_std, enc_std = build_fold_encoded_matrices(
        policy="standard", feature_columns=list(raw.columns), feature_blocks=blocks,
        train_raw=train_raw, raw_by_label={"clean": val_raw},
    )
    pre_gauss, Xtr_gauss, enc_gauss = build_fold_encoded_matrices(
        policy="rank_gaussian", feature_columns=list(raw.columns), feature_blocks=blocks,
        train_raw=train_raw, raw_by_label={"clean": val_raw},
    )
    assert list(Xtr_gauss.columns) == list(Xtr_std.columns) == list(enc_gauss["clean"].columns)
    assert len(pre_gauss.continuous_columns) > 0
    assert len(pre_gauss.continuous_columns) < len(Xtr_std.columns)
    cont = set(pre_gauss.continuous_columns)
    noncont = [c for c in Xtr_gauss.columns if c not in cont]
    assert np.allclose(Xtr_gauss[noncont].to_numpy(), Xtr_std[noncont].to_numpy(), atol=0.0, rtol=0.0)
    assert np.array_equal(enc_gauss["clean"][noncont].to_numpy(), enc_std["clean"][noncont].to_numpy())
    assert np.isfinite(Xtr_gauss.to_numpy()).all() and np.isfinite(enc_gauss["clean"].to_numpy()).all()
    # Training-only post scaling means ~0 and std ~1 for transformed continuous columns.
    assert np.max(np.abs(Xtr_gauss[pre_gauss.continuous_columns].mean().to_numpy())) < 1e-10
    assert np.max(np.abs(Xtr_gauss[pre_gauss.continuous_columns].std(ddof=0).to_numpy() - 1.0)) < 1e-8
    # Transform invariance across row order and single-row/batch composition; unseen distribution isolation.
    pre2, _, enc2 = build_fold_encoded_matrices(
        policy="rank_gaussian", feature_columns=list(raw.columns), feature_blocks=blocks,
        train_raw=train_raw, raw_by_label={"clean": val_raw.iloc[::-1].reset_index(drop=True)},
    )
    assert np.allclose(enc2["clean"].to_numpy()[::-1], enc_gauss["clean"].to_numpy(), atol=1e-12, rtol=0.0)
    single = pre2.transform(val_raw.iloc[[0]])
    assert np.allclose(single.iloc[0].to_numpy(), enc2["clean"].iloc[-1].to_numpy(), atol=1e-12, rtol=0.0)
    assert pre2.state_fingerprint() == pre_gauss.state_fingerprint()


def test_multiview_view_source_identity_and_fixed_weight_aggregation() -> None:
    preds = {v["view_id"]: np.array([0.25, 0.75]) for v in [
        {"view_id": "clean"}, {"view_id": "omit_VS"}, {"view_id": "omit_ECG"},
        {"view_id": "omit_QS1"}, {"view_id": "omit_QS2"},
    ]}
    # Build weights exactly from config order via aggregate helper requires view IDs matching MULTIVIEW_VIEWS.
    from novartis_pfs.m16_2.config import MULTIVIEW_VIEWS
    preds = {v["view_id"]: np.array([0.25, 0.75]) for v in MULTIVIEW_VIEWS}
    agg = aggregate_multiview_views(preds)
    assert np.allclose(agg, [0.25, 0.75])
    # Unique contribution check: clean only differs -> weighted shift exactly 0.5.
    preds2 = {k: v.copy() for k, v in preds.items()}
    preds2["clean"] = np.array([0.45, 0.95])
    agg2 = aggregate_multiview_views(preds2)
    assert np.allclose(agg2, [0.25 + 0.5 * 0.20, 0.75 + 0.5 * 0.20])
    # Already-empty omission identity and preservation of outcomes/alignment on synthetic sources.
    from novartis_pfs.features.m5_factory import M5FeatureSources
    from novartis_pfs.modeling.types import PatientAlignment, StudyMetadata, SurvivalTargets
    supp = {
        "VS": pd.DataFrame({"USUBJID": ["0000000000000001"], "VSTESTDAY": ["0"]}),
        "ECG": pd.DataFrame(columns=["USUBJID", "ECGDAY"]),
        "QS1": pd.DataFrame(columns=["USUBJID", "QSDAY"]),
        "QS2": pd.DataFrame(columns=["USUBJID", "QSDAY"]),
    }
    main = pd.DataFrame({"USUBJID": ["0000000000000001"]})
    src = M5FeatureSources(
        main_source=main, supplementary_sources=supp,
        targets=SurvivalTargets(event=np.array([1]), time=np.array([100.0])),
        alignment=PatientAlignment(patient_ids=("0000000000000001",)),
        metadata=StudyMetadata(study_type=("2",)),
        m4_legacy_supplementary_sources={k: v.copy() for k, v in supp.items()},
    )
    view, already = generate_view_source(src, "VS")
    assert already is False and len(view.supplementary_sources["VS"]) == 0
    view_empty, already_empty = generate_view_source(src, "ECG")
    assert already_empty is True and view_empty is src
    assert view.targets.event.tolist() == src.targets.event.tolist()
    assert view.alignment.patient_ids == src.alignment.patient_ids

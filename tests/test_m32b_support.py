from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m32b.config import (
    CANDIDATE_IDS, CONTROL_IDS, EXACT_DELIVERABLES, M32B_CONFIG_FILE_SHA256,
    M32B_CONFIG_PATH, M32B_OWNER_RUNTIME_OBSERVATION_CONFIG, M32B_STARTING_CHECKPOINT,
    PANEL_IDS, RAW_COMPONENT_IDS, REFERENCE_IDS, ROUTE_A, ROUTE_B, ROUTE_C,
    M32BConfigError, canonical_json, compact_canonical_json, implementation_fingerprint,
    load_m32b_config,
)
from novartis_pfs.m32b.kernels import (
    cox_objective_grad, fit_kernel_model, kernel_gram, pairwise_objective_grad,
    synthetic_kernel_objective_verification, breslow_loss_grad,
)
from novartis_pfs.m32b.preprocessing import (
    KernelPreprocessor, MISSING_CATEGORY, MatchedTabularPreprocessor, category_strings,
)
from novartis_pfs.m32b.store import M32BStore, M32BStoreError
from novartis_pfs.m32b.worker_client import (
    run_catboost_self_test, worker_environment_info,
)

ROOT = Path(__file__).resolve().parents[1]


def test_m32b_config_locking_panel_routes_and_owner_observation():
    cfg, sha = load_m32b_config(ROOT / M32B_CONFIG_PATH)
    assert sha == M32B_CONFIG_FILE_SHA256
    assert cfg["starting_checkpoint"] == M32B_STARTING_CHECKPOINT
    assert tuple(cfg["panel_ids"]) == PANEL_IDS and len(PANEL_IDS) == 16
    assert len(set(PANEL_IDS)) == 16
    assert tuple(cfg["reference_ids"]) == REFERENCE_IDS
    assert tuple(cfg["control_ids"]) == CONTROL_IDS
    assert tuple(cfg["candidate_ids"]) == CANDIDATE_IDS and len(CANDIDATE_IDS) == 12
    assert tuple(cfg["raw_component_ids"]) == RAW_COMPONENT_IDS and len(RAW_COMPONENT_IDS) == 10
    assert tuple(cfg["deliverables"]) == EXACT_DELIVERABLES
    assert cfg["routes"]["route_a"] == ROUTE_A
    assert cfg["routes"]["route_b"] == ROUTE_B
    assert cfg["routes"]["route_c"] == ROUTE_C
    assert cfg["authorization"]["no_lightgbm_training"] is True
    assert cfg["authorization"]["no_gpu"] is True
    assert cfg["scope"]["no_package_installation"] is True
    assert cfg["resource_limits"]["wall_budget_seconds"] == 7200
    assert cfg["resource_limits"]["max_cpu_threads"] == 4
    assert cfg["resource_limits"]["target_rss_gib"] == 2.0
    assert cfg["resource_limits"]["hard_rss_gib"] == 10.0
    # Aggregation weights sum to one and reference complement uses 0.75/0.25.
    for row, weights in cfg["aggregation_weights"].items():
        assert abs(sum(float(v) for v in weights.values()) - 1.0) <= 1e-12, row
    assert cfg["aggregation_weights"]["K06_CB_KERNEL_COMPLEMENT"] == {"REF_K06": 0.75, "INDEPENDENT_CB_KERNEL": 0.25}
    assert cfg["aggregation_weights"]["CB_SURVIVAL_TRIO"] == {
        "CB_COX_CATEGORICAL": 0.3333333333333333, "CB_AFT": 0.3333333333333333, "CB_DISCRETE_HAZARD": 0.3333333333333333
    }
    assert cfg["aggregation_weights"]["INDEPENDENT_CB_KERNEL"] == {"CB_SURVIVAL_TRIO": 0.5, "KERNEL_COMPOSITE": 0.5}
    # Histories/routes/status precedence locked.
    assert cfg["status_precedence"][0].endswith("BLOCKED_INTEGRITY_OR_RUNTIME")
    assert cfg["status_precedence"][1].endswith("PARTIAL_CAMPAIGN_RESUMABLE")
    assert len(cfg["matched_comparisons"]) >= 15
    # Feature representation counts.
    assert {k: v["expected_raw_columns"] for k, v in cfg["feature_representations"].items()} == {
        "F1_COMPACT_NEUTRAL": 26, "F2_COMPACT_NEUTRAL_TOX": 34,
        "F3_TRANSFER_NEUTRAL": 141, "F4_KERNEL_PUBLIC_SAFE": 44,
    }
    # Owner-observed additive companion preserves historical runtime registry.
    obs = json.loads((ROOT / M32B_OWNER_RUNTIME_OBSERVATION_CONFIG).read_text(encoding="utf-8"))
    assert obs["historical_registry_modified"] is False
    assert obs["observations"][0]["compatibility_status"] == "OWNER_OBSERVED_IMPORT_COMPATIBILITY"
    assert obs["observations"][0]["independently_verified_numerical_compatibility"] == "NOT_ESTABLISHED_FUTURE_REQUIRED"
    assert obs["observations"][0]["deployment_parity_claimed"] is False
    assert hashlib.sha256((ROOT / "configs/kaggle_native_runtime_profile_registry.json").read_bytes()).hexdigest() == obs["historical_registry_sha256"]
    # Mutation guard.
    mutated = copy.deepcopy(cfg)
    mutated["scope"]["no_gpu_execution"] = False
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m32b.json"
        p.write_text(canonical_json(mutated), encoding="utf-8")
        with pytest.raises(M32BConfigError):
            load_m32b_config(p)
    mutated2 = copy.deepcopy(cfg)
    mutated2["routes"]["route_a"]["clean_delta_vs_ref_min"] = 0.0001
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m32b2.json"
        p.write_text(canonical_json(mutated2), encoding="utf-8")
        with pytest.raises(M32BConfigError):
            load_m32b_config(p)


def test_matched_preprocessing_categorical_and_missing_invariants():
    rng = np.random.default_rng(11)
    n = 40
    raw_train = np.column_stack([
        rng.normal(size=n),
        rng.choice([1, 2, 3, np.nan], size=n).astype(float),
        rng.normal(size=n),
        rng.choice([0, 1, 2, np.nan], size=n).astype(float),
    ])
    cols = ["x0", "nom1", "x1", "nom2"]
    nom = ["nom1", "nom2"]
    pre = MatchedTabularPreprocessor(cols, nom).fit(raw_train)
    num_tr = pre.transform_numeric_control(raw_train)
    cat_tr, cat_cols = pre.transform_native_categorical(raw_train)
    assert cat_cols == nom
    assert num_tr.shape[0] == n and cat_tr.shape[0] == n
    assert len([c for c in num_tr.columns if c.startswith("onehot__")]) >= 2
    assert set(cat_tr["nom1"]).issubset({"1", "2", "3", MISSING_CATEGORY})
    # Row-order and batch-composition invariance for both representations.
    perm = rng.permutation(n)
    assert np.allclose(pre.transform_numeric_control(raw_train[perm]).to_numpy(), num_tr.to_numpy()[perm])
    assert pre.transform_native_categorical(raw_train[perm])[0][["nom1", "nom2"]].reset_index(drop=True).equals(cat_tr[["nom1", "nom2"]].iloc[perm].reset_index(drop=True))
    assert np.allclose(pre.transform_numeric_control(raw_train[:17]).to_numpy(), num_tr.to_numpy()[:17])
    assert np.allclose(pre.transform_numeric_control(raw_train[17:]).to_numpy(), num_tr.to_numpy()[17:])
    # Unseen category -> all-zero onehot; native categorical passes string through without error.
    query = np.array([[0.0, 99.0, 0.0, np.nan], [np.nan, 1.0, 0.0, 2.0]])
    num_q = pre.transform_numeric_control(query)
    cat_q, _ = pre.transform_native_categorical(query)
    unseen_onehot = [c for c in num_q.columns if c.startswith("onehot__nom1__")]
    assert all(float(num_q.iloc[0][c]) == 0.0 for c in unseen_onehot)
    assert str(cat_q.iloc[0]["nom1"]) == "99"
    assert str(cat_q.iloc[1]["nom2"]) == "2"
    assert np.isfinite(num_q.to_numpy()).all()
    # Query does not alter training vocabulary/statistics.
    pre2 = MatchedTabularPreprocessor(cols, nom).fit(raw_train)
    assert pre2.describe() == pre.describe()
    assert category_strings(np.array([np.nan, 2.0, 2.5, "A"]))[0] == MISSING_CATEGORY


def test_kernel_preprocessing_public_vs_m16_and_fold_local_behavior():
    rng = np.random.default_rng(21)
    train = pd.DataFrame({
        "cont": rng.normal(size=80) * 2.0,
        "binary": rng.integers(0, 2, size=80).astype(float),
        "small": rng.choice([0.0, 1.0, 2.0], size=80),
    })
    train.loc[0, "cont"] = np.nan
    query = pd.DataFrame({"cont": rng.normal(size=10), "binary": rng.integers(0, 2, size=10).astype(float), "small": rng.choice([0.0, 1.0, 2.0], size=10)})
    pub = KernelPreprocessor(style="public", clip=4.0, eps=1e-3).fit(train)
    m16 = KernelPreprocessor(style="m16", clip=None, eps=1e-6).fit(train)
    pub_tr, pub_q = pub.transform(train), pub.transform(query)
    m16_tr, m16_q = m16.transform(train), m16.transform(query)
    assert pub_tr.shape == (80, 3) and pub_q.shape == (10, 3)
    assert np.isfinite(pub_tr).all() and np.isfinite(pub_q).all()
    assert np.all(pub_tr >= -4.0) and np.all(pub_tr <= 4.0)
    assert np.max(np.abs(pub_tr - m16_tr)) > 0.05
    assert len(pub.reference_sorted) == 1 and len(m16.reference_sorted) == 1  # only cont has >10 distinct
    # Training-only reference and batch/order invariance.
    assert np.allclose(pub.transform(train.iloc[::-1])[::-1], pub_tr)
    assert np.allclose(pub.transform(query.iloc[:4]), pub_q[:4])
    assert np.allclose(pub.transform(query.iloc[4:]), pub_q[4:])
    # Query extremes clip, missing handled via training median.
    extreme = pd.DataFrame({"cont": [1e4, -1e4, np.nan], "binary": [0.0, 1.0, 0.0], "small": [0.0, 1.0, 2.0]})
    extreme_out = pub.transform(extreme)
    assert np.isfinite(extreme_out).all() and np.all(extreme_out >= -4.0) and np.all(extreme_out <= 4.0)


def test_kernel_objective_verification_and_deterministic_fit():
    r = synthetic_kernel_objective_verification()
    assert r["status"] == "PASS" and r["failures"] == []
    assert r["objective_gradient_checks"]["gradients_pass_tolerance_1e_5"] is True
    assert r["objective_gradient_checks"]["cox_finite_difference_max_abs_error"] <= 1e-5
    assert r["objective_gradient_checks"]["pairwise_finite_difference_max_abs_error"] <= 1e-5
    assert r["basis_checks"]["reconstruction_max_abs_diff"] <= 1e-6
    assert r["basis_checks"]["out_of_sample_centering_max_abs_diff"] <= 1e-10
    assert r["preprocessing_checks"]["public_vs_m16_train_max_abs_diff"] > 0.01
    for kind in ("poly2", "poly3", "rbf", "additive_pair", "linear"):
        assert r["kernel_formula_checks"][kind]["psd_tolerance_1e_8"] is True
    # Deterministic fit repeated on synthetic data.
    rng = np.random.default_rng(33)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    ev = (rng.random(60) < 0.65).astype(int); ev[0] = 1; ev[1] = 1
    t = np.exp(rng.normal(size=60)) * 100.0
    m1, p1 = fit_kernel_model(X, ev, t, kernel_type="poly3", g=0.5, l2=0.02, objective="cox",
                              prep_style="public", prep_clip=4.0, prep_eps=1e-3,
                              eigen_threshold_mode="relative", max_iter=120)
    m2, p2 = fit_kernel_model(X, ev, t, kernel_type="poly3", g=0.5, l2=0.02, objective="cox",
                              prep_style="public", prep_clip=4.0, prep_eps=1e-3,
                              eigen_threshold_mode="relative", max_iter=120)
    pred1 = m1.predict_raw(p1.transform(X)); pred2 = m2.predict_raw(p2.transform(X))
    assert np.isfinite(pred1).all() and np.allclose(pred1, pred2, atol=1e-12)
    # Direct objective gradient consistency.
    Z = rng.normal(size=(25, 3)); b = np.array([0.2, -0.1, 0.05])
    ev2 = (rng.random(25) < 0.6).astype(int); ev2[0] = 1
    T2 = rng.uniform(1.0, 500.0, size=25); T2[1] = T2[2]
    loss, grad = cox_objective_grad(b, Z, ev2, T2, 0.05)
    assert np.isfinite(loss) and np.isfinite(grad).all()
    a_idx, b_idx = np.where(np.triu((ev2[:, None] == 1) & (T2[None, :] > T2[:, None]), 1))
    ploss, pgrad = pairwise_objective_grad(b, Z, a_idx, b_idx, 0.02)
    assert np.isfinite(ploss) and np.isfinite(pgrad).all()


def test_catboost_worker_environment_self_test_and_no_installation(tmp_path):
    info = worker_environment_info(ROOT)
    assert info["worker_python_executable"] is True
    assert info.get("blocker") is None, info
    probe = info["worker_probe"]
    assert probe["python_version"] == "3.12.12"
    assert probe["catboost_module_version"] == "1.2.10"
    assert probe["catboost_distribution_version"] == "1.2.10"
    assert probe["torch_imported"] is False and probe["tensorflow_imported"] is False
    res = run_catboost_self_test(ROOT, tmp_path)
    assert res["status"] == "PASS" and res["failures"] == []
    assert res["synthetic_only_no_real_patient_data"] is True
    checks = res["checks"]
    assert checks["cox_fit_finite"] is True and checks["aft_fit_finite"] is True
    assert checks["cox_risk_corr_true_risk"] > 0.3
    assert checks["aft_negative_time_corr_true_risk"] > 0.2
    assert checks["determinism_same_seed_max_abs_diff"] == 0.0
    assert checks["row_order_inference_max_abs_diff"] == 0.0
    assert checks["batch_composition_inference_max_abs_diff"] == 0.0
    assert checks["catboost_info_directory_absent"] is True
    assert checks["hazard_checks"]["event_after_last_boundary_all_event_free"] is True
    assert checks["hazard_checks"]["censored_partial_second_interval_only_first_negative"] is True
    assert not (ROOT / "catboost_info").exists()


def test_store_atomic_checksum_tamper_detection(tmp_path):
    store = M32BStore(tmp_path, config_sha="a" * 64, fingerprint="b" * 16, impl_sha="c" * 64)
    payload = {"fold_key": "2027:0", "panel_predictions": {"clean": {"REF_K06": [0.1, 0.2]}}}
    p = store.save_fold((2027, 0), payload)
    payload2 = dict(payload)
    payload2.update({"split_fingerprint": "d", "train_membership_sha256": "e", "val_membership_sha256": "f"})
    p = store.save_fold((2027, 0), payload2)
    loaded = store.load_fold((2027, 0), split_fingerprint="d", train_membership_sha256="e", val_membership_sha256="f")
    assert loaded is not None and loaded["split_fingerprint"] == "d"
    # Tamper body -> checksum failure.
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["panel_predictions"]["clean"]["REF_K06"] = [0.9, 0.9]
    p.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(M32BStoreError):
        store.load_fold((2027, 0), split_fingerprint="d", train_membership_sha256="e", val_membership_sha256="f")

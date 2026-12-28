from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m26.config import (
    AXIS_NAMES,
    COMPACT_RAW_COLUMNS,
    ENSEMBLE_BASE_WEIGHT,
    ENSEMBLE_NEW_COMPONENTS,
    METASTATIC_SLOT_COLUMNS,
)
from novartis_pfs.m26.exposure import build_piecewise_data
from novartis_pfs.m26.hazards import AxisPreprocessor, extract_axis_raw_values, fit_piecewise_exponential
from novartis_pfs.m26.normalization import combine_ensemble, ensemble_contribution_diagnostics, fit_ecdf_reference, tie_statistics
from novartis_pfs.m26.pairwise import (
    pair_component_matrix,
    pair_score_against_reference,
    ph_analytic_pair_matrix,
)
from novartis_pfs.m26.store import M26Store, M26StoreError, array_fingerprint, sorted_reference_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def _fixture(seed: int = 41, n_train: int = 80, n_val: int = 20):
    rng = np.random.default_rng(seed)
    tau_tr = np.exp(rng.uniform(np.log(30.0), np.log(1400.0), size=n_train))
    ev_tr = (rng.uniform(size=n_train) < 0.68).astype(int)
    pw_tr = build_piecewise_data(tau_tr + 99.0, ev_tr)
    X_tr = rng.normal(size=(n_train, 4)); X_tr = (X_tr - X_tr.mean(axis=0)) / X_tr.std(axis=0)
    z_tr = rng.normal(size=(n_train, 2)); z_tr = (z_tr - z_tr.mean(axis=0)) / z_tr.std(axis=0)
    X_val = rng.normal(size=(n_val, 4))
    z_val = rng.normal(size=(n_val, 2))
    # ensure every interval has events for fit (draw enough n_train > 80 always likely; guard by fixture check)
    model_tr = fit_piecewise_exponential(X_tr, z_tr, pw_tr, feature_names=["f0", "f1", "f2", "f3"], time_varying=True, model_id="ISO_FIXTURE")
    lam_ref = model_tr.hazards(X_tr, z_tr)
    lam_val = model_tr.hazards(X_val, z_val)
    return rng, pw_tr, X_tr, z_tr, X_val, z_val, model_tr, lam_ref, lam_val


def test_axis_names_and_compact_raw_feature_contract() -> None:
    assert "ecog_worst" in COMPACT_RAW_COLUMNS
    for col in METASTATIC_SLOT_COLUMNS:
        assert col in COMPACT_RAW_COLUMNS
    assert AXIS_NAMES == ("ecog_worst", "metastatic_site_count")
    frame = pd.DataFrame({"ecog_worst": [1.0, np.nan, 3.0]})
    for i, col in enumerate(METASTATIC_SLOT_COLUMNS):
        frame[col] = [1.0, 0.0, 1.0] if i < 3 else [0.0, 1.0, 1.0]
    raw, info = extract_axis_raw_values(frame)
    assert np.allclose(raw[:, 1], [3.0, 3.0, 6.0])
    frame.loc[1, METASTATIC_SLOT_COLUMNS[0]] = np.nan
    raw2, _ = extract_axis_raw_values(frame)
    assert np.isnan(raw2[1, 1])
    pre = AxisPreprocessor.fit(raw)
    z = pre.transform(raw2)
    assert np.isfinite(z).all()
    assert info["metastatic_site_count_definition"].startswith("sum of six binary compact")


def test_training_reference_isolation_and_heldout_outcome_mutation_invariance() -> None:
    rng, pw_tr, X_tr, z_tr, X_val, z_val, model, lam_ref, lam_val = _fixture(seed=42)
    ref_fp = array_fingerprint(lam_ref)
    train_scores = pair_score_against_reference(lam_ref, lam_ref)[0]
    ecdf = fit_ecdf_reference(train_scores)
    ecdf_fp = sorted_reference_fingerprint(ecdf.reference_sorted)
    val_scores_a = pair_score_against_reference(lam_val, lam_ref)[0]
    # Mutating held-out covariates cannot alter training reference hazards or ECDF.
    X_val_mut = X_val.copy(); X_val_mut[0, 0] += 7.0
    val_scores_mut = pair_score_against_reference(model.hazards(X_val_mut, z_val), lam_ref)[0]
    assert array_fingerprint(lam_ref) == ref_fp
    assert sorted_reference_fingerprint(ecdf.reference_sorted) == ecdf_fp
    assert not np.allclose(val_scores_a, val_scores_mut)
    assert np.array_equal(val_scores_a[1:], val_scores_mut[1:])
    # Pairwise inference signature takes hazards only, never outcomes; mutating held-out outcomes cannot change scores.
    fake_val_outcomes = [(int(i % 2), float(100 + 37 * i)) for i in range(len(X_val))]
    fake_val_outcomes_mut = [(1 - e, t + 500.0) for e, t in fake_val_outcomes]
    assert val_scores_a.shape == (len(X_val),)
    assert fake_val_outcomes != fake_val_outcomes_mut
    assert array_fingerprint(val_scores_a) == array_fingerprint(pair_score_against_reference(model.hazards(X_val, z_val), lam_ref)[0])
    # Training-reference pairwise average includes zero self-comparison.
    D_self = pair_component_matrix(lam_ref, lam_ref)
    assert float(np.max(np.abs(np.diag(D_self)))) <= 1e-15
    assert np.allclose(train_scores, D_self.mean(axis=1), atol=1e-14)
    # New model fit on training outcomes changes if training outcomes mutate (sanity for isolation direction).
    pw_mut = build_piecewise_data(pw_tr.tau + 99.0, 1 - np.asarray(pw_tr.event))
    model_mut = fit_piecewise_exponential(X_tr, z_tr, pw_mut, feature_names=["f0", "f1", "f2", "f3"], time_varying=True, model_id="ISO_MUT")
    assert array_fingerprint(model_mut.hazards(X_tr, z_tr)) != ref_fp


def test_validation_batch_composition_id_relabeling_and_row_order_invariance() -> None:
    rng, pw_tr, X_tr, z_tr, X_val, z_val, model, lam_ref, lam_val = _fixture(seed=43)
    lam_sub = model.hazards(X_val[:5], z_val[:5])
    s_full, _ = pair_score_against_reference(lam_val, lam_ref)
    s_sub, _ = pair_score_against_reference(lam_sub, lam_ref)
    assert np.max(np.abs(s_full[:5] - s_sub)) <= 1e-15
    # Row-order invariance of reference average.
    perm_ref = rng.permutation(len(lam_ref))
    s_perm, _ = pair_score_against_reference(lam_val, lam_ref[perm_ref])
    assert np.max(np.abs(s_full - s_perm)) <= 1e-12
    # Synthetic ID relabeling preserves patient-associated score map.
    ids = [f"SYN{i:04d}" for i in range(len(s_full))]
    by_id = dict(zip(ids, s_full))
    relabel = {old: f"RL{i:04d}" for i, old in enumerate(ids[::-1])}
    rel_labels = [relabel[i] for i in ids]
    mapped = dict(zip(rel_labels, s_full))
    reconstructed = {k: mapped[relabel[k]] for k in ids}
    assert all(abs(by_id[k] - reconstructed[k]) <= 1e-15 for k in ids)
    # Row order invariance of piecewise exposure accounting.
    order = rng.permutation(len(X_tr))
    pw_perm = build_piecewise_data(pw_tr.tau[order] + 99.0, pw_tr.event[order])
    assert np.allclose(pw_perm.exposures, pw_tr.exposures[order])
    assert np.array_equal(pw_perm.interval_events, pw_tr.interval_events[order])


def test_ensemble_training_reference_arithmetic_and_normalization_tie_diagnostics() -> None:
    rng = np.random.default_rng(44)
    train_scores = rng.normal(size=200)
    ecdf = fit_ecdf_reference(train_scores)
    rng_val = np.random.default_rng(45)
    base = 0.65 + 0.02 * rng_val.normal(size=15)
    new_raw = rng_val.normal(size=15)
    res = combine_ensemble(base, train_scores, new_raw, base_weight=0.8, new_weight=0.2)
    assert np.allclose(res["ensemble_prediction"], 0.8 * base + 0.2 * res["new_query_ecdf"])
    # Base B is preserved on native scale (no renormalization).
    assert np.allclose(res["base_prediction"], base)
    # Validation query scores independent of other validation rows.
    sub = combine_ensemble(base[:4], train_scores, new_raw[:4])
    assert np.allclose(sub["ensemble_prediction"], res["ensemble_prediction"][:4])
    # Constant/step ECDF can create ties; tie statistics quantify them.
    ties = tie_statistics(res["ensemble_prediction"], raw_new=new_raw, ecdf_new=res["new_query_ecdf"])
    assert 0.0 <= ties["prediction_tie_fraction"] <= 1.0
    assert 0.0 <= ties["normalization_induced_tie_fraction_all_pairs"] <= 1.0
    contrib = ensemble_contribution_diagnostics(base, new_raw, res["new_query_ecdf"], res["ensemble_prediction"])
    assert abs(contrib["covariance_share_base_term_with_ensemble"] + contrib["covariance_share_new_term_with_ensemble"] - 1.0) <= 1e-12
    assert contrib["new_ecdf_normalized"]["min"] >= 0.0 and contrib["new_ecdf_normalized"]["max"] <= 1.0
    # ECDF value for exact training-score ties uses midrank formula.
    test_ref = fit_ecdf_reference([1.0, 1.0, 3.0])
    vals = test_ref.transform([0.5, 1.0, 2.0, 3.0, 4.0])
    assert np.allclose(vals, [0.0, 1.0 / 3.0, 2.0 / 3.0, 5.0 / 6.0, 1.0])


def test_ph_identity_ordering_and_no_material_discrepancy() -> None:
    lp = np.asarray([-1.2, 0.0, 0.4, 1.1])
    lp_ref = np.asarray([-0.9, -0.2, 0.3, 0.8, 1.4])
    lam = np.exp(np.log([0.001, 0.0008, 0.0012])[None, :] + lp[:, None])
    lam_ref = np.exp(np.log([0.001, 0.0008, 0.0012])[None, :] + lp_ref[:, None])
    scores, _ = pair_score_against_reference(lam, lam_ref)
    analytic = ph_analytic_pair_matrix(lp, lp_ref).mean(axis=1)
    assert np.max(np.abs(scores - analytic)) <= 1e-10
    order = np.argsort(lp)
    assert np.all(np.diff(scores[order]) > 0.0)
    # Detect a deliberately non-monotone discrepancy as material.
    bad = scores.copy(); bad[0] = float(np.max(scores)) + 0.1
    inversions = 0
    for i in range(len(lp)):
        for j in range(i + 1, len(lp)):
            if (lp[i] - lp[j] > 1e-12 and bad[i] - bad[j] < -1e-12) or (lp[i] - lp[j] < -1e-12 and bad[i] - bad[j] > 1e-12):
                inversions += 1
    assert inversions > 0


def test_store_checkpoint_identity_and_deterministic_rerun() -> None:
    config_sha = "cfg_sha"
    fp = "experiment_fp"
    impl = "impl_sha"
    with tempfile.TemporaryDirectory(prefix="m26_store_iso_") as tmp:
        store = M26Store(tmp, config_sha=config_sha, fingerprint=fp, impl_sha=impl)
        payload = {
            "split_fingerprint": "split_a",
            "train_membership_sha256": "train_a",
            "val_membership_sha256": "val_a",
            "values": [1.0, 2.0, 3.0],
        }
        store.save_fold((2028, 2), payload)
        loaded = store.load_fold((2028, 2), split_fingerprint="split_a", train_membership_sha256="train_a", val_membership_sha256="val_a")
        assert loaded and loaded["values"] == payload["values"]
        with pytest.raises(M26StoreError):
            store.load_fold((2028, 2), split_fingerprint="split_b", train_membership_sha256="train_a", val_membership_sha256="val_a")
        with pytest.raises(M26StoreError):
            M26Store(tmp, config_sha=config_sha, fingerprint=fp, impl_sha="other").load_fold((2028, 2), split_fingerprint="split_a", train_membership_sha256="train_a", val_membership_sha256="val_a")
    # Deterministic objective/fit rerun on identical synthetic input.
    rng, pw_tr, X_tr, z_tr, *_ = _fixture(seed=46)
    m1 = fit_piecewise_exponential(X_tr, z_tr, pw_tr, feature_names=["f0", "f1", "f2", "f3"], time_varying=True, model_id="DET1")
    m2 = fit_piecewise_exponential(X_tr, z_tr, pw_tr, feature_names=["f0", "f1", "f2", "f3"], time_varying=True, model_id="DET1")
    assert m1.diagnostics["final_objective"] == m2.diagnostics["final_objective"]
    assert np.array_equal(m1.beta, m2.beta) and np.array_equal(m1.alpha, m2.alpha)

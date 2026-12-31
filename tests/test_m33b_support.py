from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m33b.config import (
    ALL_MODEL_FEATURE_COLUMNS,
    M33B_CONFIG_PATH,
    PANEL_IDS,
    SHORTLIST_FEATURES,
    load_config,
    sha256_file,
)
from novartis_pfs.m33b.crossfit import inner_folds_for_key
from novartis_pfs.m33b.features import (
    build_base_feature_table,
    build_clean_modality_points,
    build_scenario_temporal_data,
    compute_p07_j10_from_flat,
    destroyed_feature_tensor,
    j09_concordance_from_changes,
    j09_excess_from_changes,
)
from novartis_pfs.m33b.model import (
    fit_comparable_pair_correction,
    fit_standardizer,
    objective_gradient,
    predict_incremental,
    transform_standardizer,
)
from novartis_pfs.m33b.runner import (
    _fit_h_from_matrix,
    _fit_model_from_matrix,
    _predict_from_state,
)
from novartis_pfs.m33b.verification import (
    run_all_synthetic_verifications,
    verify_excess_concordance_oracle,
)
from novartis_pfs.validation.splits import build_validation_splits, load_validation_config

ROOT = Path(__file__).resolve().parents[1]
M33A_PATH = ROOT / "scripts/run_m33a_temporal_audit.py"


def _load_m33a_module():
    spec = importlib.util.spec_from_file_location("m33a_reference_module", M33A_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _synthetic_points():
    return {
        "M01": {
            "p1": [(0.0, 0.0), (14.0, 1.0), (28.0, 2.0), (42.0, 3.0)],
            "p2": [(0.0, 1.0), (14.0, 1.0), (28.0, 2.0)],
            "p3": [(0.0, 0.0), (14.0, 1.0)],
        },
        "M02": {
            "p1": [(0.0, 70.0), (14.0, 69.0), (28.0, 68.0), (42.0, 67.0)],
            "p2": [(0.0, 70.0), (14.0, 72.0), (28.0, 71.0)],
            "p3": [(0.0, 70.0), (14.0, 69.0)],
        },
        "M03": {
            "p1": [(0.0, 80.0), (14.0, 82.0), (28.0, 84.0), (42.0, 86.0)],
            "p2": [(0.0, 80.0), (14.0, 78.0), (28.0, 79.0)],
            "p3": [(0.0, 80.0), (14.0, 83.0)],
        },
    }


def test_m33b_config_locked_panel_and_deliverables_exist():
    cfg, sha = load_config(repo_root=ROOT)
    assert sha == sha256_file(ROOT / M33B_CONFIG_PATH)
    assert cfg["starting_checkpoint"] == "9c725a3ffbe4d1aad77f4196ab786b150ae90a0e"
    assert cfg["accepted_previous_status"] == "M33A_DISTINCT_TEMPORAL_INFORMATION_IDENTIFIED"
    assert len(cfg["panel"]) == 8 and [r["id"] for r in cfg["panel"]] == list(PANEL_IDS)
    assert cfg["correction_model"]["temperature"] == 0.10
    assert cfg["correction_model"]["lambda"] == 0.10
    assert cfg["correction_model"]["k06_coefficient_fixed"] == 1.0
    assert cfg["temporal_destruction"]["realizations"] == 20
    assert cfg["evaluation"]["bootstrap_replicates"] == 2000
    assert cfg["evaluation"]["bootstrap_seed"] == 3201
    assert cfg["resource_limits"]["wall_budget_seconds"] == 2400
    required = (
        "reports/M33B_temporal_survival_correction.md",
        "reports/m33b_feature_support.json",
        "reports/m33b_crossfit_verification.json",
        "reports/m33b_candidate_comparison.csv",
        "reports/m33b_paired_comparisons.json",
        "reports/m33b_temporal_destruction.json",
        "reports/m33b_robustness.json",
        "reports/m33b_feature_contribution.json",
        "reports/m33b_qualification_decision.json",
        "reports/m33b_runtime_integrity.json",
    )
    for rel in required:
        assert (ROOT / rel).is_file() and (ROOT / rel).stat().st_size > 0, rel


def test_m33a_feature_values_and_support_reproduced():
    m33a = _load_m33a_module()
    pts = _synthetic_points()
    dev_ids = ["p1", "p2", "p3"]
    data = build_scenario_temporal_data(pts, dev_ids, scenario_id="clean", tolerance=7.0)
    base, _diag = build_base_feature_table(data)
    # Compare matching and five shortlist concept values against M33A implementation.
    for pid in dev_ids:
        m01 = m33a.match_pair_patient(pts["M01"].get(pid, []), pts["M02"].get(pid, []), 7.0)["matches"]
        p01 = m33a.compute_pair_concepts(
            m01, sign_a=1, sign_b=-1, eps_a=0.5, eps_b=0.1, scale_a=1.0, scale_b=1.0
        )
        i = dev_ids.index(pid)
        for cid, col in (("J11", "P01_J11"), ("J03", "P01_J03"), ("J01", "P01_J01")):
            a, b = p01[cid], float(base.loc[i, col])
            assert (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-12) or (not np.isfinite(a) and not np.isfinite(b))
        m07 = m33a.match_pair_patient(pts["M02"].get(pid, []), pts["M03"].get(pid, []), 7.0)["matches"]
        p07 = m33a.compute_pair_concepts(
            m07, sign_a=-1, sign_b=0, eps_a=0.1, eps_b=1.0, scale_a=1.0, scale_b=1.0
        )
        # M33A J09 computed raw signs; our M33B J09 uses raw signed interval changes.
        a, b = p07["J09"], float(base.loc[i, "P07_J09"])
        assert (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-12) or (not np.isfinite(a) and not np.isfinite(b))
        # J10 scale used in M33A was unit-independent here; compare nonmissing pattern with unit scale.
        j10 = float(compute_p07_j10_from_flat(data.p07.offsets, data.p07.dA, data.p07.dB, 3, 1.0, 1.0)[i])
        assert np.isfinite(j10) == np.isfinite(p07["J10"])
        if np.isfinite(j10):
            assert abs(j10 - p07["J10"]) <= 1e-12
    # Committed support report reproduces M33A expected counts and distributions.
    sup = json.loads((ROOT / "reports/m33b_feature_support.json").read_text(encoding="utf-8"))
    assert sup["support_report"]["all_m33a_support_reproduced"] is True
    expected = {
        "P07_J09": (539, 539), "P07_J10": (686, 677),
        "P01_J11": (716, 414), "P01_J03": (716, 64), "P01_J01": (716, 51),
    }
    for c, (nm, nt) in expected.items():
        chk = sup["support_report"]["m33a_feature_checks"][c]
        assert chk["observed_nonmissing"] == nm and chk["observed_nontrivial"] == nt
    j09 = sup["support_report"]["j09_distribution"]
    assert j09["n_computable"] == 539
    assert j09["count_equal_0"] + j09["count_between_0_and_1"] + j09["count_equal_1"] == 539
    assert j09["count_equal_0"] == 131 and j09["count_between_0_and_1"] == 251 and j09["count_equal_1"] == 157
    ex = sup["support_report"]["j09_excess_support"]
    assert ex["n_patients_ge2_eligible_intervals"] == 351
    assert ex["n_patients_nonzero_excess"] == 182
    assert ex["support_gate"]["passes"] is True
    assert sup["excess_support_gate_available"] is True
    assert sup["m33a_interpretation_corrections"]["residual_variance_fraction"]
    # Historical M33A configuration evidence unchanged by M33B.
    assert sha256_file(ROOT / "configs/m33a_temporal_information.json") == "80356f3384620d579b0fe26a86d0fbc60ad8cf646d5113d6b62fd8866b202c03"


def test_j09_excess_oracle_and_marginal_interval_permutation_preservation():
    res = verify_excess_concordance_oracle()
    assert res["status"] == "PASS" and res["all_checks_passed"] is True
    assert res["checks"]["exhaustive_expected_zero_met"] is True
    assert res["checks"]["simultaneous_sign_reversal_invariant"] is True
    assert res["checks"]["single_modality_reversal_flips_sign"] is True
    assert res["checks"]["permutations_preserve_marginal_sign_counts"] is True
    # exact marginal preservation of interval changes under destruction
    pts = _synthetic_points()
    data = build_scenario_temporal_data(pts, ["p1", "p2", "p3"], scenario_id="clean", tolerance=7.0)
    cfg = {"temporal_destruction": {"realizations": 20, "seed_base": 3301, "seed_step": 37}}
    dest = destroyed_feature_tensor(data, ["p1", "p2", "p3"], cfg)
    assert dest["diagnostics"]["marginal_preservation_violations"] == 0
    assert dest["p07_changed"].shape == (20, len(data.p07.dA))
    # each realization's per-patient sorted multiset for P07 unchanged side+changed side equals original
    for k in range(20):
        for i in range(3):
            sl = slice(data.p07.offsets[i], data.p07.offsets[i + 1])
            orig_w = data.p07.dA[sl]
            orig_h = data.p07.dB[sl]
            if data.p07.offsets[i + 1] - data.p07.offsets[i] >= 2:
                if dest["p07_changed_side"][k] == 0:
                    new_w, new_h = dest["p07_changed"][k, sl], orig_h
                else:
                    new_w, new_h = orig_w, dest["p07_changed"][k, sl]
                assert np.array_equal(np.sort(orig_w), np.sort(new_w))
                assert np.array_equal(np.sort(orig_h), np.sort(new_h))
                assert abs(np.sum(orig_w) - np.sum(new_w)) <= 1e-12
                assert abs(np.sum(np.abs(orig_w)) - np.sum(np.abs(new_w))) <= 1e-12
                assert int(np.sum(orig_w > 0)) == int(np.sum(new_w > 0))
                assert int(np.sum(orig_w < 0)) == int(np.sum(new_w < 0))


def test_comparable_pair_gradient_recovery_determinism_and_training_only_scaling():
    syn = run_all_synthetic_verifications()
    assert syn["all_checks_passed"] is True
    model = syn["parts"]["comparable_pair_model"]
    assert model["checks"]["analytic_gradient_fd_pass"] is True
    assert model["checks"]["synthetic_parameter_recovery_pass"] is True
    assert model["checks"]["deterministic_refit_exact"] is True
    # direct finite difference and constant coefficient of K06
    rng = np.random.default_rng(1)
    d0 = rng.normal(size=200)
    dz = rng.normal(size=(200, 4))
    b = np.array([0.3, -0.2, 0.1, 0.05])
    loss, grad = objective_gradient(b, d0, dz)
    fd = np.zeros(4)
    eps = 1e-6
    for j in range(4):
        bp = b.copy(); bp[j] += eps
        bm = b.copy(); bm[j] -= eps
        lp, _ = objective_gradient(bp, d0, dz)
        lm, _ = objective_gradient(bm, d0, dz)
        fd[j] = (lp - lm) / (2 * eps)
    assert np.max(np.abs(grad - fd)) <= 1e-6
    fit1 = fit_comparable_pair_correction(d0, dz)
    fit2 = fit_comparable_pair_correction(d0, dz)
    assert np.array_equal(fit1["beta"], fit2["beta"])
    assert fit1["converged"] is True
    # training-only scaling and missing/zero-variance behavior
    Xtr = np.array([[1.0, 5.0, np.nan], [3.0, 5.0, 2.0], [5.0, 5.0, 4.0]])
    std = fit_standardizer(Xtr)
    Xval = np.array([[1000.0, -999.0, np.nan], [np.nan, 5.0, 100.0]])
    zv = transform_standardizer(Xval, std)
    assert std["mean"][0] == pytest.approx(3.0) and std["scale"][0] == pytest.approx(np.std([1, 3, 5], ddof=0))
    assert bool(std["zero_variance"][1]) is True and np.all(zv[:, 1] == 0.0)
    # observed column 2 uses training mean/scale; missing validation entry maps exactly to zero
    assert zv[0, 2] == 0.0 and np.all(np.isfinite(zv))
    assert zv[1, 2] == pytest.approx((100.0 - 3.0) / 1.0)
    # entirely missing training column is deterministic zero on training and validation
    Xtr_allmissing = np.column_stack([Xtr, np.full(len(Xtr), np.nan)])
    std2 = fit_standardizer(Xtr_allmissing)
    assert bool(std2["zero_variance"][3]) is True
    assert np.all(transform_standardizer(np.column_stack([Xval, [1.0, 2.0]]), std2)[:, 3] == 0.0)
    assert transform_standardizer(Xval, std).tolist() == zv.tolist()
    # zero correction for all-missing temporal information equals K06 exactly
    prod = predict_incremental(np.array([0.65, 0.35]), np.zeros((2, 4)), fit1["beta"])
    assert np.array_equal(prod, np.array([0.65, 0.35]))


def test_nested_crossfit_isolation_and_zero_correction_stress_contracts():
    cfg = load_validation_config(ROOT / "configs/m3_validation.json")
    bundle = build_validation_splits(ROOT / "data", cfg)
    ctx = SimpleNamespace(
        bundle=bundle,
        fold_index={
            (int(r.repeat_seed), int(f.outer_fold)): {
                "train_ids": sorted(str(x) for x in f.training_ids),
                "val_ids": sorted(str(x) for x in f.validation_ids),
            }
            for r in bundle.repeats for f in r.folds
        },
    )
    confirm = set(str(x) for x in bundle.confirmation.confirmation_ids)
    for key, meta in ctx.fold_index.items():
        train = set(meta["train_ids"])
        val = set(meta["val_ids"])
        inner = inner_folds_for_key(ctx, key)
        assert len(inner) == 3
        cover = []
        for item in inner:
            it = set(item["train_ids"]); iv = set(item["val_ids"])
            assert not (it & iv)
            assert it | iv == train
            assert not (iv & val) and not (it & val)
            assert not (iv & confirm) and not (it & confirm)
            cover.extend(item["val_ids"])
        assert len(cover) == len(set(cover)) == len(train) and set(cover) == train
    cf = json.loads((ROOT / "reports/m33b_crossfit_verification.json").read_text(encoding="utf-8"))
    assert cf["status"] == "PASS" and cf["all_checks_passed"] is True
    for k, v in cf["crossfit_checks"].items():
        if isinstance(v, bool):
            assert v is True, k
    assert cf["crossfit_checks"]["no_k05_inner_substitution"] is True
    assert cf["reference_k06_verification"]["reconstructed_clean_primary"] == pytest.approx(0.6537023243669238, abs=1e-12)
    rt = json.loads((ROOT / "reports/m33b_runtime_integrity.json").read_text(encoding="utf-8"))
    assert rt["final_status"] in {
        "M33B_TEMPORAL_PREDICTIVE_SIGNAL_IDENTIFIED",
        "M33B_SECONDARY_TEMPORAL_SIGNAL_REQUIRES_REVIEW",
        "M33B_DISTINCT_INFORMATION_WITHOUT_COMPETITIVE_GAIN",
        "M33B_TEMPORAL_SIGNAL_EXPLAINED_BY_CONTROLS",
        "M33B_PARTIAL_CAMPAIGN_RESUMABLE",
        "M33B_BLOCKED_INTEGRITY_OR_RUNTIME",
    }
    for k, v in rt["stress_specific_checks"].items():
        if k.endswith("__equal_k06"):
            assert v is True, k
    assert all(rt["modality_removal_checks"]["DIAG_REMOVE_VS"][k] for k in ("all_temporal_features_missing", "all_model_corrections_exactly_zero", "all_candidates_equal_stressed_k06"))
    assert all(rt["modality_removal_checks"]["DIAG_REMOVE_ECOG"].values())
    assert all(rt["modality_removal_checks"]["DIAG_REMOVE_ECG"].values())
    assert all(rt["invariance_checks"].values())


def test_row_order_batch_composition_invariance_synthetic():
    pts = _synthetic_points()
    ids = ["p1", "p2", "p3"]
    data1 = build_scenario_temporal_data(pts, ids, scenario_id="clean", tolerance=7.0)
    base1, _ = build_base_feature_table(data1)
    pts_perm = {k: {pid: pts[k][pid] for pid in reversed(ids)} for k in pts}
    data2 = build_scenario_temporal_data(pts_perm, list(reversed(ids)), scenario_id="clean", tolerance=7.0)
    base2, _ = build_base_feature_table(data2)
    cols = [c for c in ALL_MODEL_FEATURE_COLUMNS if c != "P07_J10"]
    assert np.allclose(base1[cols].to_numpy(dtype=float), base2[cols].to_numpy(dtype=float)[::-1], equal_nan=True)
    # transform is batch-composition and row-order equivariant
    X = base1[cols].to_numpy(dtype=float)
    std = fit_standardizer(X)
    full = transform_standardizer(X, std)
    batch = np.vstack([transform_standardizer(X[:1], std), transform_standardizer(X[1:], std)])
    assert np.array_equal(full, batch)
    perm = np.array([2, 0, 1])
    assert np.array_equal(transform_standardizer(X[perm], std), full[perm])

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import M5FeatureSources
from novartis_pfs.m23_1a.temporal import _synthetic_sources_with_prior, TemporalPolicyError
from novartis_pfs.m24b.config import (
    H6_ALPHA, H6_LAMBDA_DISPERSION, H6_TAU, H7_LAMBDA_CONSISTENCY,
    H6_TRAINING_PERMUTATION_SEED, H7_MISALIGNED_PERMUTATION_SEED,
    H8_LOW_MARGIN_THRESHOLD, H8_LOW_MARGIN_WEIGHT, L2_LOCKED,
    load_m24b_config, sha256_file, M24B_CONFIG_PATH,
)
from novartis_pfs.m24b.objectives import (
    GroupPairSpec, RobustLinearObjective, compute_h8_pair_weights,
    consistency_penalty_matrix, fit_robust_linear_ranker, pair_loss_grad,
)
from novartis_pfs.m24b.store import M24BStore, M24BStoreError
from novartis_pfs.m24b.transforms import (
    apply_longitudinal_selection, build_training_view_sources,
    build_heldout_scenario_sources, compute_domain_support_for_fold,
)
from novartis_pfs.m24b.verification import run_pre_survival_objective_verification

REPO = Path(__file__).resolve().parents[1]


def _synthetic_longitudinal_sources():
    ids = ["0000000000000001", "0000000000000002"]
    supp = {}
    legacy = {}
    for table, cols in LONGITUDINAL_COLUMNS.items():
        day_col = cols[1]
        # patient 1 baseline -10, followups 20, 40, 80, 99; patient 2 baseline 0, followup 70
        rows = []
        if table in ("ECOG",):
            for d in (-10, 20, 40, 80, 99):
                row = {c: "" for c in cols}; row["USUBJID"] = ids[0]; row[day_col] = str(d); row[cols[2]] = "1"; rows.append(row)
            row = {c: "" for c in cols}; row["USUBJID"] = ids[1]; row[day_col] = "0"; row[cols[2]] = "0"; rows.append(row)
            row = {c: "" for c in cols}; row["USUBJID"] = ids[1]; row[day_col] = "70"; row[cols[2]] = "1"; rows.append(row)
        else:
            for d in (-10, 20, 99):
                row = {c: "" for c in cols}; row["USUBJID"] = ids[0]; row[day_col] = str(d); rows.append(row)
        df = pd.DataFrame(rows, columns=list(cols))
        supp[table] = df
        legacy[table] = df.loc[:, list(cols)].copy()
    main_cols = ("USUBJID", "AGEGROUP", "MENOSTAT", "ETHNIC", "STAGEINIT", "STAGEBSL", "STAGEINITDAY", "META", "LOC", "HISTGRAD", "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5", *[f"METALOC{i}" for i in range(1, 7)], *[f"RECSTATUS{i}" for i in range(1, 4)])
    main = pd.DataFrame({c: ["" for _ in ids] for c in main_cols})
    main["USUBJID"] = ids
    from novartis_pfs.modeling.types import PatientAlignment, StudyMetadata, SurvivalTargets
    return M5FeatureSources(
        main_source=main,
        supplementary_sources=supp,
        targets=SurvivalTargets(event=np.zeros(2, dtype=int), time=np.full(2, 200.0)),
        alignment=PatientAlignment(patient_ids=tuple(ids)),
        metadata=StudyMetadata(study_type=("2", "2")),
        m4_legacy_supplementary_sources=legacy,
    )


def test_pre_survival_objective_verification_all_pass() -> None:
    res = run_pre_survival_objective_verification()
    assert res["status"] == "PASS"
    assert res["check_count"] == 24 and res["checks_passed"] == 24
    assert all(v["passed"] for v in res["checks"].values())
    # Re-run reproducibility
    res2 = run_pre_survival_objective_verification()
    assert res == res2


def test_h6_dispersion_and_group_weight_properties() -> None:
    rng = np.random.default_rng(7)
    n, d = 12, 4
    X = rng.normal(size=(n, d))
    ev = np.asarray([1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0], dtype=int)
    tm = np.asarray([200, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800], dtype=float)
    from novartis_pfs.modeling.m6_models import build_comparable_pairs
    a, b = build_comparable_pairs(ev, tm)
    groups = []
    for gi, mask in enumerate((np.arange(n) % 2 == 0, np.arange(n) % 3 == 0, np.arange(n) >= 4)):
        loc = np.flatnonzero(mask)
        aa, bb = build_comparable_pairs(ev[loc], tm[loc])
        groups.append(GroupPairSpec(f"G{gi}", loc[aa], loc[bb], len(loc), int(ev[loc].sum()), int((1 - ev[loc]).sum())))
    w = rng.normal(scale=0.2, size=d)
    obj_b = RobustLinearObjective(X, a, b, mode="h6b", groups=groups, lambda_group=H6_LAMBDA_DISPERSION)
    val, grad = obj_b.objective_gradient(w)
    losses, grads = obj_b._group_losses_grads(w)
    mean_l = float(np.mean(losses))
    disp = float(np.mean((losses - mean_l) ** 2))
    l_g, g_g = pair_loss_grad(X, w, a, b)
    expected_val = l_g + H6_LAMBDA_DISPERSION * disp + 0.5 * L2_LOCKED * float(w @ w)
    exp_grad = g_g + 0.5 * L2_LOCKED * 2.0 * w
    for lv, gr in zip(losses, grads):
        exp_grad = exp_grad + H6_LAMBDA_DISPERSION * (2.0 * (lv - mean_l) / len(losses)) * gr
    assert val == pytest.approx(expected_val, abs=1e-12)
    assert np.allclose(grad, exp_grad, atol=1e-12)
    diag = obj_b.diagnostics(w)
    assert diag["group_loss_dispersion"] == pytest.approx(disp, abs=1e-15)
    assert diag["group_robust_weights"] == pytest.approx([1 / len(groups)] * len(groups))


def test_h7_penalty_identity_direct_quadratic_and_misalignment() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(20, 5))
    views = [X + rng.normal(scale=0.1, size=X.shape) for _ in range(3)]
    cons = consistency_penalty_matrix(X, views)
    assert cons["min_eigenvalue"] >= -1e-9 * max(1.0, cons["max_eigenvalue"])
    w = rng.normal(size=5)
    direct = np.mean([np.mean(((X - V) @ w) ** 2) for V in views])
    assert direct == pytest.approx(float(w @ (cons["P"] @ w)), abs=1e-12)
    zero = consistency_penalty_matrix(X, [X.copy(), X.copy(), X.copy()])
    assert zero["trace"] == 0.0 and np.max(np.abs(zero["P"])) == 0.0
    # Misaligned permuted views preserve marginals but differ in penalty.
    perm = np.random.default_rng(H7_MISALIGNED_PERMUTATION_SEED).permutation(len(X))
    mis_views = [V[perm] for V in views]
    for V, MV in zip(views, mis_views):
        assert np.allclose(np.sort(V, axis=0), np.sort(MV, axis=0))
    mis = consistency_penalty_matrix(X, mis_views)
    assert mis["trace"] > cons["trace"]
    # Combined objective gradient finite difference check
    ev = np.asarray([1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=int)
    tm = np.linspace(200, 900, 20)
    from novartis_pfs.modeling.m6_models import build_comparable_pairs
    a, b = build_comparable_pairs(ev, tm)
    obj = RobustLinearObjective(X, a, b, mode="h7", consistency_P=cons["P"])
    val, grad = obj.objective_gradient(w)
    eps = 1e-6
    for j in range(5):
        wp = w.copy(); wm = w.copy(); wp[j] += eps; wm[j] -= eps
        fd = (obj.objective_gradient(wp)[0] - obj.objective_gradient(wm)[0]) / (2 * eps)
        assert fd == pytest.approx(float(grad[j]), abs=1e-6)


def test_h8_weights_isolation_threshold_and_mass() -> None:
    ng = 8
    ig = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)
    comp = np.zeros((ng, 3))
    # rows groups: same-inner pair (0,1) margin .05; (1,2) margin .2; (4,5) margin .08; others cross
    vals = np.asarray([0.50, 0.55, 0.75, 0.90, 0.20, 0.28, 0.60, 0.10])
    comp[:, 0] = vals; comp[:, 1] = vals; comp[:, 2] = 0.0
    pa = np.asarray([0, 0, 0, 1, 2, 4, 4, 5, 3], dtype=int)
    pb = np.asarray([1, 2, 4, 3, 3, 5, 7, 6, 7], dtype=int)
    hw = compute_h8_pair_weights(
        train_ids=[f"id{i}" for i in range(ng)], a_idx=pa, b_idx=pb,
        inner_group_values=ig, inner_component_scores=comp,
        low_margin_threshold=H8_LOW_MARGIN_THRESHOLD, low_margin_weight=H8_LOW_MARGIN_WEIGHT,
    )
    low = hw["low_mask"]
    assert low.tolist() == [True, False, False, False, False, True, False, False, False]
    assert abs(float(np.mean(hw["pair_weights"])) - 1.0) < 1e-12
    assert abs(float(np.sum(hw["pair_weights"])) - len(pa)) < 1e-12
    assert hw["summary"]["n_pairs"] == len(pa)
    # changing score of patient 6 affects only pairs involving patient 6 (cross-inner here)
    comp2 = comp.copy(); comp2[6, :2] += 0.4
    hw2 = compute_h8_pair_weights(
        train_ids=[f"id{i}" for i in range(ng)], a_idx=pa, b_idx=pb,
        inner_group_values=ig, inner_component_scores=comp2,
        low_margin_threshold=H8_LOW_MARGIN_THRESHOLD, low_margin_weight=H8_LOW_MARGIN_WEIGHT,
    )
    # pair (0,1) and (4,5) weights unchanged because patient 6 appears only in pair index 6/8
    assert hw2["raw_weights"][0] == hw["raw_weights"][0]
    assert hw2["raw_weights"][5] == hw["raw_weights"][5]
    # same-inner margin exactly 0.10 excluded (strict <)
    comp3 = comp.copy(); comp3[0, :2] = 0.50; comp3[1, :2] = 0.75
    hw3 = compute_h8_pair_weights(
        train_ids=[f"id{i}" for i in range(ng)], a_idx=pa, b_idx=pb,
        inner_group_values=ig, inner_component_scores=comp3,
        low_margin_threshold=0.25, low_margin_weight=1.5,
    )
    assert not bool(hw3["low_mask"][0])  # strict margin < threshold


def test_transforms_longitudinal_selection_and_training_view_day_semantics() -> None:
    src = _synthetic_longitudinal_sources()
    # TR01 baseline + latest per table
    tr01, _ = apply_longitudinal_selection(src, "baseline_and_latest")
    eco = tr01.supplementary_sources["ECOG"]
    p1 = eco.loc[eco["USUBJID"] == "0000000000000001", "ECOGDAY"].tolist()
    assert p1 == ["-10", "99"]
    # HO03 through Day 56 (baseline <=0 and <=56; 99 removed)
    ho03, _ = apply_longitudinal_selection(src, "through_day56")
    p1b = ho03.supplementary_sources["ECOG"].loc[ho03.supplementary_sources["ECOG"]["USUBJID"] == "0000000000000001", "ECOGDAY"].tolist()
    assert p1b == ["-10", "20", "40"]
    # HO04 baseline + Days 57-99
    ho04, _ = apply_longitudinal_selection(src, "baseline_or_day57_99")
    p1c = ho04.supplementary_sources["ECOG"].loc[ho04.supplementary_sources["ECOG"]["USUBJID"] == "0000000000000001", "ECOGDAY"].tolist()
    assert p1c == ["-10", "80", "99"]
    # HO06 anchor 56 picks 40 (|40-56|=16 vs |80-56|=24) + baseline
    ho06, _ = apply_longitudinal_selection(src, "baseline_one_followup_anchor", anchor=56.0)
    p1d = ho06.supplementary_sources["ECOG"].loc[ho06.supplementary_sources["ECOG"]["USUBJID"] == "0000000000000001", "ECOGDAY"].tolist()
    assert p1d == ["-10", "40"]
    # baseline only baseline <=0
    bo, _ = apply_longitudinal_selection(src, "baseline_only")
    assert set(bo.supplementary_sources["ECOG"]["ECOGDAY"].tolist()) == {"-10", "0"}


def test_prior_temporal_policy_transforms_ho01_ho02_ho05_ho07_ho08() -> None:
    pid = "0000000000000001"
    base_med = {"USUBJID": pid, "PTMEDNAM": "1", "PTMEDSTARTDAY": "-100", "PTMEDENDDAY": "-50", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "2"}
    src = _synthetic_sources_with_prior(prior_med_rows=[base_med, {**base_med, "PTMEDSTARTDAY": "", "PTMEDENDDAY": ""}])
    main_cols = list(src.main_source.columns)
    raw_main = src.main_source.copy(deep=True)
    for c in ("CTCCOUNT", "SAECOUNT", "AEACNRIB"):
        raw_main[c] = "1"
    from novartis_pfs.m22.config import VIEW_COLUMNS, VIEW_NAMES
    for g in VIEW_NAMES:
        for c in VIEW_COLUMNS[g]:
            raw_main[c] = "0"
    # need all required columns in main_source? HO transforms only use raw_main for HO07 blanking and prior rows; main source from synthetic lacks toxicity cols but raw_main separate.
    ho = build_heldout_scenario_sources(src, raw_main)
    # HO01 removes unknown-start row -> only known row remains
    assert len(ho["HO01_HISTORICAL_TIMING_UNCERTAINTY"]["sources"].supplementary_sources["PriorMED"]) == 1
    # HO02 also blanks response/reason on remaining row
    pm2 = ho["HO02_COMBINED_TEMPORAL_UNCERTAINTY"]["sources"].supplementary_sources["PriorMED"]
    assert len(pm2) == 1 and pm2["PTMEDBRESP"].iloc[0] == "" and pm2["PTMEDREAS"].iloc[0] == ""
    # HO05 drops ECG/QS1/QS2
    for t in ("ECG", "QS1", "QS2"):
        assert len(ho["HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION"]["sources"].supplementary_sources[t]) == 0
    # HO07 toxicity blanked in raw_main
    rm7 = ho["HO07_TOXICITY_LONGITUDINAL_REDUCTION"]["raw_main"]
    assert (rm7["CTCCOUNT"].astype(str).str.strip() == "").all() and (rm7["SAECOUNT"].astype(str).str.strip() == "").all()
    # HO08 ECG removed and ECOG baseline only (no followup rows)
    h8src = ho["HO08_EARLY_HISTORY_MODALITY_DISRUPTION"]["sources"]
    assert len(h8src.supplementary_sources["ECG"]) == 0
    # explicit future prior start rejected
    bad = _synthetic_sources_with_prior(prior_med_rows=[{**base_med, "PTMEDSTARTDAY": "150"}], prior_rad_rows=[], prior_sur_rows=[])
    with pytest.raises(TemporalPolicyError):
        build_heldout_scenario_sources(bad, raw_main)


def test_checkpoint_store_tamper_and_identity(tmp_path: Path) -> None:
    impl = {"combined_sha256": "abc", "files": {}, "version": "v"}
    store = M24BStore(tmp_path, "fp0123456789abcdef", "cfgsha", impl)
    saved = store.save_fold((2027, 0), "splitfp", {"clean_scores": {"R00_K03": 0.65}})
    loaded = store.load_fold((2027, 0), "splitfp")
    assert loaded is not None and loaded["clean_scores"]["R00_K03"] == 0.65
    with pytest.raises(M24BStoreError):
        store.load_fold((2027, 0), "wrong")
    p = store.fold_path((2027, 0))
    data = json.loads(p.read_text())
    data["clean_scores"]["R00_K03"] = 0.99
    p.write_text(json.dumps(data))
    with pytest.raises(M24BStoreError):
        store.load_fold((2027, 0), "splitfp")
    with pytest.raises(M24BStoreError):
        M24BStore(tmp_path, "fp0123456789abcdef", "cfgsha", {"combined_sha256": "different", "files": {}, "version": "v"})


def test_domain_support_eligibility_synthetic() -> None:
    ids = [f"{i:016x}" for i in range(1, 9)]
    masks = {
        "D_OK": np.asarray([1, 1, 1, 1, 1, 0, 0, 0], dtype=bool),
        "D_FAIL": np.asarray([1, 0, 0, 0, 0, 0, 0, 0], dtype=bool),
    }
    ev = np.asarray([1, 1, 0, 0, 0, 1, 0, 1], dtype=int)
    tm = np.asarray([200, 300, 350, 400, 450, 500, 550, 600], dtype=float)
    sup = compute_domain_support_for_fold(
        masks=masks, dev_ids=ids, train_ids=ids[:5], event=ev, time=tm,
        domains=["D_OK", "D_FAIL"], min_patients=4, min_events=2, min_censored=2, min_pairs=1,
    )
    assert sup["eligible_domains"] == ["D_OK"]
    assert sup["excluded_domains"] == ["D_FAIL"]
    assert sup["domains"]["D_FAIL"]["reasons_ineligible"]

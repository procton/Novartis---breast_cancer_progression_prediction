from __future__ import annotations

import importlib.util
import itertools
import json
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts/run_m33a_temporal_audit.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("m33a_audit_module", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


M33A = _load_module()


def _brute_pair_max_matching(a_days, b_days, tol):
    best = (0, 0.0)
    n, m = len(a_days), len(b_days)
    # Enumerate small matchings via recursion.
    def rec(i, used_b, count, cost):
        nonlocal best
        if (count, -cost) > (best[0], -best[1]):
            best = (count, cost)
        if i >= n:
            return
        # skip A
        rec(i + 1, used_b, count, cost)
        for j in range(m):
            if j in used_b:
                continue
            diff = abs(a_days[i] - b_days[j])
            if diff <= tol + 1e-12:
                used_b.add(j)
                rec(i + 1, used_b, count + 1, cost + diff)
                used_b.remove(j)
    rec(0, set(), 0, 0.0)
    return best


def test_temporal_matching_cardinality_no_reuse_baseline_post_separation_and_tiebreak():
    a = [(-10.0, 2.0), (-1.0, 1.0), (5.0, 9.0)]
    b = [(-2.0, 3.0), (0.0, 4.0), (6.0, 5.0)]
    res = M33A.match_pair_patient(a, b, tol=1.0)
    # Baseline (<=0) and post-baseline (>0) matching are kept separate.
    base = res["baseline_matches"]
    post = res["post_matches"]
    assert len(base) == 1 and len(post) == 1
    assert base[0][0] == -1.0 and base[0][2] == -2.0
    assert post[0][0] == 5.0 and post[0][2] == 6.0
    used_a = [m[0] for m in base] + [m[0] for m in post]
    used_b = [m[2] for m in base] + [m[2] for m in post]
    assert len(used_a) == len(set(used_a)) and len(used_b) == len(set(used_b))

    # Compare DP with brute force max cardinality/min sep on random small fixtures.
    rng = np.random.default_rng(7)
    for _ in range(40):
        na = int(rng.integers(1, 5))
        nb = int(rng.integers(1, 5))
        ad = sorted(float(x) for x in rng.integers(-5, 6, size=na))
        bd = sorted(float(x) for x in rng.integers(-5, 6, size=nb))
        # Resolve duplicate days for matching inputs.
        ad = sorted(set(ad))
        bd = sorted(set(bd))
        tol_random = float(rng.choice([0.0, 1.0, 3.0, 7.0]))
        obs_a = [(d, 1.0) for d in ad]
        obs_b = [(d, 2.0) for d in bd]
        got = M33A._pair_dp_match(obs_a, obs_b, tol_random)
        got_count = len(got)
        got_cost = sum(abs(m[0] - m[2]) for m in got)
        exp_count, exp_cost = _brute_pair_max_matching(ad, bd, tol_random)
        assert got_count == exp_count
        assert got_cost == pytest.approx(exp_cost, abs=1e-9)
        assert len({m[0] for m in got}) == len(got)
        assert len({m[2] for m in got}) == len(got)
        assert all(abs(m[0] - m[2]) <= tol_random + 1e-12 for m in got)

    # Deterministic tie-break: two equally good single matches; lower day sum selected.
    tie = M33A._pair_dp_match([(0.0, 1.0)], [(-1.0, 3.0), (1.0, 2.0)], tol=1.0)
    assert len(tie) == 1
    assert M33A._pair_dp_match([(0.0, 1.0)], [(-1.0, 3.0), (1.0, 2.0)], tol=1.0) == tie
    # The tie-break minimizes matched day-sum, so -1 is preferred over +1.
    assert tie[0][2] == -1.0

    # Tolerance boundary inclusive.
    edge = M33A._pair_dp_match([(10.0, 1.0)], [(17.0, 2.0)], tol=7.0)
    assert len(edge) == 1
    assert len(M33A._pair_dp_match([(10.0, 1.0)], [(17.1, 2.0)], tol=7.0)) == 0


def test_triple_matching_max_range_tolerance_and_no_reuse():
    obs = [
        [(-1.0, 1.0), (14.0, 2.0)],
        [(0.0, 3.0), (15.0, 4.0)],
        [(-2.0, 5.0), (16.0, 6.0)],
    ]
    res = M33A.match_triple_patient(obs, tol=3.0)
    matches = res["matches"]
    assert len(matches) == 2
    for m in matches:
        days = [m[1], m[3], m[5]]
        assert max(days) - min(days) <= 3.0 + 1e-12
    assert len({m[1] for m in matches}) == len(matches)
    assert len({m[3] for m in matches}) == len(matches)
    assert len({m[5] for m in matches}) == len(matches)
    # Baseline/post separation: day 0 matched only with baseline period; primary 7-day tolerance not cross period.
    res2 = M33A.match_triple_patient(
        [
            [(0.0, 1.0), (5.0, 1.5)],
            [(0.0, 2.0), (5.0, 2.5)],
            [(0.0, 3.0), (5.0, 3.5)],
        ],
        tol=7.0,
    )
    assert len(res2["baseline_matches"]) == 1
    assert len(res2["post_matches"]) == 1


def test_outcome_exclusion_dev_only_loading_and_membership_key_only(tmp_path, monkeypatch):
    cfg, _sha = M33A.load_config()
    cfg = json.loads(json.dumps(cfg))
    cfg["membership"]["expected_count"] = 4

    # Membership loader must read only the development_ids key from the npz artifact.
    ids = [f"{i:016x}" for i in range(1, 5)]
    expected_sha = M33A.sha256_text("\n".join(sorted(ids)) + "\n")
    membership_path = tmp_path / "membership.npz"
    membership_path.write_bytes(b"placeholder")
    accessed = []

    class FakeArchive:
        files = ["development_ids", "events", "times"]
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def __getitem__(self, key):
            accessed.append(key)
            if key != "development_ids":
                raise AssertionError("Outcome/time array must never be accessed")
            return np.asarray(ids, dtype="<U16")

    monkeypatch.setattr(M33A.np, "load", lambda path, allow_pickle=False: FakeArchive())
    got = M33A.load_development_membership(
        tmp_path,
        cfg,
        membership_path=membership_path,
        expected_sha256=expected_sha,
    )
    assert got == sorted(ids)
    assert accessed == ["development_ids"]

    # Dev-only CSV loader must request only non-outcome columns and drop non-dev rows.
    csv_path = tmp_path / "train.csv"
    pd.DataFrame(
        {
            "USUBJID": ids,
            "PROGRESS": ["1"] * 4,
            "PROGRESSDAY": ["100"] * 4,
            "ECOGDAY": ["0", "1", "2", "3"],
            "ECOG": ["0", "1", "1", "2"],
        }
    ).to_csv(csv_path, index=False)
    captured_uses = []
    real_read_csv = M33A.pd.read_csv
    def capture_read_csv(*args, **kwargs):
        captured_uses.append(list(kwargs.get("usecols", [])))
        return real_read_csv(*args, **kwargs)
    monkeypatch.setattr(M33A.pd, "read_csv", capture_read_csv)
    dev = M33A.load_dev_table(
        csv_path,
        ["USUBJID", "ECOGDAY", "ECOG"],
        [ids[0], ids[2]],
    )
    assert set(dev["USUBJID"]) == {ids[0], ids[2]}
    assert list(dev.columns) == ["USUBJID", "ECOGDAY", "ECOG"]
    assert all(not any(c in ("PROGRESS", "PROGRESSDAY") for c in cols) for cols in captured_uses)


def test_day99_eligibility_duplicate_resolution_and_no_imputation():
    table = pd.DataFrame(
        {
            "USUBJID": ["p1", "p1", "p1", "p2", "p2", "p3"],
            "ECOGDAY": ["-5", "0", "99", "1", "1", "100"],
            "ECOG": ["1", "0", "2", "1", "2", "1"],
        }
    )
    pts = M33A.resolve_points(table.loc[table["USUBJID"] != "p3"], "ECOGDAY", "ECOG", "ordinal_conflict", {"0", "1", "2", "3", "4"})
    # Negative baseline day allowed, day 99 allowed; conflicting same-day ordinal omitted.
    assert pts["p1"] == [(-5.0, 1.0), (0.0, 0.0), (99.0, 2.0)]
    assert "p2" not in pts
    # Day 100 fails closed.
    with pytest.raises(Exception):
        M33A.resolve_points(table, "ECOGDAY", "ECOG", "ordinal_conflict", {"0", "1", "2", "3", "4"})

    # Continuous same-day duplicate resolves to median; no interpolation across missing days.
    vs = pd.DataFrame(
        {
            "USUBJID": ["p1", "p1", "p1"],
            "VSTESTDAY": ["0", "0", "42"],
            "WEIGHT": ["60.0", "64.0", "62.0"],
        }
    )
    wpts = M33A.resolve_points(vs, "VSTESTDAY", "WEIGHT", "continuous_median")
    assert wpts["p1"] == [(0.0, 62.0), (42.0, 62.0)]

    sysbp = pd.DataFrame({"USUBJID": ["p1", "p1"], "VSTESTDAY": ["0", "10"], "SYSBP": ["120", "130"], "DIABP": ["80", "90"]})
    sp = M33A.resolve_points(sysbp, "VSTESTDAY", "SYSBP", "continuous_median")
    dp = M33A.resolve_points(sysbp, "VSTESTDAY", "DIABP", "continuous_median")
    pp = M33A.paired_difference_points(sp, dp, operation="difference")
    assert pp["p1"] == [(0.0, 40.0), (10.0, 40.0)]


def test_directional_concepts_weight_hypothesis_and_signed_only_separation():
    # ECOG orientation +1; QS1 global health orientation -1 (lower worse).
    def states(vals_a, vals_b, days=None):
        if days is None:
            days = [float(i * 14) for i in range(len(vals_a))]
        return [("post", d, a, d, b) for d, a, b in zip(days, vals_a, vals_b)]

    # Both worsen at first interval; both worsen again at second -> J01/J04 true, J02/J03 false.
    m_worse = states([0, 1, 2], [100, 80, 60])
    out = M33A.compute_pair_concepts(
        m_worse, sign_a=1, sign_b=-1, eps_a=0.5, eps_b=1.0, scale_a=1.0, scale_b=10.0
    )
    assert out["J01"] == 1.0 and out["J02"] == 0.0 and out["J03"] == 0.0
    assert out["J04"] == 1.0 and out["J05"] == 0.0 and out["J12"] == 0.0
    assert out["J09"] == 0.0  # raw signs opposite because one scale is reversed
    # Deterioration then simultaneous improvement -> J05 true.
    m_rec = states([0, 1, 0], [100, 80, 100])
    out_rec = M33A.compute_pair_concepts(
        m_rec, sign_a=1, sign_b=-1, eps_a=0.5, eps_b=1.0, scale_a=1.0, scale_b=10.0
    )
    assert out_rec["J05"] == 1.0 and out_rec["J12"] == 1.0
    # Opposing directional change: ECOG worsens while QS1 global also worsens? Use b rises (improves).
    m_opp = states([0, 1], [100, 120])
    out_opp = M33A.compute_pair_concepts(
        m_opp, sign_a=1, sign_b=-1, eps_a=0.5, eps_b=1.0, scale_a=1.0, scale_b=10.0
    )
    assert out_opp["J03"] == 1.0 and out_opp["J01"] == 0.0
    # Signed-only modality: directional joint concepts must be missing, signed/instability metrics present.
    out_signed = M33A.compute_pair_concepts(
        states([0, 1, 2], [100, 80, 60]), sign_a=1, sign_b=0, eps_a=0.5, eps_b=1.0, scale_a=1.0, scale_b=10.0
    )
    for cid in ("J01", "J02", "J03", "J04", "J05", "J06", "J11", "J12"):
        assert not np.isfinite(out_signed[cid]), cid
    assert np.isfinite(out_signed["J09"]) and np.isfinite(out_signed["J10"]) and np.isfinite(out_signed["J07"])

    # Config orientation directions for documented and hypothesis scales.
    cfg, _ = M33A.load_config()
    meta = {m["key"]: m for m in cfg["modalities"]}
    assert meta["ecog"]["orientation_sign"] == 1
    assert meta["qs1_global_health"]["orientation_sign"] == -1
    assert meta["qs1_function"]["orientation_sign"] == -1
    assert meta["qs1_symptom_burden"]["orientation_sign"] == 1
    assert meta["qs2_symptoms"]["orientation_sign"] == 1
    assert meta["qs2_function"]["orientation_sign"] == -1
    assert meta["weight"]["direction_type"] == "directional_hypothesis"
    assert meta["weight"]["orientation_sign"] == -1
    for key in ("heart_rate", "systolic_bp", "diastolic_bp", "pulse_pressure", "qtcf"):
        assert meta[key]["orientation_sign"] == 0
        assert meta[key]["direction_type"] == "no_universal_direction"


def test_vectorized_destruction_matches_scalar_and_permutation_invariants():
    # Compare vectorized concept calculation against scalar implementation on synthetic random trajectories.
    rng = np.random.default_rng(19)
    n_states = 4
    mid_days = np.array([0.0, 20.0, 45.0, 80.0])
    a_day = mid_days.copy()
    b_day = mid_days.copy()
    a_base = np.array([0.0, 1.0, 2.0, 1.0])
    b_base = np.array([100.0, 80.0, 70.0, 90.0])
    n_perm = 8
    a_vals = np.tile(a_base, (n_perm, 1))
    b_vals = np.tile(b_base, (n_perm, 1))
    for p in range(1, n_perm):
        a_vals[p] = rng.permutation(a_base)
        b_vals[p] = rng.permutation(b_base)
    vec = M33A._vector_concept_values(
        mid_days=mid_days, a_day=a_day, b_day=b_day, a_values=a_vals, b_values=b_vals,
        sign_a=1, sign_b=-1, eps_a=0.5, eps_b=1.0, scale_a=1.0, scale_b=10.0, min_rate_sep=7.0,
    )
    scalar_list = []
    for p in range(n_perm):
        matches = [
            ("post", float(a_day[i]), float(a_vals[p, i]), float(b_day[i]), float(b_vals[p, i]))
            for i in range(n_states)
        ]
        scalar_list.append(
            M33A.compute_pair_concepts(
                matches, sign_a=1, sign_b=-1, eps_a=0.5, eps_b=1.0, scale_a=1.0, scale_b=10.0,
                min_rate_separation_days=7.0,
            )
        )
    for cid in [f"J{i:02d}" for i in range(1, 13)]:
        expected = np.asarray([float(s[cid]) for s in scalar_list], dtype=float)
        np.testing.assert_allclose(vec[cid], expected, rtol=0, atol=1e-12, equal_nan=True)

    # Permutation matrices: deterministic, non-identity, preserve full set; interior preserves first/last.
    p1 = M33A._perm_matrix_for_followup(5, mode="full", seed=123, max_perms=20, interior_min_n=4)
    p2 = M33A._perm_matrix_for_followup(5, mode="full", seed=123, max_perms=20, interior_min_n=4)
    assert np.array_equal(p1, p2)
    assert p1.shape[0] == 20
    for row in p1:
        assert sorted(row.tolist()) == [0, 1, 2, 3, 4]
        assert row.tolist() != [0, 1, 2, 3, 4]
    interior = M33A._perm_matrix_for_followup(5, mode="interior", seed=123, max_perms=20, interior_min_n=4)
    assert interior.shape[0] > 0
    for row in interior:
        assert row[0] == 0 and row[-1] == 4
        assert sorted(row[1:-1].tolist()) == [1, 2, 3]
        assert row.tolist() != [0, 1, 2, 3, 4]
    # Interior mode requires at least 4 follow-up observations.
    assert M33A._perm_matrix_for_followup(3, mode="interior", seed=1, max_perms=10, interior_min_n=4).shape[0] == 0


def test_destruction_changes_joint_metrics_but_marginal_invariants_hold():
    # A synthetic patient with clear synchronized change under permuted value assignment.
    pts_a = [(0.0, 0.0), (14.0, 1.0), (28.0, 2.0), (42.0, 3.0)]
    matches = [
        ("post", 0.0, 0.0, 0.0, 0.0),
        ("post", 14.0, 1.0, 14.0, 14.0),
        ("post", 28.0, 2.0, 28.0, 28.0),
        ("post", 42.0, 3.0, 42.0, 42.0),
    ]
    orig = M33A.compute_pair_concepts(matches, sign_a=1, sign_b=1, eps_a=0.5, eps_b=0.5, scale_a=1.0, scale_b=1.0)
    assert orig["J01"] == 1.0 and orig["J04"] == 1.0 and orig["J12"] == 0.0
    # Permute follow-up values of A only: (values 1,2,3 -> 3,2,1) while preserving days, baseline and multiset.
    perm_matches = [
        ("post", 0.0, 0.0, 0.0, 0.0),
        ("post", 14.0, 3.0, 14.0, 14.0),
        ("post", 28.0, 2.0, 28.0, 28.0),
        ("post", 42.0, 1.0, 42.0, 42.0),
    ]
    destroyed = M33A.compute_pair_concepts(perm_matches, sign_a=1, sign_b=1, eps_a=0.5, eps_b=0.5, scale_a=1.0, scale_b=1.0)
    assert destroyed["J04"] == 0.0  # monotone joint deterioration destroyed
    # Marginal baseline/min/max/median invariants; latest/change/slope can change.
    def summarize(pts):
        tr = M33A._trajectory_summary("p", pts)
        st = M33A._summary_stats(pts)
        return tr, st
    orig_tr, orig_st = summarize(pts_a)
    perm_pts_a = [(0.0, 0.0), (14.0, 3.0), (28.0, 2.0), (42.0, 1.0)]
    perm_tr, perm_st = summarize(perm_pts_a)
    assert orig_tr["baseline"] == perm_tr["baseline"]
    assert orig_st["min"] == perm_st["min"] and orig_st["max"] == perm_st["max"] and orig_st["median"] == perm_st["median"]
    assert orig_tr["latest"] != perm_tr["latest"] and orig_tr["change"] != perm_tr["change"]
    assert orig_st["slope"] != perm_st["slope"]


def test_crossfit_and_config_determinism():
    cfg, sha1 = M33A.load_config()
    _cfg2, sha2 = M33A.load_config()
    assert sha1 == sha2 == M33A.sha256_file(ROOT / "configs/m33a_temporal_information.json")
    assert cfg["scope"]["outcome_blind"] is True
    assert cfg["scope"]["no_outcome_columns_loaded"] is True
    assert cfg["resource_limits"]["wall_budget_seconds"] == 1200
    assert cfg["resource_limits"]["target_rss_gib"] == 2.0
    assert cfg["resource_limits"]["hard_rss_gib"] == 10.0
    # Deterministic outcome-free folds and cross-fitted ridge.
    ids = [f"{i:016x}" for i in range(1, 51)]
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"x1": rng.normal(size=50), "x2": rng.normal(size=50)})
    y = 2.0 * X["x1"].to_numpy() - 0.5 * X["x2"].to_numpy() + rng.normal(scale=0.1, size=50)
    r1 = M33A.crossfit_ridge_r2(X, y, ids, seed=11, k=5, alpha=1.0)
    r2 = M33A.crossfit_ridge_r2(X, y, ids, seed=11, k=5, alpha=1.0)
    assert r1 == r2
    assert r1["r2_crossfit"] > 0.8


def test_committed_deliverables_privacy_aggregate_only_and_status_contract():
    cfg, _ = M33A.load_config()
    deliverables = cfg["deliverables"]
    for rel in deliverables:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    report_paths = [
        ROOT / "reports/M33A_temporal_information_discovery.md",
        ROOT / "reports/m33a_temporal_coverage.csv",
        ROOT / "reports/m33a_information_diagnostics.json",
        ROOT / "reports/m33a_shortlist.json",
    ]
    # No standalone 16-hex patient identifiers and no patient-ID column literal in aggregate reports.
    pattern = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    for p in report_paths:
        text = p.read_text(encoding="utf-8")
        assert not pattern.search(text), p
        assert "USUBJID" not in text, p
    diag = json.loads((ROOT / "reports/m33a_information_diagnostics.json").read_text(encoding="utf-8"))
    allowed_statuses = {
        "M33A_DISTINCT_TEMPORAL_INFORMATION_IDENTIFIED",
        "M33A_LIMITED_TEMPORAL_INFORMATION_IDENTIFIED",
        "M33A_TEMPORAL_INFORMATION_ALREADY_REPRESENTED",
        "M33A_INSUFFICIENT_LONGITUDINAL_SUPPORT",
        "M33A_BLOCKED_INTEGRITY_OR_BUDGET",
    }
    assert diag["final_status"] in allowed_statuses
    assert diag["status_token"] == diag["final_status"]
    assert diag["outcome_blind"] is True and diag["outcomes_loaded"] is False
    assert diag["privacy_scan"]["clean"] is True
    assert diag["runtime"]["within_wall_budget"] is True
    assert diag["runtime"]["within_hard_rss_limit"] is True
    # Coverage CSV is aggregate-only: 66 pair modality combinations * 4 tolerances + 4 triples * 4 tolerances.
    cov = pd.read_csv(ROOT / "reports/m33a_temporal_coverage.csv")
    assert len(cov) == 66 * 4 + 4 * 4
    assert set(cov["row_type"]) == {"pair", "triple"}
    # Required report sections exist.
    md = (ROOT / "reports/M33A_temporal_information_discovery.md").read_text(encoding="utf-8")
    for heading in (
        "Executive conclusion", "Historical novelty assessment", "Pairwise coverage matrix",
        "Three-modality coverage", "Joint-change support", "Redundancy diagnostics",
        "Temporal destruction results", "Documentation dependence", "Ranked shortlist",
        "Explicit recommendation",
    ):
        assert heading in md, heading
    norec = json.loads((ROOT / "reports/m33a_shortlist.json").read_text(encoding="utf-8"))
    assert norec["status_token"] == diag["final_status"]
    assert len(norec["recommended_concepts"]) <= 5
    assert len({r["concept_id"] for r in norec["recommended_concepts"]}) == len(norec["recommended_concepts"])

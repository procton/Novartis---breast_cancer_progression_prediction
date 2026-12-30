from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m31b import evaluation as E
from novartis_pfs.m31b.config import (
    CANDIDATE_IDS, M31B_CONFIG_FILE_SHA256, M31B_CONFIG_PATH, PANEL_IDS,
    ROUTE_A_ELIGIBLE_IDS, ROUTE_A_ELIGIBLE_IDS as _RA, ROUTE_B_ELIGIBLE_IDS,
    ROUTE_C_ELIGIBLE_IDS, ROUTE_A, ROUTE_B, ROUTE_C, STATUS_MULTIPLE,
    STRESS_STATES, TRANSFER_PROXY_8, implementation_fingerprint, load_m31b_config,
)
from novartis_pfs.m31b.features import (
    FIXED_INTERACTION_COLUMNS, PORTABLE_EXTRA_COLUMNS, RepresentationStore,
    validate_no_prohibited,
)
from novartis_pfs.m31b.normalization import (
    ContinuousReferenceNormalizer, StepReferenceNormalizer,
    apply_risk_alignment, train_risk_alignment,
    verify_continuous_reference_invariants,
)
from novartis_pfs.m31b.routing import (
    M31BRoutingError, route_study_specialized, run_synthetic_routing_verification,
)
from novartis_pfs.m31b.config import canonical_json, jsonable
from novartis_pfs.m31b.store import M31BStore, M31BStoreError


ROOT = Path(__file__).resolve().parents[1]


def fake_context_for_features(n: int = 10) -> tuple[SimpleNamespace, dict[str, pd.DataFrame]]:
    man = json.loads((ROOT / "reports/m30_feature_manifest.json").read_text(encoding="utf-8"))
    compact = list(man["representations"]["F1_COMPACT"]["raw_columns"])
    transfer = list(man["representations"]["F2_SHARED_TRANSFER"]["raw_columns"])
    from novartis_pfs.m22.config import REQUIRED_RAW_COLUMNS
    from novartis_pfs.m30.features import F3_COLUMNS
    from novartis_pfs.m29.config import T02_REMOVED_TRANSFER
    from novartis_pfs.m31b.features import DIRECT_THERAPY_FEATURES
    from novartis_pfs.m21.categorical import FIELD_NAMES

    rng = np.random.default_rng(123)
    ids = [f"PATIENT_{i}" for i in range(n)]
    raw = pd.DataFrame({"USUBJID": ids})
    for c in REQUIRED_RAW_COLUMNS:
        if c != "USUBJID":
            raw[c] = rng.integers(0, 3, size=n)
    catcols = list(FIELD_NAMES)
    cat = pd.DataFrame({c: rng.choice(["MISSING", "A", "B"], size=n).astype(str) for c in catcols})

    def frame(cols):
        return pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)

    frames = {}
    for sid in ("clean", "S01"):
        frames[sid] = {
            "compact": frame(compact), "transfer_p3": frame(transfer),
            "f3": frame(list(F3_COLUMNS)), "raw_main": raw, "categorical": cat,
        }
    fmap = {x["name"]: x["block"] for x in man["representations"]["F2_SHARED_TRANSFER"]["features"]}
    context = SimpleNamespace(
        dev_ids=ids, frames=frames, compact_columns=compact, transfer_columns=transfer,
        transfer_t02_columns=[c for c in transfer if c not in set(T02_REMOVED_TRANSFER)],
        compact_blocks=man["representations"]["F1_COMPACT"]["block_map"],
        transfer_blocks_p3=fmap, categorical_columns=catcols,
        categorical_t02_columns=[c for c in catcols if c not in set(DIRECT_THERAPY_FEATURES)],
    )
    f3_frames = {sid: frames[sid]["f3"] for sid in frames}
    return context, f3_frames


def test_config_locking_panel_and_weights() -> None:
    cfg, sha = load_m31b_config(ROOT / M31B_CONFIG_PATH)
    assert sha == M31B_CONFIG_FILE_SHA256
    assert tuple(cfg["panel_ids"]) == PANEL_IDS
    assert len(PANEL_IDS) == 10 and len(set(PANEL_IDS)) == 10
    assert len(cfg["components"]) == 43
    assert len(STRESS_STATES) == 45
    agg = cfg["candidate_aggregation"]
    for row, weights in agg.items():
        assert abs(sum(weights.values()) - 1.0) <= 1e-12
        if row in ("R1_REGISTRY_RICH_NEUTRAL", "R2_REGISTRY_RICH_TREATMENT"):
            assert len(weights) == 11
        elif row in ("T1_TRIAL_PORTABLE_NEUTRAL", "T2_TRIAL_PORTABLE_TREATMENT"):
            assert len(weights) == 10
        elif row in ("C1_INDEPENDENT_CONTINUOUS", "C2_INDEPENDENT_STEP"):
            assert len(weights) == 12
    # C1 uses four equal families; C2 identical weights to C1; step controls reuse states.
    assert agg["C2_INDEPENDENT_STEP"] == agg["C1_INDEPENDENT_CONTINUOUS"]
    assert agg["R1_REGISTRY_RICH_STEP"] == agg["R1_REGISTRY_RICH_NEUTRAL"]
    assert agg["T1_TRIAL_PORTABLE_STEP"] == agg["T1_TRIAL_PORTABLE_NEUTRAL"]
    c1 = agg["C1_INDEPENDENT_CONTINUOUS"]
    assert abs(sum(c1[c] for c in ("R1_AFT", "R2_AFT", "R1_COX")) - 0.25) <= 1e-12
    assert abs(sum(c1[c] for c in ("R1_RIDGE_EXT", "C1_PAIRWISE_P3_NEUTRAL")) - 0.25) <= 1e-12
    assert abs(c1["R1_ET_EXT"] - 0.25) <= 1e-12
    assert abs(sum(v for k, v in c1.items() if k.startswith("R1_RMST_")) - 0.25) <= 1e-12
    assert not any(c in c1 for c in ("REF_K05_P3", "REF_K06"))
    assert cfg["routes"]["route_a"]["clean_delta_vs_ref_min"] == 0.002
    assert cfg["routes"]["route_b"]["mean_transfer_proxy_delta_min"] == 0.0025
    assert cfg["routes"]["route_c"]["clean_delta_vs_ref_min"] == -0.0015
    assert cfg["routes"]["route_c"]["eligible"] == list(ROUTE_C_ELIGIBLE_IDS)
    assert "M31B_MULTIPLE_COMPETITIVE_ARCHITECTURES_IDENTIFIED" in cfg["status_precedence"]
    c2 = agg["C2_INDEPENDENT_STEP"]
    assert not set(c2) - set(c1)
    added = set(c2) - set(c1)
    assert not added
    assert "R1_STEP" not in " ".join(c1) and "T1_STEP" not in " ".join(c1)


def test_normalization_contract_and_synthetic_invariants() -> None:
    result = verify_continuous_reference_invariants()
    assert result["all_passed"] is True
    ref = np.array([-2.0, -1.0, -1.0, 0.0, 0.5, 2.0, 5.0, 5.0, 5.0, 9.0])
    cont = ContinuousReferenceNormalizer.fit(ref)
    step = StepReferenceNormalizer.fit(ref)
    assert cont.knot_ordering_ok()
    assert np.array_equal(cont.sorted_reference, step.sorted_reference)
    assert cont.reference_size == 10 and cont.unique_knot_count == 7
    assert abs(cont.tied_fraction - 0.3) <= 1e-15
    assert abs(step.tied_fraction - cont.tied_fraction) <= 1e-15
    # Unique knots and empirical midrank percentiles.
    assert np.all(np.diff(cont.knots) > 0)
    assert np.allclose(cont.transform(np.array([-100.0, 100.0])), [cont.percentile_knots[0], cont.percentile_knots[-1]])
    # Piecewise linear between knots, not step-flat inside an interval.
    mid = cont.transform(np.array([-1.5, 0.25]))
    assert abs(float(mid[0]) - 0.125) <= 1e-12
    assert abs(float(mid[1]) - 0.4) <= 1e-12
    # Constant reference returns 0.5 everywhere for continuous.
    const = ContinuousReferenceNormalizer.fit(np.array([3.0, 3.0, 3.0]))
    assert np.allclose(const.transform(np.array([-100.0, 3.0, 100.0])), 0.5)
    # Query order/batch invariance and finite/bounds.
    q = np.linspace(-3, 10, 37)
    out = cont.transform(q)
    assert np.isfinite(out).all() and (out >= 0).all() and (out <= 1).all()
    assert np.allclose(cont.transform(q[::-1])[::-1], out)
    assert np.allclose(cont.transform(q[:11]), out[:11])
    assert np.allclose(cont.transform(q[11:]), out[11:])
    with pytest.raises(Exception):
        cont.transform(np.array([np.nan]))
    with pytest.raises(Exception):
        StepReferenceNormalizer.fit(np.array([np.inf]))


def test_training_risk_alignment_is_training_only() -> None:
    tr = np.array([1.0, 2.0, 3.0, 4.0])
    stats = train_risk_alignment(tr)
    aligned_tr = apply_risk_alignment(tr, stats)
    assert abs(float(np.mean(aligned_tr))) <= 1e-12
    assert abs(float(np.std(aligned_tr, ddof=0)) - 1.0) <= 1e-12
    q = np.array([10.0, -10.0])
    aq = apply_risk_alignment(q, stats)
    # Query values do not change training statistics.
    stats2 = train_risk_alignment(tr)
    assert stats == stats2
    assert aq[0] > 0 > aq[1]
    with pytest.raises(Exception):
        train_risk_alignment(np.ones(5))


def test_synthetic_study_routing_fail_closed_and_locality() -> None:
    r = run_synthetic_routing_verification()
    assert r["status"] == "PASS" and r["all_checks_passed"] is True
    assert all(x["passed"] for x in r["fixtures"])
    assert all(x["rejected"] for x in r["invalid_cases"])
    assert r["checks"]["input_arrays_not_mutated"] is True
    reg = np.array([0.1, 0.2, 0.3])
    tri = np.array([0.9, 0.8, 0.7])
    out = route_study_specialized(study_types=[2, 1, 2], registry_branch_predictions=reg, trial_branch_predictions=tri)
    assert np.allclose(out, [0.1, 0.8, 0.3])
    for bad in ([2, None, 2], [2, "1.5", 2], [2, "", 2], [2, np.nan, 2], ["x", 1, 2]):
        with pytest.raises(M31BRoutingError):
            route_study_specialized(study_types=bad, registry_branch_predictions=reg, trial_branch_predictions=tri)


def test_feature_representations_locked_counts_neutral_exclusions_and_tamper() -> None:
    context, f3_frames = fake_context_for_features()
    store = RepresentationStore(context, f3_frames)
    expected = {
        "COMPACT_NEUTRAL": 26, "COMPACT_TREATMENT": 30, "COMPACT_NEUTRAL_TOX": 34,
        "COMPACT_TREATMENT_TOX": 38, "TRANSFER_NEUTRAL": 141, "TRANSFER_TREATMENT": 146,
        "PUBLIC_SAFE_NEUTRAL": 44, "PUBLIC_SAFE_TREATMENT": 48, "TRAJECTORY": 79,
        "TOXICITY_BURDEN": 8, "FIXED_INTERACTIONS": 12, "PORTABLE_NEUTRAL": 85,
        "PORTABLE_TREATMENT": 90, "EXTENDED_NEUTRAL": 205, "EXTENDED_TREATMENT": 214,
    }
    assert {k: len(v) for k, v in store.columns.items()} == expected
    assert len(PORTABLE_EXTRA_COLUMNS) == 51 and len(FIXED_INTERACTION_COLUMNS) == 12
    assert len(store.columns["PORTABLE_TREATMENT"]) <= 90
    assert set(store.columns["TRAJECTORY"]).issubset(set(store.columns["TRANSFER_NEUTRAL"]))
    for rep in ("COMPACT_NEUTRAL", "TRANSFER_NEUTRAL", "PUBLIC_SAFE_NEUTRAL", "PORTABLE_NEUTRAL", "EXTENDED_NEUTRAL"):
        cols = store.columns[rep]
        assert not any(c.startswith("therapy_class_") for c in cols), rep
        assert not any(c in " ".join(cols) for c in ("USUBJID", "STUDYTYPE", "PROGRESSDAY"))
    for rep in store.columns:
        arr = store.build_rep_arrays(rep, scenarios=["clean", "S01"])
        assert arr["clean"].shape == (10, expected[rep])
        assert arr["S01"].shape == (10, expected[rep])
        assert np.isfinite(arr["clean"]).all()
    man = store.feature_manifest_payload({})
    assert len(man["representations"]) == 15
    assert man["treatment_provenance"]["neutral_exclusions_verified"] is True
    assert man["portable_extra_count"] == 51 and man["fixed_interaction_count"] == 12
    # Treatment-aware vs neutral differ only in documented treatment columns.
    assert set(store.columns["PORTABLE_TREATMENT"]) - set(store.columns["PORTABLE_NEUTRAL"]) == {
        "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai",
        "therapy_class_chemotherapy", "therapy_class_count",
    }
    with pytest.raises(Exception):
        validate_no_prohibited(["USUBJID"], "test")
    with pytest.raises(Exception):
        validate_no_prohibited(["therapy_class_serd"], "test", neutral=True)


def test_fold_checkpoint_checksum_identity_and_tamper(tmp_path: Path) -> None:
    store = M31BStore(tmp_path, config_sha="cfg", fingerprint="fp" * 16, impl_sha="impl")
    key = (2027, 0)
    payload = {"panel_predictions": {"clean": {"X": np.array([0.1, 0.2])}}, "n_train": 3}
    p = store.save_fold(key, payload)
    # Store adds checkpoint identity fields; split membership hashes are part of the payload contract.
    payload2 = dict(payload, split_fingerprint="fp", train_membership_sha256="t", val_membership_sha256="v")
    store.save_fold(key, payload2)
    loaded = store.load_fold(key, split_fingerprint="fp", train_membership_sha256="t", val_membership_sha256="v")
    assert loaded is not None and loaded["checkpoint_sha256"]
    # Tamper payload -> checksum mismatch.
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["n_train"] = 999
    p.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(M31BStoreError):
        store.load_fold(key, split_fingerprint="fp", train_membership_sha256="t", val_membership_sha256="v")
    # Restore and check identity mismatch rejected.
    store.save_fold(key, payload2)
    with pytest.raises(M31BStoreError):
        store.load_fold(key, split_fingerprint="OTHER", train_membership_sha256="t", val_membership_sha256="v")
    with pytest.raises(M31BStoreError):
        store.load_fold(key, split_fingerprint="fp", train_membership_sha256="BAD", val_membership_sha256="v")


def test_bootstrap_uses_scenario_specific_observed_values_not_clean_fallback() -> None:
    """Regression guard for the M29.1/M30 observed-statistic defect class."""
    # Tiny deterministic synthetic context: 15 folds x 10 patients with clean and 8 transfer scenarios.
    rng = np.random.default_rng(7)
    n = 24
    ids = [f"P{i:02d}" for i in range(n)]
    events = np.array([1] * 14 + [0] * 10)
    times = np.linspace(120.0, 1400.0, n)
    lookup = {p: (int(e), float(t)) for p, e, t in zip(ids, events, times)}
    strata = ["e" if e else "c" for e in events]
    from novartis_pfs.m31b.verification import _independent_pairs
    keys = [(s, f) for s in (2027, 2028, 2029) for f in range(5)]
    fold_index = {}
    for s in (2027, 2028, 2029):
        perm = np.random.default_rng(s).permutation(n)
        # 5 folds of 4/5 patients covering all 24
        parts = np.array_split(perm, 5)
        for f in range(5):
            val = [ids[int(i)] for i in parts[f]]
            tr = [x for x in ids if x not in set(val)]
            ev = np.array([lookup[x][0] for x in val]); tt = np.array([lookup[x][1] for x in val])
            a, b = _independent_pairs(ev, tt)
            fold_index[(s, f)] = {
                "train_ids": tr, "val_ids": val, "repeat_index": f,
                "expected": {"fingerprint": f"fp{s}_{f}", "n_patients": len(val),
                             "events": int(ev.sum()), "censored": int((ev == 0).sum()),
                             "comparable_pairs": len(a)},
            }
    context = SimpleNamespace(dev_ids=ids, confirm_ids=[], fold_index=fold_index,
                              dev_target_lookup=lookup, dev_target_strata=strata,
                              dev_target_events=events, dev_target_times=times)
    panel = {sid: {} for sid in STRESS_STATES}
    for sid in panel:
        for rid in PANEL_IDS:
            panel[sid][rid] = {}
            for key in keys:
                val = fold_index[key]["val_ids"]
                base = -np.array([lookup[x][1] for x in val]) / 1400.0
                # scenario-specific shift induces distinct transfer-proxy primaries
                shift = 0.0
                if sid in TRANSFER_PROXY_8:
                    shift = 0.03 if sid in TRANSFER_PROXY_8[:4] else -0.02
                noise = rng.normal(scale=0.2, size=len(val))
                panel[sid][rid][key] = np.clip(0.5 + 0.2 * (base + noise) + shift, 0.0, 1.0)
    fs = E.fold_scores_for_panel(context, panel)
    sp = E.scenario_primaries_for_panel(context, fs)
    # Confirm scenario primaries actually differ from clean (otherwise test is vacuous).
    assert abs(sp["R1_REGISTRY_RICH_NEUTRAL"][TRANSFER_PROXY_8[0]] - sp["R1_REGISTRY_RICH_NEUTRAL"]["clean"]) > 1e-6
    boot = E.run_bootstrap(context, panel, sp, matched_pairs=[], replicates=8, seed=3201)
    abs_it = [x for x in boot["intervals"] if x["comparison_type"] == "transfer_proxy_mean_absolute" and x["candidate"] == "R1_REGISTRY_RICH_NEUTRAL"][0]
    expect = float(np.mean([sp["R1_REGISTRY_RICH_NEUTRAL"][s] for s in TRANSFER_PROXY_8]))
    clean_expect = float(sp["R1_REGISTRY_RICH_NEUTRAL"]["clean"])
    assert abs(abs_it["observed"] - expect) <= 1e-12
    assert abs(abs_it["observed"] - clean_expect) > 1e-6
    delta_it = [x for x in boot["intervals"] if x["comparison_type"] == "clean_delta" and x["candidate"] == "R1_REGISTRY_RICH_NEUTRAL" and x["comparator"] == "REF_K06"][0]
    assert abs(delta_it["observed"] - (sp["R1_REGISTRY_RICH_NEUTRAL"]["clean"] - sp["REF_K06"]["clean"])) <= 1e-12
    td_it = [x for x in boot["intervals"] if x["comparison_type"] == "transfer_proxy_mean_delta" and x["candidate"] == "R1_REGISTRY_RICH_NEUTRAL" and x["comparator"] == "REF_K06"][0]
    expect_td = float(np.mean([sp["R1_REGISTRY_RICH_NEUTRAL"][s] - sp["REF_K06"][s] for s in TRANSFER_PROXY_8]))
    assert abs(td_it["observed"] - expect_td) <= 1e-12

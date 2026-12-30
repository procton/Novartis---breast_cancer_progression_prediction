from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m30.audit import build_public_methodology_audit, build_public_notebook_inventory
from novartis_pfs.m30.config import (
    M30_CONFIG_FILE_SHA256,
    M30_DATE,
    M30_MILESTONE,
    M30ConfigError,
    M30_PRIVATE_ARTIFACTS_ROOT,
    PANEL_IDS,
    STRESS_STATES,
    load_m30_config,
    sha256_text,
)
from novartis_pfs.m30.dispatch import (
    M30DispatchError,
    resolve_representation_inputs,
    validate_dispatch_record,
)
from novartis_pfs.m30.features import (
    F1_COMPACT_COLUMNS,
    F3_COLUMNS,
    build_f3_frame,
    frame_content_hash,
)
from novartis_pfs.m30.rmst import (
    RMSTPreprocessor,
    aggregate_arithmetic,
    aggregate_probit,
    ecdf_fit,
    ecdf_transform,
    km_rmst_direct_oracle,
    probit_percentile_to_z,
    rmst_targets_naive,
    rmst_targets_vectorized,
)
from novartis_pfs.m30.verification import run_m30_numerical_verification
from novartis_pfs.m30.worker_client import run_worker_job, worker_environment_info

ROOT = Path(__file__).resolve().parents[1]


def test_m30_config_locked_and_mutation_guard() -> None:
    cfg, sha = load_m30_config(ROOT / "configs/m30_competitive_reconstruction.json")
    assert sha == M30_CONFIG_FILE_SHA256
    assert cfg["milestone"] == M30_MILESTONE and cfg["date"] == M30_DATE
    assert cfg["candidate_panel_ids"] == list(PANEL_IDS)
    assert len(cfg["candidate_panel_ids"]) == 12
    assert cfg["primary_comparator"] == "REF_K06"
    assert cfg["secondary_comparator"] == "REF_K05_P3"
    assert cfg["rmst_reference_methodology"]["horizons"] == [365.0, 730.0, 1095.0]
    assert cfg["rmst_reference_methodology"]["regressor_count"] == 12
    assert cfg["rmst_reference_methodology"]["preprocessing"]["support_threshold"] == 0.15
    assert cfg["rmst_reference_methodology"]["preprocessing"]["clip_quantiles"] == [0.01, 0.99]
    assert cfg["rmst_reference_methodology"]["normalization"]["no_fitted_weights"] is True
    assert cfg["bootstrap"]["replicates"] == 2000 and cfg["bootstrap"]["seed"] == 3201
    assert len(cfg["validation_protocol"]["stress_states"]) == 45
    assert cfg["resource_limits"]["campaign_wall_budget_seconds"] == 7200
    assert cfg["authorization"]["no_gpu_cuda_torch_tensorflow"] is True
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "mutated.json"
        bad.write_bytes((ROOT / "configs/m30_competitive_reconstruction.json").read_bytes() + b"\n")
        with pytest.raises(M30ConfigError):
            load_m30_config(bad)
        payload = json.loads((ROOT / "configs/m30_competitive_reconstruction.json").read_text())
        payload["primary_comparator"] = "REF_K05_P3"
        bad2 = Path(td) / "mutated2.json"
        bad2.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(M30ConfigError):
            load_m30_config(bad2)


def test_m30_rmst_targets_match_naive_leave_one_out_and_oracle() -> None:
    rng = np.random.default_rng(30011)
    times = 99.0 + rng.integers(1, 1400, size=26).astype(float)
    events = rng.integers(0, 2, size=26, dtype=int)
    events[:7] = 1
    horizons = (365.0, 730.0, 1095.0)
    vec = rmst_targets_vectorized(times, events, horizons)
    naive = rmst_targets_naive(times, events, horizons)
    for a, b in zip(vec, naive):
        assert np.max(np.abs(a - b)) <= 1e-10
    direct = km_rmst_direct_oracle(times, events, 730.0)
    assert np.isfinite(direct) and 0.0 <= direct <= 730.0
    # No-event boundary and tied event/censor boundary.
    y_none = rmst_targets_vectorized(np.array([150.0, 300.0, 900.0]), np.zeros(3, dtype=int), [365.0])[0]
    assert np.allclose(y_none, 1.0)
    tied = np.array([120.0, 120.0, 120.0, 364.0, 364.0])
    ev = np.array([1, 1, 0, 1, 0], dtype=int)
    a = rmst_targets_vectorized(tied, ev, [365.0])[0]
    b = rmst_targets_naive(tied, ev, [365.0])[0]
    assert np.max(np.abs(a - b)) <= 1e-10
    assert np.isfinite(a).all()


def test_m30_preprocessing_contract_and_invariance() -> None:
    rng = np.random.default_rng(30012)
    cols = ["a", "const", "sparse", "allnan", "cat", "b"]
    Xtr = pd.DataFrame({
        "a": rng.normal(size=70),
        "const": 1.0,
        "sparse": np.where(np.arange(70) < 5, 1.0, np.nan),
        "allnan": np.nan,
        "cat": np.where(rng.random(70) < 0.5, 1.0, 2.0),
        "b": rng.normal(size=70),
    })
    Xtr.loc[2, "a"] = np.inf
    pre = RMSTPreprocessor().fit(Xtr, cols)
    assert "const" not in pre.kept_names
    assert "sparse" not in pre.kept_names
    assert "allnan" not in pre.kept_names
    assert {"a", "cat", "b"}.issubset(set(pre.kept_names))
    Xva = Xtr.iloc[:12].copy()
    Xva.loc[1, "a"] = np.nan
    Xva.loc[2, "b"] = -np.inf
    Xva.loc[3, "cat"] = 999.0
    T1 = pre.transform(Xva)
    T2 = pre.transform(Xva.iloc[::-1].reset_index(drop=True))
    assert np.isfinite(T1).all()
    assert np.allclose(T1[::-1], T2, atol=1e-15)
    assert all(np.allclose(pre.transform(Xva.iloc[[i]]), T1[i], atol=1e-15) for i in range(len(Xva)))
    # Validation values cannot alter fitted state.
    before_mean = pre.mean.copy()
    pre.transform(pd.DataFrame({c: [1e9] * 3 for c in cols}))
    assert np.array_equal(pre.mean, before_mean)


def test_m30_aggregation_ecdf_and_probit_stability() -> None:
    rng = np.random.default_rng(30013)
    M = rng.random((30, 12))
    M[0, :] = [0.0, 1.0] * 6
    assert np.array_equal(aggregate_arithmetic(M), aggregate_arithmetic(M.copy()))
    p1 = aggregate_probit(M, epsilon=1e-4)
    p2 = aggregate_probit(M.copy(), epsilon=1e-4)
    assert np.array_equal(p1, p2)
    assert np.allclose(aggregate_arithmetic(M[:, rng.permutation(12)]), aggregate_arithmetic(M), atol=1e-15)
    assert np.allclose(aggregate_probit(M[:, rng.permutation(12)]), p1, atol=1e-15)
    z = probit_percentile_to_z(np.array([0.0, 1.0, 0.5]), epsilon=1e-4)
    assert np.isfinite(z).all() and abs(z[0] + z[1]) <= 1e-12
    ref = ecdf_fit(np.array([1.0, 2.0, 2.0, 3.0]))
    assert np.allclose(ecdf_transform(ref, np.array([0.5, 1.0, 2.0, 3.5])), [0.0, 0.125, 0.5, 1.0], atol=1e-15)


def _synthetic_sources(n: int = 4) -> SimpleNamespace:
    ids = [f"p{i:02d}" for i in range(n)]
    main = pd.DataFrame({
        "USUBJID": ids,
        "AGEGROUP": [1, 2, 3, 4][:n],
        "MENOSTAT": [1, 2, 1, 2][:n],
        "STAGEINIT": [1, 8, 4, 3][:n],
        "STAGEBSL": [1, 8, 4, 3][:n],
        "STAGEINITDAY": [-500.0, -10.0, -1000.0, -200.0][:n],
        "META": [0, 1, 0, 1][:n],
        "LOC": [1, 0, 1, 0][:n],
        "HISTGRAD": [2, 3, 99, 4][:n],
        "METALOC1": [0, 1, 0, 0][:n], "METALOC2": [0, 0, 1, 0][:n], "METALOC3": [0, 0, 0, 1][:n],
        "METALOC4": [0, 0, 0, 0][:n], "METALOC5": [0, 0, 0, 0][:n], "METALOC6": [0, 0, 0, 0][:n],
        "RECSTATUS1": [1, 0, 1, 0][:n], "RECSTATUS2": [0, 1, 0, 1][:n], "RECSTATUS3": [0, 0, 1, 0][:n],
        "THERAPY1": [1, 0, 1, 0][:n], "THERAPY2": [0, 1, 0, 0][:n],
        "THERAPY3": [0, 0, 0, 1][:n], "THERAPY4": [0, 0, 0, 0][:n],
    })
    vs = pd.DataFrame({
        "USUBJID": ["p00", "p00", "p01", "p01", "p02", "p03"],
        "VSTESTDAY": [-10.0, 70.0, 0.0, 60.0, 80.0, 5.0],
        "HRTRATE": [70.0, 75.0, 80.0, 85.0, 90.0, 65.0],
        "DIABP": [80.0, 82.0, 70.0, 72.0, 75.0, 78.0],
        "SYSBP": [130.0, 135.0, 110.0, 115.0, 120.0, 125.0],
        "WEIGHT": [70.0, 69.0, 60.0, 59.0, 65.0, 80.0],
        "HEIGHT": [165.0, 165.0, 170.0, 170.0, 160.0, 180.0],
    })
    ecg = pd.DataFrame({
        "USUBJID": ["p00", "p01", "p02", "p03"],
        "ECGDAY": [0.0, 60.0, 80.0, 5.0],
        "QTCFTIME": [420.0, 430.0, 440.0, 450.0],
        "QTINTERV": [400.0, 390.0, 380.0, 410.0],
        "RRINTERV": [900.0, 850.0, 880.0, 950.0],
        "EGHEARTRAT": [65.0, 70.0, 72.0, 62.0],
    })
    ecog = pd.DataFrame({
        "USUBJID": ["p00", "p00", "p01", "p02", "p03"],
        "ECOGDAY": [-5.0, 60.0, 5.0, 80.0, 60.0],
        "ECOG": [1.0, 2.0, 0.0, 1.0, 1.0],
    })
    qs1 = pd.DataFrame({
        "USUBJID": ["p00", "p01", "p02", "p03"],
        "QSDAY": [0.0, 60.0, 80.0, 5.0],
        "SCORE1": [70.0, 60.0, 80.0, 50.0],
        "SCORE2": [75.0, 65.0, 85.0, 55.0],
        "SCORE3": [30.0, 35.0, 20.0, 40.0],
    })
    qs2 = pd.DataFrame({
        "USUBJID": ["p00", "p01", "p02", "p03"],
        "QSDAY": [0.0, 60.0, 80.0, 5.0],
        "SCORE4": [25.0, 30.0, 20.0, 35.0],
        "SCORE5": [70.0, 60.0, 80.0, 50.0],
    })
    prior_med = pd.DataFrame({
        "USUBJID": ["p00", "p01", "p01"],
        "PTMEDNAM": [1.0, 2.0, 5.0],
        "PTMEDSTARTDAY": [-500.0, -300.0, -100.0],
        "PTMEDENDDAY": [-400.0, -200.0, -50.0],
        "PTMEDSET": [1.0, 2.0, 3.0],
        "PTMEDBRESP": ["1", "4", "2"],
        "PTMEDREAS": ["2", "1", "2"],
    })
    empty = pd.DataFrame(columns=["USUBJID"])
    return SimpleNamespace(
        main_source=main,
        supplementary_sources={
            "VS": vs, "ECG": ecg, "ECOG": ecog, "QS1": qs1, "QS2": qs2,
            "PriorMED": prior_med, "PriorRAD": empty, "PriorSUR": empty,
        },
    )


def test_m30_f3_public_safe_features_p3_temporal_and_columns() -> None:
    src = _synthetic_sources()
    ids = list(src.main_source["USUBJID"])
    df = build_f3_frame(src, ids)
    assert list(df.columns) == list(F3_COLUMNS)
    assert df.shape == (4, 48)
    assert np.isfinite(df.fillna(0.0).to_numpy(dtype=float)).all()
    # P3: linked response/reason fields cannot affect F3 features.
    src2 = _synthetic_sources()
    src2.supplementary_sources["PriorMED"] = src2.supplementary_sources["PriorMED"].assign(
        PTMEDBRESP="0", PTMEDREAS="0"
    )
    df2 = build_f3_frame(src2, ids)
    pd.testing.assert_frame_equal(df, df2)
    # Future Day-100 longitudinal observation must be rejected.
    src3 = _synthetic_sources()
    src3.supplementary_sources["VS"].loc[0, "VSTESTDAY"] = 100.0
    with pytest.raises(Exception):
        build_f3_frame(src3, ids)
    # Study type/ID/outcome columns are not part of F3.
    assert not any(c.lower() in {"usubjid", "studytpe", "studytpe", "progress", "progressday", "studytpe"} for c in F3_COLUMNS)
    assert len(F1_COMPACT_COLUMNS) == 30


def test_m30_dispatch_fail_closed_and_mutation_detection() -> None:
    n = 5
    dev_ids = [f"p{i}" for i in range(n)]
    compact_cols = ["c1", "c2"]
    transfer_cols = ["t1", "t2"]
    clean_c = pd.DataFrame({"c1": range(n), "c2": [1.0] * n}, dtype=float)
    stress_c = clean_c.copy()
    stress_c.loc[0, "c1"] = 99.0
    clean_t = pd.DataFrame({"t1": range(n), "t2": [0.0] * n}, dtype=float)
    stress_t = clean_t.copy()
    stress_t.loc[0, "t1"] = 77.0
    clean_f3 = pd.DataFrame(np.arange(n * len(F3_COLUMNS), dtype=float).reshape(n, len(F3_COLUMNS)), columns=list(F3_COLUMNS))
    stress_f3 = clean_f3.copy()
    stress_f3.loc[0, F3_COLUMNS[0]] = 555.0
    ctx = SimpleNamespace(
        dev_ids=dev_ids, compact_columns=compact_cols, transfer_columns=transfer_cols,
        frames={
            "clean": {"compact": clean_c, "transfer_p3": clean_t},
            "S05d_longitudinal_absent": {"compact": stress_c, "transfer_p3": stress_t},
        },
    )
    f3 = {"clean": clean_f3, "S05d_longitudinal_absent": stress_f3}
    qids = dev_ids[:3]
    r = resolve_representation_inputs(ctx, f3, "S05d_longitudinal_absent", "F2_SHARED_TRANSFER", qids)
    assert r.provenance == "context.frames[S05d_longitudinal_absent].transfer_p3"
    rec = {
        "scenario_id": "S05d_longitudinal_absent",
        "representation": "F2_SHARED_TRANSFER",
        "query_ids_sha256": sha256_text("\n".join(qids) + "\n"),
        "fingerprint": r.fingerprint,
        "provenance": r.provenance,
    }
    clean_fp = frame_content_hash(clean_t.iloc[:3].reset_index(drop=True))
    assert validate_dispatch_record(
        scenario_id="S05d_longitudinal_absent", query_ids=qids, representation="F2_SHARED_TRANSFER",
        recorded=rec, independent_expected=r.fingerprint,
        clean_independent_expected=clean_fp, clean_fingerprint=clean_fp,
    ) == []
    mutated = {**rec, "fingerprint": clean_fp}
    fails = validate_dispatch_record(
        scenario_id="S05d_longitudinal_absent", query_ids=qids, representation="F2_SHARED_TRANSFER",
        recorded=mutated, independent_expected=r.fingerprint,
        clean_independent_expected=clean_fp, clean_fingerprint=clean_fp,
    )
    assert any("clean_frame_substitution_detected" in x for x in fails)
    with pytest.raises(M30DispatchError):
        resolve_representation_inputs(ctx, f3, "UNKNOWN", "F1_COMPACT", qids)
    with pytest.raises(M30DispatchError):
        resolve_representation_inputs(ctx, f3, "clean", "F1_COMPACT", ["p0", "p0"])
    with pytest.raises(M30DispatchError):
        resolve_representation_inputs(ctx, f3, "S05d_longitudinal_absent", "F1_COMPACT", qids, explicit_frame=clean_c, allow_explicit_override=True)


def test_m30_audit_inventory_determinism_and_missing_source() -> None:
    inv1 = build_public_notebook_inventory(ROOT)
    inv2 = build_public_notebook_inventory(ROOT)
    assert inv1 == inv2
    assert len(inv1["notebooks_present"]) == 3
    assert len(inv1["expected_but_missing"]) == 1
    assert inv1["expected_but_missing"][0]["availability"] == "MISSING_LOCALLY"
    for e in inv1["notebooks_present"]:
        assert e["sha256_matches_expected"] is True
        assert e["executed_by_m30"] is False
        assert e["committed_or_modified_by_m30"] is False
    audit1 = build_public_methodology_audit(ROOT, inv1)
    audit2 = build_public_methodology_audit(ROOT, inv2)
    assert audit1 == audit2
    assert len(audit1["progression_free_time_source_verification"]["regressors_verified"]) == 4
    cats = audit1["technique_categories"]
    assert len(cats) == 5 and all(cats[k] for k in cats)


def test_m30_numerical_verification_all_checks_pass() -> None:
    rep = run_m30_numerical_verification(None)
    assert rep["status"] == "PASS" and rep["all_checks_passed"] is True
    assert rep["failed_checks"] == []
    assert rep["check_count"] >= 7
    # Determinism of report regeneration (pure synthetic, no paths/timing).
    rep2 = run_m30_numerical_verification(None)
    assert json.dumps(rep, sort_keys=True) == json.dumps(rep2, sort_keys=True)


def test_m30_worker_environment_and_tiny_synthetic_job() -> None:
    info = worker_environment_info(ROOT)
    assert info["main_sklearn_available"] is False
    if not info["worker_python_executable"] or not info["worker_sklearn_available"]:
        pytest.skip("Existing authorized CPU worker environment unavailable; campaign correctly reports blocker")
    probe = info["worker_probe"]
    assert probe["torch_imported"] is False
    assert probe["tensorflow_imported"] is False
    assert probe["xgboost_imported"] is False
    rng = np.random.default_rng(30021)
    n, d = 30, 4
    X = rng.normal(size=(n, d))
    T = 99.0 + rng.exponential(400.0, size=n)
    E = (rng.random(n) < 0.6).astype(int)
    idx = np.arange(n)
    folds = [idx[0::3], idx[1::3], idx[2::3]]
    inner = []
    for k in range(3):
        va = folds[k]
        tr = np.setdiff1d(idx, va)
        inner.append({"inner_fold": k, "train_index": tr.tolist(), "val_index": va.tolist()})
    Xv = rng.normal(size=(7, d))
    req = {
        "schema_version": "m30-rmst-worker-request-v1",
        "representations": [{
            "name": "F1_COMPACT",
            "feature_names": [f"f{i}" for i in range(d)],
            "inner_splits": inner,
            "scenario_names": ["clean", "S05d_longitudinal_absent"],
        }],
    }
    arrays = {
        "F1_COMPACT__outer_train": X,
        "F1_COMPACT__outer_train_times": T,
        "F1_COMPACT__outer_train_events": E.astype(float),
        "F1_COMPACT__scenario__clean": Xv,
        "F1_COMPACT__scenario__S05d_longitudinal_absent": Xv * 1.2,
    }
    with tempfile.TemporaryDirectory() as td:
        meta, out = run_worker_job(repo_root=ROOT, job_dir=td, request=req, arrays=arrays)
    assert meta["environment"]["sklearn_available"] is True
    assert meta["environment"]["torch_imported"] is False
    assert meta["prohibited_torch_tensorflow_imported"] is False
    assert np.isfinite(out["F1_COMPACT__clean__arithmetic_ecdf_risk"]).all()
    assert np.isfinite(out["F1_COMPACT__clean__probit_risk"]).all()
    assert out["F1_COMPACT__clean__arithmetic_ecdf_risk"].shape == (7,)

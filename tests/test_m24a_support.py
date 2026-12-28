from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m24a.config import load_config, sha256_file
from novartis_pfs.m24a.ecg import (
    M24AECGError, ECGBlockScaler, build_ecg_block, control_measure_defs,
    exact_duplicate_audit, qrs_pr_measure_defs, thin_raw_ecg,
)
from novartis_pfs.m24a.store import M24AStore, M24AStoreError
from novartis_pfs.m24a.verification import run_temporal_verification

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
IDS = ["0000000000000001", "0000000000000002"]
COLS = ("USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT", "QRSINTERV", "PRINTERV", "RRINTERV", "EGHEARTRAT")


def _fixture(rows):
    df = pd.DataFrame(rows)
    for c in COLS:
        if c not in df.columns:
            df[c] = ""
    return df.loc[:, list(COLS)].copy()


def test_ecg_day99_and_day100_and_missing_day_and_duplicate_formulas() -> None:
    defs = qrs_pr_measure_defs()
    f, _ = build_ecg_block(_fixture([
        {"USUBJID": IDS[0], "ECGDAY": "-10", "QRSINTERV": "90", "PRINTERV": "150"},
        {"USUBJID": IDS[0], "ECGDAY": "99", "QRSINTERV": "100", "PRINTERV": "160"},
    ]), IDS, defs)
    assert f.loc[0, "qrs_baseline_ms"] == pytest.approx(90.0)
    assert f.loc[0, "qrs_latest_ms"] == pytest.approx(100.0)
    assert f.loc[0, "qrs_change_ms"] == pytest.approx(10.0)
    assert f.loc[0, "pr_change_ms"] == pytest.approx(10.0)
    for bad in ("100", "150", "", "abc"):
        with pytest.raises(M24AECGError):
            build_ecg_block(_fixture([{"USUBJID": IDS[0], "ECGDAY": bad, "QRSINTERV": "90"}]), IDS, defs)
    # blank measurement with day>99 still rejected
    with pytest.raises(M24AECGError):
        build_ecg_block(_fixture([{"USUBJID": IDS[0], "ECGDAY": "101", "QRSINTERV": ""}]), IDS, defs)
    # same-day median
    f2, _ = build_ecg_block(_fixture([
        {"USUBJID": IDS[0], "ECGDAY": "0", "QRSINTERV": "80"},
        {"USUBJID": IDS[0], "ECGDAY": "0", "QRSINTERV": "100"},
    ]), IDS, defs)
    assert f2.loc[0, "qrs_baseline_ms"] == pytest.approx(90.0)
    assert np.isnan(f2.loc[0, "qrs_change_ms"])
    # baseline/latest/change edge cases
    f3, _ = build_ecg_block(_fixture([{"USUBJID": IDS[0], "ECGDAY": "-5", "QRSINTERV": "88"}]), IDS, defs)
    assert f3.loc[0, "qrs_latest_ms"] == pytest.approx(88.0) and np.isnan(f3.loc[0, "qrs_change_ms"])
    f4, _ = build_ecg_block(_fixture([{"USUBJID": IDS[0], "ECGDAY": "40", "QRSINTERV": "99"}]), IDS, defs)
    assert np.isnan(f4.loc[0, "qrs_baseline_ms"]) and f4.loc[0, "qrs_latest_ms"] == pytest.approx(99.0) and np.isnan(f4.loc[0, "qrs_change_ms"])
    # baseline Day0 included, negative allowed, latest<=99
    f5, _ = build_ecg_block(_fixture([
        {"USUBJID": IDS[0], "ECGDAY": "-20", "QRSINTERV": "80"},
        {"USUBJID": IDS[0], "ECGDAY": "0", "QRSINTERV": "90"},
        {"USUBJID": IDS[0], "ECGDAY": "30", "QRSINTERV": "100"},
        {"USUBJID": IDS[0], "ECGDAY": "99", "QRSINTERV": "110"},
    ]), IDS, defs)
    assert f5.loc[0, "qrs_baseline_ms"] == pytest.approx(90.0) and f5.loc[0, "qrs_latest_ms"] == pytest.approx(110.0) and f5.loc[0, "qrs_change_ms"] == pytest.approx(20.0)
    # Missing modality preserves patient rows
    f6, _ = build_ecg_block(_fixture([{"USUBJID": IDS[0], "ECGDAY": "0", "QRSINTERV": "95"}]), IDS, defs)
    assert len(f6) == 2 and np.isnan(f6.loc[1, "qrs_baseline_ms"])


def test_ecg_scaler_training_only_and_matched_control_duplicate_audit() -> None:
    train = pd.DataFrame({"qrs_baseline_ms": [90.0, 100.0, np.nan, 110.0], "qrs_latest_ms": [90.0, 100.0, np.nan, 110.0]})
    scaler = ECGBlockScaler.fit(train, ["qrs_baseline_ms", "qrs_latest_ms"])
    z = scaler.transform(train)
    assert z.shape == (4, 2)
    assert np.allclose(z[:, 0].mean(), 0.0, atol=1e-12)
    assert np.allclose(z[:, 0].std(ddof=0), 1.0, atol=1e-12)
    assert scaler.state_dict()["missingness_indicators"] == "none"
    q = scaler.transform(pd.DataFrame({"qrs_baseline_ms": [np.nan], "qrs_latest_ms": [np.nan]}))
    assert np.allclose(q, 0.0)
    # duplicate audit identifies exact deterministic copies
    existing = pd.DataFrame({"ecg_qtcftime_baseline": [429.0, np.nan], "ecg_qtcftime_latest": [430.0, np.nan], "ecg_qtcftime_change": [1.0, np.nan]})
    new = pd.DataFrame({"control_qtcftime_baseline_ms": [429.0, np.nan], "control_qtcftime_latest_ms": [430.0, np.nan], "control_qtcftime_change_ms": [1.0, np.nan]})
    audit = exact_duplicate_audit(new, existing)
    assert all(v["exact_duplicate"] for v in audit.values())
    # thinning preserves deterministic row selection count
    raw = _fixture([{"USUBJID": IDS[0], "ECGDAY": str(d), "QRSINTERV": str(90 + i)} for i, d in enumerate([-5, 0, 20, 40, 60, 80, 99])])
    t1 = thin_raw_ecg(raw, 75, 3101); t2 = thin_raw_ecg(raw, 75, 3101)
    assert t1.equals(t2) and len(t1) <= len(raw)


def test_m24a_store_checkpoint_tamper_detection_and_identity(tmp_path: Path) -> None:
    impl = {"combined_sha256": "abc", "files": {}, "version": "v"}
    store = M24AStore(tmp_path, "fp0123456789abcdef", "cfgsha", impl)
    payload = {"fold_key": [2027, 0], "clean_scores": {"R00_K03": 0.65}}
    saved = store.save_fold((2027, 0), "splitfp", payload)
    loaded = store.load_fold((2027, 0), "splitfp")
    assert loaded is not None and loaded["clean_scores"]["R00_K03"] == 0.65
    # wrong split fingerprint rejected
    with pytest.raises(M24AStoreError):
        store.load_fold((2027, 0), "wrong")
    # tamper payload without updating checksum -> rejected
    p = store.fold_path((2027, 0))
    data = json.loads(p.read_text())
    data["clean_scores"]["R00_K03"] = 0.99
    p.write_text(json.dumps(data))
    with pytest.raises(M24AStoreError):
        store.load_fold((2027, 0), "splitfp")
    # stale implementation fingerprint rejected on new store
    with pytest.raises(M24AStoreError):
        M24AStore(tmp_path, "fp0123456789abcdef", "cfgsha", {"combined_sha256": "different", "files": {}, "version": "v"})

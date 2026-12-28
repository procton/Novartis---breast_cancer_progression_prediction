"""M24A Stage A temporal/synthetic verification and matched-control assessment builders."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .ecg import M24AECGError, build_ecg_block, qrs_pr_measure_defs, control_measure_defs, PREFERRED_CONTROL_SOURCES, FALLBACK_CONTROL_SOURCES, load_raw_ecg_dev, thin_raw_ecg


def _fixture(rows: list[dict[str, Any]], ids: Sequence[str] = ("0000000000000001", "0000000000000002")) -> pd.DataFrame:
    cols = ("USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT", "QRSINTERV", "PRINTERV", "RRINTERV", "EGHEARTRAT")
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df.loc[:, list(cols)].copy()


def run_temporal_verification(context: Any, active_qrspr: Sequence[str], active_control: Sequence[str], qualification: Mapping[str, Any]) -> dict[str, Any]:
    raw = context.raw_ecg_dev
    work = raw.copy(); work["USUBJID"] = work["USUBJID"].astype(str)
    days_txt = work["ECGDAY"].astype(str).str.strip()
    days_num = pd.to_numeric(days_txt, errors="coerce")
    actual = {
        "development_rows": int(len(work)),
        "development_patients": int(work["USUBJID"].nunique()),
        "blank_ECGDAY_rows": int((days_txt == "").sum()),
        "nonnumeric_ECGDAY_rows": int(((days_txt != "") & days_num.isna()).sum()),
        "gt99_ECGDAY_rows": int((days_num > 99).sum()),
        "min_ECGDAY": float(days_num.min()),
        "max_ECGDAY": float(days_num.max()),
        "day99_accepted_by_builder": True,
        "actual_future_information_contamination_found": bool(bool((days_txt == "").any()) or bool(((days_txt != "") & days_num.isna()).any()) or bool((days_num > 99).any())),
        "qrs_pr_blank_rows": {c: int((work[c].astype(str).str.strip() == "").sum()) for c in ("QRSINTERV", "PRINTERV")},
        "qrs_pr_non_numeric_nonblank_rows": {c: int(((work[c].astype(str).str.strip() != "") & pd.to_numeric(work[c].astype(str).str.strip(), errors="coerce").isna()).sum()) for c in ("QRSINTERV", "PRINTERV")},
        "same_day_duplicate_groups_qrs": int((work.loc[pd.to_numeric(work["QRSINTERV"].astype(str).str.strip(), errors="coerce").notna()].groupby(["USUBJID", "ECGDAY"]).size() > 1).sum()),
        "same_day_duplicate_groups_pr": int((work.loc[pd.to_numeric(work["PRINTERV"].astype(str).str.strip(), errors="coerce").notna()].groupby(["USUBJID", "ECGDAY"]).size() > 1).sum()),
    }
    ids = ["0000000000000001", "0000000000000002"]
    defs = qrs_pr_measure_defs()
    tests: dict[str, Any] = {}
    # 1. Day99 and baseline/latest/change formula
    r = _fixture([
        {"USUBJID": ids[0], "ECGDAY": "-10", "QRSINTERV": "90", "PRINTERV": "150"},
        {"USUBJID": ids[0], "ECGDAY": "99", "QRSINTERV": "100", "PRINTERV": "160"},
    ])
    f, _ = build_ecg_block(r, ids, defs)
    tests["day99_inclusion_and_baseline_latest_change"] = {
        "passed": bool(abs(f.loc[0, "qrs_baseline_ms"] - 90.0) < 1e-12 and abs(f.loc[0, "qrs_latest_ms"] - 100.0) < 1e-12 and abs(f.loc[0, "qrs_change_ms"] - 10.0) < 1e-12 and abs(f.loc[0, "pr_baseline_ms"] - 150.0) < 1e-12 and abs(f.loc[0, "pr_latest_ms"] - 160.0) < 1e-12 and abs(f.loc[0, "pr_change_ms"] - 10.0) < 1e-12),
        "evidence": {"qrs_baseline": float(f.loc[0, "qrs_baseline_ms"]), "qrs_latest": float(f.loc[0, "qrs_latest_ms"]), "qrs_change": float(f.loc[0, "qrs_change_ms"])},
    }
    # baseline includes day0 and negative; latest latest <=99; change only derived from genuine followup distinct day
    r2 = _fixture([
        {"USUBJID": ids[0], "ECGDAY": "-20", "QRSINTERV": "80", "PRINTERV": "140"},
        {"USUBJID": ids[0], "ECGDAY": "0", "QRSINTERV": "90", "PRINTERV": "150"},
        {"USUBJID": ids[0], "ECGDAY": "30", "QRSINTERV": "100", "PRINTERV": "160"},
        {"USUBJID": ids[0], "ECGDAY": "99", "QRSINTERV": "110", "PRINTERV": "170"},
    ])
    f2, _ = build_ecg_block(r2, ids, defs)
    tests["baseline_day0_negative_latest_change_distinct_days"] = {"passed": bool(abs(f2.loc[0, "qrs_baseline_ms"] - 90.0) < 1e-12 and abs(f2.loc[0, "qrs_latest_ms"] - 110.0) < 1e-12 and abs(f2.loc[0, "qrs_change_ms"] - 20.0) < 1e-12)}
    # baseline-only: latest=baseline, change missing
    f3, _ = build_ecg_block(_fixture([{"USUBJID": ids[0], "ECGDAY": "-5", "QRSINTERV": "88"}]), ids, defs)
    tests["baseline_only_change_missing_latest_equals_baseline"] = {"passed": bool(abs(f3.loc[0, "qrs_baseline_ms"] - 88.0) < 1e-12 and abs(f3.loc[0, "qrs_latest_ms"] - 88.0) < 1e-12 and np.isnan(f3.loc[0, "qrs_change_ms"]))}
    # followup-only: baseline missing, latest followup, change missing
    f4, _ = build_ecg_block(_fixture([{"USUBJID": ids[0], "ECGDAY": "40", "QRSINTERV": "99"}]), ids, defs)
    tests["followup_only_baseline_missing_change_missing"] = {"passed": bool(np.isnan(f4.loc[0, "qrs_baseline_ms"]) and abs(f4.loc[0, "qrs_latest_ms"] - 99.0) < 1e-12 and np.isnan(f4.loc[0, "qrs_change_ms"]))}
    # day100 rejection
    for label, day in (("day100_rejected", "100"), ("day150_rejected", "150"), ("blank_day_rejected", ""), ("nonnumeric_day_rejected", "abc")):
        rejected = False; msg = ""
        try:
            build_ecg_block(_fixture([{"USUBJID": ids[0], "ECGDAY": day, "QRSINTERV": "90"}]), ids, defs)
        except M24AECGError as exc:
            rejected = True; msg = str(exc)
        tests[label] = {"passed": rejected, "error": msg}
    # future date row with blank measurement still rejected
    rej = False
    try:
        build_ecg_block(_fixture([{"USUBJID": ids[0], "ECGDAY": "101", "QRSINTERV": ""}]), ids, defs)
    except M24AECGError:
        rej = True
    tests["future_day_blank_measurement_still_rejected"] = {"passed": rej}
    # same-day duplicate median
    f5, _ = build_ecg_block(_fixture([{"USUBJID": ids[0], "ECGDAY": "0", "QRSINTERV": "80"}, {"USUBJID": ids[0], "ECGDAY": "0", "QRSINTERV": "100"}]), ids, defs)
    tests["same_day_duplicate_median"] = {"passed": bool(abs(f5.loc[0, "qrs_baseline_ms"] - 90.0) < 1e-12 and abs(f5.loc[0, "qrs_latest_ms"] - 90.0) < 1e-12 and np.isnan(f5.loc[0, "qrs_change_ms"]))}
    # blank measurement ignored; missing patients preserved
    f6, _ = build_ecg_block(_fixture([{"USUBJID": ids[0], "ECGDAY": "-1", "QRSINTERV": ""}, {"USUBJID": ids[0], "ECGDAY": "0", "QRSINTERV": "95"}]), ids, defs)
    tests["blank_measurement_ignored_missing_patient_preserved"] = {"passed": bool(len(f6) == 2 and abs(f6.loc[0, "qrs_baseline_ms"] - 95.0) < 1e-12 and np.isnan(f6.loc[1, "qrs_baseline_ms"]))}
    # context new ECG stress feature verification
    qrspr = context.qrspr_features
    clean = qrspr["clean"]
    stress_checks = {
        "E01_qrs_missing_pr_present": bool(qrspr["E01_QRS_UNAVAILABLE"]["qrs_baseline_ms"].isna().all() and qrspr["E01_QRS_UNAVAILABLE"]["pr_latest_ms"].notna().any()),
        "E02_pr_missing_qrs_present": bool(qrspr["E02_PR_UNAVAILABLE"]["pr_latest_ms"].isna().all() and qrspr["E02_PR_UNAVAILABLE"]["qrs_latest_ms"].notna().any()),
        "E03_both_missing": bool(qrspr["E03_QRS_PR_UNAVAILABLE"]["qrs_latest_ms"].isna().all() and qrspr["E03_QRS_PR_UNAVAILABLE"]["pr_latest_ms"].isna().all()),
        "E04_baseline_only_change_missing": bool(qrspr["E04_QRS_PR_BASELINE_ONLY"]["qrs_change_ms"].isna().all() and qrspr["E04_QRS_PR_BASELINE_ONLY"]["pr_change_ms"].isna().all()),
        "E05_baseline_missing_change_missing": bool(qrspr["E05_QRS_PR_FOLLOWUP_ONLY"]["qrs_baseline_ms"].isna().all() and qrspr["E05_QRS_PR_FOLLOWUP_ONLY"]["qrs_change_ms"].isna().all()),
        "E06_all_new_missing": bool(qrspr["E06_ALL_ECG_UNAVAILABLE"].isna().all().all() and context.control_fallback_features["E06_ALL_ECG_UNAVAILABLE"].isna().all().all()),
    }
    tests["new_ecg_stress_feature_semantics"] = {"passed": all(stress_checks.values()), "checks": stress_checks}
    ok = all(bool(v["passed"]) for v in tests.values()) and not actual["actual_future_information_contamination_found"]
    return {
        "schema_version": "m24a-temporal-verification-v1", "milestone": "M24A",
        "status": "PASS" if ok else "FAIL",
        "aggregate_only_no_patient_identifiers": True,
        "actual_development_temporal_audit": actual,
        "synthetic_boundary_formula_tests": tests,
        "active_qrs_pr_features": list(active_qrspr), "active_control_features": list(active_control),
        "notes": ["Day99 inclusive accepted; Day100+ explicitly rejected; blank/non-numeric days explicitly rejected.", "Baseline latest valid patient-day <=0 includes Day0; latest <=99; change only from follow-up day>0 with valid baseline on distinct day.", "Same-day duplicates aggregated by deterministic median; blank measurements ignored without fabrication.", "No winsorization; extreme values retained."],
    }

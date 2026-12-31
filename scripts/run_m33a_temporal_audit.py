#!/usr/bin/env python3
"""M33A outcome-blind cross-modal temporal information discovery.

This script performs a bounded, outcome-blind, CPU-only exploratory audit of
cross-modal temporal synchronization in the frozen 974-patient M3 development
partition. It does not read survival outcome columns, does not fit predictive
models, does not use confirmation/hidden data, and writes only aggregate
evidence.
"""

from __future__ import annotations

import os

# Keep BLAS/OpenMP within the authorized CPU budget before importing NumPy/SciPy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import hashlib
import itertools
import json
import math
import re
import resource
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
import sys

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novartis_pfs.features.factory import _patient_day_aggregate  # noqa: E402
from novartis_pfs.features.m8c4_schedule import (  # noqa: E402
    _select_patient_days,
    schedule_stress_catalog,
)

CONFIG_PATH = "configs/m33a_temporal_information.json"
EXPECTED_ARCHIVE_PREFIXES = ("M33A", "m33a_")


# ---------------------------------------------------------------------------
# Small deterministic utilities
# ---------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def atomic_write_text(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    atomic_write_text(path, canonical_json(payload))


def jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/pandas scalars and non-finite floats safely."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (float, np.ndarray)):
        if isinstance(obj, np.ndarray):
            return jsonable(obj.tolist())
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    return obj


def finite_list(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def quantile_dict(values: Sequence[float]) -> dict[str, Any]:
    arr = finite_list(values)
    if arr.size == 0:
        return {"n": 0}
    qs = np.quantile(arr, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(qs[0]),
        "p05": float(qs[1]),
        "p25": float(qs[2]),
        "median": float(qs[3]),
        "p75": float(qs[4]),
        "p95": float(qs[5]),
        "max": float(qs[6]),
        "iqr": float(qs[4] - qs[2]),
    }


def distribution_stats(values: Sequence[float]) -> dict[str, Any]:
    arr = finite_list(values)
    n = int(arr.size)
    if n == 0:
        return {
            "n_nonmissing": 0,
            "n_nonzero": 0,
            "unique_value_count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "iqr": None,
            "quantiles": {"n": 0},
            "degenerate_value_frequency": None,
            "zero_fraction": None,
            "most_common_value": None,
            "constant": None,
        }
    rounded = np.round(arr, 10)
    vals, counts = np.unique(rounded, return_counts=True)
    idx = int(np.argmax(counts))
    mc_val = float(vals[idx])
    mc_freq = float(counts[idx] / n)
    qs = np.quantile(arr, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "n_nonmissing": n,
        "n_nonzero": int(np.sum(np.abs(arr) > 1e-12)),
        "unique_value_count": int(vals.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "median": float(qs[3]),
        "iqr": float(qs[4] - qs[2]),
        "quantiles": {
            "p0": float(qs[0]),
            "p05": float(qs[1]),
            "p25": float(qs[2]),
            "p50": float(qs[3]),
            "p75": float(qs[4]),
            "p95": float(qs[5]),
            "p100": float(qs[6]),
        },
        "degenerate_value_frequency": mc_freq,
        "zero_fraction": float(np.mean(np.abs(arr) <= 1e-12)),
        "most_common_value": mc_val,
        "constant": bool(vals.size <= 1),
    }


def load_config(path: str | Path = CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    raw = p.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("schema_version") != "m33a-temporal-information-config-v1":
        raise ValueError("M33A config schema mismatch")
    if payload.get("milestone") != "M33A":
        raise ValueError("M33A config milestone mismatch")
    cfg_sha = sha256_bytes(raw)
    payload["_config_sha256"] = cfg_sha
    return payload, cfg_sha


# ---------------------------------------------------------------------------
# Outcome-free development membership and dev-only table loading
# ---------------------------------------------------------------------------


def load_development_membership(
    repo_root: str | Path,
    config: Mapping[str, Any],
    *,
    membership_path: str | Path | None = None,
    expected_sha256: str | None = None,
) -> list[str]:
    """Read only development_ids from the private frozen membership artifact."""
    root = Path(repo_root).resolve()
    mcfg = config["membership"]
    p = Path(membership_path) if membership_path is not None else root / mcfg["private_npz_path"]
    if not p.is_absolute():
        p = root / p
    if not p.is_file():
        raise FileNotFoundError(f"Outcome-free membership artifact not found: {p}")
    key = str(mcfg["npz_key"])
    # np.load on npz is lazy for individual arrays: only development_ids is accessed.
    with np.load(p, allow_pickle=False) as archive:
        if key not in archive.files:
            raise ValueError(f"Membership artifact missing required key: {key}")
        raw_ids = archive[key]
    ids = sorted(str(v) for v in raw_ids.tolist())
    if len(ids) != int(mcfg["expected_count"]):
        raise ValueError(f"Development membership count mismatch: {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError("Development membership contains duplicate IDs")
    if not all(re.fullmatch(r"[0-9a-f]{16}", v) for v in ids):
        raise ValueError("Development membership contains invalid opaque IDs")
    expected = str(expected_sha256 if expected_sha256 is not None else mcfg["expected_sha256"])
    actual = sha256_text("\n".join(ids) + "\n")
    if actual != expected:
        raise ValueError("Development membership SHA-256 mismatch")
    return ids


def load_dev_table(
    path: str | Path,
    required_columns: Sequence[str],
    dev_ids: Sequence[str],
    *,
    chunksize: int = 50000,
) -> pd.DataFrame:
    """Chunked read retaining only rows belonging to frozen development patients."""
    cols = [str(c) for c in required_columns]
    if "USUBJID" not in cols:
        raise ValueError("required_columns must include USUBJID join column")
    dev_set = set(str(p) for p in dev_ids)
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        usecols=cols,
        chunksize=int(chunksize),
    ):
        mask = chunk["USUBJID"].astype(str).isin(dev_set)
        if bool(mask.any()):
            parts.append(chunk.loc[mask].copy(deep=True))
    if parts:
        out = pd.concat(parts, ignore_index=True)
    else:
        out = pd.DataFrame(columns=cols)
    out["USUBJID"] = out["USUBJID"].astype(str)
    return out


def verify_membership_against_train_ids(
    repo_root: str | Path,
    config: Mapping[str, Any],
    dev_ids: Sequence[str],
    *,
    chunksize: int = 50000,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    train_ids: list[str] = []
    reader = pd.read_csv(
        root / "data/train.csv",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        usecols=["USUBJID"],
        chunksize=int(chunksize),
    )
    for chunk in reader:
        train_ids.extend(chunk["USUBJID"].astype(str).tolist())
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("Duplicate identifiers in training main table ID column")
    missing = sorted(set(str(p) for p in dev_ids) - set(train_ids))
    if missing:
        raise ValueError(f"{len(missing)} development identifiers absent from training main table")
    return {
        "training_main_id_column_loaded": True,
        "outcome_columns_loaded": False,
        "training_main_unique_ids": int(len(train_ids)),
        "development_membership_ids_present": True,
        "development_membership_missing_count": 0,
        "membership_sha256": sha256_text("\n".join(sorted(str(p) for p in dev_ids)) + "\n"),
    }


# ---------------------------------------------------------------------------
# Timeline reconstruction
# ---------------------------------------------------------------------------


def resolve_points(
    table: pd.DataFrame,
    day_column: str,
    measurement_column: str,
    aggregation: str,
    allowed_values: Sequence[str] | None = None,
) -> dict[str, list[tuple[float, float]]]:
    allowed = set(str(v) for v in allowed_values) if allowed_values else None
    grouped = _patient_day_aggregate(
        table,
        day_column,
        measurement_column,
        aggregation,
        allowed=allowed,
    )
    if grouped.empty:
        return {}
    out: dict[str, list[tuple[float, float]]] = {}
    grouped = grouped.sort_values(["USUBJID", "day"], kind="mergesort")
    for pid, sub in grouped.groupby("USUBJID", sort=False):
        vals: list[tuple[float, float]] = []
        for day, value in zip(sub["day"].to_numpy(dtype=float), sub["value"].to_numpy(dtype=float)):
            if not np.isfinite(day) or not np.isfinite(value):
                continue
            vals.append((float(day), float(value)))
        if vals:
            out[str(pid)] = sorted(vals, key=lambda x: x[0])
    return out


def paired_difference_points(
    left: Mapping[str, Sequence[tuple[float, float]]],
    right: Mapping[str, Sequence[tuple[float, float]]],
    *,
    operation: str,
) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    for pid in set(left) & set(right):
        lmap = {float(d): float(v) for d, v in left[pid]}
        rmap = {float(d): float(v) for d, v in right[pid]}
        pts: list[tuple[float, float]] = []
        for day in sorted(set(lmap) & set(rmap)):
            lv, rv = lmap[day], rmap[day]
            if operation == "difference":
                val = lv - rv
            elif operation == "bmi":
                if rv > 0.0 and lv > 0.0:
                    val = lv / ((rv / 100.0) ** 2)
                else:
                    continue
            else:
                raise ValueError(f"Unknown paired operation: {operation}")
            if np.isfinite(val):
                pts.append((day, float(val)))
        if pts:
            out[pid] = sorted(pts, key=lambda x: x[0])
    return out


def build_timeline(
    raw_tables: Mapping[str, pd.DataFrame],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve authoritative patient-day measurement points for all modalities."""
    modality_points: dict[str, dict[str, list[tuple[float, float]]]] = {}
    resolution_stats: dict[str, Any] = {}
    modalities = {str(m["id"]): m for m in config["modalities"]}
    for mid, spec in modalities.items():
        table = raw_tables[spec["table"]]
        agg = str(spec["aggregation"])
        allowed = spec.get("allowed_values")
        if agg == "paired_same_day_difference":
            cols = list(spec["measurement_columns"])
            left_pts = resolve_points(table, spec["day_column"], cols[0], "continuous_median")
            right_pts = resolve_points(table, spec["day_column"], cols[1], "continuous_median")
            pts = paired_difference_points(left_pts, right_pts, operation="difference")
        else:
            pts = resolve_points(
                table,
                spec["day_column"],
                spec["measurement_columns"][0],
                agg,
                allowed,
            )
        modality_points[mid] = pts
        resolution_stats[mid] = {
            "modality_id": mid,
            "key": spec["key"],
            "raw_rows_in_development": int(len(table)),
            "resolved_patient_day_points": int(sum(len(v) for v in pts.values())),
            "patients_with_resolved_point": int(len(pts)),
        }
    # Additional K06/M31B summary-only resolution (not part of the 12 focus modalities).
    modality_points["EXT_HEIGHT"] = resolve_points(
        raw_tables["VS"], "VSTESTDAY", "HEIGHT", "continuous_median"
    )
    weight_pts = modality_points["M02"]
    modality_points["EXT_BMI"] = paired_difference_points(
        weight_pts, modality_points["EXT_HEIGHT"], operation="bmi"
    )
    modality_points["EXT_QTINTERV"] = resolve_points(
        raw_tables["ECG"], "ECGDAY", "QTINTERV", "continuous_median"
    )
    modality_points["EXT_QTC_CATEGORY"] = resolve_points(
        raw_tables["ECG"], "ECGDAY", "QTINTERCAT", "ordinal_conflict", {"1", "2", "3"}
    )
    modality_points["EXT_RRINTERV"] = resolve_points(
        raw_tables["ECG"], "ECGDAY", "RRINTERV", "continuous_median"
    )
    modality_points["EXT_EGHEARTRAT"] = resolve_points(
        raw_tables["ECG"], "ECGDAY", "EGHEARTRAT", "continuous_median"
    )
    return {
        "points": modality_points,
        "resolution_stats": resolution_stats,
    }


def split_obs(
    pts: Sequence[tuple[float, float]]
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    baseline = [(float(d), float(v)) for d, v in pts if float(d) <= 0.0]
    post = [(float(d), float(v)) for d, v in pts if 0.0 < float(d) <= 99.0]
    return sorted(baseline, key=lambda x: x[0]), sorted(post, key=lambda x: x[0])


def _pair_dp_match(
    a_obs: Sequence[tuple[float, float]],
    b_obs: Sequence[tuple[float, float]],
    tol: float,
) -> list[tuple[float, float, float, float]]:
    """Deterministic maximum-cardinality minimum-separation bipartite matching."""
    n, m = len(a_obs), len(b_obs)
    if n == 0 or m == 0:
        return []
    # score tuple: (count, total_abs, sum_days, sum_indices) minimized after maximizing count
    dp: list[list[tuple[int, float, float, int]]] = [
        [(0, 0.0, 0.0, 0) for _ in range(m + 1)] for _ in range(n + 1)
    ]
    choice = [[0 for _ in range(m + 1)] for _ in range(n + 1)]

    def better(cand: tuple[int, float, float, int], cur: tuple[int, float, float, int]) -> bool:
        # prefer higher count, lower sep, lower day-sum, lower index-sum
        if cand[0] != cur[0]:
            return cand[0] > cur[0]
        for i in (1, 2, 3):
            if abs(cand[i] - cur[i]) > 1e-12:
                return cand[i] < cur[i]
        return False

    for i in range(1, n + 1):
        a_day, _ = a_obs[i - 1]
        for j in range(1, m + 1):
            b_day, _ = b_obs[j - 1]
            best = dp[i - 1][j]
            best_choice = 0  # skip A
            cand_b = dp[i][j - 1]
            if better(cand_b, best):
                best = cand_b
                best_choice = 1  # skip B
            diff = abs(a_day - b_day)
            if diff <= tol + 1e-12:
                prev = dp[i - 1][j - 1]
                cand = (
                    prev[0] + 1,
                    prev[1] + diff,
                    prev[2] + a_day + b_day,
                    prev[3] + (i + j),
                )
                if better(cand, best):
                    best = cand
                    best_choice = 2
            dp[i][j] = best
            choice[i][j] = best_choice
    matches: list[tuple[float, float, float, float]] = []
    i, j = n, m
    while i > 0 and j > 0:
        c = choice[i][j]
        if c == 2:
            a_day, a_val = a_obs[i - 1]
            b_day, b_val = b_obs[j - 1]
            matches.append((float(a_day), float(a_val), float(b_day), float(b_val)))
            i -= 1
            j -= 1
        elif c == 0:
            i -= 1
        else:
            j -= 1
    matches.sort(key=lambda x: (x[0] + x[2], x[0], x[2]))
    return matches


def match_pair_patient(
    a_pts: Sequence[tuple[float, float]],
    b_pts: Sequence[tuple[float, float]],
    tol: float,
) -> dict[str, Any]:
    a_base, a_post = split_obs(a_pts)
    b_base, b_post = split_obs(b_pts)
    base_matches = _pair_dp_match(a_base, b_base, tol)
    post_matches = _pair_dp_match(a_post, b_post, tol)
    all_matches = sorted(
        [("baseline", *m) for m in base_matches] + [("post", *m) for m in post_matches],
        key=lambda x: ((x[1] + x[3]) / 2.0, x[1], x[3]),
    )
    return {
        "baseline_exists_a": bool(a_base),
        "baseline_exists_b": bool(b_base),
        "baseline_matches": base_matches,
        "post_matches": post_matches,
        "matches": all_matches,
    }


def _triple_dp_match(
    obs_list: Sequence[Sequence[tuple[float, float]]],
    tol: float,
) -> list[tuple[float, float, float, float, float, float]]:
    """Deterministic noncrossing 3-way matching by max-range tolerance."""
    a, b, c = obs_list
    n1, n2, n3 = len(a), len(b), len(c)
    if min(n1, n2, n3) == 0:
        return []
    # dp key -> (count, total_range, total_days, total_index_sum)
    zero = (0, 0.0, 0.0, 0)
    dp: dict[tuple[int, int, int], tuple[int, float, float, int]] = {
        (i, j, k): zero for i in range(n1 + 1) for j in range(n2 + 1) for k in range(n3 + 1)
    }
    choice: dict[tuple[int, int, int], int] = {}

    def better(cand: tuple[int, float, float, int], cur: tuple[int, float, float, int]) -> bool:
        if cand[0] != cur[0]:
            return cand[0] > cur[0]
        for idx in (1, 2, 3):
            if abs(cand[idx] - cur[idx]) > 1e-12:
                return cand[idx] < cur[idx]
        return False

    for i in range(1, n1 + 1):
        da = a[i - 1][0]
        for j in range(1, n2 + 1):
            db = b[j - 1][0]
            for k in range(1, n3 + 1):
                dc = c[k - 1][0]
                best = dp[(i - 1, j, k)]
                best_c = 0
                for cid, key in ((1, (i, j - 1, k)), (2, (i, j, k - 1))):
                    cand = dp[key]
                    if better(cand, best):
                        best = cand
                        best_c = cid
                rng = max(da, db, dc) - min(da, db, dc)
                if rng <= tol + 1e-12:
                    prev = dp[(i - 1, j - 1, k - 1)]
                    cand = (
                        prev[0] + 1,
                        prev[1] + rng,
                        prev[2] + da + db + dc,
                        prev[3] + i + j + k,
                    )
                    if better(cand, best):
                        best = cand
                        best_c = 3
                dp[(i, j, k)] = best
                choice[(i, j, k)] = best_c
    matches: list[tuple[float, float, float, float, float, float]] = []
    i, j, k = n1, n2, n3
    while i > 0 and j > 0 and k > 0:
        ch = choice.get((i, j, k), 0)
        if ch == 3:
            da, va = a[i - 1]
            db, vb = b[j - 1]
            dc, vc = c[k - 1]
            matches.append((float(da), float(va), float(db), float(vb), float(dc), float(vc)))
            i -= 1
            j -= 1
            k -= 1
        elif ch == 0:
            i -= 1
        elif ch == 1:
            j -= 1
        else:
            k -= 1
    matches.sort(key=lambda x: (sum(x[0::2]) / 3.0, x[0], x[2], x[4]))
    return matches


def match_triple_patient(
    obs_by_modality: Sequence[Sequence[tuple[float, float]]],
    tol: float,
) -> dict[str, Any]:
    splits = [split_obs(o) for o in obs_by_modality]
    base_obs = [s[0] for s in splits]
    post_obs = [s[1] for s in splits]
    base_matches = _triple_dp_match(base_obs, tol)
    post_matches = _triple_dp_match(post_obs, tol)
    all_matches = sorted(
        [("baseline", *m) for m in base_matches] + [("post", *m) for m in post_matches],
        key=lambda x: (sum(x[1::2]) / 3.0, x[1], x[3], x[5]),
    )
    return {
        "baseline_exists_all": all(bool(s) for s in base_obs),
        "baseline_matches": base_matches,
        "post_matches": post_matches,
        "matches": all_matches,
    }


def _match_days_and_period(matches: Sequence[MutableMatch]) -> tuple[list[float], list[bool]]:
    days = []
    periods = []
    for m in matches:
        if len(m) >= 6:
            # triple: (period, d1, v1, d2, v2, d3, v3) or pair-like len 5
            pass
    return days, periods


def _temporal_span_and_repeats(
    periods: Sequence[str], mid_days: Sequence[float]
) -> tuple[int, bool, float | None]:
    n = len(mid_days)
    if n == 0:
        return 0, False, None
    positive_intervals = 0
    for i in range(1, n):
        if mid_days[i] - mid_days[i - 1] > 0.0:
            positive_intervals += 1
    repeated = bool(n >= 3 and positive_intervals >= 2)
    span = float(max(mid_days) - min(mid_days)) if n >= 2 else 0.0
    return positive_intervals, repeated, span


def coverage_from_matches(
    match_results: Sequence[Mapping[str, Any]],
    *,
    triple: bool = False,
) -> dict[str, Any]:
    n1 = n2 = n3 = 0
    n_base_valid = 0
    n_base_followup = 0
    n_base_matched_followup = 0
    n_post_ge2 = 0
    n_repeated = 0
    spans: list[float] = []
    abs_seps: list[float] = []
    patient_med_seps: list[float] = []
    max_seps: list[float] = []
    for res in match_results:
        all_m = res["matches"]
        n = len(all_m)
        n1 += int(n >= 1)
        n2 += int(n >= 2)
        n3 += int(n >= 3)
        n_post = len(res["post_matches"])
        n_base_matches = len(res["baseline_matches"])
        if triple:
            base_ok = bool(res["baseline_exists_all"])
        else:
            base_ok = bool(res["baseline_exists_a"] and res["baseline_exists_b"])
        n_base_valid += int(base_ok)
        n_base_followup += int(base_ok and len(res["post_matches"]) >= 1)
        n_base_matched_followup += int(n_base_matches >= 1 and n_post >= 1)
        n_post_ge2 += int(n_post >= 2)
        mids: list[float] = []
        seps: list[float] = []
        for m in all_m:
            if triple:
                # ("period", d1,v1,d2,v2,d3,v3) len 7
                days = [m[1], m[3], m[5]]
            else:
                # ("period", a_day,a_val,b_day,b_val) len 5
                days = [m[1], m[3]]
            mids.append(float(np.mean(days)))
            seps.append(float(max(days) - min(days)))
        _, repeated, span = _temporal_span_and_repeats(
            [m[0] for m in all_m], sorted(mids)
        )
        n_repeated += int(repeated)
        if span is not None and n >= 2:
            spans.append(span)
        abs_seps.extend(seps)
        max_seps.extend(seps)
        if seps:
            patient_med_seps.append(float(np.median(seps)))
    out = {
        "n_at_least_1_matched": int(n1),
        "n_at_least_2_matched": int(n2),
        "n_at_least_3_matched": int(n3),
        "n_baseline_valid_all": int(n_base_valid),
        "n_baseline_and_aligned_followup": int(n_base_followup),
        "n_baseline_matched_and_followup": int(n_base_matched_followup),
        "n_post_baseline_at_least_2": int(n_post_ge2),
        "n_sufficient_repeated_states": int(n_repeated),
        "median_temporal_span_days_ge2": float(np.median(spans)) if spans else None,
        "median_abs_separation_days": float(np.median(abs_seps)) if abs_seps else None,
        "median_patient_median_abs_separation_days": (
            float(np.median(patient_med_seps)) if patient_med_seps else None
        ),
        "median_triple_max_separation_days": (
            float(np.median(max_seps)) if triple and max_seps else None
        ),
    }
    return out


# ---------------------------------------------------------------------------
# Measurement timeline support report
# ---------------------------------------------------------------------------


def timeline_support_summary(
    timeline: Mapping[str, Any],
    config: Mapping[str, Any],
    dev_ids: Sequence[str],
) -> dict[str, Any]:
    points = timeline["points"]
    out: dict[str, Any] = {}
    late_lo, late_hi = config["temporal_rules"]["late_followup_window"]
    windows = config["temporal_rules"]["treatment_windows"]
    for mid, spec in [(str(m["id"]), m) for m in config["modalities"]]:
        pby = points[mid]
        counts = {
            "n_patients_at_least_one_valid_observation": 0,
            "n_patients_valid_baseline": 0,
            "n_patients_at_least_one_valid_followup": 0,
            "n_patients_at_least_two_distinct_days": 0,
            "n_patients_at_least_three_distinct_days": 0,
            "n_patients_at_least_four_distinct_days": 0,
            "n_patients_valid_baseline_and_late_followup": 0,
            "n_patients_valid_in_multiple_treatment_windows": 0,
        }
        all_days: list[float] = []
        earliest: list[float] = []
        latest: list[float] = []
        gaps: list[float] = []
        for pid in dev_ids:
            pts = pby.get(pid, [])
            if not pts:
                continue
            days = [float(d) for d, _ in pts]
            counts["n_patients_at_least_one_valid_observation"] += 1
            has_base = any(d <= 0.0 for d in days)
            has_fu = any(0.0 < d <= 99.0 for d in days)
            counts["n_patients_valid_baseline"] += int(has_base)
            counts["n_patients_at_least_one_valid_followup"] += int(has_fu)
            counts["n_patients_at_least_two_distinct_days"] += int(len(set(days)) >= 2)
            counts["n_patients_at_least_three_distinct_days"] += int(len(set(days)) >= 3)
            counts["n_patients_at_least_four_distinct_days"] += int(len(set(days)) >= 4)
            counts["n_patients_valid_baseline_and_late_followup"] += int(
                has_base and any(late_lo <= d <= late_hi for d in days)
            )
            win_hits = 0
            for lo, hi in windows:
                if any(lo <= d <= hi for d in days):
                    win_hits += 1
            counts["n_patients_valid_in_multiple_treatment_windows"] += int(win_hits >= 2)
            all_days.extend(days)
            earliest.append(min(days))
            latest.append(max(days))
            sd = sorted(set(days))
            for i in range(1, len(sd)):
                gaps.append(sd[i] - sd[i - 1])
        out[mid] = {
            "modality_id": mid,
            "key": spec["key"],
            "label": spec["label"],
            "unit": spec["unit"],
            "direction_type": spec["direction_type"],
            "counts": counts,
            "observation_days_distribution": quantile_dict(all_days),
            "patient_earliest_day_distribution": quantile_dict(earliest),
            "patient_latest_day_distribution": quantile_dict(latest),
            "within_patient_consecutive_separation_days_distribution": quantile_dict(gaps),
        }
    return out


# ---------------------------------------------------------------------------
# Scales and K06/M31B summary reconstruction
# ---------------------------------------------------------------------------


def compute_modality_scales(
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    config: Mapping[str, Any],
) -> dict[str, float]:
    out: dict[str, float] = {}
    for spec in config["modalities"]:
        mid = str(spec["id"])
        vals: list[float] = []
        for pts in points[mid].values():
            vals.extend(float(v) for _, v in pts if np.isfinite(v))
        arr = np.asarray(vals, dtype=float)
        sd = float(np.std(arr, ddof=0)) if arr.size > 1 else 1.0
        if not np.isfinite(sd) or sd <= 0.0:
            sd = 1.0
        out[mid] = sd
    return out


def _trajectory_summary(pid: str, pts: Sequence[tuple[float, float]]) -> dict[str, float]:
    if not pts:
        return {
            "baseline": float("nan"),
            "latest": float("nan"),
            "change": float("nan"),
            "followup": float("nan"),
        }
    ordered = sorted(pts, key=lambda x: x[0])
    base_recs = [(d, v) for d, v in ordered if d <= 0.0]
    latest_recs = [(d, v) for d, v in ordered if d <= 99.0]
    fu_recs = [(d, v) for d, v in ordered if 0.0 < d <= 99.0]
    base = base_recs[-1][1] if base_recs else float("nan")
    latest = latest_recs[-1][1] if latest_recs else float("nan")
    fu = fu_recs[-1][1] if fu_recs else float("nan")
    change = float(fu - base) if np.isfinite(base) and np.isfinite(fu) else float("nan")
    return {"baseline": base, "latest": latest, "change": change, "followup": fu}


def _summary_stats(pts: Sequence[tuple[float, float]]) -> dict[str, float]:
    if not pts:
        return {
            "min": float("nan"), "max": float("nan"), "median": float("nan"),
            "slope": float("nan"), "earliest_day": float("nan"), "latest_day": float("nan"),
        }
    ordered = sorted(pts, key=lambda x: x[0])
    vals = [float(v) for _, v in ordered]
    slope = float("nan")
    if len(ordered) >= 2 and ordered[-1][0] > ordered[0][0]:
        slope = (ordered[-1][1] - ordered[0][1]) / (ordered[-1][0] - ordered[0][0])
    return {
        "min": float(min(vals)),
        "max": float(max(vals)),
        "median": float(np.median(vals)),
        "slope": slope,
        "earliest_day": float(ordered[0][0]),
        "latest_day": float(ordered[-1][0]),
    }


def build_k06_temporal_summary(
    timeline: Mapping[str, Any],
    config: Mapping[str, Any],
    dev_ids: Sequence[str],
) -> pd.DataFrame:
    """Reconstruct the exact 79 K06 longitudinal temporal summary columns outcome-free."""
    pts = timeline["points"]
    rows: dict[str, list[float]] = {}

    def add(name: str, vals: Sequence[float]) -> None:
        rows[name] = [float(v) if v is not None and np.isfinite(v) else float("nan") for v in vals]

    # Prefix mapping for K06 temporal columns.
    mapping = {
        "M01": ("ecog", "documented"),
        "M02": ("vs_weight", "documented"),
        "M03": ("vs_hrtrate", "documented"),
        "M04": ("vs_sysbp", "documented"),
        "M05": ("vs_diabp", "documented"),
        "M06": ("vs_pulse_pressure", "documented"),
        "M07": ("ecg_qtcftime", "documented"),
        "M08": ("qs1_global_health", "better"),
        "M09": ("qs1_function", "better"),
        "M10": ("qs1_symptom_burden", "worse"),
        "M11": ("qs2_symptoms", "worse"),
        "M12": ("qs2_function", "better"),
        "EXT_HEIGHT": ("vs_height", "height_only"),
        "EXT_BMI": ("vs_bmi", "documented"),
        "EXT_QTINTERV": ("ecg_qtinterv", "documented"),
        "EXT_QTC_CATEGORY": ("ecg_qtc_category", "category_only"),
        "EXT_RRINTERV": ("ecg_rrinterv", "documented"),
        "EXT_EGHEARTRAT": ("ecg_egheartrat", "documented"),
    }
    for ext_id, (prefix, kind) in mapping.items():
        pby = pts[ext_id]
        base: list[float] = []
        latest: list[float] = []
        change: list[float] = []
        mins: list[float] = []
        maxs: list[float] = []
        medians: list[float] = []
        slopes: list[float] = []
        for pid in dev_ids:
            p = pby.get(pid, [])
            tr = _trajectory_summary(pid, p)
            st = _summary_stats(p)
            base.append(tr["baseline"])
            latest.append(tr["latest"])
            change.append(tr["change"])
            mins.append(st["min"])
            maxs.append(st["max"])
            medians.append(st["median"])
            slopes.append(st["slope"])
        add(f"{prefix}_baseline", base)
        add(f"{prefix}_latest", latest)
        add(f"{prefix}_change", change)
        base_arr = np.asarray(base, dtype=float)
        change_arr = np.asarray(change, dtype=float)
        if prefix == "ecog":
            add("ecog_best", mins)
            add("ecog_worst", maxs)
            add(
                "ecog_improved",
                [1.0 if np.isfinite(v) and v < 0 else (0.0 if np.isfinite(v) else float("nan")) for v in change_arr],
            )
            add(
                "ecog_worsened",
                [1.0 if np.isfinite(v) and v > 0 else (0.0 if np.isfinite(v) else float("nan")) for v in change_arr],
            )
        elif prefix in {"qs1_global_health", "qs1_function", "qs1_symptom_burden", "qs2_symptoms", "qs2_function"}:
            if kind == "better":
                add(f"{prefix}_worst", mins)
                add(f"{prefix}_best", maxs)
            else:
                add(f"{prefix}_worst", maxs)
                add(f"{prefix}_best", mins)
        elif prefix.startswith("vs_") and prefix not in {"vs_height", "vs_bmi", "vs_pulse_pressure"}:
            rel = [
                float(100.0 * (c / b)) if np.isfinite(c) and np.isfinite(b) and b > 0 else float("nan")
                for b, c in zip(base_arr, change_arr)
            ]
            add(f"{prefix}_rel_change_pct", rel)
            add(f"{prefix}_slope_per_day", slopes)
            add(f"{prefix}_median", medians)
            if prefix == "vs_weight":
                add("vs_weight_min", mins)
                add("vs_weight_max", maxs)
        elif prefix == "vs_height":
            pass
    # Keep only columns present in the locked K06 transfer feature contract.
    k06_cfg = json.loads((REPO_ROOT / config["redundancy_audit"]["k06_config_path"]).read_text(encoding="utf-8"))
    expected_k06_temporal: list[str] = []
    for comp in k06_cfg["components"].values():
        for col in comp["raw_feature_columns"]:
            if col.startswith(("ecog_", "vs_", "ecg_", "qs1_", "qs2_")) and col not in expected_k06_temporal:
                expected_k06_temporal.append(col)
    missing = [c for c in expected_k06_temporal if c not in rows]
    if missing:
        raise RuntimeError(f"K06 temporal summary reconstruction missing columns: {missing[:12]}")
    out = pd.DataFrame({c: rows[c] for c in expected_k06_temporal})
    if list(out.columns) != expected_k06_temporal:
        raise RuntimeError("K06 temporal summary column order mismatch")
    return out


def build_baseline_clinical_fields(
    repo_root: str | Path,
    dev_ids: Sequence[str],
    *,
    raw_main: pd.DataFrame,
) -> pd.DataFrame:
    """Minimal K06 baseline static fields loaded without outcome columns."""
    raw_cols = [
        "AGEGROUP", "MENOSTAT", "ETHNIC", "STAGEINIT", "STAGEBSL", "STAGEINITDAY",
        "META", "LOC", "HISTGRAD",
        *[f"METALOC{i}" for i in range(1, 7)],
        *[f"RECSTATUS{i}" for i in range(1, 4)],
    ]
    row_by_id = {str(r["USUBJID"]): r for _, r in raw_main.iterrows()}
    rows = []
    for pid in dev_ids:
        if pid not in row_by_id:
            raise ValueError("Development identifier absent from static main table")
        row = row_by_id[pid]
        vals = []
        for c in raw_cols:
            text = str(row[c]).strip() if c in raw_main.columns else ""
            if text == "":
                vals.append(float("nan"))
            else:
                try:
                    vals.append(float(text))
                except ValueError:
                    vals.append(float("nan"))
        rows.append(vals)
    return pd.DataFrame(rows, columns=[f"base_{c}" for c in raw_cols])


def build_f3_approx_qol_burden(
    timeline: Mapping[str, Any],
    dev_ids: Sequence[str],
) -> dict[str, np.ndarray]:
    """Outcome-free reconstruction of F3 QoL burden windows for M31B interactions."""
    qol_specs = [
        ("M08", -0.01, 1.0),
        ("M09", -0.01, 1.0),
        ("M10", 0.01, 0.0),
        ("M11", 0.01, 0.0),
        ("M12", -0.01, 1.0),
    ]
    base_mat = np.full((len(dev_ids), 5), np.nan)
    last_mat = np.full((len(dev_ids), 5), np.nan)
    chg_mat = np.full((len(dev_ids), 5), np.nan)
    for pi, pid in enumerate(dev_ids):
        for qi, (mid, scale, zero) in enumerate(qol_specs):
            pts = timeline["points"][mid].get(pid, [])
            if not pts:
                continue
            early_vals = [
                max(0.0, min(1.0, float(v) * scale + zero))
                for d, v in pts
                if -45.0 <= d <= 14.0 and np.isfinite(v)
            ]
            late_vals = [
                max(0.0, min(1.0, float(v) * scale + zero))
                for d, v in pts
                if 56.0 <= d <= 99.0 and np.isfinite(v)
            ]
            if early_vals:
                base_mat[pi, qi] = float(np.median(early_vals))
            if late_vals:
                last_mat[pi, qi] = float(np.median(late_vals))
            if np.isfinite(base_mat[pi, qi]) and np.isfinite(last_mat[pi, qi]):
                chg_mat[pi, qi] = last_mat[pi, qi] - base_mat[pi, qi]
    with np.errstate(invalid="ignore"):
        base = np.nanmean(base_mat, axis=1)
        last = np.nanmean(last_mat, axis=1)
        chg = np.nanmean(chg_mat, axis=1)
    all_nan = np.all(np.isnan(base_mat), axis=1)
    base[all_nan] = np.nan
    last[all_nan] = np.nan
    chg[all_nan] = np.nan
    return {"f3_burden_base": base, "f3_burden_last": last, "f3_burden_change": chg}


def build_m31b_fixed_interactions(
    timeline: Mapping[str, Any],
    k06_summary: pd.DataFrame,
    baseline_fields: pd.DataFrame,
    dev_ids: Sequence[str],
    raw_main: pd.DataFrame,
    prior_med_count: np.ndarray | None = None,
) -> pd.DataFrame:
    f3q = build_f3_approx_qol_burden(timeline, dev_ids)
    age = baseline_fields["base_AGEGROUP"].to_numpy(dtype=float)
    meno = baseline_fields["base_MENOSTAT"].to_numpy(dtype=float)
    grade_raw = baseline_fields["base_HISTGRAD"].to_numpy(dtype=float)
    grade = np.where((grade_raw >= 1.0) & (grade_raw <= 4.0), grade_raw, np.nan)
    stage = baseline_fields["base_STAGEINIT"].to_numpy(dtype=float)
    met_cols = baseline_fields[[f"base_METALOC{i}" for i in range(1, 7)]].to_numpy(dtype=float)
    met_count = np.where(np.all(np.isfinite(met_cols), axis=1), np.sum(met_cols, axis=1), np.nan)
    # Distinct recorded PriorMED classes as simple prior-med count proxy.
    prior_count = (
        np.asarray(prior_med_count, dtype=float).copy()
        if prior_med_count is not None
        else np.zeros(len(dev_ids), dtype=float)
    )
    ecog_b = k06_summary["ecog_baseline"].to_numpy(dtype=float)
    ecog_l = k06_summary["ecog_latest"].to_numpy(dtype=float)
    ecog_c = k06_summary["ecog_change"].to_numpy(dtype=float)
    wt_b = k06_summary["vs_weight_baseline"].to_numpy(dtype=float)
    wt_l = k06_summary["vs_weight_latest"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f3_wt_change = np.where(np.isfinite(wt_b) & (wt_b != 0) & np.isfinite(wt_l), (wt_l - wt_b) / wt_b, np.nan)
    pulse_l = k06_summary["vs_pulse_pressure_latest"].to_numpy(dtype=float)
    def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = a * b
        out[~np.isfinite(out)] = np.nan
        return out
    cols = {
        "ix_age_x_meno": mul(age, meno),
        "ix_ecog_base_x_change": mul(ecog_b, ecog_c),
        "ix_ecog_latest_x_weight_change": mul(ecog_l, f3_wt_change),
        "ix_ecog_latest_x_qol_change": mul(ecog_l, f3q["f3_burden_change"]),
        "ix_pulse_latest_x_age": mul(pulse_l, age),
        "ix_grade_x_prior_med_count": mul(grade, prior_count),
        "ix_met_sites_x_ecog_base": mul(met_count, ecog_b),
        "ix_stage_init_x_ecog_base": mul(stage, ecog_b),
        "ix_qol_last_x_age": mul(f3q["f3_burden_last"], age),
        "ix_pulse_latest_x_ecog_latest": mul(pulse_l, ecog_l),
        "ix_weight_change_x_age": mul(f3_wt_change, age),
        "ix_prior_med_count_x_ecog_latest": mul(prior_count, ecog_l),
    }
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# Joint temporal concepts
# ---------------------------------------------------------------------------


def _sign_strict(value: float) -> int:
    if not np.isfinite(value):
        return 0
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def _sign_deadband(value: float, eps: float) -> int:
    if not np.isfinite(value):
        return 0
    if value > eps:
        return 1
    if value < -eps:
        return -1
    return 0


def compute_pair_concepts(
    matches: Sequence[tuple[Any, ...]],
    *,
    sign_a: float,
    sign_b: float,
    eps_a: float,
    eps_b: float,
    scale_a: float,
    scale_b: float,
    use_deadband_direction: bool = False,
    min_rate_separation_days: float = 7.0,
) -> dict[str, float]:
    """Compute J01-J12 patient-level concept values from matched pair states."""
    # matches entries: (period, a_day, a_val, b_day, b_val)
    states = sorted(
        [
            {
                "mid": (float(m[1]) + float(m[3])) / 2.0,
                "a_day": float(m[1]),
                "a_val": float(m[2]),
                "b_day": float(m[3]),
                "b_val": float(m[4]),
            }
            for m in matches
        ],
        key=lambda s: (s["mid"], s["a_day"], s["b_day"]),
    )
    nan = float("nan")
    keys = [f"J{i:02d}" for i in range(1, 13)]
    out: dict[str, float] = {k: nan for k in keys}
    if len(states) < 2:
        return out
    intervals: list[dict[str, float]] = []
    for i in range(1, len(states)):
        s0, s1 = states[i - 1], states[i]
        dt = s1["mid"] - s0["mid"]
        if dt <= 0.0:
            continue
        da = s1["a_val"] - s0["a_val"]
        db = s1["b_val"] - s0["b_val"]
        intervals.append(
            {
                "dt": dt,
                "t_mid": (s0["mid"] + s1["mid"]) / 2.0,
                "da": da,
                "db": db,
                "da_ori": sign_a * da if sign_a != 0 else nan,
                "db_ori": sign_b * db if sign_b != 0 else nan,
            }
        )
    if not intervals:
        return out
    # Generic signed/absolute summaries are reported separately in diagnostics; here J09/J10.
    concordant = []
    for it in intervals:
        if np.isfinite(it["da"]) and np.isfinite(it["db"]) and abs(it["da"]) > 0 and abs(it["db"]) > 0:
            concordant.append(1.0 if it["da"] * it["db"] > 0 else 0.0)
    if concordant:
        out["J09"] = float(np.mean(concordant))
    mags = [
        math.sqrt((it["da"] / scale_a) ** 2 + (it["db"] / scale_b) ** 2)
        for it in intervals
        if np.isfinite(it["da"]) and np.isfinite(it["db"])
    ]
    if mags:
        out["J10"] = float(np.mean(mags))
    if len(intervals) >= 2:
        # J08 temporal separation of largest absolute raw change (earliest interval on tie).
        abs_a = np.asarray([abs(it["da"]) for it in intervals], dtype=float)
        abs_b = np.asarray([abs(it["db"]) for it in intervals], dtype=float)
        if np.nanmax(abs_a) > 0 and np.nanmax(abs_b) > 0:
            ia = int(np.nanargmax(abs_a))
            ib = int(np.nanargmax(abs_b))
            out["J08"] = float(abs(intervals[ia]["t_mid"] - intervals[ib]["t_mid"]))
    directional = bool(sign_a != 0 and sign_b != 0)
    sgn = _sign_deadband if use_deadband_direction else _sign_strict
    if directional:
        sa = [sgn(it["da_ori"], eps_a) if use_deadband_direction else sgn(it["da_ori"]) for it in intervals]
        sb = [sgn(it["db_ori"], eps_b) if use_deadband_direction else sgn(it["db_ori"]) for it in intervals]
        # J01, J02, J03, J11
        out["J01"] = float(any(x > 0 and y > 0 for x, y in zip(sa, sb)))
        out["J02"] = float(any(x < 0 and y < 0 for x, y in zip(sa, sb)))
        out["J03"] = float(any((x > 0 and y < 0) or (x < 0 and y > 0) for x, y in zip(sa, sb)))
        out["J11"] = float(
            any(
                (x > 0 and abs(it["db_ori"]) <= eps_b) or (y > 0 and abs(it["da_ori"]) <= eps_a)
                for x, y, it in zip(sa, sb, intervals)
            )
        )
        if len(intervals) >= 2:
            out["J04"] = float(
                any(sa[i] > 0 and sb[i] > 0 and sa[i + 1] > 0 and sb[i + 1] > 0 for i in range(len(intervals) - 1))
            )
            out["J05"] = float(
                any(sa[i] > 0 and sb[i] > 0 and sa[i + 1] < 0 and sb[i + 1] < 0 for i in range(len(intervals) - 1))
            )
            out["J06"] = float(
                any(
                    abs(intervals[i]["da_ori"]) <= eps_a
                    and abs(intervals[i]["db_ori"]) <= eps_b
                    and sa[i + 1] > 0
                    and sb[i + 1] > 0
                    for i in range(len(intervals) - 1)
                )
            )
            out["J12"] = float(
                any(
                    sa[i] != 0
                    and sb[i] != 0
                    and sa[i] == sb[i]
                    and sa[i + 1] == -sa[i]
                    and sb[i + 1] == -sb[i]
                    for i in range(len(intervals) - 1)
                )
            )
    # J07 early vs late joint rate.
    if len(states) >= 3:
        times = [float(s["mid"]) for s in states]
        t0, tlast = times[0], times[-1]
        mid_t = (t0 + tlast) / 2.0
        interior = list(range(1, len(states) - 1))
        best_s = min(interior, key=lambda i: (abs(times[i] - mid_t), i))
        early_dt = times[best_s] - t0
        late_dt = tlast - times[best_s]
        if early_dt >= min_rate_separation_days and late_dt >= min_rate_separation_days:
            v0a, vsa, vla = states[0]["a_val"], states[best_s]["a_val"], states[-1]["a_val"]
            v0b, vsb, vlb = states[0]["b_val"], states[best_s]["b_val"], states[-1]["b_val"]
            if directional:
                early_rate = 0.5 * (
                    sign_a * (vsa - v0a) / scale_a + sign_b * (vsb - v0b) / scale_b
                ) / early_dt
                late_rate = 0.5 * (
                    sign_a * (vla - vsa) / scale_a + sign_b * (vlb - vsb) / scale_b
                ) / late_dt
            else:
                early_rate = 0.5 * (
                    abs(vsa - v0a) / scale_a + abs(vsb - v0b) / scale_b
                ) / early_dt
                late_rate = 0.5 * (
                    abs(vla - vsa) / scale_a + abs(vlb - vsb) / scale_b
                ) / late_dt
            out["J07"] = float(late_rate - early_rate)
    return out


def _pair_matches_for_all(
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    dev_ids: Sequence[str],
    a_mid: str,
    b_mid: str,
    tol: float,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    a_by = points[a_mid]
    b_by = points[b_mid]
    for pid in dev_ids:
        out[pid] = match_pair_patient(a_by.get(pid, []), b_by.get(pid, []), tol)
    return out


def _triple_matches_for_all(
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    dev_ids: Sequence[str],
    mids: Sequence[str],
    tol: float,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for pid in dev_ids:
        obs = [points[m].get(pid, []) for m in mids]
        out[pid] = match_triple_patient(obs, tol)
    return out


# ---------------------------------------------------------------------------
# Availability features, redundancy and projection diagnostics
# ---------------------------------------------------------------------------


def availability_frame_for_pair(
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    matches: Mapping[str, Mapping[str, Any]],
    dev_ids: Sequence[str],
    a_mid: str,
    b_mid: str,
) -> pd.DataFrame:
    rows = []
    for pid in dev_ids:
        pa = points[a_mid].get(pid, [])
        pb = points[b_mid].get(pid, [])
        da = [float(d) for d, _ in pa]
        db = [float(d) for d, _ in pb]
        m = matches.get(pid, {"matches": [], "post_matches": []})
        rows.append(
            {
                "n_obs_A": float(len(pa)),
                "n_distinct_days_A": float(len(set(da))),
                "n_obs_B": float(len(pb)),
                "n_distinct_days_B": float(len(set(db))),
                "n_matched_states": float(len(m["matches"])),
                "n_post_matched_states": float(len(m["post_matches"])),
                "baseline_available_A": 1.0 if any(d <= 0.0 for d in da) else 0.0,
                "baseline_available_B": 1.0 if any(d <= 0.0 for d in db) else 0.0,
                "earliest_day_A": float(min(da)) if da else float("nan"),
                "earliest_day_B": float(min(db)) if db else float("nan"),
                "latest_day_A": float(max(da)) if da else float("nan"),
                "latest_day_B": float(max(db)) if db else float("nan"),
                "history_length_A": float(max(da) - min(da)) if da else float("nan"),
                "history_length_B": float(max(db) - min(db)) if db else float("nan"),
            }
        )
    return pd.DataFrame(rows, index=range(len(dev_ids)))


def fold_assignment(dev_ids: Sequence[str], *, seed: int, k: int) -> np.ndarray:
    return np.asarray(
        [int(sha256_text(f"{seed}:fold:{pid}")[:8], 16) % int(k) for pid in dev_ids],
        dtype=int,
    )


def crossfit_ridge_r2(
    X: pd.DataFrame,
    y: np.ndarray,
    ids: Sequence[str],
    *,
    seed: int,
    k: int,
    alpha: float,
) -> dict[str, Any]:
    mask = np.isfinite(y)
    n = int(mask.sum())
    if n < 30:
        return {"n": n, "r2_crossfit": None, "residual_variance_fraction": None, "reason": "n<30"}
    Xv = X.loc[mask].to_numpy(dtype=float, copy=True)
    yv = y[mask].astype(float, copy=True)
    ids_v = [str(p) for p, m in zip(ids, mask) if m]
    folds = fold_assignment(ids_v, seed=seed, k=k)
    preds = np.full(n, np.nan, dtype=float)
    for f in range(k):
        te = folds == f
        tr = ~te
        if not np.any(te) or not np.any(tr):
            continue
        Xtr = Xv[tr].copy()
        Xte = Xv[te].copy()
        med = np.zeros(Xtr.shape[1], dtype=float)
        not_all_nan = np.any(np.isfinite(Xtr), axis=0)
        if np.any(not_all_nan):
            med[not_all_nan] = np.nanmedian(Xtr[:, not_all_nan], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        for j in range(Xtr.shape[1]):
            bad_tr = ~np.isfinite(Xtr[:, j])
            bad_te = ~np.isfinite(Xte[:, j])
            Xtr[bad_tr, j] = med[j]
            Xte[bad_te, j] = med[j]
        mu = np.mean(Xtr, axis=0)
        sd = np.std(Xtr, axis=0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        Xtr_s = (Xtr - mu) / sd
        Xte_s = (Xte - mu) / sd
        ytr = yv[tr]
        ymean = float(np.mean(ytr))
        Xc = Xtr_s - np.mean(Xtr_s, axis=0, keepdims=True)
        yc = ytr - ymean
        p = Xc.shape[1]
        A = Xc.T @ Xc + float(alpha) * np.eye(p)
        b = Xc.T @ yc
        try:
            w = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            w = np.linalg.pinv(A) @ b
        preds[te] = Xte_s @ w + ymean
    if not np.all(np.isfinite(preds)):
        return {"n": n, "r2_crossfit": None, "residual_variance_fraction": None, "reason": "nonfinite_pred"}
    sse = float(np.sum((yv - preds) ** 2))
    sst = float(np.sum((yv - np.mean(yv)) ** 2))
    if sst <= 0.0:
        return {"n": n, "r2_crossfit": None, "residual_variance_fraction": None, "reason": "zero_variance"}
    r2 = float(1.0 - sse / sst)
    return {
        "n": n,
        "r2_crossfit": r2,
        "residual_variance_fraction": float(1.0 - r2),
        "n_features": int(Xv.shape[1]),
        "fold_count": int(k),
    }


def max_correlations_to_features(
    feature_frame: pd.DataFrame,
    y: np.ndarray,
    *,
    min_n: int,
) -> dict[str, Any]:
    mask = np.isfinite(y)
    n = int(mask.sum())
    best_p = {"feature": None, "abs_pearson": None, "signed_pearson": None}
    best_s = {"feature": None, "abs_spearman": None, "signed_spearman": None}
    if n < min_n:
        return {
            "n": n,
            "max_abs_pearson": None,
            "max_abs_pearson_feature": None,
            "max_abs_spearman": None,
            "max_abs_spearman_feature": None,
            "min_n_required": int(min_n),
        }
    yv = y[mask]
    for col in feature_frame.columns:
        x = feature_frame[col].to_numpy(dtype=float)[mask]
        good = np.isfinite(x) & np.isfinite(yv)
        if int(good.sum()) < min_n:
            continue
        xg, yg = x[good], yv[good]
        if np.std(xg) <= 1e-15 or np.std(yg) <= 1e-15:
            rp = rs = 0.0
        else:
            rp = float(np.corrcoef(xg, yg)[0, 1])
            rs = float(scipy_stats.spearmanr(xg, yg).statistic)
            if not np.isfinite(rp):
                rp = 0.0
            if not np.isfinite(rs):
                rs = 0.0
        if best_p["abs_pearson"] is None or abs(rp) > best_p["abs_pearson"]:
            best_p = {"feature": col, "abs_pearson": abs(rp), "signed_pearson": rp}
        if best_s["abs_spearman"] is None or abs(rs) > best_s["abs_spearman"]:
            best_s = {"feature": col, "abs_spearman": abs(rs), "signed_spearman": rs}
    return {
        "n": n,
        "max_abs_pearson": best_p["abs_pearson"],
        "max_abs_pearson_feature": best_p["feature"],
        "max_abs_spearman": best_s["abs_spearman"],
        "max_abs_spearman_feature": best_s["feature"],
        "min_n_required": int(min_n),
    }


def rank_augmented(
    X: pd.DataFrame,
    y: np.ndarray,
) -> dict[str, Any]:
    mask = np.isfinite(y)
    if int(mask.sum()) < 30:
        return {"n": int(mask.sum()), "rank_X": None, "rank_X_plus_y": None, "rank_increment": None}
    Xv = X.loc[mask].to_numpy(dtype=float, copy=True)
    med = np.zeros(Xv.shape[1], dtype=float)
    not_all_nan = np.any(np.isfinite(Xv), axis=0)
    if np.any(not_all_nan):
        med[not_all_nan] = np.nanmedian(Xv[:, not_all_nan], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(~np.isfinite(Xv))
    Xv[inds] = np.take(med, inds[1])
    n = Xv.shape[0]
    rank_x = int(np.linalg.matrix_rank(Xv, tol=1e-8))
    aug = np.column_stack([Xv, y[mask].astype(float)])
    rank_aug = int(np.linalg.matrix_rank(aug, tol=1e-8))
    return {
        "n": int(n),
        "rank_X": rank_x,
        "rank_X_plus_y": rank_aug,
        "rank_increment": int(rank_aug - rank_x),
    }


# ---------------------------------------------------------------------------
# Matched marginal-summary neighborhood audit
# ---------------------------------------------------------------------------


def pair_summary_six_columns(
    k06_summary: Mapping[str, np.ndarray] | pd.DataFrame,
    a_key: str,
    b_key: str,
) -> list[str]:
    prefix_map = {
        "ecog": "ecog_",
        "weight": "vs_weight_",
        "heart_rate": "vs_hrtrate_",
        "systolic_bp": "vs_sysbp_",
        "diastolic_bp": "vs_diabp_",
        "pulse_pressure": "vs_pulse_pressure_",
        "qtcf": "ecg_qtcftime_",
        "qs1_global_health": "qs1_global_health_",
        "qs1_function": "qs1_function_",
        "qs1_symptom_burden": "qs1_symptom_burden_",
        "qs2_symptoms": "qs2_symptoms_",
        "qs2_function": "qs2_function_",
    }
    cols = []
    for key in (a_key, b_key):
        p = prefix_map[key]
        cols.extend([f"{p}baseline", f"{p}latest", f"{p}change"])
    return cols


def matched_summary_audit(
    *,
    summary_six: pd.DataFrame,
    concept_values: Mapping[str, np.ndarray],
    dev_ids: Sequence[str],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    radius = float(config["redundancy_audit"]["matched_neighborhood_radius_standardized"])
    mat_threshold_std = float(config["redundancy_audit"]["material_difference_threshold_std"])
    arr = summary_six.to_numpy(dtype=float, copy=True)
    complete = np.all(np.isfinite(arr), axis=1)
    # Exact-summary groups (rounded to 6 decimals).
    rounded = np.round(arr, 6)
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i in range(arr.shape[0]):
        if not complete[i]:
            continue
        key = tuple(None if not np.isfinite(v) else float(v) for v in rounded[i])
        groups.setdefault(key, []).append(i)
    multi_groups = [g for g in groups.values() if len(g) >= 2]
    exact_info = {
        "complete_summary_patients": int(complete.sum()),
        "exact_groups_total": int(len(groups)),
        "exact_multi_patient_groups": int(len(multi_groups)),
        "exact_patients_in_multi_groups": int(sum(len(g) for g in multi_groups)),
        "per_concept": {},
    }
    # Nearest-neighbor approximate matches in standardized 6-D summary space.
    if int(complete.sum()) >= 2:
        Xc = arr[complete]
        mu = np.mean(Xc, axis=0)
        sd = np.std(Xc, axis=0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        Z = (Xc - mu) / sd
        D = np.sqrt(np.maximum(0.0, np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)))
        np.fill_diagonal(D, np.inf)
        complete_idx = np.where(complete)[0]
        pairs_set: set[tuple[int, int, float]] = set()
        for pos, global_i in enumerate(complete_idx):
            jpos = int(np.argmin(D[pos]))
            dist = float(D[pos, jpos])
            if dist <= radius and np.isfinite(dist):
                gi, gj = sorted((int(global_i), int(complete_idx[jpos])))
                pairs_set.add((gi, gj, dist))
        approx_pairs = sorted(pairs_set)
    else:
        approx_pairs = []
    approx_info = {
        "radius_standardized": radius,
        "matched_neighbor_pair_count": int(len(approx_pairs)),
        "matched_neighbor_patient_count": int(len({i for i, j, _ in approx_pairs} | {j for i, j, _ in approx_pairs})),
        "median_summary_distance": float(np.median([d for _, _, d in approx_pairs])) if approx_pairs else None,
        "per_concept": {},
    }
    rng = np.random.default_rng(int(config["temporal_destruction"]["seed"]))
    for cid, values in concept_values.items():
        y = np.asarray(values, dtype=float)
        # Exact multi-patient groups restricted to pairs with concept nonmissing.
        ex_groups = []
        for g in multi_groups:
            idx = [i for i in g if np.isfinite(y[i])]
            if len(idx) >= 2:
                ex_groups.append(idx)
        ex_disc = None
        ex_material_frac = None
        ex_pair_count = int(sum(len(g) * (len(g) - 1) // 2 for g in ex_groups))
        if ex_groups and np.isfinite(y).sum() >= 2:
            y_fin = y[np.isfinite(y)]
            is_binary = bool(np.all(np.isin(np.unique(y_fin), [0.0, 1.0])))
            ystd = float(np.std(y_fin, ddof=1)) if y_fin.size > 1 else 0.0
            mat_cut = mat_threshold_std * ystd
            disc_any = 0
            mat_groups = 0
            if is_binary:
                for g in ex_groups:
                    vals = set(float(y[i]) for i in g)
                    if len(vals) > 1:
                        disc_any += 1
                ex_disc = float(disc_any / len(ex_groups))
                ex_material_frac = ex_disc
            else:
                ranges = [float(np.max(y[g]) - np.min(y[g])) for g in ex_groups]
                ex_material_frac = float(np.mean([r > mat_cut for r in ranges]))
                ex_disc = float(np.mean(ranges))
        exact_info["per_concept"][cid] = {
            "multi_groups_with_concept": int(len(ex_groups)),
            "pair_count": ex_pair_count,
            "discordance_or_mean_range": ex_disc,
            "material_difference_fraction": ex_material_frac,
        }
        # Approx matched pairs where both concept values finite.
        valid_pairs = [(i, j, d) for i, j, d in approx_pairs if np.isfinite(y[i]) and np.isfinite(y[j])]
        y_fin = y[np.isfinite(y)]
        ap_info: dict[str, Any] = {
            "pair_count": int(len(valid_pairs)),
            "median_summary_distance": float(np.median([d for _, _, d in valid_pairs])) if valid_pairs else None,
        }
        if valid_pairs and y_fin.size >= 2:
            is_binary = bool(np.all(np.isin(np.unique(y_fin), [0.0, 1.0])))
            ystd = float(np.std(y_fin, ddof=1)) if y_fin.size > 1 else 0.0
            mat_cut = mat_threshold_std * ystd
            if is_binary:
                discord = float(np.mean([abs(y[i] - y[j]) > 0.5 for i, j, _ in valid_pairs]))
                ap_info["binary_discordance_fraction"] = discord
                ap_info["material_difference_fraction"] = discord
                ap_info["mean_abs_difference"] = float(np.mean([abs(y[i] - y[j]) for i, j, _ in valid_pairs]))
                # Random pair reference.
                finite_idx = np.where(np.isfinite(y))[0]
                if finite_idx.size >= 2:
                    n_ref = min(5000, finite_idx.size * (finite_idx.size - 1) // 2)
                    ri = rng.integers(0, finite_idx.size, size=(n_ref, 2))
                    good = ri[:, 0] != ri[:, 1]
                    ri = ri[good]
                    ref_disc = (
                        float(np.mean([abs(y[finite_idx[a]] - y[finite_idx[b]]) > 0.5 for a, b in ri]))
                        if len(ri)
                        else None
                    )
                    ap_info["random_pair_reference_discordance_fraction"] = ref_disc
            else:
                diffs = np.asarray([abs(y[i] - y[j]) for i, j, _ in valid_pairs], dtype=float)
                ap_info["mean_abs_difference"] = float(np.mean(diffs))
                ap_info["median_abs_difference"] = float(np.median(diffs))
                ap_info["fraction_abs_difference_gt_threshold"] = float(np.mean(diffs > mat_cut))
                ap_info["material_difference_fraction"] = float(np.mean(diffs > mat_cut))
                finite_idx = np.where(np.isfinite(y))[0]
                if finite_idx.size >= 2:
                    n_ref = min(5000, finite_idx.size * (finite_idx.size - 1) // 2)
                    ri = rng.integers(0, finite_idx.size, size=(n_ref, 2))
                    good = ri[:, 0] != ri[:, 1]
                    ri = ri[good]
                    ref_diffs = np.asarray(
                        [abs(y[finite_idx[a]] - y[finite_idx[b]]) for a, b in ri], dtype=float
                    )
                    ap_info["random_pair_reference_mean_abs_difference"] = float(np.mean(ref_diffs)) if ref_diffs.size else None
                    ap_info["matched_to_reference_mean_abs_diff_ratio"] = (
                        float(np.mean(diffs) / np.mean(ref_diffs)) if ref_diffs.size and np.mean(ref_diffs) > 0 else None
                    )
        approx_info["per_concept"][cid] = ap_info
    return {"exact_summary": exact_info, "approximate_matched_neighborhood": approx_info}


# ---------------------------------------------------------------------------
# Temporal destruction
# ---------------------------------------------------------------------------


def generate_deterministic_permutations(
    n: int,
    *,
    seed: int,
    max_perms: int,
) -> list[tuple[int, ...]]:
    """Generate deterministic unique non-identity permutations of indices 0..n-1."""
    if n <= 1:
        return []
    if n <= 4:
        perms = [p for p in itertools.permutations(range(n)) if p != tuple(range(n))]
        return perms[: int(max_perms)]
    rng = np.random.default_rng(int(seed) % (2**64 - 1))
    base = tuple(range(n))
    out: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    # For small n we can enumerate exact set to avoid long rejection loops.
    if n == 5:
        all_perms = [p for p in itertools.permutations(range(n)) if p != base]
        rng.shuffle(all_perms)
        return all_perms[: int(max_perms)]
    while len(out) < int(max_perms):
        p = tuple(int(x) for x in rng.permutation(n))
        if p == base or p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def generate_single_permutations(
    n: int,
    *,
    seed: int,
    max_perms: int,
) -> list[tuple[int, ...]]:
    if n <= 1:
        return []
    rng = np.random.default_rng(int(seed) % (2**64 - 1))
    base = tuple(range(n))
    out: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    if n <= 4:
        all_perms = [p for p in itertools.permutations(range(n)) if p != base]
        rng.shuffle(all_perms)
        return all_perms[: int(max_perms)]
    while len(out) < int(max_perms):
        p = tuple(int(x) for x in rng.permutation(n))
        if p == base or p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def permute_modality_values_for_patient(
    pts: Sequence[tuple[float, float]],
    *,
    mode: str,
    perm: tuple[int, ...],
    followup_days: Sequence[float],
    followup_vals: Sequence[float],
) -> dict[float, float]:
    """Return day->value map after applying a permutation to follow-up values."""
    mapping = {float(d): float(v) for d, v in pts if float(d) <= 0.0}
    for idx, day in enumerate(followup_days):
        mapping[float(day)] = float(followup_vals[perm[idx]])
    return mapping


def _concept_values_for_patient_from_matches(
    matches: Sequence[tuple[Any, ...]],
    a_vals_override: Mapping[float, float] | None,
    b_vals_override: Mapping[float, float] | None,
    *,
    sign_a: float,
    sign_b: float,
    eps_a: float,
    eps_b: float,
    scale_a: float,
    scale_b: float,
    use_deadband: bool,
    min_rate_sep: float,
) -> dict[str, float]:
    if not matches:
        return {f"J{i:02d}": float("nan") for i in range(1, 13)}
    new_matches = []
    for m in matches:
        period, ad, av, bd, bv = m
        nav = a_vals_override.get(float(ad), float(av)) if a_vals_override is not None else float(av)
        nbv = b_vals_override.get(float(bd), float(bv)) if b_vals_override is not None else float(bv)
        new_matches.append((period, ad, nav, bd, nbv))
    return compute_pair_concepts(
        new_matches,
        sign_a=sign_a,
        sign_b=sign_b,
        eps_a=eps_a,
        eps_b=eps_b,
        scale_a=scale_a,
        scale_b=scale_b,
        use_deadband_direction=use_deadband,
        min_rate_separation_days=min_rate_sep,
    )


# ---------------------------------------------------------------------------
# Temporal destruction (vectorized over permutations per patient)
# ---------------------------------------------------------------------------


def _vector_concept_values(
    *,
    mid_days: np.ndarray,
    a_day: np.ndarray,
    b_day: np.ndarray,
    a_values: np.ndarray,
    b_values: np.ndarray,
    sign_a: float,
    sign_b: float,
    eps_a: float,
    eps_b: float,
    scale_a: float,
    scale_b: float,
    min_rate_sep: float,
) -> dict[str, np.ndarray]:
    """Vectorized J01-J12 for a batch of value trajectories sharing state times."""
    n_perm = a_values.shape[0]
    n_states = len(mid_days)
    out = {f"J{i:02d}": np.full(n_perm, np.nan, dtype=float) for i in range(1, 13)}
    if n_states < 2 or n_perm == 0:
        return out
    dt = np.diff(mid_days)
    keep = dt > 0.0
    if not bool(np.any(keep)):
        return out
    dt_valid = dt[keep]
    tmid = ((mid_days[:-1] + mid_days[1:]) / 2.0)[keep]
    da = np.diff(a_values, axis=1)[:, keep]
    db = np.diff(b_values, axis=1)[:, keep]
    int_count = da.shape[1]
    da_ori = sign_a * da if sign_a != 0 else np.full_like(da, np.nan)
    db_ori = sign_b * db if sign_b != 0 else np.full_like(db, np.nan)
    # J09 signed concordance
    mask_both = (np.abs(da) > 0.0) & (np.abs(db) > 0.0)
    cnt_both = np.sum(mask_both, axis=1)
    same = (da * db > 0.0) & mask_both
    cnt_same = np.sum(same, axis=1)
    j09 = np.where(cnt_both > 0, cnt_same / np.maximum(cnt_both, 1), np.nan)
    out["J09"] = j09
    # J10 standardized magnitude
    mag = np.sqrt((da / scale_a) ** 2 + (db / scale_b) ** 2)
    out["J10"] = np.mean(mag, axis=1)
    # J08 largest-change timing separation
    if int_count >= 2:
        abs_a = np.abs(da)
        abs_b = np.abs(db)
        max_a = np.max(abs_a, axis=1)
        max_b = np.max(abs_b, axis=1)
        ia = np.argmax(abs_a, axis=1)
        ib = np.argmax(abs_b, axis=1)
        j08 = np.abs(tmid[ia] - tmid[ib])
        j08 = np.where((max_a > 0.0) & (max_b > 0.0), j08, np.nan)
        out["J08"] = j08
    directional = bool(sign_a != 0 and sign_b != 0)
    if directional:
        sa = np.sign(da_ori)
        sb = np.sign(db_ori)
        joint_worse = (sa > 0) & (sb > 0)
        joint_improve = (sa < 0) & (sb < 0)
        opposing = ((sa > 0) & (sb < 0)) | ((sa < 0) & (sb > 0))
        out["J01"] = np.any(joint_worse, axis=1).astype(float)
        out["J02"] = np.any(joint_improve, axis=1).astype(float)
        out["J03"] = np.any(opposing, axis=1).astype(float)
        one_deteriorate = ((sa > 0) & (np.abs(db_ori) <= eps_b)) | (
            (sb > 0) & (np.abs(da_ori) <= eps_a)
        )
        out["J11"] = np.any(one_deteriorate, axis=1).astype(float)
        if int_count >= 2:
            out["J04"] = np.any(joint_worse[:, :-1] & joint_worse[:, 1:], axis=1).astype(float)
            out["J05"] = np.any(joint_worse[:, :-1] & joint_improve[:, 1:], axis=1).astype(float)
            stable = (np.abs(da_ori) <= eps_a) & (np.abs(db_ori) <= eps_b)
            out["J06"] = np.any(stable[:, :-1] & joint_worse[:, 1:], axis=1).astype(float)
            out["J12"] = np.any(
                (sa[:, :-1] == sb[:, :-1])
                & (sa[:, :-1] != 0)
                & (sa[:, 1:] == -sa[:, :-1])
                & (sb[:, 1:] == -sb[:, :-1]),
                axis=1,
            ).astype(float)
        # J07 early vs late joint rate.
        if n_states >= 3:
            t0, tlast = float(mid_days[0]), float(mid_days[-1])
            mid_t = (t0 + tlast) / 2.0
            interior_idx = list(range(1, n_states - 1))
            split = min(interior_idx, key=lambda i: (abs(float(mid_days[i]) - mid_t), i))
            early_dt = float(mid_days[split] - mid_days[0])
            late_dt = float(mid_days[-1] - mid_days[split])
            if early_dt >= min_rate_sep and late_dt >= min_rate_sep:
                v0a, vsa, vla = a_values[:, 0], a_values[:, split], a_values[:, -1]
                v0b, vsb, vlb = b_values[:, 0], b_values[:, split], b_values[:, -1]
                if directional:
                    early_rate = 0.5 * (
                        sign_a * (vsa - v0a) / scale_a + sign_b * (vsb - v0b) / scale_b
                    ) / early_dt
                    late_rate = 0.5 * (
                        sign_a * (vla - vsa) / scale_a + sign_b * (vlb - vsb) / scale_b
                    ) / late_dt
                else:
                    early_rate = 0.5 * (
                        np.abs(vsa - v0a) / scale_a + np.abs(vsb - v0b) / scale_b
                    ) / early_dt
                    late_rate = 0.5 * (
                        np.abs(vla - vsa) / scale_a + np.abs(vlb - vsb) / scale_b
                    ) / late_dt
                out["J07"] = late_rate - early_rate
    else:
        # J07 signed-only: absolute instability rate difference.
        if n_states >= 3:
            t0, tlast = float(mid_days[0]), float(mid_days[-1])
            mid_t = (t0 + tlast) / 2.0
            interior_idx = list(range(1, n_states - 1))
            split = min(interior_idx, key=lambda i: (abs(float(mid_days[i]) - mid_t), i))
            early_dt = float(mid_days[split] - mid_days[0])
            late_dt = float(mid_days[-1] - mid_days[split])
            if early_dt >= min_rate_sep and late_dt >= min_rate_sep:
                v0a, vsa, vla = a_values[:, 0], a_values[:, split], a_values[:, -1]
                v0b, vsb, vlb = b_values[:, 0], b_values[:, split], b_values[:, -1]
                early_rate = 0.5 * (
                    np.abs(vsa - v0a) / scale_a + np.abs(vsb - v0b) / scale_b
                ) / early_dt
                late_rate = 0.5 * (
                    np.abs(vla - vsa) / scale_a + np.abs(vlb - vsb) / scale_b
                ) / late_dt
                out["J07"] = late_rate - early_rate
    return out


def _perm_matrix_for_followup(
    n_followup: int,
    *,
    mode: str,
    seed: int,
    max_perms: int,
    interior_min_n: int,
) -> np.ndarray:
    """Return permutation index matrix (P, n_followup), excluding identity."""
    if n_followup < 2:
        return np.zeros((0, n_followup), dtype=int)
    if mode == "full":
        perms = generate_single_permutations(n_followup, seed=seed, max_perms=max_perms)
        if not perms:
            return np.zeros((0, n_followup), dtype=int)
        return np.asarray(perms, dtype=int)
    if mode == "interior":
        if n_followup < interior_min_n:
            return np.zeros((0, n_followup), dtype=int)
        interior_count = n_followup - 2
        if interior_count < 2:
            return np.zeros((0, n_followup), dtype=int)
        iperms = generate_single_permutations(interior_count, seed=seed, max_perms=max_perms)
        if not iperms:
            return np.zeros((0, n_followup), dtype=int)
        mat = np.zeros((len(iperms), n_followup), dtype=int)
        mat[:, 0] = 0
        mat[:, -1] = n_followup - 1
        for j, perm in enumerate(iperms):
            for k, src in enumerate(perm):
                mat[j, 1 + k] = 1 + int(src)
        return mat
    raise ValueError(f"Unknown destruction mode: {mode}")


def compute_marginal_summary_sensitivity(
    *,
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    dev_ids: Sequence[str],
    modality_ids: Sequence[str],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    max_perms = int(config["temporal_destruction"]["max_permutations_per_patient"])
    seed = int(config["temporal_destruction"]["seed"])
    out: dict[str, Any] = {}
    for mid in modality_ids:
        fmap: dict[str, tuple[list[float], list[float]]] = {}
        for pid in dev_ids:
            pts = points[mid].get(pid, [])
            fu = [(float(d), float(v)) for d, v in pts if float(d) > 0.0]
            if fu:
                fm = {float(d): float(v) for d, v in fu}
                days = sorted(fm.keys())
                fmap[pid] = (days, [fm[d] for d in days])
        eligible = 0
        changed_latest = changed_change = changed_slope = 0
        changed_median = changed_min = changed_max = 0
        abs_latest: list[float] = []
        abs_change: list[float] = []
        abs_slope: list[float] = []
        interior_changed_latest = interior_changed_change = interior_changed_slope = 0
        interior_eligible = 0
        for pid in dev_ids:
            if pid not in fmap:
                continue
            days, vals = fmap[pid]
            if len(days) < 2:
                continue
            eligible += 1
            pts = points[mid][pid]
            tr0 = _trajectory_summary(pid, pts)
            st0 = _summary_stats(pts)
            pseed = int(sha256_text(f"{seed}:marginal:{mid}:{pid}")[:16], 16)
            perms = generate_single_permutations(len(days), seed=pseed, max_perms=max_perms)
            any_latest = any_change = any_slope = any_med = any_min = any_max = False
            lmax = cmax = smax = 0.0
            for perm in perms:
                new_fu = {days[i]: vals[perm[i]] for i in range(len(days))}
                new_pts = sorted(
                    [(d, v) for d, v in pts if d <= 0.0] + [(d, new_fu[d]) for d in days],
                    key=lambda x: x[0],
                )
                new_tr = _trajectory_summary(pid, new_pts)
                new_st = _summary_stats(new_pts)
                for key, orig in (("latest", tr0["latest"]), ("change", tr0["change"]), ("slope", st0["slope"])):
                    new_v = (
                        new_tr["latest"] if key == "latest" else new_tr["change"] if key == "change" else new_st["slope"]
                    )
                    if np.isfinite(new_v) != np.isfinite(orig) or (
                        np.isfinite(new_v) and np.isfinite(orig) and abs(new_v - orig) > 1e-12
                    ):
                        if key == "latest":
                            any_latest = True
                            if np.isfinite(new_v) and np.isfinite(orig):
                                lmax = max(lmax, abs(new_v - orig))
                        elif key == "change":
                            any_change = True
                            if np.isfinite(new_v) and np.isfinite(orig):
                                cmax = max(cmax, abs(new_v - orig))
                        else:
                            any_slope = True
                            if np.isfinite(new_v) and np.isfinite(orig):
                                smax = max(smax, abs(new_v - orig))
                any_med |= bool(not np.isclose(new_st["median"], st0["median"], equal_nan=True))
                any_min |= bool(not np.isclose(new_st["min"], st0["min"], equal_nan=True))
                any_max |= bool(not np.isclose(new_st["max"], st0["max"], equal_nan=True))
            changed_latest += int(any_latest)
            changed_change += int(any_change)
            changed_slope += int(any_slope)
            changed_median += int(any_med)
            changed_min += int(any_min)
            changed_max += int(any_max)
            if any_latest:
                abs_latest.append(lmax)
            if any_change:
                abs_change.append(cmax)
            if any_slope:
                abs_slope.append(smax)
            # Interior-only (preserve first and last follow-up values).
            if len(days) >= int(config["temporal_destruction"]["interior_only_min_followup_observations"]):
                interior_eligible += 1
                interior_count = len(days) - 2
                if interior_count >= 2:
                    iperms = generate_single_permutations(
                        interior_count,
                        seed=int(sha256_text(f"{seed}:marginal_interior:{mid}:{pid}")[:16], 16),
                        max_perms=max_perms,
                    )
                    i_l = i_c = i_s = False
                    for perm in iperms:
                        new_vals = list(vals)
                        for j, src in enumerate(perm):
                            new_vals[1 + j] = vals[1 + int(src)]
                        new_fu = {days[i]: new_vals[i] for i in range(len(days))}
                        new_pts = sorted(
                            [(d, v) for d, v in pts if d <= 0.0] + [(d, new_fu[d]) for d in days],
                            key=lambda x: x[0],
                        )
                        new_tr = _trajectory_summary(pid, new_pts)
                        new_st = _summary_stats(new_pts)
                        for key, orig in (("latest", tr0["latest"]), ("change", tr0["change"]), ("slope", st0["slope"])):
                            new_v = (
                                new_tr["latest"] if key == "latest" else new_tr["change"] if key == "change" else new_st["slope"]
                            )
                            if np.isfinite(new_v) != np.isfinite(orig) or (
                                np.isfinite(new_v) and np.isfinite(orig) and abs(new_v - orig) > 1e-12
                            ):
                                if key == "latest":
                                    i_l = True
                                elif key == "change":
                                    i_c = True
                                else:
                                    i_s = True
                    interior_changed_latest += int(i_l)
                    interior_changed_change += int(i_c)
                    interior_changed_slope += int(i_s)
        out[mid] = {
            "eligible_patients_ge2_followup_days": int(eligible),
            "baseline_changed_fraction": 0.0,
            "min_changed_fraction": float(changed_min / eligible) if eligible else None,
            "max_changed_fraction": float(changed_max / eligible) if eligible else None,
            "median_changed_fraction": float(changed_median / eligible) if eligible else None,
            "latest_changed_fraction": float(changed_latest / eligible) if eligible else None,
            "change_changed_fraction": float(changed_change / eligible) if eligible else None,
            "slope_changed_fraction": float(changed_slope / eligible) if eligible else None,
            "mean_abs_latest_change_when_changed": float(np.mean(abs_latest)) if abs_latest else None,
            "mean_abs_change_when_changed": float(np.mean(abs_change)) if abs_change else None,
            "mean_abs_slope_change_when_changed": float(np.mean(abs_slope)) if abs_slope else None,
            "interior_only_eligible_ge4": int(interior_eligible),
            "interior_only_latest_changed_fraction": float(interior_changed_latest / interior_eligible) if interior_eligible else None,
            "interior_only_change_changed_fraction": float(interior_changed_change / interior_eligible) if interior_eligible else None,
            "interior_only_slope_changed_fraction": float(interior_changed_slope / interior_eligible) if interior_eligible else None,
            "min_max_median_invariant": bool(changed_min == 0 and changed_max == 0 and changed_median == 0),
        }
    return out


def run_joint_temporal_destruction(
    *,
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    matches_by_pid: Mapping[str, Mapping[str, Any]],
    concept_clean: Mapping[str, Mapping[str, np.ndarray]],
    dev_ids: Sequence[str],
    pair_specs: Sequence[Mapping[str, Any]],
    modality_meta: Mapping[str, Mapping[str, Any]],
    scales: Mapping[str, float],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    max_perms = int(config["temporal_destruction"]["max_permutations_per_patient"])
    seed = int(config["temporal_destruction"]["seed"])
    min_rate_sep = float(config["temporal_rules"]["minimum_rate_segment_separation_days"])
    interior_min_n = int(config["temporal_destruction"]["interior_only_min_followup_observations"])
    result: dict[str, Any] = {
        "max_permutations": max_perms,
        "seed": seed,
        "modes": ["full_followup", "interior_only_preserve_first_last"],
        "pairs": {},
    }
    fu_info: dict[str, dict[str, tuple[list[float], list[float]]]] = {}
    for mid in modality_meta:
        fmap: dict[str, tuple[list[float], list[float]]] = {}
        for pid in dev_ids:
            pts = points[mid].get(pid, [])
            fu = [(float(d), float(v)) for d, v in pts if float(d) > 0.0]
            if fu:
                fm = {float(d): float(v) for d, v in fu}
                days = sorted(fm.keys())
                fmap[pid] = (days, [fm[d] for d in days])
        fu_info[mid] = fmap
    for ps in pair_specs:
        pair_id = str(ps["id"])
        a_mid, b_mid = str(ps["a"]), str(ps["b"])
        meta_a, meta_b = modality_meta[a_mid], modality_meta[b_mid]
        sign_a, sign_b = float(meta_a["orientation_sign"]), float(meta_b["orientation_sign"])
        eps_a, eps_b = float(meta_a["deadband"]), float(meta_b["deadband"])
        scale_a, scale_b = scales[a_mid], scales[b_mid]
        clean_vals = concept_clean[pair_id]
        concept_ids = sorted(clean_vals.keys())
        binary_flags = {}
        orig_std = {}
        for cid in concept_ids:
            arr = finite_list(clean_vals[cid])
            binary_flags[cid] = bool(arr.size and np.all(np.isin(np.unique(arr), [0.0, 1.0])))
            orig_std[cid] = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        orig_by_cid_pid = {
            cid: {pid: float(clean_vals[cid][i]) for i, pid in enumerate(dev_ids)}
            for cid in concept_ids
        }
        pair_out: dict[str, Any] = {
            "modality_permuted_counts": {},
            "modes": {},
        }
        counts_meta: dict[str, dict[str, int]] = {}
        for side, mid in (("A", a_mid), ("B", b_mid)):
            fmap = fu_info[mid]
            counts_meta[side] = {
                "eligible_ge2_followup": int(sum(1 for pid in dev_ids if len(fmap.get(pid, ([], []))[0]) >= 2)),
                "nontrivial_possible": int(sum(1 for pid in dev_ids if len(fmap.get(pid, ([], []))[0]) >= 2)),
                "eligible_ge3_followup": int(sum(1 for pid in dev_ids if len(fmap.get(pid, ([], []))[0]) >= 3)),
                "interior_only_nontrivial_possible_ge4": int(
                    sum(1 for pid in dev_ids if len(fmap.get(pid, ([], []))[0]) >= interior_min_n)
                ),
            }
        pair_out["modality_permuted_counts"] = counts_meta
        for mode in ("full", "interior"):
            # patient_results[side][cid][pid] = dict
            patient_results: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
                "A": {cid: {} for cid in concept_ids},
                "B": {cid: {} for cid in concept_ids},
            }
            for side, mid in (("A", a_mid), ("B", b_mid)):
                fmap = fu_info[mid]
                for pid in dev_ids:
                    matches = matches_by_pid[pair_id][pid]["matches"]
                    if len(matches) < 2:
                        continue
                    if pid not in fmap:
                        continue
                    fu_days, fu_vals = fmap[pid]
                    pseed = int(
                        sha256_text(f"{seed}:{pair_id}:{side}:{mode}:{pid}")[:16], 16
                    )
                    perm_mat = _perm_matrix_for_followup(
                        len(fu_days),
                        mode=mode,
                        seed=pseed,
                        max_perms=max_perms,
                        interior_min_n=interior_min_n,
                    )
                    if perm_mat.shape[0] == 0:
                        continue
                    # Sort matches by midpoint exactly as scalar concept function.
                    states = sorted(
                        matches,
                        key=lambda m: ((float(m[1]) + float(m[3])) / 2.0, float(m[1]), float(m[3])),
                    )
                    mid_days = np.asarray([(float(m[1]) + float(m[3])) / 2.0 for m in states], dtype=float)
                    a_days = np.asarray([float(m[1]) for m in states], dtype=float)
                    b_days = np.asarray([float(m[3]) for m in states], dtype=float)
                    a_orig = np.asarray([float(m[2]) for m in states], dtype=float)
                    b_orig = np.asarray([float(m[4]) for m in states], dtype=float)
                    n_perm = perm_mat.shape[0]
                    a_mat = np.tile(a_orig, (n_perm, 1))
                    b_mat = np.tile(b_orig, (n_perm, 1))
                    fu_day_to_col = {float(d): i for i, d in enumerate(fu_days)}
                    if side == "A":
                        for si, d in enumerate(a_days):
                            if d > 0.0 and d in fu_day_to_col:
                                col = fu_day_to_col[d]
                                a_mat[:, si] = np.asarray(fu_vals, dtype=float)[perm_mat[:, col]]
                    else:
                        for si, d in enumerate(b_days):
                            if d > 0.0 and d in fu_day_to_col:
                                col = fu_day_to_col[d]
                                b_mat[:, si] = np.asarray(fu_vals, dtype=float)[perm_mat[:, col]]
                    vres = _vector_concept_values(
                        mid_days=mid_days,
                        a_day=a_days,
                        b_day=b_days,
                        a_values=a_mat,
                        b_values=b_mat,
                        sign_a=sign_a,
                        sign_b=sign_b,
                        eps_a=eps_a,
                        eps_b=eps_b,
                        scale_a=scale_a,
                        scale_b=scale_b,
                        min_rate_sep=min_rate_sep,
                    )
                    for cid in concept_ids:
                        orig = orig_by_cid_pid[cid][pid]
                        if not np.isfinite(orig):
                            continue
                        vals_arr = vres[cid]
                        finite_mask = np.isfinite(vals_arr)
                        n_finite = int(np.sum(finite_mask))
                        n_total = int(vals_arr.shape[0])
                        if binary_flags[cid]:
                            changed = (~finite_mask) | (np.abs(vals_arr - orig) > 1e-12)
                            changed_count = int(np.sum(changed))
                            sum_abs = 0.0
                            n_abs = 0
                        else:
                            diffs = np.abs(vals_arr[finite_mask] - orig)
                            sum_abs = float(np.sum(diffs))
                            n_abs = int(diffs.size)
                            changed_count = 0
                        patient_results[side][cid][pid] = {
                            "orig": float(orig),
                            "n_total": n_total,
                            "n_finite": n_finite,
                            "changed_count": changed_count,
                            "sum_abs": sum_abs,
                            "n_abs": n_abs,
                            "sum_perm_valid": float(np.sum(vals_arr[finite_mask])) if n_finite else 0.0,
                        }
            # Aggregate modes and directions.
            mode_summary: dict[str, Any] = {}
            for direction in ("A", "B", "either"):
                dir_summary: dict[str, Any] = {}
                for cid in concept_ids:
                    combined: dict[str, dict[str, Any]] = {}
                    for pid in dev_ids:
                        pa = patient_results["A"][cid].get(pid)
                        pb = patient_results["B"][cid].get(pid)
                        if direction == "A":
                            if pa:
                                combined[pid] = pa
                        elif direction == "B":
                            if pb:
                                combined[pid] = pb
                        else:
                            parts = [x for x in (pa, pb) if x is not None]
                            if not parts:
                                continue
                            if len(parts) == 1:
                                combined[pid] = parts[0]
                            else:
                                # Pool permutation counts across directions.
                                combined[pid] = {
                                    "orig": pa["orig"],
                                    "n_total": pa["n_total"] + pb["n_total"],
                                    "n_finite": pa["n_finite"] + pb["n_finite"],
                                    "changed_count": pa["changed_count"] + pb["changed_count"],
                                    "sum_abs": pa["sum_abs"] + pb["sum_abs"],
                                    "n_abs": pa["n_abs"] + pb["n_abs"],
                                    "sum_perm_valid": pa["sum_perm_valid"] + pb["sum_perm_valid"],
                                }
                    if not combined:
                        dir_summary[cid] = {
                            "n_patients_evaluated": 0,
                            "n_binary_changed_patients": 0,
                            "mean_changed_fraction": None,
                            "median_changed_fraction": None,
                            "p75_changed_fraction": None,
                            "orig_mean": None,
                            "orig_std": None,
                            "perm_mean": None,
                            "mean_abs_change": None,
                            "median_abs_change": None,
                            "p75_abs_change": None,
                            "mean_abs_change_over_orig_std": None,
                            "temporal_destruction_sensitivity_score": None,
                        }
                        continue
                    origs = np.asarray([combined[p]["orig"] for p in combined], dtype=float)
                    perm_means = []
                    changed_fracs = []
                    abs_means = []
                    for p, rec in combined.items():
                        if rec["n_finite"] > 0:
                            perm_means.append(rec["sum_perm_valid"] / rec["n_finite"])
                        if rec["n_total"] > 0:
                            if binary_flags[cid]:
                                changed_fracs.append(rec["changed_count"] / rec["n_total"])
                            else:
                                if rec["n_abs"] > 0:
                                    abs_means.append(rec["sum_abs"] / rec["n_abs"])
                    orig_std_val = float(np.std(origs, ddof=1)) if origs.size > 1 else 0.0
                    if binary_flags[cid]:
                        mean_changed = float(np.mean(changed_fracs)) if changed_fracs else None
                        median_changed = float(np.median(changed_fracs)) if changed_fracs else None
                        p75_changed = float(np.quantile(changed_fracs, 0.75)) if changed_fracs else None
                        sensitivity = mean_changed
                        mean_abs = None
                        median_abs = None
                        p75_abs = None
                        ratio = None
                        n_changed_patients = int(
                            sum(1 for r in combined.values() if r["changed_count"] > 0)
                        )
                    else:
                        mean_changed = None
                        median_changed = None
                        p75_changed = None
                        mean_abs = float(np.mean(abs_means)) if abs_means else None
                        median_abs = float(np.median(abs_means)) if abs_means else None
                        p75_abs = float(np.quantile(abs_means, 0.75)) if abs_means else None
                        ratio = (
                            float(mean_abs / orig_std_val) if (mean_abs is not None and orig_std_val > 0) else None
                        )
                        sensitivity = float(min(1.0, ratio)) if ratio is not None else None
                        n_changed_patients = int(sum(1 for v in abs_means if v > 0.0))
                    dir_summary[cid] = {
                        "n_patients_evaluated": int(len(combined)),
                        "n_patients_with_change": int(n_changed_patients),
                        "mean_changed_fraction": mean_changed,
                        "median_changed_fraction": median_changed,
                        "p75_changed_fraction": p75_changed,
                        "orig_mean": float(np.mean(origs)) if origs.size else None,
                        "orig_std": orig_std_val,
                        "perm_mean": float(np.mean(perm_means)) if perm_means else None,
                        "mean_abs_change": mean_abs,
                        "median_abs_change": median_abs,
                        "p75_abs_change": p75_abs,
                        "mean_abs_change_over_orig_std": ratio,
                        "temporal_destruction_sensitivity_score": sensitivity,
                    }
                mode_summary[direction] = dir_summary
            pair_out["modes"][mode] = mode_summary
        result["pairs"][pair_id] = pair_out
    return result


# ---------------------------------------------------------------------------
# Schedule / tolerance sensitivity
# ---------------------------------------------------------------------------


def apply_accepted_schedule_to_raw_tables(
    raw_tables: Mapping[str, pd.DataFrame],
    scenario_id: str,
    catalog: Mapping[str, Mapping[str, Any]],
) -> dict[str, pd.DataFrame]:
    if scenario_id == "REMOVE_LATEST_FOLLOWUP":
        return {k: v.copy(deep=True) for k, v in raw_tables.items()}
    if scenario_id not in catalog:
        raise ValueError(f"Unknown accepted schedule scenario: {scenario_id}")
    spec = catalog[scenario_id]
    day_cols = {"ECOG": "ECOGDAY", "VS": "VSTESTDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
    out: dict[str, pd.DataFrame] = {}
    for table, frame in raw_tables.items():
        if table not in day_cols or table not in set(spec.get("tables", day_cols.keys())):
            out[table] = frame.copy(deep=True)
            continue
        selected, _meta = _select_patient_days(
            frame,
            day_col=day_cols[table],
            kind=str(spec["kind"]),
            spec=spec,
        )
        out[table] = selected.reset_index(drop=True).copy(deep=True)
    return out


def remove_latest_followup_from_points(
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    modality_ids: Sequence[str],
) -> dict[str, dict[str, list[tuple[float, float]]]]:
    out: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for mid in modality_ids:
        pby: dict[str, list[tuple[float, float]]] = {}
        for pid, pts in points[mid].items():
            ordered = sorted(pts, key=lambda x: x[0])
            if not ordered:
                continue
            if ordered[-1][0] > 0.0:
                pby[pid] = ordered[:-1]
            else:
                pby[pid] = ordered
        out[mid] = pby
    return out


def compute_concept_values_for_all_pairs(
    *,
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    dev_ids: Sequence[str],
    pair_specs: Sequence[Mapping[str, Any]],
    modality_meta: Mapping[str, Mapping[str, Any]],
    scales: Mapping[str, float],
    config: Mapping[str, Any],
    tolerance: float,
    use_deadband_direction: bool = False,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, np.ndarray]]]:
    min_rate_sep = float(config["temporal_rules"]["minimum_rate_segment_separation_days"])
    matches_by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    concepts_by_pair: dict[str, dict[str, np.ndarray]] = {}
    for ps in pair_specs:
        pair_id, a_mid, b_mid = str(ps["id"]), str(ps["a"]), str(ps["b"])
        meta_a, meta_b = modality_meta[a_mid], modality_meta[b_mid]
        matches = _pair_matches_for_all(points, dev_ids, a_mid, b_mid, tolerance)
        matches_by_pair[pair_id] = matches
        vals = {f"J{i:02d}": np.full(len(dev_ids), np.nan, dtype=float) for i in range(1, 13)}
        for i, pid in enumerate(dev_ids):
            mv = compute_pair_concepts(
                matches[pid]["matches"],
                sign_a=float(meta_a["orientation_sign"]),
                sign_b=float(meta_b["orientation_sign"]),
                eps_a=float(meta_a["deadband"]),
                eps_b=float(meta_b["deadband"]),
                scale_a=scales[a_mid],
                scale_b=scales[b_mid],
                use_deadband_direction=use_deadband_direction,
                min_rate_separation_days=min_rate_sep,
            )
            for cid, val in mv.items():
                vals[cid][i] = float(val)
        concepts_by_pair[pair_id] = vals
    return matches_by_pair, concepts_by_pair


def nontrivial_predicate(cid: str, value: float) -> bool:
    if not np.isfinite(value):
        return False
    if cid in {"J01", "J02", "J03", "J04", "J05", "J06", "J11", "J12"}:
        return abs(value - 1.0) <= 1e-12
    if cid == "J07":
        return abs(value) > 0.0
    if cid == "J08":
        return value > 0.0
    if cid == "J09":
        # nonmissing J09 means at least one interval had both raw changes nonzero
        return True
    if cid == "J10":
        return value > 0.0
    return False


def concept_base_eligibility(
    matches: Sequence[tuple[Any, ...]],
    *,
    cid: str,
    directional: bool,
    requires_directional: bool,
) -> bool:
    if requires_directional and not directional:
        return False
    # Count strictly separated consecutive intervals.
    mids = [(float(m[1]) + (float(m[3]) if len(m) == 5 else (float(m[3]) + float(m[5])) / 2.0)) / 2.0 for m in matches]
    # For pair matches len=5; keep generic simple.
    mids = []
    for m in matches:
        if len(m) == 5:
            mids.append((float(m[1]) + float(m[3])) / 2.0)
        else:
            mids.append(sum(float(x) for x in m[1::2]) / 3.0)
    mids_sorted = sorted(mids)
    intervals = sum(1 for i in range(1, len(mids_sorted)) if mids_sorted[i] - mids_sorted[i - 1] > 0.0)
    if cid in {"J01", "J02", "J03", "J09", "J10", "J11"}:
        return intervals >= 1
    if cid in {"J04", "J05", "J06", "J08", "J12"}:
        return intervals >= 2
    if cid == "J07":
        return len(matches) >= 3
    return False


def concept_statistics(
    *,
    cid: str,
    values: np.ndarray,
    matches_by_pid: Mapping[str, Mapping[str, Any]],
    dev_ids: Sequence[str],
    directional: bool,
    requires_directional: bool,
) -> dict[str, Any]:
    elig = 0
    for pid in dev_ids:
        if concept_base_eligibility(
            matches_by_pid[pid]["matches"],
            cid=cid,
            directional=directional,
            requires_directional=requires_directional,
        ):
            elig += 1
    arr = np.asarray(values, dtype=float)
    stats = distribution_stats(arr)
    nontrivial = int(sum(1 for v in arr if nontrivial_predicate(cid, float(v))))
    stats.update(
        {
            "required_directional": bool(requires_directional),
            "directional_pair": bool(directional),
            "eligible_patient_count": int(elig),
            "nonmissing_count": int(np.sum(np.isfinite(arr))),
            "nontrivial_count": int(nontrivial),
        }
    )
    return stats


def summarize_concepts_for_pair(
    *,
    pair_id: str,
    matches_by_pid: Mapping[str, Mapping[str, Any]],
    concept_values: Mapping[str, np.ndarray],
    dev_ids: Sequence[str],
    meta_a: Mapping[str, Any],
    meta_b: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    directional = bool(float(meta_a["orientation_sign"]) != 0 and float(meta_b["orientation_sign"]) != 0)
    out: dict[str, Any] = {}
    requires_map = {c["id"]: bool(c.get("requires_both_directional", False)) for c in config["concepts"]}
    for c in config["concepts"]:
        cid = str(c["id"])
        vals = concept_values[cid]
        stats = concept_statistics(
            cid=cid,
            values=vals,
            matches_by_pid=matches_by_pid,
            dev_ids=dev_ids,
            directional=directional,
            requires_directional=requires_map[cid],
        )
        req = requires_map[cid]
        stats["applicable"] = bool((not req) or directional)
        stats["definition"] = c["definition"]
        stats["support_rule"] = c["support_rule"]
        out[cid] = stats
    return out


def support_pass_flags(
    *,
    concept_stats: Mapping[str, Any],
    pair_coverage: Mapping[str, Any],
    concept_cfg: Mapping[str, Any],
    support_rules: Mapping[str, Any],
    algebraic_duplicate: bool,
) -> dict[str, Any]:
    rule_name = str(concept_cfg["support_rule"])
    rule = support_rules[rule_name]
    if rule_name == "simple":
        coverage_needed = int(rule["min_valid_matched_baseline_and_followup_patients"])
        coverage_count = int(pair_coverage["n_baseline_matched_and_followup"])
        nontrivial_needed = int(rule["min_nontrivial_patients"])
    else:
        coverage_needed = int(rule["min_sufficient_aligned_repeated_state_patients"])
        coverage_count = int(pair_coverage["n_sufficient_repeated_states"])
        nontrivial_needed = int(rule["min_nontrivial_patients"])
    applicable = bool(concept_stats.get("applicable", True))
    cov_ok = bool(coverage_count >= coverage_needed)
    nontriv_count = int(concept_stats.get("nontrivial_count", 0))
    nontriv_ok = bool(nontriv_count >= nontrivial_needed)
    alg_ok = bool(not algebraic_duplicate)
    temporal_order_ok = True
    if rule_name == "repeated":
        temporal_order_ok = bool(concept_cfg["id"] in {"J04", "J05", "J06", "J07", "J08", "J12"})
    passed = bool(applicable and cov_ok and nontriv_ok and alg_ok and temporal_order_ok)
    return {
        "support_rule": rule_name,
        "applicable": applicable,
        "coverage_count": coverage_count,
        "coverage_threshold": coverage_needed,
        "coverage_threshold_met": cov_ok,
        "nontrivial_count": nontriv_count,
        "nontrivial_threshold": nontrivial_needed,
        "nontrivial_threshold_met": nontriv_ok,
        "not_algebraically_identical": alg_ok,
        "temporal_order_required_and_present": temporal_order_ok,
        "passed": passed,
    }


def reduction_retention(clean: float | int, scenario: float | int) -> float | None:
    if clean is None or scenario is None:
        return None
    if float(clean) <= 0.0:
        return None
    return float(float(scenario) / float(clean))


# ---------------------------------------------------------------------------
# Historical novelty assessment (static, exact source references)
# ---------------------------------------------------------------------------


def historical_novelty_assessment() -> dict[str, Any]:
    return {
        "summary": (
            "All inspected historical implementations store independent per-modality endpoint/window "
            "summaries, single-modality persistence/recovery flags, static interactions/products of "
            "summaries, or generic longitudinal latent/empirical-Bayes trajectories. No historical "
            "implementation contains deterministic temporally matched cross-modal change states, "
            "joint persistence/recovery, joint reversal, cross-modal change ordering, or simultaneous "
            "change-rate acceleration."
        ),
        "requested_features": [
            {
                "feature": "Cross-modal synchronized changes",
                "status": "NOT_IDENTICALLY_IMPLEMENTED",
                "closest_historical": "M16 joint empirical Bayes shared latent random intercept/slope across six channels (src/novartis_pfs/m16/eb.py JointEBModel, lines ~402-660); M16.1 independent EB per-channel posterior summary at Day 0/Day 99 (src/novartis_pfs/m16_1/features.py, lines ~1-214); M8C.4 single-modality harmonized windows (src/novartis_pfs/features/m8c4_temporal.py, lines ~27-166, 250-420)",
                "distinction": "No historical feature requires two different modalities to be measured within a matching tolerance or computes an interval change jointly on aligned dates.",
            },
            {
                "feature": "Temporally matched changes",
                "status": "NOT_IDENTICALLY_IMPLEMENTED",
                "closest_historical": "M5 same-day paired derivation for BMI/pulse pressure only (src/novartis_pfs/features/m5_factory.py, _paired_day_map lines ~690-708; builders ~1857-1920); M16 longitudinal support audit counts cross-modality overlap only (src/novartis_pfs/m16/longitudinal.py, lines ~418-501) without constructing matched change features",
                "distinction": "Paired same-day BMI/pulse pressure is within-table derived physiology, not a temporal change matched across ECOG/VS/QoL/ECG observations.",
            },
            {
                "feature": "Joint deterioration persistence",
                "status": "NOT_IDENTICALLY_IMPLEMENTED",
                "closest_historical": "M8C.4 m8c4_ecog_persistent_worsening (ECOG only) and m8c4_weight_persistent_loss/gain (weight only) (src/novartis_pfs/features/m8c4_temporal.py, lines ~60-159, 280-420, 560-625)",
                "distinction": "Historical persistence is single-modality; no joint cross-modal matched interval requirement.",
            },
            {
                "feature": "Joint recovery",
                "status": "NOT_IDENTICALLY_IMPLEMENTED",
                "closest_historical": "M8C.4 m8c4_ecog_recovery_after_worsening (single modality, fixed W56/W84 windows; src/novartis_pfs/features/m8c4_temporal.py lines ~112-125, 314-325)",
                "distinction": "Recovery is ECOG-only and window-based; no simultaneous two-modality recovery matched in time.",
            },
            {
                "feature": "Cross-modal trajectory discordance",
                "status": "NOT_IDENTICALLY_IMPLEMENTED",
                "closest_historical": "M31B FIXED_INTERACTION_COLUMNS (products of independent summaries; src/novartis_pfs/m31b/features.py lines ~40-46, 104-142; reports/m31b_feature_manifest.json trajectory_columns 79 + fixed_interactions 12); M5/M31B baseline/latest/change summaries",
                "distinction": "Products of independently calculated summaries and static interactions do not detect temporally opposing or simultaneously worsening matched changes.",
            },
            {
                "feature": "Acceleration of simultaneous deterioration",
                "status": "NOT_IDENTICALLY_IMPLEMENTED",
                "closest_historical": "M8C.4 m8c4_ecog_early_late_change_delta (single-modality ECOG W56->W84 delta; src/novartis_pfs/features/m8c4_temporal.py lines ~70-125, 270-315)",
                "distinction": "Single-modality fixed-window difference, not a matched cross-modal early-vs-late rate contrast.",
            },
            {
                "feature": "Temporal ordering of changes across modalities",
                "status": "NOT_IDENTICALLY_IMPLEMENTED",
                "closest_historical": "M5/M8C.4 window summaries and slopes; M16/M16.1 random intercept/slope; M27B two-window ECOG contrast (src/novartis_pfs/m27b/ecog.py lines ~39-253); M25R missed-opportunities audit (reports/m25r/15_missed_opportunities.md section 1) proposed a partially pooled joint trajectory as an untested hypothesis",
                "distinction": "No accepted feature uses the relative timing or sequence order of changes between modalities; M25R only proposed such a direction and did not implement it.",
            },
        ],
        "distinguished_existing_mechanisms": {
            "independent_per_modality_changes": "M5/M8C.4 baseline/latest/change/best/worst/slope summaries per modality (src/novartis_pfs/features/factory.py LONGITUDINAL_SPECS lines ~57-220; src/novartis_pfs/features/m5_factory.py lines ~599-1040)",
            "products_of_independent_summaries_and_static_interactions": "M31B FIXED_INTERACTION_COLUMNS (src/novartis_pfs/m31b/features.py lines ~40-46, 104-142)",
            "independent_slopes": "M5 vs_*_slope_per_day and M16/M16.1 per-channel EB slopes (src/novartis_pfs/features/m5_factory.py lines ~940-1039; src/novartis_pfs/m16/eb.py)",
            "generic_latent_representations": "M16 JointEBModel shared two-dimensional latent b0/b1 across six channels (src/novartis_pfs/m16/eb.py lines ~402-660); M16 failed its measurement-reconstruction gate (reports/M16_joint_longitudinal_health_state.md)",
        },
        "k06_production_feature_check": {
            "source": "configs/k06_treatment_neutral_ensemble.json components A0/B2/C7 raw_feature_columns; src/novartis_pfs/deployment/k06_pipeline.py K06_COMPACT_NEUTRAL_COLUMNS/K06_TRANSFER_T02_COLUMNS lines ~200-247",
            "k06_introduces_new_temporal_synchronization_features": False,
            "k06_temporal_summary_columns": 79,
            "k06_contains_m8c4_features": False,
            "k06_contains_m16_or_m16_1_eb_features": False,
            "k06_contains_m27b_ecog_contrast": False,
            "note": "K06 temporal columns are inherited independent per-modality baseline/latest/change/min/max/median/slope/worst/best summaries; M31B trajectory columns equal these 79 summary columns and its 12 fixed interactions are summary products.",
        },
    }


# ---------------------------------------------------------------------------
# Shortlist metadata and report generation
# ---------------------------------------------------------------------------


CLOSEST_EXISTING = {
    "J01": "K06 ecog_improved/ecog_worsened plus per-modality vs_weight_change or qs1_*_change (independent endpoint changes)",
    "J02": "K06 ecog_improved and per-modality change columns (independent endpoint changes)",
    "J03": "K06 sign of independent ecog_change/vs_weight_change/qs1_*_change columns (no discordance feature)",
    "J04": "M8C.4 m8c4_ecog_persistent_worsening / m8c4_weight_persistent_loss (single-modality only; not in K06)",
    "J05": "M8C.4 m8c4_ecog_recovery_after_worsening (single-modality only; not in K06)",
    "J06": "M8C.4 single-modality window change and ecog persistent_worsening (not in K06)",
    "J07": "M8C.4 m8c4_ecog_early_late_change_delta (single-modality only; not in K06)",
    "J08": "M5/M31B slope and latest-change summary columns (no timing-separation feature)",
    "J09": "Signs of K06 per-modality change columns (no interval concordance summary)",
    "J10": "K06 per-modality change/rel_change_pct columns (no matched cross-modal magnitude)",
    "J11": "K06 ecog_worsened and per-modality stability/worst summaries (no joint stability definition)",
    "J12": "No equivalent; closest are independent sign changes and M8C.4 single-modality recovery",
}
PRIMARY_FAILURE_RISK = {
    "J01": "May largely reflect baseline severity or observation frequency rather than synchronized progression biology.",
    "J02": "Recovery events may be sparse and sensitive to irregular assessment timing.",
    "J03": "Opposing signs can be measurement noise without a clinically meaningful threshold.",
    "J04": "Requires at least three aligned observations; repeated-state support may be limited and documentation-dependent.",
    "J05": "Requires a prior joint deterioration followed by joint recovery; sparse rare pattern.",
    "J06": "Stability deadband is resolution-scale, not clinical; small fluctuations can change labels.",
    "J07": "Split-time rate contrast is sensitive to number/timing of matched states and interval length.",
    "J08": "Largest-change timing can be driven by sparse irregular sampling and single noisy observations.",
    "J09": "Signed concordance can be dominated by one-interval patients and availability patterns.",
    "J10": "Standardized magnitude depends on development-cohort scales and matched interval count.",
    "J11": "Stability threshold is exploratory measurement-resolution only; sensitive to missing intermediate visits.",
    "J12": "Reversal requires repeated aligned states and may capture noise reversal rather than real trajectory change.",
}


def matched_control_for_concept(cid: str, pair_label: str) -> str:
    base = (
        "In a future survival test compare the temporal concept against (a) the same concept computed "
        "after deterministic within-patient follow-up value permutation for one modality, "
        "(b) matched baseline/latest/change summary features from the same two modalities, and "
        "(c) availability-only count/day features."
    )
    if cid in {"J04", "J05", "J06", "J07", "J08", "J12"}:
        base += " Additionally compare against a state-order-shuffled repeated-state control preserving multiset and day set."
    return f"{pair_label}: {base}"


def build_shortlist_metadata(
    *,
    pair_id: str,
    pair_label: str,
    a_meta: Mapping[str, Any],
    b_meta: Mapping[str, Any],
    concept_cfg: Mapping[str, Any],
    stats: Mapping[str, Any],
    projection: Mapping[str, Any],
    destruction: Mapping[str, Any],
    schedule: Mapping[str, Any],
    support_flags: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    cid = str(concept_cfg["id"])
    rule = config["support_rules"][concept_cfg["support_rule"]]
    if concept_cfg["support_rule"] == "simple":
        required_obs = rule["min_valid_matched_baseline_and_followup_patients"]
        required_note = f">= {required_obs} development patients with matched baseline and follow-up under 7-day tolerance; >= {rule['min_nontrivial_patients']} nontrivial patients"
    else:
        required_obs = rule["min_sufficient_aligned_repeated_state_patients"]
        required_note = f">= {required_obs} development patients with >=3 aligned repeated states and >=2 positive-separation intervals; >= {rule['min_nontrivial_patients']} relevant temporal-pattern patients"
    return {
        "pair_id": pair_id,
        "pair_label": pair_label,
        "concept_id": cid,
        "concept_name": concept_cfg["name"],
        "exact_mathematical_definition": concept_cfg["definition"],
        "input_tables_and_columns": [
            f"{a_meta['table']}.csv: {a_meta['day_column']}, {a_meta['measurement_columns'][0]}"
            + (f" and {a_meta['measurement_columns'][1]}" if len(a_meta["measurement_columns"]) > 1 else ""),
            f"{b_meta['table']}.csv: {b_meta['day_column']}, {b_meta['measurement_columns'][0]}"
            + (f" and {b_meta['measurement_columns'][1]}" if len(b_meta["measurement_columns"]) > 1 else ""),
        ],
        "temporal_matching_rule": (
            "One-to-one deterministic matching separately in baseline (day<=0) and post-baseline "
            "(0<day<=99) periods; maximize matched pairs, minimize total absolute day separation, "
            "fixed lower-day-sum tie-break; tolerance 7 days primary; baseline/post never cross-matched."
        ),
        "required_observation_count": required_note,
        "missing_data_behavior": (
            "Missing if fewer than required matched states/intervals or endpoints unavailable; no forward-fill, "
            "backward-fill, interpolation or fabrication; pairwise complete observations only."
        ),
        "actual_support": {
            "eligible_patient_count": stats.get("eligible_patient_count"),
            "nonmissing_count": stats.get("nonmissing_count"),
            "nontrivial_count": stats.get("nontrivial_count"),
            "mean": stats.get("mean"),
            "median": stats.get("median"),
            "iqr": stats.get("iqr"),
            "support_rule_passed": support_flags.get("passed"),
        },
        "closest_existing_feature": CLOSEST_EXISTING[cid],
        "material_methodological_difference": (
            "Requires temporally aligned cross-modal observation states and interval sequence/order; "
            "K06/M31B store only independent per-modality summary columns or products of summaries."
        ),
        "primary_risk_of_failure": PRIMARY_FAILURE_RISK[cid],
        "proposed_matched_control": matched_control_for_concept(cid, pair_label),
        "diagnostic_evidence": {
            "crossfit_residual_variance_fraction_full_k06": projection.get("residual_variance_fraction_full_k06"),
            "availability_crossfit_r2": projection.get("r2_availability"),
            "temporal_destruction_sensitivity_either": destruction.get("temporal_destruction_sensitivity_score"),
            "schedule_robustness_worst_retention": schedule.get("worst_retention"),
            "documentation_classification": projection.get("documentation_classification"),
        },
    }


def generate_markdown_report(diag: Mapping[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# M33A — Cross-Modal Temporal Information Discovery")
    lines.append("")
    lines.append(f"**Final status token:** `{diag['final_status']}`")
    lines.append("")
    lines.append(f"Starting checkpoint: `{diag['starting_checkpoint']}`  ")
    lines.append(f"Config SHA-256: `{diag['config_sha256']}`  ")
    lines.append("")
    lines.append("## Executive conclusion")
    lines.append("")
    lines.append(diag["executive_conclusion"])
    lines.append("")
    lines.append("## Historical novelty assessment")
    lines.append("")
    lines.append(diag["historical_novelty_summary"])
    lines.append("")
    lines.append("| Proposed information | Historical status | Closest accepted source | Material distinction |")
    lines.append("|---|---|---|---|")
    for row in diag["historical_novelty"]["requested_features"]:
        lines.append(
            f"| {row['feature']} | {row['status']} | {row['closest_historical']} | {row['distinction']} |"
        )
    lines.append("")
    lines.append(
        "Existing mechanisms deliberately distinguished: independent per-modality changes, products of "
        "independent summaries/static interactions, independent slopes, and generic latent representations "
        "(M16/M16.1 EB). K06 contains no M8C.4, M16/M16.1 EB or M27B ECOG contrast features."
    )
    lines.append("")
    lines.append("## Development measurement timeline support (n=974 frozen development patients)")
    lines.append("")
    lines.append("| Modality | Any valid obs | Baseline | Follow-up | >=2 days | >=3 days | >=4 days | Baseline+late | Multiple treatment windows |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mid, rec in diag["timeline_support"].items():
        c = rec["counts"]
        lines.append(
            f"| {mid} {rec['key']} | {c['n_patients_at_least_one_valid_observation']} | "
            f"{c['n_patients_valid_baseline']} | {c['n_patients_at_least_one_valid_followup']} | "
            f"{c['n_patients_at_least_two_distinct_days']} | {c['n_patients_at_least_three_distinct_days']} | "
            f"{c['n_patients_at_least_four_distinct_days']} | {c['n_patients_valid_baseline_and_late_followup']} | "
            f"{c['n_patients_valid_in_multiple_treatment_windows']} |"
        )
    lines.append("")
    lines.append("Observation-day and within-patient separation distributions are reported in the diagnostics JSON. "
                 "No observations were fabricated, forward-filled, backward-filled or interpolated; day>99 and conflicting "
                 "ordinal same-day values fail closed/are omitted under the accepted duplicate policy.")
    lines.append("")
    lines.append("Actual observation-day and within-patient consecutive-separation distributions:")
    lines.append("")
    lines.append("| Modality | Observation-day median [p25, p75] (min–max) | Earliest-day median [p25, p75] | Latest-day median [p25, p75] | Consecutive-separation median [p25, p75] (n gaps) |")
    lines.append("|---|---|---|---|---|")
    for mid, rec in diag["timeline_support"].items():
        def qfmt(d):
            if not d or d.get("n", 0) == 0:
                return "NA"
            return (
                f"{d['median']:.2f} [{d['p25']:.2f}, {d['p75']:.2f}]"
            )
        od = rec["observation_days_distribution"]
        ed = rec["patient_earliest_day_distribution"]
        ld = rec["patient_latest_day_distribution"]
        sd = rec["within_patient_consecutive_separation_days_distribution"]
        obs_txt = "NA" if not od or od.get("n", 0) == 0 else f"{od['median']:.1f} [{od['p25']:.1f}, {od['p75']:.1f}] ({od['min']:.1f}-{od['max']:.1f})"
        sep_txt = "NA" if not sd or sd.get("n", 0) == 0 else f"{sd['median']:.1f} [{sd['p25']:.1f}, {sd['p75']:.1f}] ({sd['n']})"
        lines.append(f"| {mid} {rec['key']} | {obs_txt} | {qfmt(ed)} | {qfmt(ld)} | {sep_txt} |")
    lines.append("")
    lines.append("## Pairwise coverage matrix (primary pairs; tolerance = 7 days)")
    lines.append("")
    lines.append("| Pair | Modalities | >=1 matched | >=2 | >=3 | Baseline+aligned follow-up | Baseline matched + follow-up | >=2 post-baseline | Sufficient repeated states (>=3 states, >=2 intervals) | Median span (days) | Median abs separation (days) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pid, rec in diag["primary_pair_coverage_7d"].items():
        def fmt(v):
            return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append(
            f"| {pid} | {rec['label']} | {rec['n_at_least_1_matched']} | {rec['n_at_least_2_matched']} | "
            f"{rec['n_at_least_3_matched']} | {rec['n_baseline_and_aligned_followup']} | "
            f"{rec['n_baseline_matched_and_followup']} | {rec['n_post_baseline_at_least_2']} | "
            f"{rec['n_sufficient_repeated_states']} | {fmt(rec['median_temporal_span_days_ge2'])} | "
            f"{fmt(rec['median_abs_separation_days'])} |"
        )
    lines.append("")
    lines.append("Tolerance sensitivity (>=1 matched, baseline matched + follow-up, sufficient repeated states) for primary pairs:")
    lines.append("")
    lines.append("| Pair | tol 0 >=1 | tol 3 >=1 | tol 7 >=1 | tol 14 >=1 | tol 0 base+fu | tol 7 base+fu | tol 14 base+fu | tol 0 repeated | tol 7 repeated | tol 14 repeated |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pid in diag["primary_pair_coverage_7d"]:
        by_tol = diag["primary_pair_coverage_by_tolerance"][pid]
        lines.append(
            f"| {pid} | "
            + " | ".join(
                str(by_tol[str(t)]["n_at_least_1_matched"]) for t in (0, 3, 7, 14)
            )
            + " | "
            + " | ".join(
                str(by_tol[str(t)]["n_baseline_matched_and_followup"]) for t in (0, 7, 14)
            )
            + " | "
            + " | ".join(
                str(by_tol[str(t)]["n_sufficient_repeated_states"]) for t in (0, 7, 14)
            )
            + " |"
        )
    lines.append("")
    lines.append("## Three-modality coverage")
    lines.append("")
    lines.append("| Triple | Modalities | tol | >=1 matched | >=2 | >=3 | Baseline matched + follow-up | >=2 post-baseline | Repeated states | Median triple max separation (days) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tid, rec in diag["triple_coverage"].items():
        for tol, row in rec["by_tolerance"].items():
            def fmt(v):
                return "" if v is None else f"{v:.3f}"
            lines.append(
                f"| {tid} | {rec['label']} | {tol} | {row['n_at_least_1_matched']} | {row['n_at_least_2_matched']} | "
                f"{row['n_at_least_3_matched']} | {row['n_baseline_matched_and_followup']} | "
                f"{row['n_post_baseline_at_least_2']} | {row['n_sufficient_repeated_states']} | "
                f"{fmt(row['median_triple_max_separation_days'])} |"
            )
    lines.append("")
    lines.append("## Joint-change support (primary 7-day tolerance)")
    lines.append("")
    lines.append(
        "Concept support is computational coverage only; it is not evidence of prognostic utility. "
        "Concepts requiring documented/hypothesis clinical directions are not evaluated for signed-only modalities. "
        "Full per-concept nonzero counts, unique-value counts, standard deviations, quantiles and degenerate-frequency "
        "diagnostics are recorded in `reports/m33a_information_diagnostics.json`."
    )
    lines.append("")
    lines.append("| Pair | Concept | Applicable | Eligible | Nonmissing | Nontrivial | Mean | Median | IQR | Support rule pass |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for pid in diag["primary_pair_order"]:
        pref = diag["joint_change_support"][pid]["concepts"]
        for cid, rec in pref.items():
            if not rec.get("applicable", True):
                continue
            def fnum(v):
                return "" if v is None else f"{v:.4f}"
            lines.append(
                f"| {pid} | {cid} | {rec['applicable']} | {rec.get('eligible_patient_count')} | "
                f"{rec.get('nonmissing_count')} | {rec.get('nontrivial_count')} | "
                f"{fnum(rec.get('mean'))} | {fnum(rec.get('median'))} | {fnum(rec.get('iqr'))} | "
                f"{diag['support_flags'][pid][cid]['passed']} |"
            )
    lines.append("")
    lines.append("## Redundancy diagnostics")
    lines.append("")
    lines.append(
        "Outcome-independent diagnostics compare each concept against reconstructed K06/M31B summary "
        "information. Cross-fitted ridge projections use deterministic outcome-free folds; residual variance "
        "fraction = 1 - cross-fitted R2. No patient IDs are used as features."
    )
    lines.append("")
    lines.append("| Pair | Concept | Pair-summary residual frac | Full K06 residual frac | M31B residual frac | Availability R2 | Max |Pearson| feature | Matched-neighbor material diff frac | Documentation class |")
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---|")
    for pid in diag["primary_pair_order"]:
        for cid, rec in diag["redundancy_diagnostics"].get(pid, {}).items():
            if not rec.get("evaluated", False):
                continue
            def fnum(v):
                return "" if v is None else f"{v:.3f}"
            lines.append(
                f"| {pid} | {cid} | {fnum(rec.get('residual_variance_fraction_pair_k06'))} | "
                f"{fnum(rec.get('residual_variance_fraction_full_k06'))} | "
                f"{fnum(rec.get('residual_variance_fraction_m31b'))} | "
                f"{fnum((rec.get('r2_availability') or {}).get('r2_crossfit'))} | "
                f"{rec.get('max_abs_pearson_feature') or ''} ({fnum(rec.get('max_abs_pearson'))}) | "
                f"{fnum(rec.get('matched_neighbor_material_difference_fraction'))} | "
                f"{rec.get('documentation_classification') or ''} |"
            )
    lines.append("")
    lines.append("Matched marginal-summary audit (baseline/latest/change for both modalities):")
    lines.append("")
    lines.append("| Pair | Complete summary patients | Exact multi-patient summary groups | Patients in exact multi groups | Approx matched neighbor pairs (radius 0.5 standardized) | Median summary distance | Max matched-neighbor material-difference fraction (concept) |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for pid in diag["primary_pair_order"]:
        ex = diag["matched_summary_audits"][pid]["exact_summary"]
        ap = diag["matched_summary_audits"][pid]["approximate_matched_neighborhood"]
        pc = ap.get("per_concept", {})
        best = (None, None)
        for cid, rec in pc.items():
            v = rec.get("material_difference_fraction")
            if v is not None and (best[0] is None or v > best[0]):
                best = (v, cid)
        lines.append(
            f"| {pid} | {ex['complete_summary_patients']} | {ex['exact_multi_patient_groups']} | "
            f"{ex['exact_patients_in_multi_groups']} | {ap['matched_neighbor_pair_count']} | "
            f"{('NA' if ap.get('median_summary_distance') is None else f'{ap["median_summary_distance"]:.3f}')} | "
            f"{('NA' if best[0] is None else f'{best[0]:.3f} ({best[1]})')} |"
        )
    lines.append("")
    any_algebraic = any(
        rec.get("algebraic_duplicate")
        for pid in diag["primary_pair_order"]
        for rec in diag["redundancy_diagnostics"].get(pid, {}).values()
    )
    lines.append(
        "Analytical/empirical equivalence result: "
        + ("at least one evaluated concept was an affine duplicate of a K06 summary column." if any_algebraic else
           "no evaluated concept was an exact/affine duplicate of any K06 summary column; all concepts require "
           "matched interval states or multi-state sequence order, whereas K06/M31B contain independent endpoint/window summaries.")
    )
    lines.append("")
    lines.append("## Temporal destruction results")
    lines.append("")
    lines.append(
        f"Deterministic within-patient follow-up value permutations: up to {diag['temporal_destruction']['max_permutations']} "
        f"permutations/patient, seed {diag['temporal_destruction']['seed']}, one modality at a time; baseline and day/value "
        "multisets preserved; interior-only mode preserves first and last follow-up observations."
    )
    lines.append("")
    lines.append("| Pair | Permute A eligible>=2fu | Permute B eligible>=2fu | Interior A possible>=4fu | Interior B possible>=4fu |")
    lines.append("|---|---:|---:|---:|---:|")
    for pid, rec in diag["temporal_destruction"]["pairs"].items():
        c = rec["modality_permuted_counts"]
        lines.append(
            f"| {pid} | {c['A']['eligible_ge2_followup']} | {c['B']['eligible_ge2_followup']} | "
            f"{c['A']['interior_only_nontrivial_possible_ge4']} | {c['B']['interior_only_nontrivial_possible_ge4']} |"
        )
    lines.append("")
    lines.append("Full-followup destruction summary (pooled direction 'either'; metric-specific sensitivity score):")
    lines.append("")
    lines.append("| Pair | Concept | Evaluated | Changed patients | Mean changed fraction (binary) | Mean abs change (continuous) | Change / orig SD | Sensitivity score | Interior-only evaluated | Interior mean changed fraction / mean abs change |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pid in diag["primary_pair_order"]:
        rec = diag["temporal_destruction"]["pairs"][pid]["modes"]["full"]["either"]
        interior = diag["temporal_destruction"]["pairs"][pid]["modes"]["interior"]["either"]
        for cid, s in rec.items():
            if s.get("n_patients_evaluated", 0) == 0:
                continue
            ic = interior.get(cid, {})
            def fnum(v):
                return "" if v is None else f"{v:.4f}"
            lines.append(
                f"| {pid} | {cid} | {s['n_patients_evaluated']} | {s['n_patients_with_change']} | "
                f"{fnum(s.get('mean_changed_fraction'))} | {fnum(s.get('mean_abs_change'))} | "
                f"{fnum(s.get('mean_abs_change_over_orig_std'))} | {fnum(s.get('temporal_destruction_sensitivity_score'))} | "
                f"{ic.get('n_patients_evaluated', 0)} | {fnum(ic.get('mean_changed_fraction') if ic.get('mean_changed_fraction') is not None else ic.get('mean_abs_change'))} |"
            )
    lines.append("")
    lines.append("Ordinary marginal-summary sensitivity under temporal destruction (per modality; full-followup permutations):")
    lines.append("")
    lines.append("| Modality | Eligible >=2fu | Baseline changed | Latest changed | Change changed | Slope changed | Min/max/median changed |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mid, rec in diag["temporal_destruction"]["marginal_summary_sensitivity"].items():
        def fnum(v):
            return "" if v is None else f"{v:.3f}"
        lines.append(
            f"| {mid} | {rec['eligible_patients_ge2_followup_days']} | {fnum(rec['baseline_changed_fraction'])} | "
            f"{fnum(rec['latest_changed_fraction'])} | {fnum(rec['change_changed_fraction'])} | "
            f"{fnum(rec['slope_changed_fraction'])} | {fnum(float(rec['min_changed_fraction'] or 0)+float(rec['max_changed_fraction'] or 0)+float(rec['median_changed_fraction'] or 0))} |"
        )
    lines.append("")
    lines.append("## Documentation dependence")
    lines.append("")
    lines.append(
        "Availability variables are diagnostic only and are never authorized predictors. Classification thresholds "
        "were predeclared: availability cross-fitted R2 >= 0.50 -> B; < 0.25 with temporal destruction sensitivity >= 0.05 "
        "-> A; otherwise C."
    )
    lines.append("")
    lines.append("| Pair | Concept | Availability R2 | Max |Spearman| availability feature | Documentation class | Worst accepted-schedule retention | Tolerance 7 nontrivial / tol 14 nontrivial |")
    lines.append("|---|---|---:|---|---|---:|---|")
    for pid in diag["primary_pair_order"]:
        for cid in diag["concept_order"]:
            rd = diag["redundancy_diagnostics"].get(pid, {}).get(cid, {})
            if not rd.get("evaluated", False):
                continue
            sch = (rd.get("schedule_robustness") or {})
            tol = diag["tolerance_concept_sensitivity"].get(pid, {}).get(cid, {})
            def fnum(v):
                return "" if v is None else f"{v:.3f}"
            lines.append(
                f"| {pid} | {cid} | {fnum((rd.get('r2_availability') or {}).get('r2_crossfit'))} | "
                f"{rd.get('max_abs_spearman_availability_feature') or ''} ({fnum(rd.get('max_abs_spearman_availability'))}) | "
                f"{rd.get('documentation_classification') or ''} | {fnum(sch.get('worst_retention'))} | "
                f"{tol.get('7', {}).get('nontrivial_count', '')} / {tol.get('14', {}).get('nontrivial_count', '')} |"
            )
    lines.append("")
    rec_pairs = [(r["pair_id"], r["concept_id"]) for r in diag["shortlist"]["recommended_concepts"]]
    if rec_pairs:
        lines.append("Measurement-support strata for recommended pair-concepts (mean / nontrivial fraction by matched-state stratum):")
        lines.append("")
        lines.append("| Pair | Concept | Matched-states stratum 0-1 n / mean / nontriv | 2 n / mean / nontriv | 3+ n / mean / nontriv |")
        lines.append("|---|---|---|---|---|")
        for pid, cid in rec_pairs:
            strata = diag["redundancy_diagnostics"][pid][cid].get("support_strata", {}).get("matched_state_stratum", {})
            cells = []
            for lab in ("0-1", "2", "3+"):
                v = strata.get(lab, {})
                if not v or v.get("n_nonmissing", v.get("n", 0)) == 0:
                    cells.append("0")
                else:
                    cells.append(f"{v['n_nonmissing']} / {v['mean']:.3f} / {v['nontrivial_count']}")
            lines.append(f"| {pid} | {cid} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("Accepted schedule-stress and latest-followup-removal retention for recommended pair-concepts:")
        lines.append("")
        scen_ids = list(diag["schedule_sensitivity"][rec_pairs[0][0]][rec_pairs[0][1]].keys())
        lines.append("| Pair | Concept | " + " | ".join(scen_ids) + " |")
        lines.append("|---|---|" + "---:|" * len(scen_ids))
        for pid, cid in rec_pairs:
            smap = diag["schedule_sensitivity"][pid][cid]
            vals = []
            for sid in scen_ids:
                r = smap[sid]["retention_vs_clean"]
                vals.append("NA" if r is None else f"{r:.3f}")
            lines.append(f"| {pid} | {cid} | " + " | ".join(vals) + " |")
        lines.append("")
        lines.append("Tolerance sensitivity for recommended pair-concepts (nontrivial count / nonmissing):")
        lines.append("")
        lines.append("| Pair | Concept | tol 0 | tol 3 | tol 7 | tol 14 |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for pid, cid in rec_pairs:
            tmap = diag["tolerance_concept_sensitivity"][pid][cid]
            cells = [f"{tmap[str(t)]['nontrivial_count']} / {tmap[str(t)]['n_nonmissing']}" for t in (0, 3, 7, 14)]
            lines.append(f"| {pid} | {cid} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("## Ranked shortlist")
    lines.append("")
    lines.append(
        "Ranking is strictly outcome-free using the predeclared eight-criterion rubric. Passing computational "
        "feasibility thresholds does not imply prognostic value."
    )
    lines.append("")
    lines.append("| Rank | Pair | Concept | Composite score | Coverage | Informative | Novelty | Independence | Temporal sync | Schedule robustness | Interpretability | Simplicity | Gates passed |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for idx, cand in enumerate(diag["shortlist"]["ranked_candidates"][:25], start=1):
        sc = cand["scores"]
        lines.append(
            f"| {idx} | {cand['pair_id']} | {cand['concept_id']} | {cand['composite_score']:.2f} | "
            f"{sc['patient_coverage']:.3f} | {sc['informative_changes']:.3f} | {sc['mathematical_novelty']:.3f} | "
            f"{sc['independence_from_marginal_summaries']:.3f} | {sc['temporal_synchronization_dependence']:.3f} | "
            f"{sc['schedule_robustness']:.3f} | {sc['measurement_interpretability']:.3f} | "
            f"{sc['implementation_simplicity']:.3f} | {cand['passes_shortlist_gates']} |"
        )
    lines.append("")
    lines.append("**Recommended concepts for potential M33B:** " + (", ".join(diag["shortlist"]["recommended_concept_ids"]) if diag["shortlist"]["recommended_concept_ids"] else "NONE (zero concepts recommended under predeclared gates)."))
    lines.append("")
    for rec in diag["shortlist"]["recommended_concepts"]:
        lines.append(f"### {rec['pair_id']} {rec['concept_id']} — {rec['concept_name']}")
        lines.append(f"- Exact definition: {rec['exact_mathematical_definition']}")
        lines.append(f"- Inputs: {'; '.join(rec['input_tables_and_columns'])}")
        lines.append(f"- Temporal matching: {rec['temporal_matching_rule']}")
        lines.append(f"- Required observations: {rec['required_observation_count']}")
        lines.append(f"- Missing-data behavior: {rec['missing_data_behavior']}")
        lines.append(f"- Actual support: {json.dumps(rec['actual_support'], sort_keys=True)}")
        lines.append(f"- Closest existing feature: {rec['closest_existing_feature']}")
        lines.append(f"- Material difference: {rec['material_methodological_difference']}")
        lines.append(f"- Primary failure risk: {rec['primary_risk_of_failure']}")
        lines.append(f"- Proposed matched control: {rec['proposed_matched_control']}")
        lines.append("")
    lines.append("## Explicit recommendation")
    lines.append("")
    lines.append(diag["recommendation_text"])
    lines.append("")
    lines.append("## Limitations and protections")
    lines.append("")
    lines.append(
        "- Registry development data only; no trial outcomes exist locally; no prognostic performance was estimated. "
        "Temporal synchronization representation information is not demonstrated survival benefit. "
        "- Repeated measurements are sparse/irregular; temporal destruction is feasible only for patients with repeated follow-up observations. "
        "- Availability/documentation proxies can explain part of every joint metric; acquisition proxies were diagnostic only. "
        "For several discrete-pair shortlisted concepts, nonmissing counts are much smaller than matched-person coverage "
        "(for example P01 J09 124/664 baseline matched + follow-up), so availability governs computability even where "
        "availability R2 among nonmissing patients is near zero; this cannot be fully separated from documentation intensity. "
        "- No confirmation/hidden-test access, no PROGRESS/PROGRESSDAY loading, no external data, no GPU/model training, no notebook or submission. "
        "- Committed artifacts are aggregate-only; patient-level intermediate values are never written."
    )
    lines.append("")
    lines.append("## Runtime and verification metadata")
    lines.append("")
    rt = diag.get("runtime", {})
    lines.append(
        f"- CPU-only wall time: {rt.get('wall_seconds')} s (budget {rt.get('wall_budget_seconds')} s); "
        f"peak RSS: {rt.get('peak_rss_kib')} KiB; max CPU threads configured: {rt.get('max_cpu_threads')}."
    )
    lines.append(f"- Membership verification: {json.dumps(diag['membership_verification'], sort_keys=True)}")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def run_analysis(
    *,
    repo_root: str | Path = REPO_ROOT,
    data_root: str | Path = "data",
    config_path: str | Path = CONFIG_PATH,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    config, config_sha = load_config(root / config_path if not Path(config_path).is_absolute() else config_path)
    data_path = Path(data_root)
    if not data_path.is_absolute():
        data_path = root / data_path
    modality_meta = {str(m["id"]): m for m in config["modalities"]}
    concept_cfg = {str(c["id"]): c for c in config["concepts"]}
    concept_order = [str(c["id"]) for c in config["concepts"]]
    primary_pairs = list(config["primary_pairs"])
    pair_order = [str(p["id"]) for p in primary_pairs]
    traw = float(config["primary_tolerance_days"])
    tolerances = [float(t) for t in config["tolerances_days"]]

    # Outcome-free membership.
    dev_ids = load_development_membership(root, config)
    membership_verification = verify_membership_against_train_ids(root, config, dev_ids)

    # Load dev-only non-outcome raw tables.
    raw_tables: dict[str, pd.DataFrame] = {}
    raw_tables["ECOG"] = load_dev_table(
        data_path / "train/ECOG.csv", ["USUBJID", "ECOGDAY", "ECOG"], dev_ids
    )
    raw_tables["VS"] = load_dev_table(
        data_path / "train/VS.csv",
        ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
        dev_ids,
    )
    raw_tables["ECG"] = load_dev_table(
        data_path / "train/ECG.csv",
        ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT"],
        dev_ids,
    )
    raw_tables["QS1"] = load_dev_table(
        data_path / "train/QS1.csv",
        ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"],
        dev_ids,
    )
    raw_tables["QS2"] = load_dev_table(
        data_path / "train/QS2.csv",
        ["USUBJID", "QSDAY", "SCORE4", "SCORE5"],
        dev_ids,
    )
    # No outcome columns are requested or loaded from train.csv.
    raw_main_static_cols = [
        "USUBJID", "AGEGROUP", "MENOSTAT", "ETHNIC", "STAGEINIT", "STAGEBSL", "STAGEINITDAY",
        "META", "LOC", "HISTGRAD", *[f"METALOC{i}" for i in range(1, 7)],
        *[f"RECSTATUS{i}" for i in range(1, 4)],
    ]
    raw_main = load_dev_table(data_path / "train.csv", raw_main_static_cols, dev_ids)

    timeline = build_timeline(raw_tables, config)
    points = timeline["points"]
    scales = compute_modality_scales(points, config)
    timeline_support = timeline_support_summary(timeline, config, dev_ids)

    # Coverage all modality pairs and triples at all tolerances.
    coverage_rows: list[dict[str, Any]] = []
    primary_pair_coverage_by_tolerance: dict[str, dict[str, Any]] = {pid: {} for pid in pair_order}
    pair_modalities = {f"{a['id']}_{b['id']}": f"{a['key']} x {b['key']}" for a in config["modalities"] for b in config["modalities"]}
    primary_lookup = {frozenset((str(p["a"]), str(p["b"]))): str(p["id"]) for p in primary_pairs}
    all_modalities = [str(m["id"]) for m in config["modalities"]]
    # Compute pair coverage.
    for i, ma in enumerate(all_modalities):
        for mb in all_modalities[i + 1 :]:
            pkey = frozenset((ma, mb))
            ppid = primary_lookup.get(pkey, "")
            label = ""
            if ppid:
                ps = next(p for p in primary_pairs if str(p["id"]) == ppid)
                label = str(ps["label"])
            else:
                label = f"{modality_meta[ma]['key']} x {modality_meta[mb]['key']}"
            for tol in tolerances:
                matches = _pair_matches_for_all(points, dev_ids, ma, mb, tol)
                cov = coverage_from_matches([matches[pid] for pid in dev_ids], triple=False)
                row = {
                    "row_type": "pair",
                    "row_id": f"PAIR_{ma}_{mb}",
                    "primary_id": ppid,
                    "modalities": f"{ma},{mb}",
                    "label": label,
                    "tolerance_days": tol,
                    **cov,
                }
                coverage_rows.append(row)
                if ppid:
                    primary_pair_coverage_by_tolerance[ppid][str(int(tol) if tol.is_integer() else tol)] = cov
    # Triple coverage.
    triple_coverage: dict[str, Any] = {}
    for tc in config["triple_combinations"]:
        tid = str(tc["id"])
        mids = [str(m) for m in tc["modalities"]]
        triple_coverage[tid] = {"label": str(tc["label"]), "modalities": mids, "by_tolerance": {}}
        for tol in tolerances:
            matches = _triple_matches_for_all(points, dev_ids, mids, tol)
            cov = coverage_from_matches([matches[pid] for pid in dev_ids], triple=True)
            triple_coverage[tid]["by_tolerance"][str(int(tol) if tol.is_integer() else tol)] = cov
            coverage_rows.append(
                {
                    "row_type": "triple",
                    "row_id": tid,
                    "primary_id": tid,
                    "modalities": ",".join(mids),
                    "label": str(tc["label"]),
                    "tolerance_days": tol,
                    **cov,
                }
            )
    coverage_df = pd.DataFrame(coverage_rows)
    # Order columns explicitly.
    cov_cols = [
        "row_type", "row_id", "primary_id", "modalities", "label", "tolerance_days",
        "n_at_least_1_matched", "n_at_least_2_matched", "n_at_least_3_matched",
        "n_baseline_valid_all", "n_baseline_and_aligned_followup", "n_baseline_matched_and_followup",
        "n_post_baseline_at_least_2", "n_sufficient_repeated_states",
        "median_temporal_span_days_ge2", "median_abs_separation_days",
        "median_patient_median_abs_separation_days", "median_triple_max_separation_days",
    ]
    coverage_df = coverage_df.reindex(columns=cov_cols)
    primary_pair_coverage_7d = {pid: primary_pair_coverage_by_tolerance[pid][str(int(traw))] for pid in pair_order}
    # Add label to coverage summary copies.
    for pid in pair_order:
        ps = next(p for p in primary_pairs if str(p["id"]) == pid)
        primary_pair_coverage_7d[pid]["label"] = str(ps["label"])
        primary_pair_coverage_7d[pid]["modalities"] = f"{ps['a']},{ps['b']}"

    # Primary-pair matching and concept values at primary tolerance.
    matches_by_pair, concept_values = compute_concept_values_for_all_pairs(
        points=points,
        dev_ids=dev_ids,
        pair_specs=primary_pairs,
        modality_meta=modality_meta,
        scales=scales,
        config=config,
        tolerance=traw,
        use_deadband_direction=False,
    )
    # Deadband sensitivity.
    _, concept_values_deadband = compute_concept_values_for_all_pairs(
        points=points,
        dev_ids=dev_ids,
        pair_specs=primary_pairs,
        modality_meta=modality_meta,
        scales=scales,
        config=config,
        tolerance=traw,
        use_deadband_direction=True,
    )
    joint_change_support: dict[str, Any] = {}
    deadband_sensitivity: dict[str, Any] = {}
    for ps in primary_pairs:
        pid_pair = str(ps["id"])
        a_mid, b_mid = str(ps["a"]), str(ps["b"])
        summary = summarize_concepts_for_pair(
            pair_id=pid_pair,
            matches_by_pid=matches_by_pair[pid_pair],
            concept_values=concept_values[pid_pair],
            dev_ids=dev_ids,
            meta_a=modality_meta[a_mid],
            meta_b=modality_meta[b_mid],
            config=config,
        )
        joint_change_support[pid_pair] = {
            "label": str(ps["label"]),
            "modalities": [a_mid, b_mid],
            "directional_pair": bool(
                float(modality_meta[a_mid]["orientation_sign"]) != 0
                and float(modality_meta[b_mid]["orientation_sign"]) != 0
            ),
            "concepts": summary,
        }
        # Deadband nonzero/nontrivial summary.
        deadband_sensitivity[pid_pair] = {}
        for cid in concept_order:
            arr_db = concept_values_deadband[pid_pair][cid]
            arr_st = concept_values[pid_pair][cid]
            deadband_sensitivity[pid_pair][cid] = {
                "strict_nontrivial_count": int(sum(1 for v in arr_st if nontrivial_predicate(cid, float(v)))),
                "deadband_nontrivial_count": int(sum(1 for v in arr_db if nontrivial_predicate(cid, float(v)))),
                "strict_nonmissing_count": int(np.sum(np.isfinite(arr_st))),
                "deadband_nonmissing_count": int(np.sum(np.isfinite(arr_db))),
                "strict_mean": float(np.nanmean(arr_st)) if np.isfinite(arr_st).any() else None,
                "deadband_mean": float(np.nanmean(arr_db)) if np.isfinite(arr_db).any() else None,
            }

    # Tolerance concept sensitivity (0/3/7/14 days).
    tolerance_concept_sensitivity: dict[str, Any] = {pid: {} for pid in pair_order}
    for tol in tolerances:
        tol_key = str(int(tol) if tol.is_integer() else tol)
        if tol == traw:
            tol_concepts = concept_values
        else:
            _, tol_concepts = compute_concept_values_for_all_pairs(
                points=points,
                dev_ids=dev_ids,
                pair_specs=primary_pairs,
                modality_meta=modality_meta,
                scales=scales,
                config=config,
                tolerance=tol,
                use_deadband_direction=False,
            )
        for ps in primary_pairs:
            pid_pair = str(ps["id"])
            for cid in concept_order:
                arr = tol_concepts[pid_pair][cid]
                tolerance_concept_sensitivity[pid_pair].setdefault(cid, {})[tol_key] = {
                    "n_nonmissing": int(np.sum(np.isfinite(arr))),
                    "nontrivial_count": int(sum(1 for v in arr if nontrivial_predicate(cid, float(v)))),
                    "mean": float(np.nanmean(arr)) if np.isfinite(arr).any() else None,
                }

    # Generic signed-change / absolute-instability summaries for signed-only modalities.
    signed_instability_summary: dict[str, Any] = {}
    for ps in primary_pairs:
        pid_pair = str(ps["id"])
        a_mid, b_mid = str(ps["a"]), str(ps["b"])
        out: dict[str, Any] = {}
        for side, mid in (("A", a_mid), ("B", b_mid),):
            mean_signed = []
            mean_abs = []
            for pid in dev_ids:
                matches = matches_by_pair[pid_pair][pid]["matches"]
                states = sorted(
                    matches,
                    key=lambda m: ((float(m[1]) + float(m[3])) / 2.0, float(m[1]), float(m[3])),
                )
                if len(states) < 2:
                    continue
                key_days = 1 if side == "A" else 3
                key_vals = 2 if side == "A" else 4
                deltas = []
                for i in range(1, len(states)):
                    d0 = float(states[i - 1][key_days])
                    d1 = float(states[i][key_days])
                    if d1 <= d0:
                        continue
                    deltas.append(float(states[i][key_vals]) - float(states[i - 1][key_vals]))
                if deltas:
                    mean_signed.append(float(np.mean(deltas)))
                    mean_abs.append(float(np.mean(np.abs(deltas))))
            out[f"{side}_{modality_meta[mid]['key']}"] = {
                "direction_type": modality_meta[mid]["direction_type"],
                "mean_signed_interval_change_distribution": quantile_dict(mean_signed),
                "mean_absolute_interval_change_distribution": quantile_dict(mean_abs),
            }
        signed_instability_summary[pid_pair] = out

    # Reconstruct K06/M31B summary controls.
    k06_summary = build_k06_temporal_summary(timeline, config, dev_ids)
    baseline_fields = build_baseline_clinical_fields(root, dev_ids, raw_main=raw_main)
    prior_med_raw = load_dev_table(
        data_path / "train/PriorMED.csv", ["USUBJID", "PTMEDNAM"], dev_ids
    )
    prior_med_count = np.zeros(len(dev_ids), dtype=float)
    if len(prior_med_raw) > 0:
        pm = prior_med_raw.copy()
        pm["USUBJID"] = pm["USUBJID"].astype(str)
        pm["PTMEDNAM"] = pm["PTMEDNAM"].astype(str).str.strip()
        pm = pm.loc[pm["PTMEDNAM"] != ""]
        grouped = pm.groupby("USUBJID")["PTMEDNAM"].nunique()
        for i, pid in enumerate(dev_ids):
            prior_med_count[i] = float(grouped.get(pid, 0))
    m31b_manifest = json.loads(
        (root / config["redundancy_audit"]["m31b_feature_manifest_path"]).read_text(encoding="utf-8")
    )
    m31b_trajectory_cols = list(m31b_manifest["trajectory_columns"])
    if set(m31b_trajectory_cols) != set(k06_summary.columns):
        # K06 temporal columns should equal the historical M31B trajectory subset.
        # Keep only columns present and report any mismatch.
        m31b_traj_df = k06_summary[[c for c in m31b_trajectory_cols if c in k06_summary.columns]].copy()
        m31b_traj_missing = sorted(set(m31b_trajectory_cols) - set(k06_summary.columns))
    else:
        m31b_traj_df = k06_summary.loc[:, m31b_trajectory_cols].copy()
        m31b_traj_missing = []
    m31b_interactions = build_m31b_fixed_interactions(
        timeline, k06_summary, baseline_fields, dev_ids, raw_main, prior_med_count=prior_med_count
    )
    m31b_summary = pd.concat([m31b_traj_df, m31b_interactions], axis=1)
    k06_full_summary = pd.concat([k06_summary, baseline_fields], axis=1)

    # Redundancy diagnostics.
    redundancy_diagnostics: dict[str, Any] = {pid: {} for pid in pair_order}
    availability_frames: dict[str, pd.DataFrame] = {}
    matched_summary_audits: dict[str, Any] = {}
    support_flags: dict[str, Any] = {pid: {} for pid in pair_order}
    shortlist_candidates_pre: list[dict[str, Any]] = []
    cf_seed = int(config["redundancy_audit"]["crossfit_seed"])
    cf_k = int(config["redundancy_audit"]["crossfit_folds"])
    ridge_alpha = float(config["redundancy_audit"]["ridge_alpha"])
    min_corr_n = int(config["redundancy_audit"]["min_nonmissing_for_correlation"])
    pair_six_cache: dict[str, Any] = {}
    for ps in primary_pairs:
        pid_pair = str(ps["id"])
        a_mid, b_mid = str(ps["a"]), str(ps["b"])
        avail = availability_frame_for_pair(
            points, matches_by_pair[pid_pair], dev_ids, a_mid, b_mid
        )
        availability_frames[pid_pair] = avail
        six_cols = pair_summary_six_columns(
            k06_summary, str(modality_meta[a_mid]["key"]), str(modality_meta[b_mid]["key"])
        )
        pair_summary_cols = []
        for key in (str(modality_meta[a_mid]["key"]), str(modality_meta[b_mid]["key"])):
            # find temporal columns by prefix mapping
            prefix = {
                "ecog": "ecog_",
                "weight": "vs_weight_",
                "heart_rate": "vs_hrtrate_",
                "systolic_bp": "vs_sysbp_",
                "diastolic_bp": "vs_diabp_",
                "pulse_pressure": "vs_pulse_pressure_",
                "qtcf": "ecg_qtcftime_",
                "qs1_global_health": "qs1_global_health_",
                "qs1_function": "qs1_function_",
                "qs1_symptom_burden": "qs1_symptom_burden_",
                "qs2_symptoms": "qs2_symptoms_",
                "qs2_function": "qs2_function_",
            }[key]
            pair_summary_cols.extend([c for c in k06_summary.columns if c.startswith(prefix)])
        pair_X = k06_summary.loc[:, sorted(set(pair_summary_cols), key=pair_summary_cols.index)]
        # Matched-summary audit uses six baseline/latest/change columns.
        pair_six_cache[pid_pair] = k06_summary.loc[:, six_cols]
        matched_summary_audits[pid_pair] = matched_summary_audit(
            summary_six=pair_six_cache[pid_pair],
            concept_values=concept_values[pid_pair],
            dev_ids=dev_ids,
            config=config,
        )
        for cid in concept_order:
            vals = concept_values[pid_pair][cid]
            stats = joint_change_support[pid_pair]["concepts"][cid]
            n_fin = int(np.sum(np.isfinite(vals)))
            rec: dict[str, Any] = {
                "evaluated": bool(n_fin >= min_corr_n),
                "n_nonmissing": n_fin,
                "documentation_classification": "NOT_EVALUATED_INSUFFICIENT_NONMISSING",
                "algebraic_duplicate": False,
                "matched_neighbor_material_difference_fraction": None,
                "schedule_robustness": None,
            }
            if n_fin >= min_corr_n:
                rec["max_abs_pearson"], rec["max_abs_pearson_feature"] = None, None
                corr_full = max_correlations_to_features(
                    k06_full_summary, vals, min_n=min_corr_n
                )
                rec.update(
                    {
                        "max_abs_pearson": corr_full["max_abs_pearson"],
                        "max_abs_pearson_feature": corr_full["max_abs_pearson_feature"],
                        "max_abs_spearman": corr_full["max_abs_spearman"],
                        "max_abs_spearman_feature": corr_full["max_abs_spearman_feature"],
                    }
                )
                r2_pair = crossfit_ridge_r2(
                    pair_X, vals, dev_ids, seed=cf_seed, k=cf_k, alpha=ridge_alpha
                )
                r2_full = crossfit_ridge_r2(
                    k06_full_summary, vals, dev_ids, seed=cf_seed, k=cf_k, alpha=ridge_alpha
                )
                r2_m31b = crossfit_ridge_r2(
                    m31b_summary, vals, dev_ids, seed=cf_seed, k=cf_k, alpha=ridge_alpha
                )
                r2_avail = crossfit_ridge_r2(
                    avail, vals, dev_ids, seed=cf_seed, k=cf_k, alpha=ridge_alpha
                )
                corr_avail = max_correlations_to_features(avail, vals, min_n=min_corr_n)
                rank_diag = rank_augmented(k06_full_summary, vals)
                rec.update(
                    {
                        "r2_pair_k06": r2_pair,
                        "r2_full_k06_summary": r2_full,
                        "r2_m31b_summary": r2_m31b,
                        "r2_availability": r2_avail,
                        "residual_variance_fraction_pair_k06": r2_pair.get("residual_variance_fraction"),
                        "residual_variance_fraction_full_k06": r2_full.get("residual_variance_fraction"),
                        "residual_variance_fraction_m31b": r2_m31b.get("residual_variance_fraction"),
                        "max_abs_spearman_availability": corr_avail["max_abs_spearman"],
                        "max_abs_spearman_availability_feature": corr_avail["max_abs_spearman_feature"],
                        "max_abs_pearson_availability": corr_avail["max_abs_pearson"],
                        "max_abs_pearson_availability_feature": corr_avail["max_abs_pearson_feature"],
                        "matrix_rank_audit": rank_diag,
                    }
                )
                # Exact/affine duplicate check against the most correlated feature.
                top_feat = corr_full.get("max_abs_pearson_feature")
                is_affine = False
                if top_feat is not None:
                    x = k06_full_summary[top_feat].to_numpy(dtype=float)
                    m = np.isfinite(x) & np.isfinite(vals)
                    if m.sum() >= min_corr_n and np.std(vals[m]) > 0:
                        coef = np.polyfit(x[m], vals[m], deg=1)
                        resid = vals[m] - (coef[0] * x[m] + coef[1])
                        if np.max(np.abs(resid)) <= 1e-8:
                            is_affine = True
                rec["algebraic_duplicate"] = bool(is_affine)
                ms = matched_summary_audits[pid_pair]["approximate_matched_neighborhood"]["per_concept"].get(cid, {})
                rec["matched_neighbor_material_difference_fraction"] = ms.get("material_difference_fraction")
                rec["matched_neighbor_pair_count"] = ms.get("pair_count")
                rec["matched_neighbor_summary_distance"] = ms.get("median_summary_distance")
                # Support-strata diagnostic.
                strata: dict[str, Any] = {"matched_state_stratum": {}, "max_observation_stratum": {}}
                matched_counts = np.asarray(
                    [len(matches_by_pair[pid_pair][pid]["matches"]) for pid in dev_ids], dtype=float
                )
                max_obs = np.maximum(
                    avail["n_obs_A"].to_numpy(dtype=float), avail["n_obs_B"].to_numpy(dtype=float)
                )
                for stratum_name, labels in (
                    ("matched_state_stratum", np.where(matched_counts <= 1, "0-1", np.where(matched_counts == 2, "2", "3+"))),
                    ("max_observation_stratum", np.where(max_obs <= 2, "0-2", np.where(max_obs <= 4, "3-4", "5+"))),
                ):
                    for lab in ("0-1", "2", "3+") if stratum_name == "matched_state_stratum" else ("0-2", "3-4", "5+"):
                        mask = (labels == lab) & np.isfinite(vals)
                        if not np.any(mask):
                            strata[stratum_name][lab] = {"n": 0}
                        else:
                            strata[stratum_name][lab] = {
                                "n_nonmissing": int(np.sum(mask)),
                                "mean": float(np.mean(vals[mask])),
                                "nontrivial_count": int(sum(1 for v in vals[mask] if nontrivial_predicate(cid, float(v)))),
                            }
                rec["support_strata"] = strata
            # Provisional support flags (documentation class filled later).
            algebraic_dup = bool(rec["algebraic_duplicate"])
            flags = support_pass_flags(
                concept_stats=stats,
                pair_coverage=primary_pair_coverage_7d[pid_pair],
                concept_cfg=concept_cfg[cid],
                support_rules=config["support_rules"],
                algebraic_duplicate=algebraic_dup,
            )
            support_flags[pid_pair][cid] = flags
            redundancy_diagnostics[pid_pair][cid] = rec
            if flags["passed"]:
                shortlist_candidates_pre.append({"pair_id": pid_pair, "concept_id": cid})
    # Matched-summary audit per pair; note exact-summary audit already in matched_summary_audits.
    # Matrix-rank/SVD aggregate audit on full K06 summary matrix.
    X_full_arr = k06_full_summary.to_numpy(dtype=float, copy=True)
    med = np.zeros(X_full_arr.shape[1], dtype=float)
    not_all_nan = np.any(np.isfinite(X_full_arr), axis=0)
    if np.any(not_all_nan):
        med[not_all_nan] = np.nanmedian(X_full_arr[:, not_all_nan], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(~np.isfinite(X_full_arr))
    X_full_arr[inds] = np.take(med, inds[1])
    sv = np.linalg.svd(X_full_arr, compute_uv=False)
    matrix_rank_audit = {
        "full_k06_summary_columns": int(k06_full_summary.shape[1]),
        "full_k06_temporal_columns": int(k06_summary.shape[1]),
        "m31b_summary_columns": int(m31b_summary.shape[1]),
        "m31b_trajectory_missing_columns": m31b_traj_missing,
        "full_k06_summary_rank_tol_1e-8": int(np.linalg.matrix_rank(X_full_arr, tol=1e-8)),
        "top_10_singular_values": [float(v) for v in sv[:10]],
        "condition_number_top_vs_tenth": float(sv[0] / sv[9]) if sv.size > 9 and sv[9] > 0 else None,
    }

    # Temporal destruction (full + interior) and marginal summary sensitivity.
    marginal_sensitivity = compute_marginal_summary_sensitivity(
        points=points, dev_ids=dev_ids, modality_ids=all_modalities, config=config
    )
    destruction = run_joint_temporal_destruction(
        points=points,
        matches_by_pid=matches_by_pair,
        concept_clean=concept_values,
        dev_ids=dev_ids,
        pair_specs=primary_pairs,
        modality_meta=modality_meta,
        scales=scales,
        config=config,
    )
    destruction["marginal_summary_sensitivity"] = marginal_sensitivity

    # Documentation classification and schedule robustness.
    schedule_catalog = schedule_stress_catalog()
    accepted_scenarios = [str(s) for s in config["schedule_and_documentation_sensitivity"]["accepted_schedule_stresses"]]
    extra_scenarios = [str(s) for s in config["schedule_and_documentation_sensitivity"]["additional_scenarios"]]
    all_scenarios = accepted_scenarios + extra_scenarios
    schedule_sensitivity: dict[str, Any] = {pid: {} for pid in pair_order}
    clean_nontriv = {
        (pid, cid): int(joint_change_support[pid]["concepts"][cid]["nontrivial_count"])
        for pid in pair_order for cid in concept_order
    }
    for scen in all_scenarios:
        if scen == "REMOVE_LATEST_FOLLOWUP":
            scen_points = {"points": remove_latest_followup_from_points(points, all_modalities)}
        else:
            scen_raw = apply_accepted_schedule_to_raw_tables(raw_tables, scen, schedule_catalog)
            scen_timeline = build_timeline(scen_raw, config)
            scen_points = {"points": scen_timeline["points"]}
        for ps in primary_pairs:
            pid_pair = str(ps["id"])
            a_mid, b_mid = str(ps["a"]), str(ps["b"])
            matches = _pair_matches_for_all(scen_points["points"], dev_ids, a_mid, b_mid, traw)
            vals = {cid: np.full(len(dev_ids), np.nan, dtype=float) for cid in concept_order}
            for i, pid in enumerate(dev_ids):
                mv = compute_pair_concepts(
                    matches[pid]["matches"],
                    sign_a=float(modality_meta[a_mid]["orientation_sign"]),
                    sign_b=float(modality_meta[b_mid]["orientation_sign"]),
                    eps_a=float(modality_meta[a_mid]["deadband"]),
                    eps_b=float(modality_meta[b_mid]["deadband"]),
                    scale_a=scales[a_mid],
                    scale_b=scales[b_mid],
                    use_deadband_direction=False,
                    min_rate_separation_days=float(config["temporal_rules"]["minimum_rate_segment_separation_days"]),
                )
                for cid in concept_order:
                    vals[cid][i] = float(mv[cid])
            for cid in concept_order:
                arr = vals[cid]
                nonmiss = int(np.sum(np.isfinite(arr)))
                nt = int(sum(1 for v in arr if nontrivial_predicate(cid, float(v))))
                schedule_sensitivity[pid_pair].setdefault(cid, {})[scen] = {
                    "n_nonmissing": nonmiss,
                    "nontrivial_count": nt,
                    "retention_vs_clean": reduction_retention(clean_nontriv[(pid_pair, cid)], nt),
                }
    # Compute worst retention and documentation classification.
    for pid in pair_order:
        for cid in concept_order:
            rec = redundancy_diagnostics[pid][cid]
            scen_map = schedule_sensitivity[pid].get(cid, {})
            retentions = [v["retention_vs_clean"] for v in scen_map.values() if v.get("retention_vs_clean") is not None]
            worst_ret = min(retentions) if retentions else None
            mean_ret = float(np.mean(retentions)) if retentions else None
            rec["schedule_robustness"] = {
                "worst_retention": worst_ret,
                "mean_retention": mean_ret,
                "per_scenario": scen_map,
            }
            # Destruction sensitivity from full/either, else interior/either.
            dest = destruction["pairs"][pid]["modes"]["full"]["either"].get(cid, {})
            dest_int = destruction["pairs"][pid]["modes"]["interior"]["either"].get(cid, {})
            sens = dest.get("temporal_destruction_sensitivity_score")
            if sens is None:
                sens = dest_int.get("temporal_destruction_sensitivity_score")
            rec["temporal_destruction_sensitivity_score"] = sens
            rec["temporal_destruction_full_either"] = dest
            rec["temporal_destruction_interior_either"] = dest_int
            # Classification.
            th = config["redundancy_audit"]["documentation_classification_thresholds"]
            low = float(th["availability_r2_low"])
            high = float(th["availability_r2_high"])
            r2a = rec.get("r2_availability", {}).get("r2_crossfit") if rec.get("evaluated") else None
            if rec.get("algebraic_duplicate", False):
                cls = "ALREADY_REPRESENTED_ALGEBRAIC_EQUIVALENT"
            elif r2a is None:
                cls = "NOT_EVALUATED_INSUFFICIENT_NONMISSING"
            elif r2a >= high:
                cls = "B_OBSERVATION_FREQUENCY_DRIVEN"
            elif r2a < low and sens is not None and sens >= 0.05:
                cls = "A_GENUINE_VALUE_DEPENDENT_TRAJECTORY"
            else:
                cls = "C_INSEPARABLE_FROM_DOCUMENTATION_INTENSITY"
            rec["documentation_classification"] = cls

    # Shortlist ranking.
    weights = {str(k): float(v) for k, v in config["shortlist_rubric"]["weights"].items()}
    rubric = config["shortlist_rubric"]
    ranked: list[dict[str, Any]] = []
    for cand in shortlist_candidates_pre:
        pid_pair, cid = cand["pair_id"], cand["concept_id"]
        ps = next(p for p in primary_pairs if str(p["id"]) == pid_pair)
        stats = joint_change_support[pid_pair]["concepts"][cid]
        rec = redundancy_diagnostics[pid_pair][cid]
        flags = support_flags[pid_pair][cid]
        ccfg = concept_cfg[cid]
        rule = config["support_rules"][ccfg["support_rule"]]
        if ccfg["support_rule"] == "simple":
            cov_den = float(rule["min_valid_matched_baseline_and_followup_patients"])
            nt_den = float(rule["min_nontrivial_patients"])
            cov_val = float(primary_pair_coverage_7d[pid_pair]["n_baseline_matched_and_followup"])
        else:
            cov_den = float(rule["min_sufficient_aligned_repeated_state_patients"])
            nt_den = float(rule["min_nontrivial_patients"])
            cov_val = float(primary_pair_coverage_7d[pid_pair]["n_sufficient_repeated_states"])
        score_cov = float(np.clip(cov_val / max(cov_den, 1.0), 0.0, 1.0))
        score_info = float(np.clip(float(stats["nontrivial_count"]) / max(nt_den, 1.0), 0.0, 1.0))
        score_novel = 0.0 if rec.get("algebraic_duplicate") else 1.0
        resid = rec.get("residual_variance_fraction_full_k06")
        if resid is None:
            # fallback to pair summary residual or m31b
            resid = rec.get("residual_variance_fraction_pair_k06")
        if resid is None:
            resid = rec.get("residual_variance_fraction_m31b")
        score_indep = float(np.clip(float(resid) if resid is not None else 0.0, 0.0, 1.0))
        sens = rec.get("temporal_destruction_sensitivity_score")
        score_sync = float(np.clip(float(sens) if sens is not None else 0.0, 0.0, 1.0))
        sch = rec.get("schedule_robustness", {})
        worst_ret = sch.get("worst_retention")
        score_sched = float(np.clip(float(worst_ret) if worst_ret is not None else 0.0, 0.0, 1.0))
        interp = float(rubric["interpretability_base_scores"][cid])
        if bool(joint_change_support[pid_pair]["directional_pair"]) and "M02" in {str(ps["a"]), str(ps["b"])}:
            interp *= 0.95  # weight-loss directional hypothesis caveat
        simplify = float(rubric["implementation_simplicity_scores"][cid])
        scores = {
            "patient_coverage": score_cov,
            "informative_changes": score_info,
            "mathematical_novelty": score_novel,
            "independence_from_marginal_summaries": score_indep,
            "temporal_synchronization_dependence": score_sync,
            "schedule_robustness": score_sched,
            "measurement_interpretability": float(interp),
            "implementation_simplicity": simplify,
        }
        composite = float(100.0 * sum(weights[k] * scores[k] for k in weights))
        class_ok = not (
            bool(rubric.get("disallow_documentation_class_B", True))
            and rec.get("documentation_classification") == "B_OBSERVATION_FREQUENCY_DRIVEN"
        )
        gates = {
            "support_rule_passed": bool(flags["passed"]),
            "not_algebraically_identical": bool(not rec.get("algebraic_duplicate", False)),
            "independence_threshold_met": bool(score_indep >= float(rubric["minimum_independence_residual_variance_fraction"])),
            "temporal_destruction_threshold_met": bool(score_sync >= float(rubric["minimum_temporal_destruction_sensitivity"])),
            "schedule_robustness_threshold_met": bool(score_sched >= float(rubric["minimum_schedule_robustness"])),
            "composite_score_threshold_met": bool(composite >= float(rubric["minimum_composite_score"])),
            "documentation_class_gate_met": bool(class_ok),
        }
        passes = bool(all(gates.values()))
        ranked.append(
            {
                "pair_id": pid_pair,
                "pair_label": str(ps["label"]),
                "concept_id": cid,
                "concept_name": ccfg["name"],
                "composite_score": composite,
                "scores": scores,
                "gates": gates,
                "passes_shortlist_gates": passes,
                "support_flags": flags,
                "documentation_classification": rec.get("documentation_classification"),
            }
        )
    ranked.sort(key=lambda c: (-c["composite_score"], c["pair_id"], c["concept_id"]))
    # Recommend at most one pair realization per individual temporal concept ID,
    # taking the highest-ranked passing realization for each distinct concept.
    recommended = []
    seen_concepts: set[str] = set()
    for c in ranked:
        if not c["passes_shortlist_gates"]:
            continue
        if c["concept_id"] in seen_concepts:
            continue
        seen_concepts.add(c["concept_id"])
        recommended.append(c)
        if len(recommended) >= int(rubric["max_recommended"]):
            break
    # Build full metadata for recommended concepts.
    recommended_records = []
    for c in recommended:
        pid_pair, cid = c["pair_id"], c["concept_id"]
        ps = next(p for p in primary_pairs if str(p["id"]) == pid_pair)
        a_mid, b_mid = str(ps["a"]), str(ps["b"])
        rec = redundancy_diagnostics[pid_pair][cid]
        dest_full = destruction["pairs"][pid_pair]["modes"]["full"]["either"].get(cid, {})
        rec_meta = build_shortlist_metadata(
            pair_id=pid_pair,
            pair_label=str(ps["label"]),
            a_meta=modality_meta[a_mid],
            b_meta=modality_meta[b_mid],
            concept_cfg=concept_cfg[cid],
            stats=joint_change_support[pid_pair]["concepts"][cid],
            projection=rec,
            destruction=dest_full,
            schedule=rec.get("schedule_robustness", {}),
            support_flags=support_flags[pid_pair][cid],
            config=config,
        )
        rec_meta["composite_score"] = c["composite_score"]
        rec_meta["scores"] = c["scores"]
        rec_meta["documentation_classification"] = rec.get("documentation_classification")
        recommended_records.append(rec_meta)

    # Status determination.
    any_pair_simple_support = any(
        int(primary_pair_coverage_7d[pid]["n_baseline_matched_and_followup"]) >= 200 for pid in pair_order
    )
    any_nonzero_support = any(
        int(joint_change_support[pid]["concepts"][cid]["nontrivial_count"]) >= (
            50 if concept_cfg[cid]["support_rule"] == "simple" else 30
        )
        for pid in pair_order
        for cid in concept_order
        if joint_change_support[pid]["concepts"][cid].get("applicable", True)
    )
    any_residual = any(
        rec.get("evaluated")
        and rec.get("residual_variance_fraction_full_k06") is not None
        and rec.get("residual_variance_fraction_full_k06") > 0.0
        and not rec.get("algebraic_duplicate", False)
        for pid in pair_order
        for rec in redundancy_diagnostics[pid].values()
    )
    if not any_pair_simple_support or not any_nonzero_support:
        final_status = "M33A_INSUFFICIENT_LONGITUDINAL_SUPPORT"
    elif recommended:
        final_status = "M33A_DISTINCT_TEMPORAL_INFORMATION_IDENTIFIED"
    elif any_residual:
        final_status = "M33A_LIMITED_TEMPORAL_INFORMATION_IDENTIFIED"
    else:
        final_status = "M33A_TEMPORAL_INFORMATION_ALREADY_REPRESENTED"

    # Executive text.
    n_pairs = len(primary_pairs)
    cov7 = primary_pair_coverage_7d
    strongest_pair = max(pair_order, key=lambda p: int(cov7[p]["n_baseline_matched_and_followup"]))
    strong_count = int(cov7[strongest_pair]["n_baseline_matched_and_followup"])
    max_repeated_pair = max(pair_order, key=lambda p: int(cov7[p]["n_sufficient_repeated_states"]))
    max_repeated = int(cov7[max_repeated_pair]["n_sufficient_repeated_states"])
    triple_summary = {
        tid: {
            "tol7_ge1": triple_coverage[tid]["by_tolerance"].get("7", {}).get("n_at_least_1_matched"),
            "tol7_ge3": triple_coverage[tid]["by_tolerance"].get("7", {}).get("n_at_least_3_matched"),
            "tol7_repeated": triple_coverage[tid]["by_tolerance"].get("7", {}).get("n_sufficient_repeated_states"),
        }
        for tid in triple_coverage
    }
    exec_text = (
        f"Outcome-blind audit of 974 frozen development patients. Primary 7-day coverage is highest for "
        f"{strongest_pair} ({strong_count} patients with baseline matched + follow-up) and repeated-state support "
        f"is highest for {max_repeated_pair} ({max_repeated} patients with >=3 states and >=2 positive intervals). "
        f"Recommended concepts under predeclared outcome-free gates: {len(recommended)}. "
        f"Final status: {final_status}. This is representation-information evidence only, not prognostic utility."
    )
    if recommended:
        rec_text = (
            f"Under the predeclared outcome-free feasibility and ranking gates, {len(recommended)} concept/pair "
            "candidates merit consideration for a future separately authorized survival experiment. "
            "No survival model was fit and no performance claim is made."
        )
    else:
        rec_text = (
            "No proposed cross-modal temporal concept passes all predeclared feasibility, novelty, "
            "temporal-destruction and documentation-robustness gates. Recommend zero concepts for M33B "
            "unless the Architect explicitly re-scopes the investigation; do not proceed to a survival campaign."
        )

    # Runtime measurement.
    wall = time.perf_counter() - t0
    peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    runtime = {
        "wall_seconds": float(round(wall, 3)),
        "peak_rss_kib": peak_rss,
        "peak_rss_gib": float(peak_rss / (1024 * 1024)),
        "wall_budget_seconds": int(config["resource_limits"]["wall_budget_seconds"]),
        "max_cpu_threads": int(config["resource_limits"]["max_cpu_threads"]),
        "target_rss_gib": float(config["resource_limits"]["target_rss_gib"]),
        "hard_rss_gib": float(config["resource_limits"]["hard_rss_gib"]),
        "within_wall_budget": bool(wall <= float(config["resource_limits"]["wall_budget_seconds"])),
        "within_hard_rss_limit": bool(peak_rss / (1024 * 1024) <= float(config["resource_limits"]["hard_rss_gib"])),
    }

    # Assemble diagnostics JSON.
    diagnostics = {
        "schema_version": "m33a-information-diagnostics-v1",
        "milestone": "M33A",
        "date": config["date"],
        "starting_checkpoint": config["starting_checkpoint"],
        "config_sha256": config_sha,
        "final_status": final_status,
        "status_token": final_status,
        "outcome_blind": True,
        "outcomes_loaded": False,
        "no_patient_identifiers": True,
        "executive_conclusion": exec_text,
        "recommendation_text": rec_text,
        "membership_verification": membership_verification,
        "resource_limits": config["resource_limits"],
        "modality_metadata": {
            mid: {
                "key": m["key"], "label": m["label"], "table": m["table"],
                "day_column": m["day_column"], "unit": m["unit"],
                "direction_type": m["direction_type"], "orientation_sign": m["orientation_sign"],
                "eps_deadband": m["deadband"], "scale_population_sd": scales[mid],
            }
            for mid, m in modality_meta.items()
        },
        "timeline_resolution_stats": timeline["resolution_stats"],
        "timeline_support": timeline_support,
        "primary_pair_order": pair_order,
        "concept_order": concept_order,
        "primary_pair_coverage_7d": primary_pair_coverage_7d,
        "primary_pair_coverage_by_tolerance": primary_pair_coverage_by_tolerance,
        "triple_coverage": triple_coverage,
        "coverage_csv_rows": int(len(coverage_df)),
        "joint_change_support": joint_change_support,
        "signed_change_and_absolute_instability_summary": signed_instability_summary,
        "deadband_sensitivity": deadband_sensitivity,
        "tolerance_concept_sensitivity": tolerance_concept_sensitivity,
        "historical_novelty": historical_novelty_assessment(),
        "historical_novelty_summary": (
            "Historical implementations were inspected directly in M5, M8C.4, M16/M16.1, M25R, M27B, "
            "M31B and K06 source/config files. None implements temporally matched cross-modal change states, "
            "joint persistence/recovery/reversal, cross-modal change ordering or joint acceleration; K06's 79 "
            "temporal columns are independent per-modality summaries and M31B interactions are products of summaries."
        ),
        "redundancy_diagnostics": redundancy_diagnostics,
        "matched_summary_audits": matched_summary_audits,
        "matrix_rank_audit": matrix_rank_audit,
        "temporal_destruction": destruction,
        "schedule_sensitivity": schedule_sensitivity,
        "support_flags": support_flags,
        "shortlist_rubric": config["shortlist_rubric"],
        "shortlist": {
            "ranked_candidates": ranked[:50],
            "total_feasible_candidates": len(ranked),
            "recommended_concept_ids": [c["concept_id"] for c in recommended],
            "recommended_pair_concept_ids": [f"{c['pair_id']}:{c['concept_id']}" for c in recommended],
            "recommended_concepts": recommended_records,
        },
        "runtime": runtime,
    }
    # Privacy self-scan on aggregate payload.
    text_payload = canonical_json(jsonable(diagnostics))
    privacy_hits = re.findall(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])", text_payload)
    diagnostics["privacy_scan"] = {
        "standalone_16hex_identifier_hits": len(privacy_hits),
        "clean": len(privacy_hits) == 0,
        "aggregate_only": True,
    }

    # Write deliverables.
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    atomic_write_json(reports / "m33a_information_diagnostics.json", jsonable(diagnostics))
    shortlist_payload = {
        "schema_version": "m33a-shortlist-v1",
        "milestone": "M33A",
        "date": config["date"],
        "starting_checkpoint": config["starting_checkpoint"],
        "config_sha256": config_sha,
        "final_status": final_status,
        "status_token": final_status,
        "outcome_blind": True,
        "aggregate_only_no_patient_identifiers": True,
        "recommendation": rec_text,
        "max_recommended": config["shortlist_rubric"]["max_recommended"],
        "recommended_concept_ids": [c["concept_id"] for c in recommended],
        "recommended_pair_concept_ids": [f"{c['pair_id']}:{c['concept_id']}" for c in recommended],
        "recommended_concepts": recommended_records,
        "ranked_candidates_top": ranked[:25],
        "ranking_is_outcome_free": True,
        "no_prognostic_claim": True,
    }
    atomic_write_json(reports / "m33a_shortlist.json", jsonable(shortlist_payload))
    coverage_df.to_csv(reports / "m33a_temporal_coverage.csv", index=False, lineterminator="\n")
    # Markdown report uses diagnostics plus its own fields.
    diag_for_md = dict(diagnostics)
    diag_for_md["historical_novelty"] = diagnostics["historical_novelty"]
    md = generate_markdown_report(jsonable(diag_for_md))
    atomic_write_text(reports / "M33A_temporal_information_discovery.md", md)
    return diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args()
    result = run_analysis(
        repo_root=args.repo_root,
        data_root=args.data_root,
        config_path=args.config,
    )
    print(
        json.dumps(
            {
                "final_status": result["final_status"],
                "config_sha256": result["config_sha256"],
                "runtime": result["runtime"],
                "recommended_pair_concept_ids": result["shortlist"]["recommended_pair_concept_ids"],
                "privacy_scan": result["privacy_scan"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

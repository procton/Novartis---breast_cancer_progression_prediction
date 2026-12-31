"""M33B Stage A temporal feature reconstruction, controls and destruction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.factory import _patient_day_aggregate
from .config import (
    ALL_AVAILABILITY_COLUMNS,
    ALL_MARGINAL_COLUMNS,
    ALL_MODEL_FEATURE_COLUMNS,
    AVAILABILITY_COLUMNS_P01,
    AVAILABILITY_COLUMNS_P07,
    EXPECTED_CONCORDANCE_COLUMNS,
    FEATURE_EXCESS,
    FEATURE_P01,
    FEATURE_P07,
    MARGINAL_COLUMNS_P01,
    MARGINAL_COLUMNS_P07,
    SHORTLIST_FEATURES,
    sha256_text,
)

EPS_ECOG = 0.5
EPS_WEIGHT = 0.1


class M33BFeatureError(RuntimeError):
    """Invalid M33B temporal feature construction or support failure."""


# ---------------------------------------------------------------------------
# Accepted patient-day resolution and matching
# ---------------------------------------------------------------------------


def resolve_points_from_table(
    table: pd.DataFrame,
    day_column: str,
    measurement_column: str,
    aggregation: str,
    allowed_values: Sequence[str] | None = None,
) -> dict[str, list[tuple[float, float]]]:
    if table is None or len(table) == 0:
        return {}
    allowed = set(str(v) for v in allowed_values) if allowed_values else None
    grouped = _patient_day_aggregate(
        table, day_column, measurement_column, aggregation, allowed=allowed
    )
    if grouped.empty:
        return {}
    grouped = grouped.sort_values(["USUBJID", "day"], kind="mergesort")
    out: dict[str, list[tuple[float, float]]] = {}
    for pid, sub in grouped.groupby("USUBJID", sort=False):
        pts = []
        for d, v in zip(sub["day"].to_numpy(dtype=float), sub["value"].to_numpy(dtype=float)):
            if np.isfinite(d) and np.isfinite(v):
                pts.append((float(d), float(v)))
        if pts:
            out[str(pid)] = sorted(pts, key=lambda x: x[0])
    return out


def build_clean_modality_points(
    eco_table: pd.DataFrame,
    vs_table: pd.DataFrame,
) -> dict[str, dict[str, list[tuple[float, float]]]]:
    return {
        "M01": resolve_points_from_table(eco_table, "ECOGDAY", "ECOG", "ordinal_conflict", ["0", "1", "2", "3", "4"]),
        "M02": resolve_points_from_table(vs_table, "VSTESTDAY", "WEIGHT", "continuous_median"),
        "M03": resolve_points_from_table(vs_table, "VSTESTDAY", "HRTRATE", "continuous_median"),
    }


def split_obs(pts: Sequence[tuple[float, float]]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    base = [(float(d), float(v)) for d, v in pts if float(d) <= 0.0]
    post = [(float(d), float(v)) for d, v in pts if 0.0 < float(d) <= 99.0]
    return sorted(base, key=lambda x: x[0]), sorted(post, key=lambda x: x[0])


def pair_dp_match(
    a_obs: Sequence[tuple[float, float]],
    b_obs: Sequence[tuple[float, float]],
    tol: float,
) -> list[tuple[float, float, float, float]]:
    """Exact M33A deterministic max-cardinality min-separation one-to-one match."""
    n, m = len(a_obs), len(b_obs)
    if n == 0 or m == 0:
        return []
    dp = [[(0, 0.0, 0.0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    choice = [[0 for _ in range(m + 1)] for _ in range(n + 1)]

    def better(cand, cur) -> bool:
        if cand[0] != cur[0]:
            return cand[0] > cur[0]
        for idx in (1, 2, 3):
            if abs(cand[idx] - cur[idx]) > 1e-12:
                return cand[idx] < cur[idx]
        return False

    for i in range(1, n + 1):
        a_day, _ = a_obs[i - 1]
        for j in range(1, m + 1):
            b_day, _ = b_obs[j - 1]
            best = dp[i - 1][j]
            best_choice = 0
            cand_skip_b = dp[i][j - 1]
            if better(cand_skip_b, best):
                best = cand_skip_b
                best_choice = 1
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
    matches = []
    i, j = n, m
    while i > 0 and j > 0:
        c = choice[i][j]
        if c == 2:
            ad, av = a_obs[i - 1]
            bd, bv = b_obs[j - 1]
            matches.append((float(ad), float(av), float(bd), float(bv)))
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
    base_matches = pair_dp_match(a_base, b_base, tol)
    post_matches = pair_dp_match(a_post, b_post, tol)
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


# ---------------------------------------------------------------------------
# Scenario interval data
# ---------------------------------------------------------------------------


@dataclass
class PairIntervalData:
    offsets: np.ndarray  # length n_patients + 1
    dt: np.ndarray
    dA: np.ndarray
    dB: np.ndarray
    n_matched: np.ndarray
    matched_span: np.ndarray  # NaN when n_matched == 0, else >= 0
    j09_mask: np.ndarray | None = None  # P07 only, boolean per interval


@dataclass
class ScenarioTemporalData:
    scenario_id: str
    n_patients: int
    p01: PairIntervalData
    p07: PairIntervalData


def _build_pair_intervals(
    matches_by_pid: Mapping[str, Mapping[str, Any]],
    dev_ids: Sequence[str],
    *,
    pair_id: str,
) -> PairIntervalData:
    n = len(dev_ids)
    offsets = [0]
    dts: list[float] = []
    dAs: list[float] = []
    dBs: list[float] = []
    n_matched = np.zeros(n, dtype=np.int64)
    spans = np.full(n, np.nan, dtype=float)
    j09_mask: list[bool] = []
    for i, pid in enumerate(dev_ids):
        res = matches_by_pid[pid]
        ms = sorted(
            res["matches"],
            key=lambda m: ((float(m[1]) + float(m[3])) / 2.0, float(m[1]), float(m[3])),
        )
        n_matched[i] = len(ms)
        if len(ms) > 0:
            mids = [(float(m[1]) + float(m[3])) / 2.0 for m in ms]
            spans[i] = float(max(mids) - min(mids)) if len(ms) >= 2 else 0.0
        for k in range(1, len(ms)):
            t0 = (float(ms[k - 1][1]) + float(ms[k - 1][3])) / 2.0
            t1 = (float(ms[k][1]) + float(ms[k][3])) / 2.0
            if t1 <= t0:
                continue
            dA = float(ms[k][2]) - float(ms[k - 1][2])
            dB = float(ms[k][4]) - float(ms[k - 1][4])
            dts.append(float(t1 - t0))
            dAs.append(dA)
            dBs.append(dB)
            if pair_id == "P07":
                j09_mask.append(bool(np.isfinite(dA) and np.isfinite(dB) and abs(dA) > 0.0 and abs(dB) > 0.0))
        offsets.append(len(dts))
    return PairIntervalData(
        offsets=np.asarray(offsets, dtype=np.int64),
        dt=np.asarray(dts, dtype=float),
        dA=np.asarray(dAs, dtype=float),
        dB=np.asarray(dBs, dtype=float),
        n_matched=n_matched,
        matched_span=spans,
        j09_mask=np.asarray(j09_mask, dtype=bool) if pair_id == "P07" else None,
    )


def build_scenario_temporal_data(
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    dev_ids: Sequence[str],
    *,
    scenario_id: str,
    tolerance: float = 7.0,
) -> ScenarioTemporalData:
    matches_p01 = {
        pid: match_pair_patient(points["M01"].get(pid, []), points["M02"].get(pid, []), tolerance)
        for pid in dev_ids
    }
    matches_p07 = {
        pid: match_pair_patient(points["M02"].get(pid, []), points["M03"].get(pid, []), tolerance)
        for pid in dev_ids
    }
    return ScenarioTemporalData(
        scenario_id=str(scenario_id),
        n_patients=len(dev_ids),
        p01=_build_pair_intervals(matches_p01, dev_ids, pair_id="P01"),
        p07=_build_pair_intervals(matches_p07, dev_ids, pair_id="P07"),
    )


def coverage_counts(points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
                    dev_ids: Sequence[str], tolerance: float = 7.0) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for pair_id, ma, mb in (("P01", "M01", "M02"), ("P07", "M02", "M03")):
        n1 = n2 = n3 = basefu = matched_basefu = rep = 0
        for pid in dev_ids:
            res = match_pair_patient(points[ma].get(pid, []), points[mb].get(pid, []), tolerance)
            n = len(res["matches"])
            n1 += int(n >= 1)
            n2 += int(n >= 2)
            n3 += int(n >= 3)
            base_ok = bool(res["baseline_exists_a"] and res["baseline_exists_b"])
            basefu += int(base_ok and len(res["post_matches"]) >= 1)
            matched_basefu += int(len(res["baseline_matches"]) >= 1 and len(res["post_matches"]) >= 1)
            mids = sorted((float(m[1]) + float(m[3])) / 2.0 for m in res["matches"])
            intervals = sum(1 for i in range(1, len(mids)) if mids[i] - mids[i - 1] > 0.0)
            rep += int(len(mids) >= 3 and intervals >= 2)
        out[pair_id] = {
            "n_at_least_1_matched": int(n1),
            "n_at_least_2_matched": int(n2),
            "n_at_least_3_matched": int(n3),
            "n_baseline_and_aligned_followup": int(basefu),
            "n_baseline_matched_and_followup": int(matched_basefu),
            "n_sufficient_repeated_states": int(rep),
        }
    return out


# ---------------------------------------------------------------------------
# Feature computation from interval data
# ---------------------------------------------------------------------------


def _pair_arrays(data: PairIntervalData, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    st = data.offsets[:-1]
    en = data.offsets[1:]
    counts = en - st
    return st, en, counts


def _marginal_features(dA: np.ndarray, dB: np.ndarray, offsets: np.ndarray, n: int, prefix_a: str, prefix_b: str) -> dict[str, np.ndarray]:
    names_a = [
        f"{prefix_a}_marginal_mean_signed_change", f"{prefix_a}_marginal_mean_abs_change",
        f"{prefix_a}_marginal_prop_positive", f"{prefix_a}_marginal_prop_negative",
    ]
    names_b = [
        f"{prefix_b}_marginal_mean_signed_change", f"{prefix_b}_marginal_mean_abs_change",
        f"{prefix_b}_marginal_prop_positive", f"{prefix_b}_marginal_prop_negative",
    ]
    out = {name: np.full(n, np.nan, dtype=float) for name in names_a + names_b}
    for i in range(n):
        a = dA[offsets[i]:offsets[i + 1]]
        b = dB[offsets[i]:offsets[i + 1]]
        if len(a) == 0:
            continue
        for names, arr in ((names_a, a), (names_b, b)):
            out[names[0]][i] = float(np.mean(arr))
            out[names[1]][i] = float(np.mean(np.abs(arr)))
            out[names[2]][i] = float(np.mean(arr > 0.0))
            out[names[3]][i] = float(np.mean(arr < 0.0))
    return out



def j09_concordance_from_changes(d_weight: np.ndarray, d_hr: np.ndarray) -> float:
    """M33A P07:J09 concordance on intervals where both changes are nonzero."""
    w = np.asarray(d_weight, dtype=float)
    h = np.asarray(d_hr, dtype=float)
    m = np.isfinite(w) & np.isfinite(h) & (np.abs(w) > 0.0) & (np.abs(h) > 0.0)
    if not np.any(m):
        return float("nan")
    return float(np.mean(np.sign(w[m]) == np.sign(h[m])))


def j09_excess_from_changes(d_weight: np.ndarray, d_hr: np.ndarray) -> tuple[float, dict[str, float | bool | int]]:
    """Return P07:J09_EXCESS and diagnostics; requires at least two eligible intervals."""
    w = np.asarray(d_weight, dtype=float)
    h = np.asarray(d_hr, dtype=float)
    m = np.isfinite(w) & np.isfinite(h) & (np.abs(w) > 0.0) & (np.abs(h) > 0.0)
    n = int(np.sum(m))
    if n < 2:
        return float("nan"), {"m": n, "c_obs": float("nan"), "c_exp": float("nan"), "pW": float("nan"), "pH": float("nan"), "constant_flag": False}
    sw = np.sign(w[m])
    sh = np.sign(h[m])
    c_obs = float(np.mean(sw == sh))
    pw = float(np.mean(sw > 0.0))
    ph = float(np.mean(sh > 0.0))
    c_exp = float(pw * ph + (1.0 - pw) * (1.0 - ph))
    const_w = bool(np.all(sw > 0.0) or np.all(sw < 0.0))
    const_h = bool(np.all(sh > 0.0) or np.all(sh < 0.0))
    if const_w or const_h:
        val = 0.0
    else:
        val = float(c_obs - c_exp)
    return val, {"m": n, "c_obs": c_obs, "c_exp": c_exp, "pW": pw, "pH": ph, "constant_flag": bool(const_w or const_h)}

def _feature_matrix_base_from_data(
    data: ScenarioTemporalData,
    *,
    n: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute all static features except scale-dependent P07_J10."""
    out: dict[str, np.ndarray] = {c: np.full(n, np.nan, dtype=float) for c in ALL_MODEL_FEATURE_COLUMNS}
    diag: dict[str, np.ndarray] = {
        "P07_J09_m": np.zeros(n, dtype=np.int64),
        "P07_J09_mask_count": np.zeros(n, dtype=np.int64),
        "P07_excess_m": np.zeros(n, dtype=np.int64),
        "P07_excess_variation_both": np.zeros(n, dtype=np.int64),
        "P07_excess_constant_flag": np.zeros(n, dtype=np.int64),
        "P07_excess_nonzero": np.zeros(n, dtype=np.int64),
        "P07_J10_n_intervals": np.zeros(n, dtype=np.int64),
        "P01_intervals": np.zeros(n, dtype=np.int64),
        "P07_intervals": np.zeros(n, dtype=np.int64),
    }
    # P01 directional binary concepts
    p01 = data.p01
    for i in range(n):
        a = p01.dA[p01.offsets[i]:p01.offsets[i + 1]]  # ECOG change
        b = p01.dB[p01.offsets[i]:p01.offsets[i + 1]]  # weight change
        m = len(a)
        diag["P01_intervals"][i] = m
        if m == 0:
            continue
        ori_ecog = a  # sign +1
        ori_weight = -b  # sign -1 hypothesis
        out["P01_J11"][i] = float(
            np.any(((ori_ecog > 0.0) & (np.abs(ori_weight) <= EPS_WEIGHT))
                   | ((ori_weight > 0.0) & (np.abs(ori_ecog) <= EPS_ECOG)))
        )
        out["P01_J03"][i] = float(
            np.any(((ori_ecog > 0.0) & (ori_weight < 0.0))
                   | ((ori_ecog < 0.0) & (ori_weight > 0.0)))
        )
        out["P01_J01"][i] = float(np.any((ori_ecog > 0.0) & (ori_weight > 0.0)))
    out.update(_marginal_features(data.p01.dA, data.p01.dB, data.p01.offsets, n, "P01_ecog", "P01_weight"))

    # P07 J09, excess, marginal
    p07 = data.p07
    mask = p07.j09_mask if p07.j09_mask is not None else np.zeros(len(p07.dA), dtype=bool)
    mp = mask.copy()
    for i in range(n):
        sl = slice(p07.offsets[i], p07.offsets[i + 1])
        wa = p07.dA[sl]
        hb = p07.dB[sl]
        m = len(wa)
        diag["P07_intervals"][i] = m
        diag["P07_J10_n_intervals"][i] = m
        msk = mp[sl]
        mc = int(np.sum(msk))
        diag["P07_J09_mask_count"][i] = mc
        diag["P07_J09_m"][i] = mc
        if mc > 0:
            sw = np.sign(wa[msk])
            sh = np.sign(hb[msk])
            out["P07_J09"][i] = float(np.mean(sw == sh))
        if mc >= 2:
            diag["P07_excess_m"][i] = mc
            sw = np.sign(wa[msk])
            sh = np.sign(hb[msk])
            c_obs = float(np.mean(sw == sh))
            pw = float(np.mean(sw > 0.0))
            ph = float(np.mean(sh > 0.0))
            c_exp = pw * ph + (1.0 - pw) * (1.0 - ph)
            out["P07_marginal_expected_concordance"][i] = c_exp
            out["P07_marginal_prop_weight_positive"][i] = pw
            out["P07_marginal_prop_hr_positive"][i] = ph
            const_w = bool(np.all(sw > 0.0) or np.all(sw < 0.0))
            const_h = bool(np.all(sh > 0.0) or np.all(sh < 0.0))
            if const_w or const_h:
                out[FEATURE_EXCESS][i] = 0.0
                diag["P07_excess_constant_flag"][i] = 1
            else:
                out[FEATURE_EXCESS][i] = float(c_obs - c_exp)
                diag["P07_excess_variation_both"][i] = 1
            if np.isfinite(out[FEATURE_EXCESS][i]) and abs(out[FEATURE_EXCESS][i]) > 1e-15:
                diag["P07_excess_nonzero"][i] = 1
    out.update(_marginal_features(data.p07.dA, data.p07.dB, data.p07.offsets, n, "P07_weight", "P07_hr"))

    # Availability features
    for pair_id, pdata, cols in (
        ("P01", data.p01, AVAILABILITY_COLUMNS_P01),
        ("P07", data.p07, AVAILABILITY_COLUMNS_P07),
    ):
        st, en, counts = _pair_arrays(pdata, n)
        for i in range(n):
            if pdata.n_matched[i] <= 0:
                continue
            out[cols[0]][i] = float(pdata.n_matched[i])
            out[cols[1]][i] = float(counts[i])
            if pair_id == "P01":
                finite = sum(np.isfinite(out[c][i]) for c in FEATURE_P01)
                denom = 3.0
            else:
                finite = sum(np.isfinite(out[c][i]) for c in FEATURE_P07)
                denom = 2.0
            out[cols[2]][i] = float(finite / denom)
            out[cols[3]][i] = float(pdata.matched_span[i]) if np.isfinite(pdata.matched_span[i]) else np.nan
    # P07_J10 left NaN here; filled per training scale.
    df = pd.DataFrame({c: out[c] for c in ALL_MODEL_FEATURE_COLUMNS})
    return df, diag


def compute_p07_j10_from_flat(
    offsets: np.ndarray,
    d_weight: np.ndarray,
    d_hr: np.ndarray,
    n: int,
    scale_weight: float,
    scale_hr: float,
) -> np.ndarray:
    res = np.full(n, np.nan, dtype=float)
    if not (np.isfinite(scale_weight) and scale_weight > 0 and np.isfinite(scale_hr) and scale_hr > 0):
        raise M33BFeatureError("Invalid measurement scales for P07_J10")
    if len(d_weight) == 0:
        return res
    mag = np.sqrt((d_weight / scale_weight) ** 2 + (d_hr / scale_hr) ** 2)
    counts = np.diff(offsets)
    idx = np.where(counts > 0)[0]
    if len(idx) == 0:
        return res
    starts = offsets[idx]
    sums = np.add.reduceat(mag, starts)
    res[idx] = sums / counts[idx]
    return res


def fill_scale_dependent_features(
    data: ScenarioTemporalData,
    base_frame: pd.DataFrame,
    *,
    scale_weight: float,
    scale_hr: float,
) -> pd.DataFrame:
    out = base_frame.copy(deep=True)
    out["P07_J10"] = compute_p07_j10_from_flat(
        data.p07.offsets, data.p07.dA, data.p07.dB, data.n_patients, scale_weight, scale_hr
    )
    return out


def build_base_feature_table(
    data: ScenarioTemporalData,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    return _feature_matrix_base_from_data(data, n=data.n_patients)


def compute_clean_measurement_scales(
    points: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    train_ids: Sequence[str],
) -> dict[str, float]:
    out = {}
    for key, mid in (("weight", "M02"), ("heart_rate", "M03")):
        vals = []
        for pid in train_ids:
            vals.extend(float(v) for _, v in points[mid].get(str(pid), []) if np.isfinite(v))
        arr = np.asarray(vals, dtype=float)
        sd = float(np.std(arr, ddof=0)) if arr.size > 1 else 1.0
        if not np.isfinite(sd) or sd <= 0.0:
            sd = 1.0
        out[key] = sd
    return out


# ---------------------------------------------------------------------------
# Interval-level temporal destruction
# ---------------------------------------------------------------------------


def _destruction_seed_for_patient(seed_k: int, pair_id: str, pid: str) -> int:
    return int(sha256_text(f"{seed_k}:{pair_id}:{pid}")[:16], 16) % (2**63 - 1)


def _destruction_permutation(seed_k: int, pair_id: str, pid: str, m: int) -> np.ndarray:
    if m <= 1:
        return np.arange(m, dtype=np.int64)
    seed = _destruction_seed_for_patient(seed_k, pair_id, pid)
    return np.asarray(np.random.default_rng(seed).permutation(m), dtype=np.int64)


def destroyed_feature_tensor(
    data: ScenarioTemporalData,
    dev_ids: Sequence[str],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute interval-level destroyed features for 20 realizations.

    Returns independent-of-scale destroyed features for P07_J09, P01_J11,
    P01_J03, P01_J01, plus changed P07 choices for later scale-dependent P07_J10
    computation, and marginal-preservation diagnostics.
    """
    n = data.n_patients
    nr = int(config["temporal_destruction"]["realizations"])
    seed_base = int(config["temporal_destruction"]["seed_base"])
    seed_step = int(config["temporal_destruction"]["seed_step"])
    feats = {
        "P07_J09": np.full((nr, n), np.nan, dtype=float),
        "P01_J11": np.full((nr, n), np.nan, dtype=float),
        "P01_J03": np.full((nr, n), np.nan, dtype=float),
        "P01_J01": np.full((nr, n), np.nan, dtype=float),
    }
    p07_changed_side = np.zeros((nr,), dtype=np.int64)
    for k in range(nr):
        p07_changed_side[k] = 0 if (k % 2 == 0) else 1  # 0=A weight, 1=B HR
    # Store changed P07 chosen-modality changes flattened for J10 scale computation.
    p07_changed = np.empty((nr, len(data.p07.dA)), dtype=float)
    # Also store both? unchanged side original is available in data.p07.
    diagnostics = {
        "patients_pair_ge2_intervals": {"P01": int(np.sum(np.diff(data.p01.offsets) >= 2)),
                                        "P07": int(np.sum(np.diff(data.p07.offsets) >= 2))},
        "patients_pair_ge2_either": int(np.sum(
            (np.diff(data.p01.offsets) >= 2) | (np.diff(data.p07.offsets) >= 2)
        )),
        "patients_unchanged_all_realizations": 0,
        "marginal_preservation_violations": 0,
        "identity_permutation_count": 0,
        "m_lt2_patient_realization_count": 0,
    }
    p01_orig = (data.p01.dA.copy(), data.p01.dB.copy())
    p07_orig = (data.p07.dA.copy(), data.p07.dB.copy())
    p07_mask = data.p07.j09_mask if data.p07.j09_mask is not None else np.zeros(len(data.p07.dA), dtype=bool)
    any_changed = np.zeros(n, dtype=bool)
    for k in range(nr):
        seed_k = seed_base + seed_step * k
        p01_changed = k % 2 == 0  # even permute first modality A=ECOG, odd permute B=weight? use pair choice same rule first/second
        p07_change_first = (k % 2 == 0)  # P07 first=A weight, second=B HR
        for i, pid in enumerate(dev_ids):
            # P01
            sl1 = slice(data.p01.offsets[i], data.p01.offsets[i + 1])
            a = data.p01.dA[sl1]
            b = data.p01.dB[sl1]
            m = len(a)
            if m >= 2:
                if p01_changed:
                    perm = _destruction_permutation(seed_k, "P01_A", pid, m)
                    a2, b2 = a[perm], b
                else:
                    perm = _destruction_permutation(seed_k, "P01_B", pid, m)
                    a2, b2 = a, b[perm]
                if np.array_equal(perm, np.arange(m)):
                    diagnostics["identity_permutation_count"] += 1
                # exact marginal preservation checks
                if not (np.array_equal(np.sort(a2), np.sort(a)) and np.array_equal(np.sort(b2), np.sort(b))):
                    diagnostics["marginal_preservation_violations"] += 1
                ori_ecog = a2
                ori_weight = -b2
                j11 = float(np.any(((ori_ecog > 0.0) & (np.abs(ori_weight) <= EPS_WEIGHT))
                                   | ((ori_weight > 0.0) & (np.abs(ori_ecog) <= EPS_ECOG))))
                j03 = float(np.any(((ori_ecog > 0.0) & (ori_weight < 0.0))
                                   | ((ori_ecog < 0.0) & (ori_weight > 0.0))))
                j01 = float(np.any((ori_ecog > 0.0) & (ori_weight > 0.0)))
                feats["P01_J11"][k, i] = j11
                feats["P01_J03"][k, i] = j03
                feats["P01_J01"][k, i] = j01
                if k == 0:
                    pass
                orig_oe = a
                orig_ow = -b
                o_j11 = float(np.any(((orig_oe > 0.0) & (np.abs(orig_ow) <= EPS_WEIGHT)) | ((orig_ow > 0.0) & (np.abs(orig_oe) <= EPS_ECOG))))
                o_j03 = float(np.any(((orig_oe > 0.0) & (orig_ow < 0.0)) | ((orig_oe < 0.0) & (orig_ow > 0.0))))
                o_j01 = float(np.any((orig_oe > 0.0) & (orig_ow > 0.0)))
                if j11 != o_j11 or j03 != o_j03 or j01 != o_j01:
                    any_changed[i] = True
            elif m == 1:
                diagnostics["m_lt2_patient_realization_count"] += 1
                a2, b2 = a, b
                ori_ecog, ori_weight = a2, -b2
                feats["P01_J11"][k, i] = float(np.any(((ori_ecog > 0.0) & (np.abs(ori_weight) <= EPS_WEIGHT))
                                                      | ((ori_weight > 0.0) & (np.abs(ori_ecog) <= EPS_ECOG))))
                feats["P01_J03"][k, i] = float(np.any(((ori_ecog > 0.0) & (ori_weight < 0.0))
                                                      | ((ori_ecog < 0.0) & (ori_weight > 0.0))))
                feats["P01_J01"][k, i] = float(np.any((ori_ecog > 0.0) & (ori_weight > 0.0)))
            # P07
            sl7 = slice(data.p07.offsets[i], data.p07.offsets[i + 1])
            w = data.p07.dA[sl7]
            h = data.p07.dB[sl7]
            m7 = len(w)
            if m7 >= 2:
                if p07_change_first:
                    perm7 = _destruction_permutation(seed_k, "P07_A", pid, m7)
                    w2, h2 = w[perm7], h
                    p07_changed[k, sl7] = w2
                else:
                    perm7 = _destruction_permutation(seed_k, "P07_B", pid, m7)
                    w2, h2 = w, h[perm7]
                    p07_changed[k, sl7] = h2
                if np.array_equal(perm7, np.arange(m7)):
                    diagnostics["identity_permutation_count"] += 1
                if not (np.array_equal(np.sort(w2), np.sort(w)) and np.array_equal(np.sort(h2), np.sort(h))):
                    diagnostics["marginal_preservation_violations"] += 1
                msk = p07_mask[sl7]
                if np.any(msk):
                    sw = np.sign(w2[msk])
                    sh = np.sign(h2[msk])
                    val = float(np.mean(sw == sh))
                    feats["P07_J09"][k, i] = val
                    orig = -999.0
                    if np.any(msk):
                        sw0 = np.sign(w[msk]); sh0 = np.sign(h[msk])
                        orig = float(np.mean(sw0 == sh0))
                    if abs(val - orig) > 1e-15:
                        any_changed[i] = True
            elif m7 == 1:
                diagnostics["m_lt2_patient_realization_count"] += 1
                w2, h2 = w, h
                p07_changed[k, sl7] = w2 if p07_change_first else h2
                msk = p07_mask[sl7]
                if np.any(msk):
                    feats["P07_J09"][k, i] = float(np.mean(np.sign(w2[msk]) == np.sign(h2[msk])))
            else:
                diagnostics["m_lt2_patient_realization_count"] += 1
    diagnostics["patients_unchanged_all_realizations"] = int(np.sum(~any_changed))
    diagnostics["patients_genuinely_altered"] = int(np.sum(any_changed))
    # exact marginal aggregate preservation checks on clean scenario across all patients
    # Check global per-pair multiset and sign/mean/abs preservation for all realizations.
    # Since each patient slice is a permutation, these identities hold exactly.
    return {
        "features": feats,
        "p07_changed": p07_changed,
        "p07_changed_side": p07_changed_side,
        "diagnostics": diagnostics,
    }


def compute_destroyed_p07_j10(
    data: ScenarioTemporalData,
    destroyed: Mapping[str, Any],
    scale_weight: float,
    scale_hr: float,
) -> np.ndarray:
    nr = destroyed["p07_changed"].shape[0]
    n = data.n_patients
    out = np.full((nr, n), np.nan, dtype=float)
    for k in range(nr):
        if destroyed["p07_changed_side"][k] == 0:
            dw = destroyed["p07_changed"][k]
            dh = data.p07.dB
        else:
            dw = data.p07.dA
            dh = destroyed["p07_changed"][k]
        out[k] = compute_p07_j10_from_flat(
            data.p07.offsets, dw, dh, n, scale_weight, scale_hr
        )
    return out


def feature_matrix_from_destroyed_realization(
    scenario_data: ScenarioTemporalData,
    destroyed: Mapping[str, Any],
    realization: int,
    *,
    scale_weight: float,
    scale_hr: float,
) -> pd.DataFrame:
    n = scenario_data.n_patients
    p07_changed = destroyed["p07_changed"]
    if destroyed["p07_changed_side"][realization] == 0:
        dw = p07_changed[realization]
        dh = scenario_data.p07.dB
    else:
        dw = scenario_data.p07.dA
        dh = p07_changed[realization]
    j10 = compute_p07_j10_from_flat(
        scenario_data.p07.offsets, dw, dh, n, scale_weight, scale_hr
    )
    return pd.DataFrame({
        "P07_J09": destroyed["features"]["P07_J09"][realization],
        "P07_J10": j10,
        "P01_J11": destroyed["features"]["P01_J11"][realization],
        "P01_J03": destroyed["features"]["P01_J03"][realization],
        "P01_J01": destroyed["features"]["P01_J01"][realization],
    })


# ---------------------------------------------------------------------------
# Support diagnostics
# ---------------------------------------------------------------------------


def clean_feature_support_report(
    *,
    base_frame: pd.DataFrame,
    diag: Mapping[str, np.ndarray],
    config: Mapping[str, Any],
    coverage: Mapping[str, Any],
) -> dict[str, Any]:
    def dist(values: np.ndarray) -> dict[str, Any]:
        arr = np.asarray(values, dtype=float)
        fin = arr[np.isfinite(arr)]
        if len(fin) == 0:
            return {"n": 0}
        qs = np.quantile(fin, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
        return {
            "n": int(len(fin)), "mean": float(np.mean(fin)),
            "std": float(np.std(fin, ddof=1)) if len(fin) > 1 else 0.0,
            "min": float(qs[0]), "p05": float(qs[1]), "p25": float(qs[2]),
            "median": float(qs[3]), "p75": float(qs[4]), "p95": float(qs[5]),
            "max": float(qs[6]), "iqr": float(qs[4] - qs[2]),
            "unique_count": int(len(np.unique(np.round(fin, 10)))),
            "nonzero_count": int(np.sum(np.abs(fin) > 1e-15)),
        }
    feature_support = {}
    for c in ("P07_J09", "P07_J10", "P01_J11", "P01_J03", "P01_J01", FEATURE_EXCESS):
        arr = base_frame[c].to_numpy(dtype=float)
        feature_support[c] = dist(arr)
    # M33A expected support checks
    expected = config["m33a_reference_contract"]["expected_feature_support"]
    checks = {}
    for c, exp in expected.items():
        arr = base_frame[c].to_numpy(dtype=float)
        nonmissing = int(np.sum(np.isfinite(arr)))
        nontrivial = int(np.sum((arr == 1.0) | ((c in ("P07_J09", "P07_J10")) & np.isfinite(arr)))) if c in ("P01_J11", "P01_J03", "P01_J01") else int(np.sum(np.isfinite(arr)))
        if c == "P07_J10":
            nontrivial = int(np.sum(np.isfinite(arr) & (arr > 0.0)))
        elif c == "P07_J09":
            nontrivial = int(np.sum(np.isfinite(arr)))
        checks[c] = {
            "expected_nonmissing": int(exp["nonmissing"]),
            "observed_nonmissing": nonmissing,
            "nonmissing_match": bool(nonmissing == int(exp["nonmissing"])),
            "expected_nontrivial": int(exp["nontrivial"]),
            "observed_nontrivial": nontrivial,
            "nontrivial_match": bool(nontrivial == int(exp["nontrivial"])),
        }
    cov_checks = {}
    for pid, exp in config["m33a_reference_contract"]["expected_pair_coverage_7d"].items():
        cov_checks[pid] = {
            k: {"expected": int(v), "observed": int(coverage[pid][k]), "match": bool(int(coverage[pid][k]) == int(v))}
            for k, v in exp.items()
        }
    # J09 distribution by eligible intervals
    j09 = base_frame["P07_J09"].to_numpy(dtype=float)
    finite_j09 = np.isfinite(j09)
    j09_dist = {
        "n_computable": int(np.sum(finite_j09)),
        "count_equal_0": int(np.sum(finite_j09 & (j09 == 0.0))),
        "count_between_0_and_1": int(np.sum(finite_j09 & (j09 > 0.0) & (j09 < 1.0))),
        "count_equal_1": int(np.sum(finite_j09 & (j09 == 1.0))),
        "eligible_intervals_distribution_computable": {},
        "eligible_intervals_distribution_all_matched": {},
    }
    m_j09 = diag["P07_J09_mask_count"]
    for mval in sorted(set(int(x) for x in m_j09.tolist())):
        mask = (m_j09 == mval) & finite_j09
        j09_dist["eligible_intervals_distribution_computable"][str(mval)] = int(np.sum(mask))
    for mval in sorted(set(int(x) for x in m_j09.tolist())):
        j09_dist["eligible_intervals_distribution_all_matched"][str(mval)] = int(np.sum(m_j09 == mval))
    # Excess support diagnostics
    excess = base_frame[FEATURE_EXCESS].to_numpy(dtype=float)
    excess_fin = np.isfinite(excess)
    m_ex = diag["P07_excess_m"]
    gate = config["features"]["excess_concordance_support_gate"]
    excess_dist = {
        "n_patients_ge2_eligible_intervals": int(np.sum(m_ex >= 2)),
        "n_patients_variation_both_sign_sequences": int(np.sum(diag["P07_excess_variation_both"] == 1)),
        "n_patients_constant_sequence_flag": int(np.sum(diag["P07_excess_constant_flag"] == 1)),
        "n_patients_nonzero_excess": int(np.sum(excess_fin & (np.abs(excess) > 1e-15))),
        "n_patients_excess_finite": int(np.sum(excess_fin)),
        "unique_value_count": int(len(np.unique(np.round(excess[excess_fin], 10)))) if np.any(excess_fin) else 0,
        "distribution_by_eligible_interval_count": {},
        "support_gate": {
            "min_patients_ge2": int(gate["min_patients_at_least_two_eligible_intervals"]),
            "min_nonzero": int(gate["min_patients_nonzero_excess"]),
            "passes": bool(
                int(np.sum(m_ex >= 2)) >= int(gate["min_patients_at_least_two_eligible_intervals"])
                and int(np.sum(excess_fin & (np.abs(excess) > 1e-15))) >= int(gate["min_patients_nonzero_excess"])
            ),
        },
    }
    for mval in sorted(set(int(x) for x in m_ex.tolist())):
        mask = (m_ex == mval)
        sub = excess[mask & excess_fin]
        excess_dist["distribution_by_eligible_interval_count"][str(mval)] = {
            "n_patients": int(np.sum(mask)),
            "n_finite": int(np.sum(mask & excess_fin)),
            "n_nonzero": int(np.sum(mask & excess_fin & (np.abs(excess) > 1e-15))),
            "mean": float(np.mean(sub)) if len(sub) else None,
            "std": float(np.std(sub, ddof=1)) if len(sub) > 1 else (0.0 if len(sub) == 1 else None),
            "min": float(np.min(sub)) if len(sub) else None,
            "max": float(np.max(sub)) if len(sub) else None,
        }
    all_expected_match = all(
        all(v["match"] for v in cov_checks[pid].values()) for pid in cov_checks
    ) and all(
        v["nonmissing_match"] and v["nontrivial_match"] for v in checks.values()
    )
    return {
        "coverage": coverage,
        "coverage_checks": cov_checks,
        "feature_support": feature_support,
        "m33a_feature_checks": checks,
        "j09_distribution": j09_dist,
        "j09_excess_support": excess_dist,
        "all_m33a_support_reproduced": bool(all_expected_match),
        "note": "M33A J10 values used development-wide scales; M33B support reproduction checks only computability/nontrivial counts. M33B survival features always refit scales on outer-training partitions only.",
    }

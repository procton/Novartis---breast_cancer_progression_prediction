"""M26X Phase IV: development-only information / coverage audit with a PRE-DECLARED descriptor panel.

No model is fitted and no descriptor is selected from outcomes: the panel below was fixed before any outcome
association was computed, every descriptor is reported, and each is a deterministic patient-local function of
Day<=99 information (Day-0 baseline rule: latest distinct day <= 0; latest = last day <= 99; change needs both
endpoints on distinct days).  Reported quantity: univariate Harrell C of the descriptor (higher value =
earlier progression) on the 974-patient development population, with a patient bootstrap SE (B=300, seed 7).
Committed output is aggregate only.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dev_population import DevPopulation  # noqa: E402


def num(s):
    return pd.to_numeric(s.replace("", np.nan), errors="coerce")


def patient_series(tab, daycol, valcol, ids):
    """Per-patient (baseline<=0, latest<=99, first_post>0, n_post, last_day) with same-day median."""
    t = tab[["USUBJID", daycol, valcol]].copy()
    t["d"] = num(t[daycol])
    t["v"] = num(t[valcol])
    t = t.dropna(subset=["d", "v"])
    t = t[t["d"] <= 99]
    day_med = t.groupby(["USUBJID", "d"], as_index=False)["v"].median()
    out = {}
    for u, g in day_med.groupby("USUBJID"):
        g = g.sort_values("d")
        d, v = g["d"].to_numpy(), g["v"].to_numpy()
        pre = d <= 0
        post = d > 0
        base = v[pre][-1] if pre.any() else np.nan
        base_day = d[pre][-1] if pre.any() else np.nan
        latest = v[-1]
        latest_day = d[-1]
        first_post = v[post][0] if post.any() else np.nan
        out[u] = dict(base=base, base_day=base_day, latest=latest, latest_day=latest_day, first_post=first_post, n_post=int(post.sum()),
                      last_post_day=float(d[post][-1]) if post.any() else np.nan, max_post=float(v[post].max()) if post.any() else np.nan,
                      min_post=float(v[post].min()) if post.any() else np.nan)
    df = pd.DataFrame.from_dict(out, orient="index").reindex(ids)
    df["n_post"] = df["n_post"].fillna(0)
    return df


def main(out_path):
    t0 = time.perf_counter()
    dp = DevPopulation()
    ids = dp.ids
    T, E = dp.time, dp.event
    desc = {}
    meta = {}

    # --- ECOG -------------------------------------------------------------------------------
    ec = patient_series(dp.supp["ECOG"], "ECOGDAY", "ECOG", ids)
    desc["ECOG_baseline"] = ec["base"].to_numpy()
    desc["ECOG_latest_le99"] = ec["latest"].to_numpy()
    chg = np.where((ec["latest_day"] > ec["base_day"]), ec["latest"] - ec["base"], np.nan)
    desc["ECOG_change_latest_minus_baseline"] = chg
    desc["ECOG_worst_post_minus_baseline"] = (ec["max_post"] - ec["base"]).to_numpy()
    desc["ECOG_n_post_visits(MONITORING)"] = np.where(ec["base"].notna(), ec["n_post"], np.nan)
    desc["ECOG_last_post_visit_day(MONITORING)"] = ec["last_post_day"].to_numpy()
    # --- weight / heart rate ------------------------------------------------------------------
    for name, col in (("WEIGHT", "WEIGHT"), ("HRTRATE", "HRTRATE"), ("SYSBP", "SYSBP")):
        s = patient_series(dp.supp["VS"], "VSTESTDAY", col, ids)
        desc[f"{name}_baseline"] = s["base"].to_numpy()
        ch = np.where(s["latest_day"] > s["base_day"], s["latest"] - s["base"], np.nan)
        desc[f"{name}_change"] = ch
        if name == "WEIGHT":
            desc["WEIGHT_pct_change"] = 100.0 * ch / s["base"].to_numpy()
            desc["VS_n_post_visits(MONITORING)"] = np.where(s["base"].notna(), s["n_post"], np.nan)
    # --- QoL ------------------------------------------------------------------------------------
    for tab, col, nm in (("QS1", "SCORE1", "QLQ_global_health"), ("QS1", "SCORE3", "QLQ_symptom_burden"), ("QS2", "SCORE4", "BR23_symptoms")):
        s = patient_series(dp.supp[tab], "QSDAY", col, ids)
        desc[f"{nm}_baseline"] = s["base"].to_numpy()
        desc[f"{nm}_latest_le99"] = s["latest"].to_numpy()
        desc[f"{nm}_change"] = np.where(s["latest_day"] > s["base_day"], s["latest"] - s["base"], np.nan)
    # --- ECG ------------------------------------------------------------------------------------
    s = patient_series(dp.supp["ECG"], "ECGDAY", "QTCFTIME", ids)
    desc["QTcF_baseline"] = s["base"].to_numpy()
    desc["QTcF_first_post_minus_baseline"] = (s["first_post"] - s["base"]).to_numpy()
    desc["QTcF_max_post_minus_baseline"] = (s["max_post"] - s["base"]).to_numpy()
    desc["ECG_n_post_records(MONITORING)"] = np.where(True, s["n_post"], np.nan)
    # --- main table -------------------------------------------------------------------------------
    m = dp.main
    desc["initial_stage_IV_de_novo"] = (num(m["STAGEINIT"]) == 8).astype(float).where(num(m["STAGEINIT"]).notna()).to_numpy()
    desc["time_since_initial_staging_days"] = (-num(m["STAGEINITDAY"])).to_numpy()
    slots = np.stack([num(m[f"METALOC{k}"]).to_numpy() for k in range(1, 7)], 1)
    desc["metastatic_site_count"] = slots.sum(1)
    desc["CTCCOUNT_grade3plus_AE_total"] = num(m["CTCCOUNT"]).to_numpy()
    desc["SAECOUNT"] = num(m["SAECOUNT"]).to_numpy()
    desc["MHCOUNT_medical_history_count"] = num(m["MHCOUNT"]).to_numpy()
    desc["CMCOUNT_concomitant_med_count"] = num(m["CMCOUNT"]).to_numpy()
    desc["AEACNRIB_nonblank(masked_code_presence)"] = (m["AEACNRIB"] != "").astype(float).to_numpy()
    desc["AGEGROUP"] = num(m["AGEGROUP"]).to_numpy()
    desc["THERAPY1_SERD"] = num(m["THERAPY1"]).to_numpy()
    desc["histologic_grade_known_ordinal"] = num(m["HISTGRAD"]).where(num(m["HISTGRAD"]).isin([1, 2, 3, 4])).to_numpy()
    # prior records
    pm = dp.supp["PriorMED"]
    desc["n_PriorMED_rows"] = pd.Series(pm.groupby("USUBJID").size()).reindex(ids).fillna(0).to_numpy()
    pr = dp.supp["PriorRAD"]
    desc["n_PriorRAD_rows"] = pd.Series(pr.groupby("USUBJID").size()).reindex(ids).fillna(0).to_numpy()
    # time since last prior medication end (<= 0 days only; future/blank excluded) -- uses only documented fields
    pm2 = pm.copy()
    pm2["end"] = num(pm2["PTMEDENDDAY"])
    pm2 = pm2[pm2["end"] <= 0]
    last_end = pm2.groupby("USUBJID")["end"].max().reindex(ids)
    desc["days_since_last_prior_med_end"] = (-last_end).to_numpy()

    rng = np.random.default_rng(7)
    rows = []
    for name, x in desc.items():
        x = np.asarray(x, float)
        ok = np.isfinite(x)
        n = int(ok.sum())
        if n < 50 or np.nanstd(x[ok]) == 0:
            rows.append({"descriptor": name, "n_available": n, "C_higher_value_earlier_progression": None, "note": "insufficient support"})
            continue
        c = concordance_index(T[ok], -x[ok], E[ok])
        idx = np.where(ok)[0]
        bs = []
        for _ in range(300):
            b = rng.choice(idx, size=len(idx), replace=True)
            bs.append(concordance_index(T[b], -x[b], E[b]))
        rows.append({
            "descriptor": name,
            "n_available": n,
            "events_among_available": int(E[ok].sum()),
            "fraction_available": n / len(T),
            "C_higher_value_earlier_progression": float(c),
            "bootstrap_se": float(np.std(bs, ddof=1)),
            "monitoring_proxy": "MONITORING" in name,
        })
    # --- information-structure facts -------------------------------------------------------------------
    have = lambda k: np.isfinite(np.asarray(desc[k], float))
    facts = {
        "n_patients": len(T),
        "ECOG_baseline_available": int(have("ECOG_baseline").sum()),
        "ECOG_change_available": int(have("ECOG_change_latest_minus_baseline").sum()),
        "ECOG_baseline_and_ge1_post": int((have("ECOG_baseline") & (np.asarray(desc["ECOG_n_post_visits(MONITORING)"], float) >= 1)).sum()),
        "ECOG_baseline_value_counts": pd.Series(desc["ECOG_baseline"]).value_counts(dropna=False).sort_index().to_dict(),
        "ECOG_change_value_counts": pd.Series(desc["ECOG_change_latest_minus_baseline"]).value_counts(dropna=False).sort_index().to_dict(),
        "QLQ_change_available": int(have("QLQ_global_health_change").sum()),
        "WEIGHT_change_available": int(have("WEIGHT_change").sum()),
        "QTcF_post_minus_baseline_available": int(have("QTcF_first_post_minus_baseline").sum()),
        "any_longitudinal_change_available": int((have("ECOG_change_latest_minus_baseline") | have("WEIGHT_change") | have("QLQ_global_health_change") | have("QTcF_first_post_minus_baseline")).sum()),
        "METALOC_slots_missing_fraction": float(np.isnan(slots).mean()),
    }
    # correlation among monitoring proxies and physiological change (rank)
    mon = pd.DataFrame({k: desc[k] for k in ("ECOG_n_post_visits(MONITORING)", "ECOG_last_post_visit_day(MONITORING)", "VS_n_post_visits(MONITORING)", "ECG_n_post_records(MONITORING)")})
    facts["monitoring_proxy_spearman_matrix"] = mon.corr(method="spearman").round(3).to_dict()
    # last ECOG visit day vs outcome: share of patients whose last ECOG visit is before day 85 by event status (descriptive)
    last = np.asarray(desc["ECOG_last_post_visit_day(MONITORING)"], float)
    has_post = np.isfinite(last)
    facts["last_ECOG_post_visit_before_day_60_fraction_among_with_post"] = float((last[has_post] < 60).mean())
    res = {"descriptors": rows, "facts": facts, "runtime_seconds": time.perf_counter() - t0,
           "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "bootstrap": {"B": 300, "seed": 7},
           "panel_declared_before_outcome_inspection": True}
    json.dump(res, open(out_path, "w"), indent=1, default=float)
    df = pd.DataFrame(rows)
    print(df[["descriptor", "n_available", "C_higher_value_earlier_progression", "bootstrap_se"]].to_string(float_format=lambda v: f"{v:.3f}"))
    print(json.dumps({k: v for k, v in facts.items() if k not in ("monitoring_proxy_spearman_matrix",)}, default=str)[:1800])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/m26x_info_audit.json")

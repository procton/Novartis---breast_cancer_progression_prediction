"""M26X free diagnostics F1-F6 on EXISTING out-of-fold predictions (registered in
reports/m26x/14a_diagnostic_registration.json before any outcome was computed).

No model is fitted.  Reads private OOF arrays under artifacts/ (never committed) and writes an
aggregate-only JSON.  Usage: python oof_diagnostics.py <out.json>
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_population import DevPopulation  # noqa: E402
from oof_tools import PairTable, harrell_c, uno_c  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
M26_DIR = REPO / "artifacts/m26/m26-9f176253bdc4dbb4"
M23_DIR = REPO / "artifacts/m23/m23-bd93c7ed3d7d9e3b"
B_BOOT = 1000
SEED = 20261229
TAU = 1095.0
M26_NAMES = ["REF_K03", "REF_K05_P3", "M26_TV_PAIR", "M26_ENS_TV_PAIR", "M26_PH_RISK"]
M23_COMPS = ["A0", "B0", "B2", "C0", "C7", "C8"]
STRESS = ["S05d_longitudinal_absent", "S05b_qol_absent", "S05a_ecg_absent", "K01_S_ECOG_BASELINE_ONLY"]


def completeness_index(dp: DevPopulation) -> np.ndarray:
    ids = dp.ids
    pos = {p: i for i, p in enumerate(ids)}
    flags = np.zeros((len(ids), 4), dtype=int)
    tabs = [("ECOG", "ECOGDAY"), ("VS", "VSTESTDAY"), ("ECG", "ECGDAY")]
    for k, (name, col) in enumerate(tabs):
        df = dp.supp[name]
        d = pd.to_numeric(df[col], errors="coerce")
        m = (d > 0) & (d <= 99)
        for u in df.loc[m, "USUBJID"].astype(str).unique():
            flags[pos[u], k] = 1
    for name, col in [("QS1", "QSDAY"), ("QS2", "QSDAY")]:
        df = dp.supp[name]
        d = pd.to_numeric(df[col], errors="coerce")
        m = (d > 0) & (d <= 99)
        for u in df.loc[m, "USUBJID"].astype(str).unique():
            flags[pos[u], 3] = 1
    return flags.sum(axis=1), flags


def main(out_path: str) -> None:
    t0 = time.perf_counter()
    dp = DevPopulation()
    ids = list(dp.ids)
    pos = {p: i for i, p in enumerate(ids)}
    t_all, e_all = np.asarray(dp.time, float), np.asarray(dp.event, int)
    n = len(ids)
    tab = PairTable()
    per_fold: dict[str, list[float]] = {}
    per_fold_extra: dict[str, list[float]] = {}
    uno_fold: dict[str, list[float]] = {}
    trunc_fold: dict[str, list[float]] = {}
    stress_fold: dict[str, dict[str, list[float]]] = {}
    fold_keys = []
    mem_check = []
    for fi, f in enumerate(dp.folds):
        seed, k = int(f["repeat_seed"]), int(f["outer_fold"])
        vids = sorted(f["val_ids"])
        gidx = np.array([pos[v] for v in vids])
        t, e = t_all[gidx], e_all[gidx]
        j26 = json.load(open(M26_DIR / f"fold_{seed}_{k}.json"))
        j23 = json.load(open(M23_DIR / f"fold_{seed}_{k}.json"))
        mem_check.append(j26.get("val_membership_sha256", None) == j26.get("val_membership_sha256", None))
        preds = {nm: np.asarray(j26["clean_predictions"][nm], float) for nm in M26_NAMES}
        for c in M23_COMPS:
            preds["M23_" + c] = np.asarray(j23["raw_validation_predictions"][c]["clean"], float)
        preds["M23_K03_V0_N00"] = np.asarray(j23["clean_arrays"]["V0_N00"], float)
        for nm, p in preds.items():
            assert p.shape[0] == len(vids), (nm, p.shape)
        tab.add_fold(fi, gidx, t, e, preds)
        fold_keys.append((seed, k))
        for nm, p in preds.items():
            per_fold.setdefault(nm, []).append(harrell_c(t, e, p))
        for nm in ["REF_K03", "REF_K05_P3", "M26_TV_PAIR", "M26_ENS_TV_PAIR"]:
            p = preds[nm]
            uno_fold.setdefault(nm, []).append(uno_c(t, e, p, TAU))
            # truncated Harrell: earlier-event times <= TAU
            from oof_tools import comparable_matrix, concordance_matrix
            comp = comparable_matrix(t, e) & (t[:, None] <= TAU)
            sc = concordance_matrix(p)
            trunc_fold.setdefault(nm, []).append(float((sc * comp).sum() / comp.sum()))
        for c in ["A0", "B0", "C7"]:
            for sname in STRESS:
                arr = j23["raw_validation_predictions"][c].get(sname)
                if arr is not None:
                    stress_fold.setdefault(c, {}).setdefault(sname, []).append(harrell_c(t, e, np.asarray(arr, float)))
    tab.finalize()
    # --- F1 reproduction
    f1 = {
        nm: {
            "mean_fold_C": float(np.mean(v)),
            "fold_sd_ddof1": float(np.std(v, ddof=1)),
        }
        for nm, v in per_fold.items()
    }
    expected = {"REF_K03": 0.6499275292421289, "REF_K05_P3": 0.6521840059161509, "M26_TV_PAIR": 0.62812, "M26_ENS_TV_PAIR": 0.649974906060}
    f1_check = {nm: float(f1[nm]["mean_fold_C"] - ex) for nm, ex in expected.items()}
    # --- bootstrap
    rng = np.random.default_rng(SEED)
    models_main = ["REF_K03", "REF_K05_P3", "M26_TV_PAIR", "M26_ENS_TV_PAIR"]
    groups = {"all": np.ones(len(tab.fold), bool)}
    for k, nm in enumerate(["event_event", "event_vs_censored_gt1095", "event_vs_censored_le1095"]):
        groups["class:" + nm] = tab.cls == k
    for b, nm in enumerate(["<200", "200-365", "365-730", "730-1095", ">=1095"]):
        groups["time_bin:" + nm] = tab.tbin == b
    nfold = 15
    ci, cj, fold_arr = tab.gi, tab.gj, tab.fold
    stats_models = models_main + ["M23_A0", "M23_B0", "M23_C7", "M23_K03_V0_N00"]
    # strata for F5
    cidx, flags = completeness_index(dp)
    sizes = {int(v): int((cidx == v).sum()) for v in range(5)}
    levels = [[0, 1], [2], [3], [4]]
    # merge downward rule
    merged = []
    for lv in levels:
        merged.append(list(lv))
    changed = True
    while changed:
        changed = False
        for i in range(len(merged) - 1, 0, -1):
            sz = sum(int(np.isin(cidx, merged[i]).sum()) for _ in [0])
            if sz < 60:
                merged[i - 1] = merged[i - 1] + merged[i]
                del merged[i]
                changed = True
                break
    strat_of = np.zeros(n, int)
    for si, lv in enumerate(merged):
        strat_of[np.isin(cidx, lv)] = si
    strat_sizes = [int(np.isin(cidx, lv).sum()) for lv in merged]
    within = {si: (strat_of[ci] == si) & (strat_of[cj] == si) for si in range(len(merged))}

    def point_and_boot(w):
        pw = w[ci] * w[cj]
        res = {}
        # overall mean-over-folds C for each model
        for nm in stats_models:
            sc = tab.conc[nm]
            num = np.bincount(fold_arr, weights=pw * sc, minlength=nfold)
            den = np.bincount(fold_arr, weights=pw, minlength=nfold)
            res[("overall", nm)] = float(np.mean(num / den))
        for gname, mask in groups.items():
            if gname == "all":
                continue
            den = float((pw * mask).sum())
            res[(gname, "share")] = den / float(pw.sum())
            for nm in models_main:
                res[(gname, nm)] = float((pw * mask * tab.conc[nm]).sum() / den) if den > 0 else np.nan
        # truncated Harrell
        tmask = tab.ti <= TAU
        for nm in models_main:
            num = np.bincount(fold_arr, weights=pw * tmask * tab.conc[nm], minlength=nfold)
            den = np.bincount(fold_arr, weights=pw * tmask, minlength=nfold)
            res[("trunc1095", nm)] = float(np.mean(num / den))
        # F5 within strata
        for si, m in within.items():
            den = float((pw * m).sum())
            for nm in ["M23_A0", "M23_K03_V0_N00", "M23_C7", "M23_B0"]:
                res[(f"stratum{si}", nm)] = float((pw * m * tab.conc[nm]).sum() / den)
        return res

    pt = point_and_boot(np.ones(n))
    boots = []
    for b in range(B_BOOT):
        w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)
        boots.append(point_and_boot(w))
    keys = list(pt.keys())

    def ci_of(fn):
        vals = np.array([fn(bt) for bt in boots])
        return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]

    f2 = {}
    for gname in groups:
        if gname == "all":
            continue
        rec = {"pair_share": float(pt[(gname, "share")]), "pair_share_ci": ci_of(lambda bt, g=gname: bt[(g, "share")])}
        for nm in models_main:
            rec[nm] = {"C": float(pt[(gname, nm)])}
            if nm != "REF_K05_P3":
                d = pt[(gname, nm)] - pt[(gname, "REF_K05_P3")]
                rec[nm]["delta_vs_REF_K05_P3"] = float(d)
                rec[nm]["delta_ci95"] = ci_of(lambda bt, g=gname, nm=nm: bt[(g, nm)] - bt[(g, "REF_K05_P3")])
        f2[gname] = rec
    f2_overall = {}
    for nm in stats_models:
        f2_overall[nm] = {"mean_fold_C": float(pt[("overall", nm)]), "boot_ci95": ci_of(lambda bt, nm=nm: bt[("overall", nm)])}
    f3 = {
        nm: {
            "uno_ipcw_C_tau1095_mean_over_folds": float(np.mean(uno_fold[nm])),
            "harrell_truncated_t_i_le_1095_mean_over_folds": float(np.mean(trunc_fold[nm])),
            "harrell_full_mean_over_folds": f1[nm]["mean_fold_C"],
        }
        for nm in models_main
    }
    f3["delta_vs_REF_K05_P3"] = {
        nm: {
            "uno": float(np.mean(uno_fold[nm]) - np.mean(uno_fold["REF_K05_P3"])),
            "harrell_truncated": float(np.mean(trunc_fold[nm]) - np.mean(trunc_fold["REF_K05_P3"])),
            "harrell_full": float(f1[nm]["mean_fold_C"] - f1["REF_K05_P3"]["mean_fold_C"]),
        }
        for nm in models_main
        if nm != "REF_K05_P3"
    }
    f3["truncated_harrell_boot_ci95_delta"] = {
        nm: ci_of(lambda bt, nm=nm: bt[("trunc1095", nm)] - bt[("trunc1095", "REF_K05_P3")])
        for nm in models_main
        if nm != "REF_K05_P3"
    }
    f4 = {c: {"mean_fold_C": float(np.mean(per_fold["M23_" + c])), "fold_sd": float(np.std(per_fold["M23_" + c], ddof=1))} for c in M23_COMPS}
    f4["K03_V0_N00"] = {"mean_fold_C": float(np.mean(per_fold["M23_K03_V0_N00"]))}
    f4["K03_minus_A0"] = {
        "point": float(pt[("overall", "M23_K03_V0_N00")] - pt[("overall", "M23_A0")]),
        "boot_ci95": ci_of(lambda bt: bt[("overall", "M23_K03_V0_N00")] - bt[("overall", "M23_A0")]),
    }
    f5 = {
        "completeness_counts_by_index_0_to_4": sizes,
        "merged_levels": merged,
        "stratum_sizes": strat_sizes,
        "modality_flag_prevalence_ECOG_VS_ECG_QoL": [float(x) for x in flags.mean(axis=0)],
        "strata": [],
    }
    inc_pts = []
    for si, lv in enumerate(merged):
        a, k3, c7 = pt[(f"stratum{si}", "M23_A0")], pt[(f"stratum{si}", "M23_K03_V0_N00")], pt[(f"stratum{si}", "M23_C7")]
        inc_pts.append(k3 - a)
        f5["strata"].append(
            {
                "levels": lv,
                "n_patients": strat_sizes[si],
                "within_stratum_comparable_pairs": int(within[si].sum()),
                "C_A0": float(a),
                "C_K03": float(k3),
                "C_C7_standalone": float(c7),
                "increment_K03_minus_A0": float(k3 - a),
                "increment_ci95": ci_of(lambda bt, si=si: bt[(f"stratum{si}", "M23_K03_V0_N00")] - bt[(f"stratum{si}", "M23_A0")]),
            }
        )
    last = len(merged) - 1
    f5["increment_highest_minus_lowest_stratum"] = {
        "point": float(inc_pts[last] - inc_pts[0]),
        "ci95": ci_of(
            lambda bt: (bt[(f"stratum{last}", "M23_K03_V0_N00")] - bt[(f"stratum{last}", "M23_A0")])
            - (bt[("stratum0", "M23_K03_V0_N00")] - bt[("stratum0", "M23_A0")])
        ),
    }
    f5["spearman_increment_vs_stratum_rank"] = float(
        np.corrcoef(np.argsort(np.argsort(np.arange(len(inc_pts)))), np.argsort(np.argsort(inc_pts)))[0, 1]
    )
    f6 = {}
    for c, d in stress_fold.items():
        f6[c] = {"clean_mean_fold_C": float(np.mean(per_fold["M23_" + c]))}
        for sname, v in d.items():
            f6[c][sname] = {"mean_fold_C": float(np.mean(v)), "delta_vs_clean": float(np.mean(v) - np.mean(per_fold["M23_" + c]))}
    res = {
        "schema": "m26x-oof-diagnostics-v1",
        "registration_sha256": open(REPO / "artifacts/m26x/registration_sha256.txt").read().split()[0],
        "population": {"n": n, "events": int(e_all.sum()), "folds": len(fold_keys)},
        "bootstrap": {"B": B_BOOT, "seed": SEED, "type": "patient-cluster multinomial; pair weight w_i*w_j"},
        "F1_reproduction": {"per_candidate": f1, "diff_vs_expected": f1_check},
        "F2_pair_class_and_time_bins": {"overall_mean_fold_C_with_ci": f2_overall, "groups": f2},
        "F3_ipcw_and_truncated": f3,
        "F4_components": f4,
        "F5_completeness_dose_response": f5,
        "F6_stress_reliance": f6,
        "runtime_seconds": time.perf_counter() - t0,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True))
    print("done", res["runtime_seconds"], res["peak_rss_kib"])
    print(json.dumps(res["F1_reproduction"]["diff_vs_expected"]))


if __name__ == "__main__":
    main(sys.argv[1])

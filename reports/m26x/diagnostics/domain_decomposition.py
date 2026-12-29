"""M26X F8 (registered post hoc, reports/m26x/14c_*): within- versus between-stratum pair concordance on
EXISTING OOF predictions.  No fitting.  Usage: python domain_decomposition.py <out.json>"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_population import DevPopulation
from oof_tools import PairTable

REPO = Path(__file__).resolve().parents[3]
M26 = REPO / "artifacts/m26/m26-9f176253bdc4dbb4"
M23 = REPO / "artifacts/m23/m23-bd93c7ed3d7d9e3b"
B, SEED = 1000, 20261229
MODELS = ["REF_K03", "REF_K05_P3", "M26_ENS_TV_PAIR", "M23_A0", "M23_C7"]

def groups(dp):
    m = dp.main
    def merge(series, minn=40, keep=None):
        s = series.astype(str)
        vc = s.value_counts()
        ok = set(vc[vc >= minn].index) if keep is None else set(keep)
        return s.where(s.isin(ok), "other").to_numpy()
    sig = m[["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]].astype(str).agg("".join, axis=1)
    return {
        "THERAPY_signature": merge(sig),
        "AGEGROUP": m["AGEGROUP"].astype(str).to_numpy(),
        "STAGEINIT": merge(m["STAGEINIT"]),
        "HISTGRAD": merge(m["HISTGRAD"], keep=["1", "2", "3"]),
        "LOC": merge(m["LOC"], keep=["0", "1"]),
    }

def main(out):
    dp = DevPopulation()
    pos = {p: i for i, p in enumerate(dp.ids)}
    t_all, e_all = np.asarray(dp.time, float), np.asarray(dp.event, int)
    n = len(dp.ids)
    tab = PairTable()
    for fi, f in enumerate(dp.folds):
        seed, k = int(f["repeat_seed"]), int(f["outer_fold"])
        vids = sorted(f["val_ids"]); g = np.array([pos[v] for v in vids])
        j26 = json.load(open(M26 / f"fold_{seed}_{k}.json")); j23 = json.load(open(M23 / f"fold_{seed}_{k}.json"))
        preds = {nm: np.asarray(j26["clean_predictions"][nm], float) for nm in ["REF_K03", "REF_K05_P3", "M26_ENS_TV_PAIR"]}
        preds["M23_A0"] = np.asarray(j23["raw_validation_predictions"]["A0"]["clean"], float)
        preds["M23_C7"] = np.asarray(j23["raw_validation_predictions"]["C7"]["clean"], float)
        tab.add_fold(fi, g, t_all[g], e_all[g], preds)
    tab.finalize()
    G = groups(dp)
    masks = {}
    for name, lab in G.items():
        _, codes = np.unique(lab, return_inverse=True)
        masks[name] = codes[tab.gi] == codes[tab.gj]
    rng = np.random.default_rng(SEED)
    def stat(w):
        pw = w[tab.gi] * w[tab.gj]; r = {}
        for name, wm in masks.items():
            dw, db = float((pw * wm).sum()), float((pw * ~wm).sum())
            r[(name, "between_share")] = db / (dw + db)
            for mdl in MODELS:
                cw = float((pw * wm * tab.conc[mdl]).sum() / dw); cb = float((pw * ~wm * tab.conc[mdl]).sum() / db)
                r[(name, mdl, "within")] = cw; r[(name, mdl, "between")] = cb
        return r
    pt = stat(np.ones(n))
    bs = [stat(rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)) for _ in range(B)]
    def ci(fn):
        v = np.array([fn(b) for b in bs]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res = {"schema": "m26x-domain-decomposition-v1", "registration_sha256": open(REPO / "artifacts/m26x/registration_amendment2_sha256.txt").read().split()[0], "bootstrap": {"B": B, "seed": SEED}, "stratifiers": {}}
    for name in masks:
        rec = {"n_levels": int(len(np.unique(G[name]))), "level_counts": {str(k): int(v) for k, v in zip(*np.unique(G[name], return_counts=True))},
               "between_pair_share": {"point": pt[(name, "between_share")], "ci95": ci(lambda b, nm=name: b[(nm, "between_share")])}, "models": {}}
        for mdl in MODELS:
            w, bt = pt[(name, mdl, "within")], pt[(name, mdl, "between")]
            rec["models"][mdl] = {"C_within": w, "C_within_ci95": ci(lambda b, nm=name, m=mdl: b[(nm, m, "within")]),
                                  "C_between": bt, "C_between_ci95": ci(lambda b, nm=name, m=mdl: b[(nm, m, "between")]),
                                  "between_minus_within": bt - w, "between_minus_within_ci95": ci(lambda b, nm=name, m=mdl: b[(nm, m, "between")] - b[(nm, m, "within")])}
        rec["within_delta_REF_K05_P3_minus_M26_ENS"] = {"point": pt[(name, "REF_K05_P3", "within")] - pt[(name, "M26_ENS_TV_PAIR", "within")], "ci95": ci(lambda b, nm=name: b[(nm, "REF_K05_P3", "within")] - b[(nm, "M26_ENS_TV_PAIR", "within")])}
        res["stratifiers"][name] = rec
    Path(out).write_text(json.dumps(res, indent=1, sort_keys=True))
    for name, rec in res["stratifiers"].items():
        m = rec["models"]["REF_K05_P3"]
        print(name, "levels", rec["n_levels"], "between share %.3f" % rec["between_pair_share"]["point"], "K05 within %.4f between %.4f diff %.4f %s" % (m["C_within"], m["C_between"], m["between_minus_within"], [round(x, 4) for x in m["between_minus_within_ci95"]]))
main(sys.argv[1])

"""M26X F6 (extended): per-component reliance on information blocks via existing validation-only
stress arrays (artifacts/m23).  No fitting.  Usage: python scenario_reliance.py <out.json>"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_population import DevPopulation
from oof_tools import harrell_c

REPO = Path(__file__).resolve().parents[3]
M23 = REPO / "artifacts/m23/m23-bd93c7ed3d7d9e3b"

def main(out):
    dp = DevPopulation()
    pos = {p: i for i, p in enumerate(dp.ids)}
    t_all, e_all = np.asarray(dp.time, float), np.asarray(dp.event, int)
    acc = {}
    for f in dp.folds:
        seed, k = int(f["repeat_seed"]), int(f["outer_fold"])
        g = np.array([pos[v] for v in sorted(f["val_ids"])])
        t, e = t_all[g], e_all[g]
        j = json.load(open(M23 / f"fold_{seed}_{k}.json"))
        for comp in ["A0", "B0", "B2", "C7"]:
            raw = j["raw_validation_predictions"][comp]
            for sc, arr in raw.items():
                acc.setdefault(comp, {}).setdefault(sc, []).append(harrell_c(t, e, np.asarray(arr, float)))
    res = {}
    for comp, d in acc.items():
        clean = np.mean(d["clean"])
        res[comp] = {"clean": float(clean), "delta_vs_clean": {sc: float(np.mean(v) - clean) for sc, v in sorted(d.items()) if sc != "clean"}}
    Path(out).write_text(json.dumps(res, indent=1, sort_keys=True))
    for comp in res:
        items = sorted(res[comp]["delta_vs_clean"].items(), key=lambda kv: kv[1])[:8]
        print(comp, round(res[comp]["clean"], 5), [(k, round(v, 4)) for k, v in items])
main(sys.argv[1])

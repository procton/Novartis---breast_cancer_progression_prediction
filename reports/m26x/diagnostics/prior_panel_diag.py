"""M26X registered model diagnostics DS1-DS3 (reports/m26x/14b_diagnostic_registration_amendment.json).

Fits ONLY the project component-A XGBoost-AFT specification (K03_COMPONENT_A_PARAMS) on three
registered encoded matrices, using the 974-patient development population and all 15 frozen outer
folds.  Preprocessing and every learned transformation is fitted on outer-training rows only.
No tuning, no early stopping, no full-data fit, nothing is promoted.  Aggregate output only.

Usage (from repository root): python reports/m26x/diagnostics/prior_panel_diag.py <out.json>
"""
from __future__ import annotations

import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from novartis_pfs.deployment.k03_pipeline import K03_COMPONENT_A_PARAMS, K03_LOCKED_OFFSET_DAYS  # noqa: E402
from novartis_pfs.m19.features import make_compact_preprocessor, make_transfer_preprocessor  # noqa: E402
from novartis_pfs.m25r_2.config import P0_ID  # noqa: E402
from novartis_pfs.m25r_2.context import (  # noqa: E402
    build_compact_frame,
    build_policy_transfer_frame,
    load_development_base,
    slice_frame_by_ids,
)
from novartis_pfs.modeling.m6_models import fit_xgboost_aft_model  # noqa: E402
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF  # noqa: E402
from novartis_pfs.modeling.types import SurvivalTargets  # noqa: E402
from novartis_pfs.validation.metric import fold_registry_concordance  # noqa: E402

from oof_tools import PairTable, harrell_c  # noqa: E402

M23_DIR = REPO / "artifacts/m23/m23-bd93c7ed3d7d9e3b"
SEED = 20261229
B_BOOT = 1000
REF_EXPECTED = 0.642866029254
PANEL_COLS = [
    "tfi_days",
    "last_line_duration_days",
    "prior_history_span_days",
    "latest_setting",
    "latest_reason_progression",
    "latest_response_ordinal",
]


def build_panel(prior: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Panel P from documented PriorMED numeric fields (see registration amendment)."""
    df = prior.copy()
    df["USUBJID"] = df["USUBJID"].astype(str)
    for c in ["PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_order"] = np.arange(len(df))
    out = {c: np.full(len(ids), np.nan) for c in PANEL_COLS}
    pos = {p: i for i, p in enumerate(ids)}
    for pid, g in df.groupby("USUBJID", sort=False):
        i = pos.get(pid)
        if i is None:
            continue
        elig = g[(g["PTMEDSTARTDAY"].isna()) | (g["PTMEDSTARTDAY"] <= 99)]
        ends = elig[elig["PTMEDENDDAY"].notna() & (elig["PTMEDENDDAY"] <= 99)]
        if len(ends):
            ends = ends.sort_values(["PTMEDENDDAY", "PTMEDSTARTDAY", "_order"], ascending=[False, False, True], na_position="last")
            L = ends.iloc[0]
            out["tfi_days"][i] = -float(L["PTMEDENDDAY"])
            if np.isfinite(L["PTMEDSTARTDAY"]) and L["PTMEDENDDAY"] >= L["PTMEDSTARTDAY"]:
                out["last_line_duration_days"][i] = float(L["PTMEDENDDAY"] - L["PTMEDSTARTDAY"])
            if L["PTMEDSET"] in (1.0, 2.0, 3.0):
                out["latest_setting"][i] = float(L["PTMEDSET"])
            if L["PTMEDREAS"] in (1.0, 2.0):
                out["latest_reason_progression"][i] = 1.0 if L["PTMEDREAS"] == 1.0 else 0.0
            if L["PTMEDBRESP"] in (1.0, 2.0, 3.0, 4.0):
                out["latest_response_ordinal"][i] = float(L["PTMEDBRESP"])
        starts = elig["PTMEDSTARTDAY"].dropna()
        if len(starts):
            out["prior_history_span_days"][i] = -float(starts.min())
    return pd.DataFrame(out, index=ids)


class PanelEncoder:
    """Training-median imputation plus missing indicators; fitted on training rows only."""

    def fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        self.med = {c: (float(np.nanmedian(X[c])) if X[c].notna().any() else 0.0) for c in self.cols}
        self.ind = [c for c in self.cols if X[c].isna().any()]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for c in self.cols:
            out["panel_" + c] = X[c].fillna(self.med[c]).to_numpy(float)
        for c in self.ind:
            out["panel_" + c + "__missing"] = X[c].isna().to_numpy(float)
        return out


def fit_a(Xtr: pd.DataFrame, Xva: pd.DataFrame, targets: SurvivalTargets, tag: str):
    model = fit_xgboost_aft_model(
        Xtr, targets, model_id=tag, config_id=tag, params=dict(K03_COMPONENT_A_PARAMS), offset_days=K03_LOCKED_OFFSET_DAYS
    )
    return np.asarray(model.predict(Xtr), float).reshape(-1), np.asarray(model.predict(Xva), float).reshape(-1)


def main(out_path: str) -> None:
    cpu0, t0 = time.process_time(), time.perf_counter()
    base = load_development_base(REPO, "data")
    dev_ids = list(base["dev_ids"])
    fold_index = base["fold_index"]
    lookup = base["dev_target_lookup"]
    sources = base["sources"]
    compact, blocks = build_compact_frame(sources)
    p0, blocks_p0, _ = build_policy_transfer_frame(sources, P0_ID, expected_columns=None)
    prior_cols = [c for c in p0.columns if c.startswith("priormed_")]
    assert len(prior_cols) == 18, len(prior_cols)

    # panel from the dev-filtered raw PriorMED table (documented fields only)
    from dev_population import DevPopulation

    dp = DevPopulation()
    assert list(dp.ids) == dev_ids or sorted(dp.ids) == dev_ids
    panel = build_panel(dp.supp["PriorMED"], dev_ids)
    perm = np.random.default_rng(SEED).permutation(len(dev_ids))
    panel_perm = panel.iloc[perm].copy()
    panel_perm.index = dev_ids
    pos = {p: i for i, p in enumerate(dev_ids)}
    t_all = np.array([lookup[p][1] for p in dev_ids], float)
    e_all = np.array([lookup[p][0] for p in dev_ids], int)

    variants = ["REF", "DS1_TFI_PANEL", "DS2_PERMUTED_PANEL", "DS3_M5_PRIORMED_AGG"]
    tab = PairTable()
    fold_c: dict[str, list[float]] = {v: [] for v in variants}
    k03_c: dict[str, list[float]] = {v: [] for v in variants + ["K03_RECON", "K03_M23"]}
    repro_a, repro_k03 = [], []
    for fi, key in enumerate(sorted(fold_index)):
        meta = fold_index[key]
        tr_ids, va_ids = list(meta["train_ids"]), list(meta["val_ids"])
        assert tr_ids == sorted(tr_ids) and va_ids == sorted(va_ids)
        targets = SurvivalTargets(
            event=np.array([lookup[p][0] for p in tr_ids], int), time=np.array([lookup[p][1] for p in tr_ids], float)
        )
        va_t = np.array([lookup[p][1] for p in va_ids], float)
        va_e = np.array([lookup[p][0] for p in va_ids], int)
        gidx = np.array([pos[p] for p in va_ids])
        # --- reference matrix (project compact preprocessor, training-only fit)
        ctr = slice_frame_by_ids(compact, tr_ids, dev_ids)
        cva = slice_frame_by_ids(compact, va_ids, dev_ids)
        pre = make_compact_preprocessor(blocks)
        pre.fit(ctr)
        Xtr = pre.transform(ctr).reset_index(drop=True)
        Xva = pre.transform(cva).reset_index(drop=True)
        mats = {"REF": (Xtr, Xva)}
        for name, pn in [("DS1_TFI_PANEL", panel), ("DS2_PERMUTED_PANEL", panel_perm)]:
            enc = PanelEncoder().fit(pn.loc[tr_ids])
            mats[name] = (
                pd.concat([Xtr, enc.transform(pn.loc[tr_ids]).reset_index(drop=True)], axis=1),
                pd.concat([Xva, enc.transform(pn.loc[va_ids]).reset_index(drop=True)], axis=1),
            )
        ptr = slice_frame_by_ids(p0[prior_cols], tr_ids, dev_ids)
        pva = slice_frame_by_ids(p0[prior_cols], va_ids, dev_ids)
        pre_p = make_transfer_preprocessor(prior_cols, {c: blocks_p0[c] for c in prior_cols})
        pre_p.fit(ptr)
        Ptr = pre_p.transform(ptr).reset_index(drop=True)
        Pva = pre_p.transform(pva).reset_index(drop=True)
        mats["DS3_M5_PRIORMED_AGG"] = (pd.concat([Xtr, Ptr], axis=1), pd.concat([Xva, Pva], axis=1))
        # --- fits
        preds_val, preds_tr = {}, {}
        for v in variants:
            a_tr, a_va = fit_a(*mats[v], targets, v)
            preds_tr[v], preds_val[v] = a_tr, a_va
            sc = fold_registry_concordance(va_t, a_va, va_e)
            fold_c[v].append(float(sc.c_index))
        # --- ensemble reconstruction from saved M23 B0 / C0 arrays
        j = json.load(open(M23_DIR / f"fold_{key[0]}_{key[1]}.json"))
        b_tr = np.asarray(j["training_raw_predictions"]["B0"], float)
        c_tr = np.asarray(j["training_raw_predictions"]["C0"], float)
        a_tr_m23 = np.asarray(j["training_raw_predictions"]["A0"], float)
        b_va = np.asarray(j["raw_validation_predictions"]["B0"]["clean"], float)
        c_va = np.asarray(j["raw_validation_predictions"]["C0"]["clean"], float)
        a_va_m23 = np.asarray(j["raw_validation_predictions"]["A0"]["clean"], float)
        eb, ec = TrainingReferenceECDF.fit(b_tr), TrainingReferenceECDF.fit(c_tr)
        k03_m23 = np.asarray(j["clean_arrays"]["V0_N00"], float)
        rec = (TrainingReferenceECDF.fit(a_tr_m23).transform(a_va_m23) + eb.transform(b_va) + ec.transform(c_va)) / 3.0
        repro_k03.append(float(np.max(np.abs(rec - k03_m23))))
        repro_a.append(float(np.max(np.abs(preds_val["REF"] - a_va_m23))))
        k03_preds = {"K03_RECON": rec}
        for v in variants:
            k03_preds["K03_with_A_" + v] = (TrainingReferenceECDF.fit(preds_tr[v]).transform(preds_val[v]) + eb.transform(b_va) + ec.transform(c_va)) / 3.0
        allp = {**{v: preds_val[v] for v in variants}, **k03_preds}
        tab.add_fold(fi, gidx, va_t, va_e, allp)
        for nm, p in k03_preds.items():
            k03_c.setdefault(nm, []).append(harrell_c(va_t, va_e, p))
    tab.finalize()
    ref_mean = float(np.mean(fold_c["REF"]))
    assert abs(ref_mean - REF_EXPECTED) < 1e-9, ("REFERENCE MISMATCH", ref_mean)
    assert max(repro_k03) < 1e-9, ("K03 reconstruction mismatch", max(repro_k03))
    assert max(repro_a) < 1e-9, ("A0 reproduction mismatch", max(repro_a))

    # ---------------- bootstrap
    n = len(dev_ids)
    nfold = 15
    names = list(tab.conc.keys())
    tfi_present = np.isfinite(panel["tfi_days"].to_numpy())
    within = {
        "tfi_present": tfi_present[tab.gi] & tfi_present[tab.gj],
        "tfi_absent": (~tfi_present)[tab.gi] & (~tfi_present)[tab.gj],
    }
    rng = np.random.default_rng(SEED)

    def stats(w):
        pw = w[tab.gi] * w[tab.gj]
        res = {}
        for nm in names:
            num = np.bincount(tab.fold, weights=pw * tab.conc[nm], minlength=nfold)
            den = np.bincount(tab.fold, weights=pw, minlength=nfold)
            res[("overall", nm)] = float(np.mean(num / den))
            for gname, m in within.items():
                d = float((pw * m).sum())
                res[(gname, nm)] = float((pw * m * tab.conc[nm]).sum() / d) if d > 0 else np.nan
        return res

    pt = stats(np.ones(n))
    boots = [stats(rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)) for _ in range(B_BOOT)]

    def ci(fn):
        v = np.array([fn(b) for b in boots])
        return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]

    def delta(group, a, b):
        return {
            "point": float(pt[(group, a)] - pt[(group, b)]),
            "ci95": ci(lambda bt: bt[(group, a)] - bt[(group, b)]),
        }

    res = {
        "schema": "m26x-prior-panel-diagnostics-v1",
        "registration_amendment_sha256": open(REPO / "artifacts/m26x/registration_amendment_sha256.txt").read().split()[0],
        "controls": {
            "reference_clean_primary": ref_mean,
            "reference_expected": REF_EXPECTED,
            "A0_validation_prediction_max_abs_diff_vs_M23": max(repro_a),
            "K03_reconstruction_max_abs_diff_vs_M23_V0_N00": max(repro_k03),
        },
        "panel_availability": {c: float(np.isfinite(panel[c]).mean()) for c in PANEL_COLS},
        "fold_mean_C": {v: float(np.mean(fold_c[v])) for v in variants},
        "fold_sd_C": {v: float(np.std(fold_c[v], ddof=1)) for v in variants},
        "fold_C_lists_aggregate": {v: [round(x, 6) for x in fold_c[v]] for v in variants},
        "component_A_deltas": {
            "DS1_minus_REF": delta("overall", "DS1_TFI_PANEL", "REF"),
            "DS2_minus_REF": delta("overall", "DS2_PERMUTED_PANEL", "REF"),
            "DS3_minus_REF": delta("overall", "DS3_M5_PRIORMED_AGG", "REF"),
            "DS1_minus_DS2": delta("overall", "DS1_TFI_PANEL", "DS2_PERMUTED_PANEL"),
            "DS1_minus_DS3": delta("overall", "DS1_TFI_PANEL", "DS3_M5_PRIORMED_AGG"),
        },
        "ensemble_K03_with_A_variant": {
            "K03_reconstructed_mean_fold_C": float(np.mean(k03_c["K03_RECON"])),
            "mean_fold_C": {k: float(np.mean(v)) for k, v in k03_c.items() if k.startswith("K03_with_A_")},
            "deltas_vs_K03": {
                v: delta("overall", "K03_with_A_" + v, "K03_RECON") for v in variants
            },
            "DS1_vs_DS2": delta("overall", "K03_with_A_DS1_TFI_PANEL", "K03_with_A_DS2_PERMUTED_PANEL"),
        },
        "within_stratum_by_tfi_availability": {
            g: {
                "n_patients": int(tfi_present.sum() if g == "tfi_present" else (~tfi_present).sum()),
                "within_stratum_pairs": int(m.sum()),
                "C_REF": float(pt[(g, "REF")]),
                "C_DS1": float(pt[(g, "DS1_TFI_PANEL")]),
                "C_DS2": float(pt[(g, "DS2_PERMUTED_PANEL")]),
                "DS1_minus_REF": delta(g, "DS1_TFI_PANEL", "REF"),
                "DS1_minus_DS2": delta(g, "DS1_TFI_PANEL", "DS2_PERMUTED_PANEL"),
            }
            for g, m in within.items()
        },
        "pilot_signal_rule": {
            "DS1_minus_REF_ge_0.004": bool(np.mean(fold_c["DS1_TFI_PANEL"]) - ref_mean >= 0.004),
            "DS1_minus_DS2_ge_0.004": bool(np.mean(fold_c["DS1_TFI_PANEL"]) - np.mean(fold_c["DS2_PERMUTED_PANEL"]) >= 0.004),
        },
        "resources": {
            "cpu_seconds_process": time.process_time() - cpu0,
            "wall_seconds": time.perf_counter() - t0,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "xgboost_nthread": int(K03_COMPONENT_A_PARAMS["nthread"]),
            "new_model_specifications": 3,
        },
    }
    Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True))
    print("done", res["resources"])
    print(json.dumps(res["controls"]))


if __name__ == "__main__":
    main(sys.argv[1])

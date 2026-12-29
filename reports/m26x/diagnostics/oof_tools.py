"""M26X helper: pair-level concordance machinery on existing out-of-fold predictions.

Aggregate-only utilities.  Nothing here fits a model.  Harrell convention identical to the
project metric: pair (i, j) is comparable when t_i < t_j and e_i = 1, or t_i = t_j and
e_i = 1, e_j = 0; event/event ties excluded; tied predictions score 0.5.
"""
from __future__ import annotations

import numpy as np


def comparable_matrix(t: np.ndarray, e: np.ndarray) -> np.ndarray:
    """comp[i, j] = 1 if i is the earlier event of a comparable pair (i earlier than j)."""
    ti, tj = t[:, None], t[None, :]
    ei, ej = e[:, None], e[None, :]
    comp = ((ti < tj) & (ei == 1)) | ((ti == tj) & (ei == 1) & (ej == 0))
    np.fill_diagonal(comp, False)
    return comp


def concordance_matrix(pred: np.ndarray) -> np.ndarray:
    """score[i, j] = 1 if pred_i > pred_j, 0.5 on ties, else 0 (higher prediction = earlier)."""
    d = pred[:, None] - pred[None, :]
    return (d > 0).astype(float) + 0.5 * (d == 0)


def harrell_c(t, e, pred) -> float:
    comp = comparable_matrix(np.asarray(t, float), np.asarray(e, int))
    sc = concordance_matrix(np.asarray(pred, float))
    den = comp.sum()
    return float((sc * comp).sum() / den) if den else float("nan")


def km_censoring_left(t: np.ndarray, e: np.ndarray):
    """Return function G(s-) = P(C >= s) via Kaplan-Meier on censoring indicator (1-e)."""
    order = np.argsort(t, kind="mergesort")
    ts, cs = t[order], (1 - e[order])
    uniq = np.unique(ts[cs == 1])
    surv, g = 1.0, {}
    n = len(ts)
    steps = []
    for u in uniq:
        at_risk = np.sum(ts >= u)
        d = np.sum((ts == u) & (cs == 1))
        surv *= 1.0 - d / at_risk
        steps.append((u, surv))
    xs = np.array([s[0] for s in steps]) if steps else np.array([])
    vs = np.array([s[1] for s in steps]) if steps else np.array([])

    def G_left(s: float) -> float:
        # survival value strictly before s
        if len(xs) == 0:
            return 1.0
        k = np.searchsorted(xs, s, side="left")  # number of censor times < s
        return 1.0 if k == 0 else float(vs[k - 1])

    return G_left


def uno_c(t, e, pred, tau: float) -> float:
    """Uno IPCW C truncated at tau: weights 1/G(t_i-)^2, pairs t_i < t_j, e_i = 1, t_i <= tau."""
    t = np.asarray(t, float)
    e = np.asarray(e, int)
    G = km_censoring_left(t, e)
    w = np.array([1.0 / max(G(x), 1e-12) ** 2 if (ei == 1 and x <= tau) else 0.0 for x, ei in zip(t, e)])
    ti, tj = t[:, None], t[None, :]
    comp = (ti < tj) * w[:, None]
    np.fill_diagonal(comp, 0.0)
    sc = concordance_matrix(np.asarray(pred, float))
    den = comp.sum()
    return float((sc * comp).sum() / den) if den else float("nan")


class PairTable:
    """Concatenated comparable pairs across the 15 folds (global dev indices)."""

    def __init__(self):
        self.fold, self.gi, self.gj = [], [], []
        self.cls, self.tbin, self.conc, self.ti = [], [], {}, []

    def add_fold(self, fold_id, gidx, t, e, preds: dict[str, np.ndarray], tau_cls=1095.0):
        comp = comparable_matrix(t, e)
        I, J = np.nonzero(comp)
        self.fold.append(np.full(len(I), fold_id, dtype=np.int32))
        self.gi.append(gidx[I])
        self.gj.append(gidx[J])
        ej, tj, ti = e[J], t[J], t[I]
        self.ti.append(ti)
        cls = np.where(ej == 1, 0, np.where(tj > tau_cls, 1, 2)).astype(np.int8)  # 0 ev-ev, 1 ev-longcens, 2 ev-shortcens
        self.cls.append(cls)
        bins = np.digitize(ti, [200.0, 365.0, 730.0, 1095.0]).astype(np.int8)  # 0..4
        self.tbin.append(bins)
        for name, p in preds.items():
            sc = concordance_matrix(np.asarray(p, float))
            self.conc.setdefault(name, []).append(sc[I, J])

    def finalize(self):
        self.fold = np.concatenate(self.fold)
        self.gi = np.concatenate(self.gi)
        self.gj = np.concatenate(self.gj)
        self.cls = np.concatenate(self.cls)
        self.tbin = np.concatenate(self.tbin)
        self.ti = np.concatenate(self.ti)
        self.conc = {k: np.concatenate(v) for k, v in self.conc.items()}
        return self

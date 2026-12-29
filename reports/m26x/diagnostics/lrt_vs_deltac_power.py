"""M26X synthetic diagnostic G: statistical power of (a) the nested Cox partial-likelihood ratio test
for an added marker given a baseline score (offset with free slope) versus (b) a paired patient-bootstrap
test of Delta-C, at the development-population scale (n=974, ~53% events).  Synthetic data only.

Usage: python lrt_vs_deltac_power.py <out.json> [n_sims] [B]
"""
from __future__ import annotations
import json, sys, time, resource
from pathlib import Path
import numpy as np
from scipy.stats import chi2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oof_tools import harrell_c

def cox_ll_fit(time_, event, X, iters=25):
    """Breslow partial likelihood Newton fit; returns (beta, loglik)."""
    order = np.argsort(time_, kind="mergesort")
    t, e, X = time_[order], event[order], X[order]
    n, p = X.shape
    # group ties: risk set at time t_i includes all j with t_j >= t_i
    ut, first = np.unique(t, return_index=True)
    grp = np.searchsorted(ut, t)  # index of unique time per row
    beta = np.zeros(p)
    def ll_grad_hess(b):
        eta = X @ b
        w = np.exp(eta - eta.max())
        # risk-set sums at each unique time (reverse cumulative over rows by time group)
        S0_rows = np.cumsum(w[::-1])[::-1]
        S1_rows = np.cumsum((w[:, None] * X)[::-1], axis=0)[::-1]
        S2_rows = np.cumsum((w[:, None, None] * X[:, :, None] * X[:, None, :])[::-1], axis=0)[::-1]
        S0 = S0_rows[first][grp]; S1 = S1_rows[first][grp]; S2 = S2_rows[first][grp]
        ev = e == 1
        ll = float(np.sum(eta[ev] - eta.max() - np.log(S0[ev])))
        mean = S1[ev] / S0[ev, None]
        g = (X[ev] - mean).sum(axis=0)
        H = np.zeros((p, p))
        v = S2[ev] / S0[ev, None, None] - mean[:, :, None] * mean[:, None, :]
        H = v.sum(axis=0)
        return ll, g, H
    ll_old = -np.inf
    for _ in range(iters):
        ll, g, H = ll_grad_hess(beta)
        step = np.linalg.solve(H + 1e-9 * np.eye(p), g)
        # damped step
        s = 1.0
        while s > 1e-4:
            ll_new, _, _ = ll_grad_hess(beta + s * step)
            if ll_new >= ll - 1e-10:
                break
            s *= 0.5
        beta = beta + s * step
        if abs(ll_new - ll) < 1e-9:
            ll = ll_new
            break
    ll_final, _, _ = ll_grad_hess(beta)
    return beta, ll_final

def gen(n, sig_s, gamma, rng, shape=1.2, cens_rate=None):
    s = rng.normal(0, sig_s, n); z = rng.normal(0, 1, n)
    eta = s + gamma * z
    u = rng.random(n)
    T = (-np.log(u) / np.exp(eta)) ** (1.0 / shape) * 900.0   # Weibull, scale ~900 d
    C = rng.exponential(cens_rate, n) if cens_rate else np.full(n, np.inf)
    t = np.minimum(T, C); e = (T <= C).astype(int)
    return s, z, np.round(t), e

def main(out, n_sims=150, B=100):
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261229)
    n = 974
    # calibrate sig_s so that population C(s) ~ 0.65 and censoring ~47%
    cens_scale = 2300.0
    sig_s = 0.52
    s, z, t, e = gen(4000, sig_s, 0.0, np.random.default_rng(1), cens_rate=cens_scale)
    c0 = harrell_c(t, e, s)
    cens_frac = 1 - e.mean()
    res = {"calibration": {"sig_s": sig_s, "censor_exp_scale": cens_scale, "baseline_population_C_n4000": float(c0), "censoring_fraction": float(cens_frac)}, "scenarios": {}}
    for gamma in [0.0, 0.08, 0.14, 0.20]:
        # population delta C (n=4000, 3 reps)
        dcs = []
        for r in range(3):
            s_, z_, t_, e_ = gen(4000, sig_s, gamma, np.random.default_rng(100 + r), cens_rate=cens_scale)
            dcs.append(harrell_c(t_, e_, s_ + gamma * z_) - harrell_c(t_, e_, s_))
        lrt_p, dc_ci_excl, dc_pt, dc_ge001, wald_p = [], [], [], [], []
        for k in range(n_sims):
            s_, z_, t_, e_ = gen(n, sig_s, gamma, rng, cens_rate=cens_scale)
            b0, ll0 = cox_ll_fit(t_, e_, s_[:, None])
            b1, ll1 = cox_ll_fit(t_, e_, np.c_[s_, z_])
            stat = max(2 * (ll1 - ll0), 0.0)
            lrt_p.append(1 - chi2.cdf(stat, 1))
            sc0 = b0[0] * s_; sc1 = np.c_[s_, z_] @ b1
            d_pt = harrell_c(t_, e_, sc1) - harrell_c(t_, e_, sc0)
            ds = []
            for b in range(B):
                idx = rng.integers(0, n, n)
                ds.append(harrell_c(t_[idx], e_[idx], sc1[idx]) - harrell_c(t_[idx], e_[idx], sc0[idx]))
            lo, hi = np.percentile(ds, [2.5, 97.5])
            dc_ci_excl.append(bool(lo > 0)); dc_pt.append(d_pt); dc_ge001.append(bool(d_pt >= 0.001))
        res["scenarios"][f"gamma={gamma}"] = {
            "population_deltaC_mean_of_3_reps_n4000": float(np.mean(dcs)),
            "LRT_power_alpha05": float(np.mean(np.array(lrt_p) < 0.05)),
            "apparent_deltaC_bootstrap_CI_excludes_0_power": float(np.mean(dc_ci_excl)),
            "apparent_deltaC_point_ge_0.001_rate": float(np.mean(dc_ge001)),
            "mean_apparent_deltaC": float(np.mean(dc_pt)),
            "n_sims": n_sims, "B": B,
        }
        print(f"gamma={gamma}", res["scenarios"][f"gamma={gamma}"], flush=True)
    res["runtime_seconds"] = time.perf_counter() - t0
    res["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path(out).write_text(json.dumps(res, indent=1, sort_keys=True))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 150, int(sys.argv[3]) if len(sys.argv) > 3 else 100)

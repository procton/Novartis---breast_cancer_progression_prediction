"""M26X scalarization / ranking-optimality simulations (synthetic only).

Questions answered numerically
  Q1  Is the reference-average (Borda-type) scalarization R(i)=mean_j D(i,j) the expected-concordance optimum?
      -> exhaustive enumeration over all orderings for small populations (m=7), several hazard regimes.
  Q2  How large can the loss from a non-optimal scalarization / from ignoring non-proportional hazards be at
      realistic effect sizes?  -> population-level expected concordance for n=300 synthetic cohorts with a
      true time-varying component; local-search optimum as a (lower) bound on the achievable maximum.
  Q3  Does the reference population matter?  -> Kendall tau between R orderings under shifted references.
  Q4  Minimal realizable counterexamples (cyclic preferences, Borda != optimum).

Expected concordance of a deterministic score r (population limit, ratio of expectations):
    C(r) = sum_{i!=j} W_ij 1[r_i > r_j] / sum_{i!=j} W_ij,   W_ij = int f_i G_i S_j G_j dt
(G=1 gives the latent-time version).  All hazards are piecewise constant on (0,266],(266,631],(631,inf).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import resource
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from scipy.stats import kendalltau

WIDTHS = np.array([266.0, 365.0, np.inf])
LOWERS = np.array([0.0, 266.0, 631.0])


def surv_start(lam):
    n = lam.shape[0]
    s = np.ones((n, 3))
    s[:, 1] = np.exp(-lam[:, 0] * 266.0)
    s[:, 2] = np.exp(-lam[:, 0] * 266.0 - lam[:, 1] * 365.0)
    return s


def W_matrix(lam, rho=None):
    """W[i,j] = int f_i G_i S_j G_j dt with G_i(t)=exp(-rho_i t) (closed form, own derivation)."""
    n = lam.shape[0]
    rho = np.zeros(n) if rho is None else np.asarray(rho, float)
    S0 = surv_start(lam)
    W = np.zeros((n, n))
    for k in range(3):
        h = lam[:, k][:, None] + lam[:, k][None, :] + rho[:, None] + rho[None, :]
        pre = S0[:, k][:, None] * S0[:, k][None, :] * np.exp(-(rho[:, None] + rho[None, :]) * LOWERS[k])
        if math.isinf(WIDTHS[k]):
            fac = np.where(h > 0, lam[:, k][:, None] / np.where(h > 0, h, 1.0), 0.0)
        else:
            fac = np.where(h > 0, lam[:, k][:, None] / np.where(h > 0, h, 1.0) * (-np.expm1(-h * WIDTHS[k])), lam[:, k][:, None] * WIDTHS[k])
        W += pre * fac
    np.fill_diagonal(W, 0.0)
    return W


def D_matrix(lam):
    W = W_matrix(lam)
    return W - W.T


def exp_C(W, r):
    gt = (r[:, None] > r[None, :]).astype(float) + 0.5 * (r[:, None] == r[None, :]).astype(float)
    np.fill_diagonal(gt, 0.0)
    return float((W * gt).sum() / W.sum())


def rmst_score(lam, horizon=631.0):
    s0 = surv_start(lam)
    a = [(-np.expm1(-lam[:, k] * w) / np.where(lam[:, k] > 0, lam[:, k], 1.0)) for k, w in enumerate((266.0, 365.0))]
    r = s0[:, 0] * a[0] + s0[:, 1] * a[1]
    return -r  # higher = riskier


def local_search(order, W, passes=6):
    """Insertion local search maximising sum_{a above b} W[a,b]; order = indices from highest to lowest risk."""
    order = list(order)
    n = len(order)
    for _ in range(passes):
        improved = False
        for e in list(order):
            rest = [u for u in order if u != e]
            a = W[rest, e]  # u above e contributes W[u,e]
            b = W[e, rest]  # e above u contributes W[e,u]
            cum_a = np.concatenate([[0.0], np.cumsum(a)])
            tot_b = b.sum()
            cum_b = np.concatenate([[0.0], np.cumsum(b)])
            score = cum_a + (tot_b - cum_b)
            p = int(np.argmax(score))
            new = rest[:p] + [e] + rest[p:]
            cur_pos = order.index(e)
            cur_score = score[cur_pos]
            if score[p] > cur_score + 1e-15:
                order = new
                improved = True
        if not improved:
            break
    return order


def order_to_score(order, n):
    r = np.zeros(n)
    for rank, idx in enumerate(order):
        r[idx] = n - rank
    return r


# ----------------------------------------------------------------------------------------------
def regime_hazards(rng, m, regime):
    base = np.array([7e-4, 6e-4, 4e-4])
    if regime == "PH":
        lp = rng.normal(scale=0.6, size=m)
        return base[None, :] * np.exp(lp)[:, None]
    if regime == "mild_nonPH":
        lp = rng.normal(scale=0.6, size=m)
        pert = rng.normal(scale=0.2, size=(m, 3))
        return base[None, :] * np.exp(lp[:, None] + pert)
    if regime == "strong_nonPH":
        pert = rng.normal(scale=0.7, size=(m, 3))
        return base[None, :] * np.exp(pert)
    raise ValueError(regime)


def exhaustive_best(W):
    m = W.shape[0]
    perms = np.array(list(itertools.permutations(range(m))))  # perms[p, rank] = patient at that rank (0 = highest risk)
    rank_of = np.empty_like(perms)
    for r in range(m):
        rank_of[np.arange(len(perms)), perms[:, r]] = m - r  # higher value = higher risk
    gt = rank_of[:, :, None] > rank_of[:, None, :]
    scores = (gt * W[None, :, :]).sum(axis=(1, 2))
    p = int(np.argmax(scores))
    return float(scores[p] / W.sum()), rank_of[p].astype(float)


def q1_exhaustive(seed=71, pops=600, m=7, rho_levels=(0.0, 0.0012)):
    rng = np.random.default_rng(seed)
    out = {}
    for regime in ("PH", "mild_nonPH", "strong_nonPH"):
        for rho in rho_levels:
            gaps = {"borda_D": [], "borda_Wdiff": [], "neg_rmst": [], "ph_lp_proxy": []}
            opt_hits = {k: 0 for k in gaps}
            cyc = 0
            for _ in range(pops):
                lam = regime_hazards(rng, m, regime)
                W = W_matrix(lam, np.full(m, rho))
                best, _ = exhaustive_best(W)
                D = D_matrix(lam)
                A = W - W.T
                # tournament cyclic? any 3-cycle in sign(A)
                sg = np.sign(A)
                has_cycle = any(sg[a, b] > 0 and sg[b, c] > 0 and sg[c, a] > 0 for a, b, c in itertools.permutations(range(m), 3))
                cyc += int(has_cycle)
                cands = {
                    "borda_D": D.mean(axis=1),
                    "borda_Wdiff": A.mean(axis=1),
                    "neg_rmst": rmst_score(lam),
                    "ph_lp_proxy": np.log(lam).mean(axis=1),
                }
                for k, r in cands.items():
                    c = exp_C(W, r)
                    gaps[k].append(best - c)
                    opt_hits[k] += int(best - c < 1e-12)
            out[f"{regime}|rho={rho}"] = {
                "pops": pops,
                "m": m,
                "fraction_populations_with_preference_cycle": cyc / pops,
                **{f"{k}_mean_gap": float(np.mean(v)) for k, v in gaps.items()},
                **{f"{k}_max_gap": float(np.max(v)) for k, v in gaps.items()},
                **{f"{k}_fraction_optimal": opt_hits[k] / pops for k in gaps},
            }
    return out


def minimal_counterexamples(seed=72, tries=4000):
    """Smallest realizable populations (m=3,4) where the M26 Borda ordering is strictly suboptimal."""
    rng = np.random.default_rng(seed)
    found = {}
    for m in (3, 4):
        best = None
        for _ in range(tries):
            lam = regime_hazards(rng, m, "strong_nonPH")
            for rho in (0.0, 0.0012):
                W = W_matrix(lam, np.full(m, rho))
                opt, _ = exhaustive_best(W)
                r = D_matrix(lam).mean(axis=1) if rho == 0.0 else (W - W.T).mean(axis=1)
                gap = opt - exp_C(W, r)
                A = W - W.T
                sg = np.sign(A)
                cyc = any(sg[a, b] > 0 and sg[b, c] > 0 and sg[c, a] > 0 for a, b, c in itertools.permutations(range(m), 3))
                if gap > 1e-4 and (best is None or gap > best["gap_expected_C"]):
                    best = {"m": m, "censoring_rate": rho, "hazards_per_day": lam.round(7).tolist(), "gap_expected_C": float(gap),
                            "optimal_expected_C": float(opt), "borda_expected_C": float(exp_C(W, r)), "cyclic_tournament": bool(cyc),
                            "borda_scores": r.round(5).tolist()}
        found[f"m={m}"] = best
    return found


# ----------------------------------------------------------------------------------------------
def make_cohort(rng, n, s_tv, sd_lp=0.6, p=6, rho=0.0007):
    X = rng.normal(size=(n, p))
    beta = rng.normal(size=p)
    beta *= sd_lp / np.sqrt((beta**2).sum())
    # time-varying component on axes 0 and 1: gamma_k = s*(+1,0,-1)
    gam = np.array([[1.0, 1.0], [0.0, 0.0], [-1.0, -1.0]]) * s_tv
    base = np.array([7e-4, 6e-4, 4e-4])
    lp = X @ beta
    lam = np.exp(np.log(base)[None, :] + lp[:, None] + X[:, :2] @ gam.T)
    return X, beta, lam, np.full(n, rho), gam


def q2_headroom(seed=73, n=300, reps=12, s_levels=(0.0, 0.05, 0.1, 0.2, 0.3, 0.5), rho=0.0007):
    rng = np.random.default_rng(seed)
    res = {}
    for s in s_levels:
        rows = []
        for _ in range(reps):
            X, beta, lam, rho_v, gam = make_cohort(rng, n, s, rho=rho)
            W = W_matrix(lam, rho_v)
            Wl = W_matrix(lam, None)  # latent-time target
            # PH projection: best single LP of the form x'beta + sum_k w_k * x[:, :2] gamma_k, w=expected event shares
            w = np.array([0.33, 0.31, 0.36])
            lp_ph = X @ beta + X[:, :2] @ (w @ gam)
            borda_D = (Wl - Wl.T).mean(axis=1)
            borda_W = (W - W.T).mean(axis=1)
            order = list(np.argsort(-borda_W))
            order = local_search(order, W)
            ls = order_to_score(order, n)
            rows.append({
                "C_obs_PH_projection": exp_C(W, lp_ph),
                "C_obs_borda_latent_D": exp_C(W, borda_D),
                "C_obs_borda_observed_W": exp_C(W, borda_W),
                "C_obs_local_search_opt": exp_C(W, ls),
                "C_latent_PH_projection": exp_C(Wl, lp_ph),
                "C_latent_borda_latent_D": exp_C(Wl, borda_D),
            })
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg["gain_borda_D_over_PH_obs"] = agg["C_obs_borda_latent_D"] - agg["C_obs_PH_projection"]
        agg["gain_borda_W_over_PH_obs"] = agg["C_obs_borda_observed_W"] - agg["C_obs_PH_projection"]
        agg["gain_local_search_over_PH_obs"] = agg["C_obs_local_search_opt"] - agg["C_obs_PH_projection"]
        agg["gain_borda_D_over_PH_latent"] = agg["C_latent_borda_latent_D"] - agg["C_latent_PH_projection"]
        agg["early_to_late_HR_ratio_per_SD"] = math.exp(2 * s)
        res[f"s_tv={s}"] = agg
    return res


def q3_reference_dependence(seed=74, n=300, s_tv=0.3, shifts=(0.0, 0.5, 1.0)):
    rng = np.random.default_rng(seed)
    X, beta, lam, rho_v, gam = make_cohort(rng, n, s_tv)
    out = {}
    for s_tv_case in (0.0, s_tv):
        X, beta, lam, rho_v, gam = make_cohort(np.random.default_rng(seed), n, s_tv_case)
        base = np.array([7e-4, 6e-4, 4e-4])
        res = {}
        # reference populations: same DGP with a covariate shift of the mean on the two TV axes
        rr = np.random.default_rng(seed + 1)
        Xr0 = rr.normal(size=(400, X.shape[1]))
        orders = []
        for sh in shifts:
            Xr = Xr0.copy()
            Xr[:, :2] += sh
            lam_r = np.exp(np.log(base)[None, :] + (Xr @ beta)[:, None] + Xr[:, :2] @ gam.T)
            S0q, S0r = surv_start(lam), surv_start(lam_r)
            # D(query, reference) via the same closed form as D_matrix on the stacked set
            allh = np.vstack([lam, lam_r])
            Dfull = D_matrix(allh)
            R = Dfull[:n, n:].mean(axis=1)
            orders.append(R)
        taus = [float(kendalltau(orders[0], o).statistic) for o in orders[1:]]
        res["kendall_tau_vs_unshifted_reference"] = dict(zip([str(s) for s in shifts[1:]], taus))
        out[f"s_tv={s_tv_case}"] = res
    return out


def main(out_path):
    t0 = time.perf_counter()
    res = {
        "script": "reports/m26x/diagnostics/scalarization_sims.py",
        "command": "OMP_NUM_THREADS=4 .venv/bin/python reports/m26x/diagnostics/scalarization_sims.py <out.json>",
        "seeds": {"q1": 71, "counterexamples": 72, "q2": 73, "q3": 74},
        "Q1_exhaustive_small_populations": q1_exhaustive(),
        "Q4_minimal_counterexamples": minimal_counterexamples(),
        "Q2_headroom_n300": q2_headroom(),
        "Q3_reference_dependence": q3_reference_dependence(),
        "data_used": "synthetic only",
    }
    res["runtime_seconds"] = time.perf_counter() - t0
    res["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print("runtime", res["runtime_seconds"], "rss", res["peak_rss_kib"])
    for k, v in res["Q1_exhaustive_small_populations"].items():
        print(k, {a: round(b, 5) for a, b in v.items() if "mean_gap" in a or "cycle" in a or a.endswith("fraction_optimal")})
    for k, v in res["Q2_headroom_n300"].items():
        print(k, {a: round(b, 5) for a, b in v.items() if a.startswith("gain") or a == "C_obs_PH_projection"})
    print(res["Q3_reference_dependence"])
    print(json.dumps(res["Q4_minimal_counterexamples"], indent=None)[:1500])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/m26x_scalarization.json")

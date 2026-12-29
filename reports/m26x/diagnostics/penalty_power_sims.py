"""M26X synthetic experiments: penalty strength, effective degrees of freedom, recovery and detection power
of time-dependent (non-proportional) coefficients in an M26-like model; plus a check of the metastatic-count
representation question.  Synthetic data only; own penalised piecewise-exponential (PEM) fitter.

Model (same family as M26):  log lam_ik = alpha_k + x_i'beta + z_i' gamma_k,  sum_k gamma_k = 0,
objective  (1/n) sum_i sum_k [exposure_ik exp(eta_ik) - event_ik eta_ik] + (lam_b/2)|beta|^2 + (lam_g/2)|theta|^2
with the orthonormal zero-sum contrast basis C (gamma_a = C theta_a).

Usage: python penalty_power_sims.py <out.json> [n_sims]
"""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from lifelines.utils import concordance_index
from scipy import stats
from scipy.optimize import minimize

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scalarization_sims import surv_start  # noqa: E402

C_BASIS = np.array([[1 / np.sqrt(2), 1 / np.sqrt(6)], [-1 / np.sqrt(2), 1 / np.sqrt(6)], [0.0, -2 / np.sqrt(6)]])
EDGES = np.array([0.0, 266.0, 631.0])


def piecewise_data(tau):
    expo = np.stack([np.clip(tau, 0, 266.0), np.clip(tau - 266.0, 0, 365.0), np.clip(tau - 631.0, 0, None)], 1)
    return expo


def events_matrix(tau, delta):
    ev = np.zeros((len(tau), 3))
    ev[:, 0] = (delta == 1) & (tau <= 266.0)
    ev[:, 1] = (delta == 1) & (tau > 266.0) & (tau <= 631.0)
    ev[:, 2] = (delta == 1) & (tau > 631.0)
    return ev


class PEM:
    def __init__(self, X, Z, tau, delta, lam_b, lam_g, tv=True):
        self.X, self.Z = X, Z
        self.n, self.p = X.shape
        self.na = Z.shape[1]
        self.expo = piecewise_data(tau)
        self.ev = events_matrix(tau, delta)
        self.lam_b, self.lam_g, self.tv = lam_b, lam_g, tv

    def eta(self, par):
        a = par[:3]
        b = par[3 : 3 + self.p]
        e = a[None, :] + (self.X @ b)[:, None]
        if self.tv:
            th = par[3 + self.p :].reshape(self.na, 2)
            e = e + self.Z @ (C_BASIS @ th.T).T
        return e

    def fg(self, par):
        eta = self.eta(par)
        mu = self.expo * np.exp(np.minimum(eta, 50.0))
        b = par[3 : 3 + self.p]
        val = (mu - self.ev * eta).sum() / self.n + 0.5 * self.lam_b * float(b @ b)
        d = (mu - self.ev) / self.n
        g = [d.sum(0), self.X.T @ d.sum(1) + self.lam_b * b]
        if self.tv:
            th = par[3 + self.p :].reshape(self.na, 2)
            val += 0.5 * self.lam_g * float((th * th).sum())
            Gm = d.T @ self.Z  # (3, na)
            g.append(((C_BASIS.T @ Gm).T + self.lam_g * th).reshape(-1))
        return val, np.concatenate(g)

    def fit(self):
        x0 = np.concatenate([np.log(np.maximum(self.ev.sum(0), 1) / self.expo.sum(0)), np.zeros(self.p), np.zeros(self.na * 2 if self.tv else 0)])
        r = minimize(self.fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-14, "gtol": 1e-9})
        self.par = r.x
        self.val = r.fun
        self.ok = bool(r.success)
        return self

    def hazards(self, X, Z):
        a = self.par[:3]
        b = self.par[3 : 3 + self.p]
        e = a[None, :] + (X @ b)[:, None]
        if self.tv:
            th = self.par[3 + self.p :].reshape(self.na, 2)
            e = e + Z @ (C_BASIS @ th.T).T
        return np.exp(e)

    def gamma(self):
        th = self.par[3 + self.p :].reshape(self.na, 2)
        return C_BASIS @ th.T  # (3, na)

    def data_information_theta(self):
        """theta-block of the *data* Hessian (1/n) sum mu J J' at the fitted point (not including penalty)."""
        eta = self.eta(self.par)
        mu = self.expo * np.exp(eta)
        na = self.na
        info = np.zeros((na * 2, na * 2))
        for k in range(3):
            J = np.zeros((self.n, na * 2))
            for a in range(na):
                for m in range(2):
                    J[:, a * 2 + m] = self.Z[:, a] * C_BASIS[k, m]
            info += (J * mu[:, k : k + 1]).T @ J
        return info / self.n


def W_rect(la, lb):
    """[a,b] = int f_a S_b dt (closed form)."""
    Sa, Sb = surv_start(la), surv_start(lb)
    out = np.zeros((la.shape[0], lb.shape[0]))
    for k, w in enumerate((266.0, 365.0, np.inf)):
        h = la[:, k][:, None] + lb[:, k][None, :]
        pre = Sa[:, k][:, None] * Sb[:, k][None, :]
        fac = la[:, k][:, None] / h * (1.0 if np.isinf(w) else -np.expm1(-h * w))
        out += pre * fac
    return out


def pair_score(lam_q, lam_r):
    return (W_rect(lam_q, lam_r) - W_rect(lam_r, lam_q).T).mean(axis=1)


def gen_cohort(rng, n, p, s_tv, beta, rho=0.0007, sd_lp=0.55):
    X = rng.normal(size=(n, p))
    gam = np.array([[1.0, 1.0], [0.0, 0.0], [-1.0, -1.0]]) * s_tv
    base = np.array([7e-4, 6e-4, 4e-4])
    lam = np.exp(np.log(base)[None, :] + (X @ beta)[:, None] + X[:, :2] @ gam.T)
    E = rng.exponential(size=n)
    H1 = lam[:, 0] * 266.0
    H2 = H1 + lam[:, 1] * 365.0
    t = np.where(E < H1, E / lam[:, 0], np.where(E < H2, 266.0 + (E - H1) / lam[:, 1], 631.0 + (E - H2) / lam[:, 2]))
    c = rng.exponential(1.0 / rho, size=n)
    tau = np.minimum(t, c)
    delta = (t <= c).astype(int)
    tau = np.maximum(np.ceil(tau), 1.0)  # integer residual days
    return X, tau, delta, lam, gam


def shrink_summary(info, lam_g):
    ev = np.linalg.eigvalsh(info)
    f = ev / (ev + lam_g)
    return {"eigs_data_info_per_patient": ev.tolist(), "shrink_factors": f.tolist(), "effective_df_of_4": float(f.sum())}


def main(out_path, n_sims=100):
    t0 = time.perf_counter()
    rng = np.random.default_rng(91)
    n_train, n_test, p = 779, 2500, 12
    scenarios = (0.0, 0.05, 0.1, 0.2, 0.3)
    lam_gs = (0.0, 0.05, 0.5, 5.0)
    out = {"n_train": n_train, "n_test": n_test, "p": p, "n_sims": n_sims, "lambda_beta": 0.1, "scenarios": {}}
    beta = rng.normal(size=p)
    beta *= 0.55 / np.sqrt((beta**2).sum())
    for s in scenarios:
        rec = {lg: {"gamma_slope": [], "gamma_norm_ratio": [], "dC_tv_minus_ph": [], "eff_df": []} for lg in lam_gs}
        lrt, oracle_gain, oracle_est_gap, ph_c, info_eigs = [], [], [], [], []
        events_frac = []
        for sim in range(n_sims):
            rs = np.random.default_rng(1000 * int(round(1000 * s)) + sim)
            X, tau, delta, lam, gam = gen_cohort(rs, n_train, p, s, beta)
            Xt, taut, deltat, lamt, _ = gen_cohort(rs, n_test, p, s, beta)
            events_frac.append(delta.mean())
            ph = PEM(X, X[:, :2], tau, delta, 0.1, 0.0, tv=False).fit()
            lp_ph = Xt @ ph.par[3:]
            c_ph = concordance_index(taut, -lp_ph, deltat)
            ph_c.append(c_ph)
            # unpenalised TV for LRT (lam_g = 0)
            for lg in lam_gs:
                tv = PEM(X, X[:, :2], tau, delta, 0.1, lg, tv=True).fit()
                sc = pair_score(tv.hazards(Xt, Xt[:, :2]), tv.hazards(X, X[:, :2]))
                dC = concordance_index(taut, -sc, deltat) - c_ph
                rec[lg]["dC_tv_minus_ph"].append(dC)
                g = tv.gamma()
                if s > 0:
                    rec[lg]["gamma_slope"].append(float((g * gam).sum() / (gam * gam).sum()))
                    rec[lg]["gamma_norm_ratio"].append(float(np.linalg.norm(g) / np.linalg.norm(gam)))
                if lg == 0.0:
                    # LRT: compare penalised objective values scaled to log-lik (penalties on beta equal in both models)
                    lrt.append(2.0 * (ph.val - tv.val) * n_train)
                    info = tv.data_information_theta()
                    info_eigs.append(np.linalg.eigvalsh(info))
            # oracle: true hazards pair score for test vs reference
            lam_ref = np.exp(np.log(np.array([7e-4, 6e-4, 4e-4]))[None, :] + (X @ beta)[:, None] + X[:, :2] @ (np.array([[1.0, 1.0], [0.0, 0.0], [-1.0, -1.0]]) * s).T)
            sc_or = pair_score(lamt, lam_ref)
            # oracle PH projection: true common LP + event-share-weighted average of the true gamma_k (isolates non-PH headroom
            # from estimation error of beta-hat, which the fitted PH model carries)
            w_ev = np.array([0.33, 0.31, 0.36])
            lp_true_ph = Xt @ beta + Xt[:, :2] @ (w_ev @ (np.array([[1.0, 1.0], [0.0, 0.0], [-1.0, -1.0]]) * s))
            oracle_gain.append(concordance_index(taut, -sc_or, deltat) - concordance_index(taut, -lp_true_ph, deltat))
            oracle_est_gap.append(concordance_index(taut, -lp_true_ph, deltat) - c_ph)
        crit = stats.chi2.ppf(0.95, 4)
        ie = np.mean(np.array(info_eigs), axis=0)
        sc_ = {
            "true_gamma_profile": "(+s, 0, -s) on both axes",
            "early_to_late_hazard_ratio_per_SD_axis": math.exp(2 * s),
            "mean_event_fraction": float(np.mean(events_frac)),
            "mean_PH_heldout_C": float(np.mean(ph_c)),
            "LRT_power_alpha_0.05_df4_unpenalised": float(np.mean(np.array(lrt) > crit)),
            "mean_LRT_statistic": float(np.mean(lrt)),
            "mean_data_information_eigs_per_patient_theta_block": ie.tolist(),
            "oracle_true_hazard_pair_minus_PH_heldout_dC": {"mean": float(np.mean(oracle_gain)), "se": float(np.std(oracle_gain, ddof=1) / math.sqrt(n_sims))},
            "oracle_PHprojection_minus_fittedPH_heldout_dC_estimation_error": {"mean": float(np.mean(oracle_est_gap)), "se": float(np.std(oracle_est_gap, ddof=1) / math.sqrt(n_sims))},
            "by_lambda_gamma": {},
        }
        for lg in lam_gs:
            d = np.array(rec[lg]["dC_tv_minus_ph"])
            sc_["by_lambda_gamma"][str(lg)] = {
                "dC_tv_pair_minus_ph_mean": float(d.mean()),
                "dC_se": float(d.std(ddof=1) / math.sqrt(n_sims)),
                "fraction_dC_gt_0": float((d > 0).mean()),
                "fraction_dC_ge_0.001": float((d >= 0.001).mean()),
                "gamma_regression_slope_on_truth": float(np.mean(rec[lg]["gamma_slope"])) if rec[lg]["gamma_slope"] else None,
                "gamma_norm_ratio_est_over_true": float(np.mean(rec[lg]["gamma_norm_ratio"])) if rec[lg]["gamma_norm_ratio"] else None,
                "shrink_factors_from_information": shrink_summary(np.diag(ie), lg) if lg > 0 else None,
            }
        out["scenarios"][f"s={s}"] = sc_
        print(f"s={s}", {lg: round(v["dC_tv_pair_minus_ph_mean"], 5) for lg, v in sc_["by_lambda_gamma"].items()},
              "LRT power", round(sc_["LRT_power_alpha_0.05_df4_unpenalised"], 3), "oracle", round(sc_["oracle_true_hazard_pair_minus_PH_heldout_dC"]["mean"], 5),
              "slope@0.5", sc_["by_lambda_gamma"]["0.5"]["gamma_regression_slope_on_truth"], flush=True)
    out["count_representation"] = count_representation_check()
    out["runtime_seconds"] = time.perf_counter() - t0
    out["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    json.dump(out, open(out_path, "w"), indent=1, default=float)
    print("runtime", out["runtime_seconds"], "rss", out["peak_rss_kib"])


# ----------------------------------------------------------------------------------------------
def count_representation_check(seed=95):
    """Is 'six slot indicators in beta + count only in the zero-sum time interaction' equivalent to a
    hierarchical model with an explicit common count coefficient?"""
    rng = np.random.default_rng(seed)
    n = 800
    prev = np.array([0.24, 0.20, 0.10, 0.15, 0.08, 0.12])
    slots = (rng.random((n, 6)) < prev).astype(float)
    ecog = rng.normal(size=n)
    count = slots.sum(1)
    beta_slots = np.array([0.05, 0.10, 0.25, -0.1, 0.0, 0.2])
    tv_count = np.array([0.12, 0.0, -0.12])
    base = np.array([7e-4, 6e-4, 4e-4])
    zc = (count - count.mean()) / count.std()
    lam = np.exp(np.log(base)[None, :] + (slots @ beta_slots + 0.15 * ecog)[:, None] + zc[:, None] * tv_count[None, :])
    E = rng.exponential(size=n)
    H1, H2 = lam[:, 0] * 266, lam[:, 0] * 266 + lam[:, 1] * 365
    t = np.where(E < H1, E / lam[:, 0], np.where(E < H2, 266 + (E - H1) / lam[:, 1], 631 + (E - H2) / lam[:, 2]))
    c = rng.exponential(1 / 0.0007, size=n)
    tau = np.maximum(np.ceil(np.minimum(t, c)), 1.0)
    delta = (t <= c).astype(int)

    def std(a):
        return (a - a.mean(0)) / a.std(0)

    S6 = std(slots)
    zcount = std(count[:, None])
    ze = std(ecog[:, None])
    Z = np.hstack([ze, zcount])  # axes: ecog, count
    XA = np.hstack([S6, ze])  # slots + ecog main (project-style: no explicit count main effect)
    XB = np.hstack([S6, ze, zcount])  # hierarchical: explicit common count coefficient
    out = {}
    for lam_b in (1e-8, 0.1):
        A = PEM(XA, Z, tau, delta, lam_b, 0.5, tv=True).fit()
        B = PEM(XB, Z, tau, delta, lam_b, 0.5, tv=True).fit()
        hA, hB = A.hazards(XA, Z), B.hazards(XB, Z)
        out[f"lambda_beta={lam_b}"] = {
            "max_abs_log_hazard_difference_A_vs_B": float(np.max(np.abs(np.log(hA) - np.log(hB)))),
            "objective_A_minus_B_unpenalised_part": float(A.val - B.val),
            "kendall_tau_of_PH_linear_predictors": float(stats.kendalltau(XA @ A.par[3:3 + XA.shape[1]], XB @ B.par[3:3 + XB.shape[1]]).statistic),
            "count_common_coefficient_in_B": float(B.par[3 + XB.shape[1] - 1]),
        }
    # missing constituents: MCAR 3% per slot.  Project rule: count = NaN if any slot missing -> median imputation.
    miss = rng.random((n, 6)) < 0.03
    slots_m = np.where(miss, np.nan, slots)
    count_proj = slots_m.sum(1)  # NaN if any missing
    med = np.nanmedian(count_proj)
    count_imp_proj = np.where(np.isnan(count_proj), med, count_proj)
    slots_filled = np.where(np.isnan(slots_m), np.nanmedian(slots_m, axis=0), slots_m)
    count_slotwise = slots_filled.sum(1)
    anym = miss.any(1)
    out["missing_constituents_MCAR_3pct"] = {
        "fraction_patients_with_any_missing_slot": float(anym.mean()),
        "fraction_with_count_imputed_differently_projectrule_vs_slotwise": float((count_imp_proj != count_slotwise).mean()),
        "mean_abs_count_error_project_rule_vs_truth_in_missing_rows": float(np.abs(count_imp_proj - count)[anym].mean()),
        "mean_abs_count_error_slotwise_vs_truth_in_missing_rows": float(np.abs(count_slotwise - count)[anym].mean()),
        "note": "In the 974-patient development population no METALOC slot is blank (see 04_data_information_coverage.md), so this branch is inactive in M26 but would silently degrade the time-axis if triggered.",
    }
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/m26x_power.json", int(sys.argv[2]) if len(sys.argv) > 2 else 100)

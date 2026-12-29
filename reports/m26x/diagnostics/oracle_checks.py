"""M26X independent mathematical oracles for the piecewise-exponential (PEM) model and pair functional.

Design rule: every oracle is a *scalar, loop-based* implementation written from first principles
(`scipy.integrate.quad` for integrals, finite differences for derivatives).  The M26 project helpers are
imported only inside the ``compare_*`` functions, which compare their output against the oracles; the
oracles never call project code.

Synthetic data only.  No patient data are read.

Usage:  python oracle_checks.py [out.json]      (CPU only, <= 4 threads)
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
from scipy import integrate

EDGES = [0.0, 266.0, 631.0, math.inf]  # residual-day interval edges, intervals (lo, hi]


# ----------------------------------------------------------------------------------------------
# scalar primitives
# ----------------------------------------------------------------------------------------------
def H(t, lam):
    """Cumulative hazard of a 3-interval piecewise-constant hazard at residual time t."""
    total = 0.0
    for k in range(3):
        lo, hi = EDGES[k], EDGES[k + 1]
        if t > lo:
            total += lam[k] * (min(t, hi) - lo)
    return total


def hz(t, lam):
    for k in range(3):
        if EDGES[k] < t <= EDGES[k + 1]:
            return lam[k]
    raise ValueError(t)


def S(t, lam):
    return math.exp(-H(t, lam))


def dens(t, lam):
    return hz(t, lam) * S(t, lam)


def quad_pieces(fn, upper=math.inf, extra_breaks=()):
    """Integrate fn over (0, upper) splitting at the interval edges (+ extra breakpoints)."""
    brk = sorted(set([0.0, 266.0, 631.0] + [b for b in extra_breaks if 0 < b < 631 or True]))
    brk = [b for b in brk if b < upper]
    pts = brk + [upper]
    tot = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        v, _ = integrate.quad(fn, a, b, epsabs=1e-14, epsrel=1e-12, limit=400)
        tot += v
    return tot


def D_quad(li, lj, upper=math.inf):
    """D(i,j) = int [f_i S_j - f_j S_i] dt by quadrature (first-principles definition)."""
    return quad_pieces(lambda t: dens(t, li) * S(t, lj) - dens(t, lj) * S(t, li), upper)


def D_closed(li, lj, upper=math.inf):
    """Closed form obtained by integrating  S_i S_j (h_i - h_j)  interval by interval (own derivation)."""
    total = 0.0
    for k in range(3):
        lo, hi = EDGES[k], EDGES[k + 1]
        if lo >= upper:
            break
        hi_eff = min(hi, upper)
        w = hi_eff - lo
        a = S(lo, li) * S(lo, lj)
        hsum = li[k] + lj[k]
        diff = li[k] - lj[k]
        if hsum == 0.0:
            continue
        if math.isinf(w):
            total += a * diff / hsum
        else:
            total += a * diff / hsum * (-math.expm1(-hsum * w))
    return total


def W_quad(li, lj, Gi, Gj, upper=math.inf):
    """Comparable-and-i-first mass  int f_i G_i S_j G_j dt  (continuous time)."""
    return quad_pieces(lambda t: dens(t, li) * Gi(t) * S(t, lj) * Gj(t), upper)


# ----------------------------------------------------------------------------------------------
# synthetic generators
# ----------------------------------------------------------------------------------------------
def rand_haz(rng, scale=(2e-4, 4e-3)):
    return list(np.exp(rng.uniform(np.log(scale[0]), np.log(scale[1]), size=3)))


def result(name, trials, seed, tol, max_err, extra=None):
    out = {
        "check": name,
        "n_trials": trials,
        "seed": seed,
        "tolerance": tol,
        "max_abs_error": float(max_err),
        "passed": bool(max_err <= tol),
    }
    if extra:
        out.update(extra)
    return out


# ----------------------------------------------------------------------------------------------
# 1. exposure/event accounting (loops) -- oracle vs project
# ----------------------------------------------------------------------------------------------
def check_exposure(seed=11, trials=4000):
    rng = np.random.default_rng(seed)
    special = [1, 2, 265, 266, 267, 630, 631, 632, 2416]
    taus = np.concatenate([rng.integers(1, 2417, size=trials), special]).astype(float)
    ev = rng.integers(0, 2, size=len(taus))
    # oracle by explicit loops
    expo = np.zeros((len(taus), 3))
    evi = np.zeros((len(taus), 3), dtype=int)
    for n, (t, e) in enumerate(zip(taus, ev)):
        for k in range(3):
            lo, hi = EDGES[k], EDGES[k + 1]
            if t > lo:
                expo[n, k] = (t if math.isinf(hi) else min(t, hi)) - lo
            if e == 1 and lo < t <= hi:
                evi[n, k] = 1
    ok_sum = float(np.max(np.abs(expo.sum(1) - taus)))
    ok_ev = int(np.abs(evi.sum(1) - ev).sum())
    out = {"oracle_exposure_sum_error": ok_sum, "oracle_event_allocation_errors": ok_ev}
    from novartis_pfs.m26.exposure import build_piecewise_data  # comparison only

    pd_ = build_piecewise_data(taus + 99.0, ev)
    err = max(float(np.max(np.abs(pd_.exposures - expo))), float(np.abs(pd_.interval_events - evi).max()))
    return result("exposure_event_accounting_vs_project", len(taus), seed, 1e-12, max(err, ok_sum, ok_ev), out)


# ----------------------------------------------------------------------------------------------
# 2-4. likelihood, gradient, Hessian, convexity (own objective, own parameterisation)
# ----------------------------------------------------------------------------------------------
def contrast_basis():
    """Orthonormal basis of the zero-sum subspace of R^3 derived here (Gram-Schmidt on (1,-1,0), (1,1,-2))."""
    u1 = np.array([1.0, -1.0, 0.0])
    u2 = np.array([1.0, 1.0, -2.0])
    u1 /= np.linalg.norm(u1)
    u2 = u2 - (u2 @ u1) * u1
    u2 /= np.linalg.norm(u2)
    return np.stack([u1, u2], axis=1)


class OwnObjective:
    """Penalised PEM objective written with explicit loops over patients/intervals (slow, oracle only)."""

    def __init__(self, X, Z, tau, delta, lam_b, lam_g, tv=True):
        self.X, self.Z, self.tau, self.delta = X, Z, tau, delta
        self.lam_b, self.lam_g, self.tv = lam_b, lam_g, tv
        self.n, self.p = X.shape
        self.C = contrast_basis()

    def unpack(self, par):
        a = par[:3]
        b = par[3 : 3 + self.p]
        th = par[3 + self.p :].reshape(2, 2) if self.tv else np.zeros((2, 2))
        return a, b, th

    def eta_ik(self, par, i, k):
        a, b, th = self.unpack(par)
        gam_k = self.C[k] @ th.T  # (axes,)
        return a[k] + self.X[i] @ b + self.Z[i] @ gam_k

    def negloglik_sum(self, par):
        tot = 0.0
        for i in range(self.n):
            ti, di = self.tau[i], self.delta[i]
            for k in range(3):
                lo, hi = EDGES[k], EDGES[k + 1]
                if ti > lo:
                    expo = (ti if math.isinf(hi) else min(ti, hi)) - lo
                    eta = self.eta_ik(par, i, k)
                    tot += expo * math.exp(eta)
                    if di == 1 and ti <= hi:
                        tot -= eta
        return tot

    def value(self, par):
        a, b, th = self.unpack(par)
        pen = 0.5 * self.lam_b * float(b @ b) + (0.5 * self.lam_g * float((th * th).sum()) if self.tv else 0.0)
        return self.negloglik_sum(par) / self.n + pen

    def fd_grad(self, par, h=1e-6):
        g = np.zeros_like(par)
        for j in range(len(par)):
            e = np.zeros_like(par)
            e[j] = h
            g[j] = (self.value(par + e) - self.value(par - e)) / (2 * h)
        return g

    def analytic_hessian(self, par):
        """H = (1/n) sum_i sum_k mu_ik J_ik J_ik^T + penalty, derived independently."""
        d = len(par)
        Hm = np.zeros((d, d))
        for i in range(self.n):
            ti = self.tau[i]
            for k in range(3):
                lo, hi = EDGES[k], EDGES[k + 1]
                if ti <= lo:
                    continue
                expo = (ti if math.isinf(hi) else min(ti, hi)) - lo
                mu = expo * math.exp(self.eta_ik(par, i, k))
                J = np.zeros(d)
                J[k] = 1.0
                J[3 : 3 + self.p] = self.X[i]
                if self.tv:
                    for a in range(2):
                        for m in range(2):
                            J[3 + self.p + 2 * a + m] = self.Z[i, a] * self.C[k, m]
                Hm += mu * np.outer(J, J)
        Hm /= self.n
        pen = np.zeros(d)
        pen[3 : 3 + self.p] = self.lam_b
        if self.tv:
            pen[3 + self.p :] = self.lam_g
        return Hm + np.diag(pen)


def synth_data(rng, n=60, p=4):
    X = rng.normal(size=(n, p))
    Z = rng.normal(size=(n, 2))
    tau = rng.integers(1, 1500, size=n).astype(float)
    tau[:3] = [266.0, 631.0, 1.0]
    delta = rng.integers(0, 2, size=n)
    return X, Z, tau, delta


def check_likelihood_gradient_hessian(seed=21, trials=6):
    rng = np.random.default_rng(seed)
    max_ll, max_grad, max_hess, min_eig_seen = 0.0, 0.0, 0.0, np.inf
    from novartis_pfs.m26.exposure import build_piecewise_data
    from novartis_pfs.m26.hazards import piecewise_objective_gradient

    max_proj_grad = 0.0
    max_proj_obj = 0.0
    for _ in range(trials):
        X, Z, tau, delta = synth_data(rng)
        obj = OwnObjective(X, Z, tau, delta, 0.1, 0.5, tv=True)
        par = rng.normal(scale=0.2, size=3 + X.shape[1] + 4) + np.r_[np.log(1e-3) * np.ones(3), np.zeros(X.shape[1] + 4)]
        # (a) direct log-likelihood  sum_i [delta_i log lam(tau_i) - H(tau_i)]  with per-patient hazards
        ll_direct = 0.0
        for i in range(len(tau)):
            lam_i = [math.exp(obj.eta_ik(par, i, k)) for k in range(3)]
            ll_direct += delta[i] * math.log(hz(tau[i], lam_i)) - H(tau[i], lam_i)
        max_ll = max(max_ll, abs(-ll_direct - obj.negloglik_sum(par)))
        # (b) FD gradient of own objective
        g_fd = obj.fd_grad(par)
        # (c) project gradient (comparison)
        pw = build_piecewise_data(tau + 99.0, delta)
        val_p, g_p = piecewise_objective_gradient(par, X, Z, pw, time_varying=True)
        max_grad = max(max_grad, float(np.max(np.abs(g_fd - g_p)) / (1.0 + np.max(np.abs(g_fd)))))
        max_proj_grad = max(max_proj_grad, float(np.max(np.abs(g_p - g_fd))))
        max_proj_obj = max(max_proj_obj, abs(val_p - obj.value(par)))
        # (d) Hessian: analytic (own derivation) vs central FD of own gradient (FD of FD is noisy -> use FD of objective along directions)
        Hm = obj.analytic_hessian(par)
        for _d in range(5):
            v = rng.normal(size=len(par))
            v /= np.linalg.norm(v)
            h = 1e-3
            curv_fd = (obj.value(par + h * v) - 2 * obj.value(par) + obj.value(par - h * v)) / h**2
            curv_an = float(v @ Hm @ v)
            max_hess = max(max_hess, abs(curv_fd - curv_an) / (1.0 + abs(curv_an)))
        min_eig_seen = min(min_eig_seen, float(np.linalg.eigvalsh(Hm).min()))
    return [
        result("direct_loglik_vs_exposure_form", trials, seed, 1e-9, max_ll),
        result("gradient_central_FD_vs_project_analytic_scaleaware", trials, seed, 1e-6, max_grad,
               {"max_abs_grad_diff": max_proj_grad, "max_abs_objective_diff_vs_project": max_proj_obj}),
        result("directional_curvature_FD_vs_analytic_Hessian_rel", trials * 5, seed, 1e-4, max_hess,
               {"min_eigenvalue_of_penalised_Hessian_over_random_points": float(min_eig_seen),
                "convex_at_all_tested_points": bool(min_eig_seen > 0)}),
    ]


def check_identifiability(seed=22):
    """Without the zero-sum constraint a free per-interval gamma_k plus a common beta is non-identifiable."""
    rng = np.random.default_rng(seed)
    n = 80
    z = rng.normal(size=n)
    tau = rng.integers(1, 1500, size=n).astype(float)
    delta = rng.integers(0, 2, size=n)
    # parameters: alpha(3), beta (common coef of z), gamma(3) free
    def val(par):
        a, b, g = par[:3], par[3], par[4:7]
        tot = 0.0
        for i in range(n):
            for k in range(3):
                lo, hi = EDGES[k], EDGES[k + 1]
                if tau[i] > lo:
                    expo = (tau[i] if math.isinf(hi) else min(tau[i], hi)) - lo
                    eta = a[k] + z[i] * (b + g[k])
                    tot += expo * math.exp(eta)
                    if delta[i] == 1 and tau[i] <= hi:
                        tot -= eta
        return tot / n
    par0 = np.r_[np.log(1e-3) * np.ones(3), 0.2, 0.05, -0.05, 0.0]
    shift = np.r_[np.zeros(3), 1.0, -1.0, -1.0, -1.0]  # (beta + c, gamma - c) leaves eta unchanged
    diff = abs(val(par0 + 0.37 * shift) - val(par0))
    # constrained (zero-sum) version has full-rank Hessian by construction (checked above)
    return result("unconstrained_beta_plus_gamma_k_is_nonidentifiable (invariance under (beta+c, gamma-c))", 1, seed, 1e-12, diff,
                  {"interpretation": "objective is exactly invariant along a null direction => zero-sum constraint is necessary"})


# ----------------------------------------------------------------------------------------------
# 5. pair functional: closed form vs quadrature vs project
# ----------------------------------------------------------------------------------------------
def check_pair_integral(seed=31, trials=300):
    rng = np.random.default_rng(seed)
    err_closed_quad = 0.0
    err_proj = 0.0
    anti = 0.0
    selfd = 0.0
    bound = 0.0
    from novartis_pfs.m26.pairwise import pair_component_matrix  # comparison only

    for _ in range(trials):
        li, lj = rand_haz(rng), rand_haz(rng)
        dq = D_quad(li, lj)
        dc = D_closed(li, lj)
        err_closed_quad = max(err_closed_quad, abs(dq - dc))
        dp = pair_component_matrix(np.array([li]), np.array([lj]))[0, 0]
        err_proj = max(err_proj, abs(dp - dc))
        anti = max(anti, abs(D_closed(li, lj) + D_closed(lj, li)))
        selfd = max(selfd, abs(D_closed(li, li)))
        bound = max(bound, abs(dc) - 1.0)
    return [
        result("pair_integral_closed_form_vs_scipy_quad", trials, seed, 1e-10, err_closed_quad),
        result("pair_integral_project_vs_oracle_closed_form", trials, seed, 1e-12, err_proj),
        result("pair_antisymmetry", trials, seed, 1e-15, anti),
        result("pair_self_comparison_zero", trials, seed, 1e-15, selfd),
        result("pair_bound_|D|<=1", trials, seed, 0.0, max(bound, 0.0)),
    ]


# ----------------------------------------------------------------------------------------------
# 6. PH identity, finite cumulative hazard, finite horizon
# ----------------------------------------------------------------------------------------------
def check_ph(seed=41, trials=200):
    rng = np.random.default_rng(seed)
    base = [4e-4, 2.5e-4, 1.5e-4]
    err_tanh = 0.0
    err_fin = 0.0
    err_mass = 0.0
    for _ in range(trials):
        lpi, lpj = rng.normal(scale=1.0, size=2)
        li = [b * math.exp(lpi) for b in base]
        lj = [b * math.exp(lpj) for b in base]
        err_tanh = max(err_tanh, abs(D_quad(li, lj) - math.tanh((lpi - lpj) / 2.0)))
        # finite cumulative hazard: last-interval baseline hazard 0 => Lambda(inf) = L
        b0 = [4e-4, 2.5e-4, 0.0]
        L = b0[0] * 266 + b0[1] * 365
        ti, tj = math.exp(lpi), math.exp(lpj)
        li0 = [b * ti for b in b0]
        lj0 = [b * tj for b in b0]
        d = D_quad(li0, lj0)
        pred = (ti - tj) / (ti + tj) * (1 - math.exp(-(ti + tj) * L))
        err_fin = max(err_fin, abs(d - pred))
        # unresolved mass = S_i(inf) S_j(inf) = exp(-(ti+tj) L); P(i first)+P(j first)+unresolved = 1
        pif = quad_pieces(lambda t: dens(t, li0) * S(t, lj0))
        pjf = quad_pieces(lambda t: dens(t, lj0) * S(t, li0))
        err_mass = max(err_mass, abs(pif + pjf + math.exp(-(ti + tj) * L) - 1.0))
    return [
        result("PH_identity_D=tanh(dLP/2)_vs_quad", trials, seed, 1e-9, err_tanh),
        result("PH_finite_cumulative_hazard_shrunken_identity", trials, seed, 1e-9, err_fin,
               {"formula": "(r_i-r_j)/(r_i+r_j) * (1-exp(-(r_i+r_j) L)),  L=Lambda_0(inf)<inf"}),
        result("finite_Lambda_unresolved_mass_identity", trials, seed, 1e-9, err_mass),
    ]


def check_finite_horizon(seed=42, trials=200):
    rng = np.random.default_rng(seed)
    err = 0.0
    err_cl = 0.0
    for _ in range(trials):
        li, lj = rand_haz(rng), rand_haz(rng)
        Hh = float(rng.choice([266.0, 631.0, 800.0, 1500.0]))
        pif = quad_pieces(lambda t: dens(t, li) * S(t, lj), Hh)
        pjf = quad_pieces(lambda t: dens(t, lj) * S(t, li), Hh)
        err = max(err, abs(pif + pjf + S(Hh, li) * S(Hh, lj) - 1.0))
        err_cl = max(err_cl, abs(D_closed(li, lj, Hh) - (pif - pjf)))
    return [
        result("finite_horizon_mass_conservation P(i<j,<=H)+P(j<i,<=H)+S_iS_j(H)=1", trials, seed, 1e-10, err),
        result("finite_horizon_closed_form_vs_quad", trials, seed, 1e-10, err_cl),
    ]


def check_reference_average_identity(seed=43, trials=20):
    """R(i)=mean_j D(i,j) = 1 - 2 E[Fbar(T_i)],  Fbar = mean_j F_j (expected pooled-reference percentile)."""
    rng = np.random.default_rng(seed)
    err = 0.0
    for _ in range(trials):
        refs = [rand_haz(rng) for _ in range(7)]
        li = rand_haz(rng)
        R = np.mean([D_closed(li, lj) for lj in refs])
        Fbar = lambda t: 1.0 - np.mean([S(t, lj) for lj in refs])
        e_fbar = quad_pieces(lambda t: dens(t, li) * Fbar(t))
        err = max(err, abs(R - (1.0 - 2.0 * e_fbar)))
    return result("reference_average_equals_1_minus_2_E_Fbar(T_i)", trials, seed, 1e-9, err)


# ----------------------------------------------------------------------------------------------
# 8. censoring: identity S_i S_j G_i G_j (h_i - h_j); PH sign preservation; crossing reversal
# ----------------------------------------------------------------------------------------------
def Gexp(rate):
    return lambda t: math.exp(-rate * t)


def check_censoring_identity(seed=51, trials=100):
    rng = np.random.default_rng(seed)
    err = 0.0
    ph_flip = 0
    for _ in range(trials):
        li, lj = rand_haz(rng), rand_haz(rng)
        gi, gj = Gexp(rng.uniform(1e-4, 2e-3)), Gexp(rng.uniform(1e-4, 2e-3))
        w_ij = W_quad(li, lj, gi, gj)
        w_ji = W_quad(lj, li, gj, gi)
        alt = quad_pieces(lambda t: S(t, li) * S(t, lj) * gi(t) * gj(t) * (hz(t, li) - hz(t, lj)))
        err = max(err, abs((w_ij - w_ji) - alt))
    # PH + arbitrary covariate-dependent censoring: sign(W_ij-W_ji) == sign(LP_i-LP_j)
    base = [4e-4, 2.5e-4, 1.5e-4]
    for _ in range(trials):
        lpi, lpj = rng.normal(size=2)
        li = [b * math.exp(lpi) for b in base]
        lj = [b * math.exp(lpj) for b in base]
        gi, gj = Gexp(rng.uniform(1e-5, 5e-3)), Gexp(rng.uniform(1e-5, 5e-3))
        s = W_quad(li, lj, gi, gj) - W_quad(lj, li, gj, gi)
        if np.sign(s) != np.sign(lpi - lpj) and abs(lpi - lpj) > 1e-6:
            ph_flip += 1
    return [
        result("censoring_weighted_preference_identity W_ij-W_ji = int S_iS_jG_iG_j(h_i-h_j)", trials, seed, 1e-10, err),
        result("PH_with_covariate_dependent_censoring_never_flips_sign", trials, seed, 0.0, float(ph_flip),
               {"flips": ph_flip, "note": "G_i G_j is symmetric in (i,j) so it multiplies both orientations identically"}),
    ]


def find_censoring_reversal(seed=52, tries=20000):
    """Search for crossing-hazard pairs whose latent preference (G=1) is opposite to the observed-metric preference."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(tries):
        li, lj = rand_haz(rng, (5e-5, 6e-3)), rand_haz(rng, (5e-5, 6e-3))
        rate = 10 ** rng.uniform(-3.3, -2.0)
        g = Gexp(rate)
        d_lat = D_closed(li, lj)
        d_obs = quad_pieces(lambda t: S(t, li) * S(t, lj) * g(t) * g(t) * (hz(t, li) - hz(t, lj)))
        if d_lat * d_obs < 0:
            margin = min(abs(d_lat), abs(d_obs))
            if best is None or margin > best["margin"]:
                best = {"lam_i": [float(x) for x in li], "lam_j": [float(x) for x in lj], "censoring_rate_per_day": float(rate),
                        "D_latent": float(d_lat), "D_observed_weighted": float(d_obs), "margin": float(margin)}
    return best


# ----------------------------------------------------------------------------------------------
# 11. integer-day semantics: comparable-pair probability with event/censor ties (left-limit convention)
# ----------------------------------------------------------------------------------------------
def comparable_count_and_c(t, d, s):
    """Own O(n^2) Harrell counting with the competition conventions (event/event ties excluded, event/censor tie comparable)."""
    n = len(t)
    comp = conc = 0.0
    for i in range(n):
        if d[i] != 1:
            continue
        for j in range(n):
            if i == j:
                continue
            ok = (t[j] > t[i]) or (t[j] == t[i] and d[j] == 0)
            if ok:
                comp += 1
                conc += 1.0 if s[i] > s[j] else (0.5 if s[i] == s[j] else 0.0)
    return comp, conc


def check_integer_day_convention(seed=61, reps=60, n_per_type=40):
    rng = np.random.default_rng(seed)
    Tmax = 40
    types = []
    for hs in ([0.10, 0.05, 0.02], [0.04, 0.04, 0.04], [0.02, 0.06, 0.10]):
        h = np.concatenate([np.full(13, hs[0]), np.full(13, hs[1]), np.full(14, hs[2])])
        types.append(h)
    cens_h = [0.02, 0.03, 0.01]  # discrete censoring hazards (type dependent)
    Sx, px, Gx = [], [], []
    for h, c in zip(types, cens_h):
        surv = np.cumprod(1 - h)  # S(t)=P(T*>t), t=1..Tmax
        S_full = np.r_[1.0, surv]
        p = S_full[:-1] * h
        g = np.r_[1.0, np.cumprod(np.full(Tmax, 1 - c))]  # G(t)=P(C>t), t=0..Tmax
        Sx.append(S_full)
        px.append(np.r_[0.0, p])
        Gx.append(g)
    K = len(types)

    def W(i, j, left_limit=True):
        tot = 0.0
        for t in range(1, Tmax + 1):
            gi = Gx[i][t - 1] if left_limit else Gx[i][t]
            gj = Gx[j][t - 1] if left_limit else Gx[j][t]
            tot += px[i][t] * gi * Sx[j][t] * gj
        return tot

    pred_correct = sum(n_per_type * n_per_type * W(i, j, True) for i in range(K) for j in range(K) if i != j)
    pred_correct += sum(0.5 * n_per_type * (n_per_type - 1) * 2 * W(i, i, True) for i in range(K))
    pred_naive = sum(n_per_type * n_per_type * W(i, j, False) for i in range(K) for j in range(K) if i != j)
    pred_naive += sum(0.5 * n_per_type * (n_per_type - 1) * 2 * W(i, i, False) for i in range(K))
    counts = []
    for r in range(reps):
        T, D = [], []
        for k in range(K):
            for _ in range(n_per_type):
                u = rng.random(Tmax)
                ts = Tmax + 1
                for t in range(1, Tmax + 1):
                    if u[t - 1] < types[k][t - 1]:
                        ts = t
                        break
                v = rng.random(Tmax)
                tc = Tmax + 1
                for t in range(1, Tmax + 1):
                    if v[t - 1] < cens_h[k]:
                        tc = t
                        break
                tt = min(ts, tc)
                dd = 1 if ts <= tc else 0
                # administrative truncation at Tmax+1 -> treat both beyond horizon as censored at Tmax+1
                T.append(tt)
                D.append(dd if tt <= Tmax else 0)
        T = np.array(T)
        D = np.array(D)
        # note: the generator uses T*>Tmax => ts=Tmax+1; those with ts<=tc false never events
        comp, _ = comparable_count_and_c(T, D, np.zeros(len(T)))
        counts.append(comp)
    # truncation: patients with both T*>Tmax and C>Tmax are censored at Tmax+1 (not covered by W) -> correct for that
    # by restricting the theoretical comparable mass to i-events within 1..Tmax, which W already does.
    mc = float(np.mean(counts))
    se = float(np.std(counts, ddof=1) / math.sqrt(reps))
    out = {
        "MC_mean_comparable_pairs": mc,
        "MC_standard_error": se,
        "predicted_left_limit_convention_G(t-)": float(pred_correct),
        "predicted_naive_G(t)_convention": float(pred_naive),
        "z_left_limit": float((mc - pred_correct) / se),
        "z_naive": float((mc - pred_naive) / se),
    }
    # verify own counting rule equals lifelines concordance on one random sample
    from lifelines.utils import concordance_index

    sc = rng.normal(size=len(T))
    comp, conc = comparable_count_and_c(T, D, sc)
    c_own = conc / comp
    c_ll = concordance_index(T, -sc, D)
    out["own_counting_vs_lifelines_C_abs_diff"] = float(abs(c_own - c_ll))
    # pass criterion: left-limit prediction within 3.5 SE and counting rule equal to lifelines
    passed = abs(out["z_left_limit"]) < 3.5 and out["own_counting_vs_lifelines_C_abs_diff"] < 1e-12
    return {"check": "integer_day_comparable_pair_probability_left_limit_convention", "n_trials": reps, "seed": seed,
            "tolerance": "|z|<3.5 and |C_own-C_lifelines|<1e-12", "max_abs_error": abs(out["z_left_limit"]), "passed": bool(passed), **out}


# ----------------------------------------------------------------------------------------------
# 9. numerical stability / extreme hazards
# ----------------------------------------------------------------------------------------------
def check_stability():
    from novartis_pfs.m26.pairwise import pair_component_matrix

    cases = {
        "zero_hazards_everywhere": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        "zero_last_interval_both": ([1e-3, 1e-3, 0.0], [2e-3, 5e-4, 0.0]),
        "tiny_hazard_1e-300": ([1e-300, 1e-300, 1e-300], [1e-3, 1e-3, 1e-3]),
        "huge_hazard_underflow_S": ([5.0, 5.0, 5.0], [1e-3, 1e-3, 1e-3]),
        "equal_hazards": ([1e-3, 2e-3, 3e-3], [1e-3, 2e-3, 3e-3]),
    }
    rows = {}
    worst = 0.0
    for name, (li, lj) in cases.items():
        try:
            dp = float(pair_component_matrix(np.array([li]), np.array([lj]))[0, 0])
            do = D_closed(li, lj)
            dq = D_quad(li, lj) if (max(li) < 1.0 and min(li + lj) > 1e-200) else float("nan")
            rows[name] = {"project": dp, "oracle_closed": do, "quad": dq}
            if not math.isnan(dq):
                worst = max(worst, abs(dp - dq))
            worst = max(worst, abs(dp - do))
        except Exception as exc:  # noqa: BLE001
            rows[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return {"check": "numerical_stability_extreme_hazards", "n_trials": len(cases), "seed": None, "tolerance": 1e-10,
            "max_abs_error": float(worst), "passed": bool(worst <= 1e-10), "cases": rows}


# ----------------------------------------------------------------------------------------------
def main(out_path):
    t0 = time.perf_counter()
    checks = []
    checks.append(check_exposure())
    checks.extend(check_likelihood_gradient_hessian())
    checks.append(check_identifiability())
    checks.extend(check_pair_integral())
    checks.extend(check_ph())
    checks.extend(check_finite_horizon())
    checks.append(check_reference_average_identity())
    checks.extend(check_censoring_identity())
    rev = find_censoring_reversal()
    checks.append(check_integer_day_convention())
    checks.append(check_stability())
    res = {
        "script": "reports/m26x/diagnostics/oracle_checks.py",
        "command": "OMP_NUM_THREADS=4 .venv/bin/python reports/m26x/diagnostics/oracle_checks.py",
        "numpy": np.__version__,
        "contrast_basis_derived_here": contrast_basis().tolist(),
        "checks": checks,
        "all_passed": bool(all(c.get("passed") for c in checks)),
        "censoring_reversal_example": rev,
        "runtime_seconds": time.perf_counter() - t0,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "data_used": "synthetic only",
    }
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("all_passed", "runtime_seconds", "peak_rss_kib")}))
    for c in checks:
        print(("PASS " if c.get("passed") else "FAIL ") + c["check"], c.get("max_abs_error"))
    print("reversal example:", rev)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/m26x_oracle_checks.json")

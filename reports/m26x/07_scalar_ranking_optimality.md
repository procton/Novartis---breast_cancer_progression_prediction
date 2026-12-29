# 07 — Is a scalar risk score the right object, and is M26's scalarisation optimal?

Evidence: `diagnostics/scalarization_sims.py`, `diagnostics/cycle_example.py` (synthetic; 15.4 s;
132 MB). Raw output summarised in `09_independent_numerical_verification.json`.

## 1. Formal statement

The score to be maximised is the expected observed concordance of a ranking r over m
patients,

    E[C](r) = Σ_{i,j} W_ij · 1[r_i > r_j] / Σ_{i,j} W_ij ,   W_ij from (II) in `05`.

For a given pairwise table this is a *linear-ordering* (Kemeny / maximum-weight-arrangement)
problem: NP-hard in general and generally **not** solved by a per-patient average. Borda-type
scalarisations (`score_i = Σ_j (W_ij − W_ji)` or `Σ_j D_ij`) are the classical weighted-win
heuristics (constant-factor approximations for tournaments: Coppersmith–Fleischer–Rudra 2010;
see `13`). They are *exactly optimal* iff the weighted tournament is transitive in a
rank-consistent way — which holds under proportional hazards (a single latent index) and fails
in general under crossing hazards.

## 2. Exhaustive tests (m = 7 patients, 600 random populations per regime, all 5,040 orderings)

| regime | cycle freq. | latent-D Borda (M26-type) optimal / mean gap in E[C] | observed-W Borda optimal / gap | −RMST optimal / gap | PH-LP proxy optimal / gap |
|---|---|---|---|---|---|
| PH, any censoring | 0 | 100% / 0 | 100% / 0 | 100% / 0 | 100% / 0 |
| mild non-PH, no censoring | 0 | 87.7% / 4e-5 | 87.7% / 4e-5 | 29.8% / 3.0e-3 | 63.2% / 4.9e-4 |
| mild non-PH, censoring 0.0012/d | 0 | **33.8% / 2.3e-3** (max 0.025) | **94.7% / ≈0** | 81.5% / 7e-5 | 35.0% / 2.0e-3 |
| strong non-PH, no censoring | 2% | 57.5% / 6e-4 | 57.5% / 6e-4 | 1.0% / 3.1e-2 | 11.0% / 8.0e-3 |
| strong non-PH, censoring 0.0012/d | 0 | **2.5% / 2.3e-2** (max 0.135) | **86.2% / 6e-5** | 47.7% / 1.1e-3 | 1.8% / 3.3e-2 |

Findings:

* **Under PH every scalarisation is exactly optimal** (0 gap in all 600 populations): M26's
  `PH_PAIR ≡ PH_RISK` identity is a special case of this fact and the project's finding that all
  five M26 standalone variants agree to ±0.0004 is *predicted*, not informative.
* Under crossing hazards **with censoring**, latent-D Borda is no better than simply using the PH
  linear predictor (gaps 2.3e-3 vs 2.0e-3 mild, 2.3e-2 vs 3.3e-2 strong), while the
  censoring-weighted Borda (W_ij − W_ji, true G) is near-optimal. Without censoring the two coincide
  (G ≡ 1) — so the entire advantage of the censoring-aware functional is a *censoring* effect,
  exactly the effect M26's diagnostic did not test (`08`).
* −RMST is a better scalarisation than latent-D in censored settings and a worse one without
  censoring: it is *not* a robust proxy.

## 3. Minimal counterexamples (realisable by piecewise-exponential hazards)

* m = 3, no censoring, non-cyclic tournament: Borda-D loses **0.0368** in expected C
  (0.5984 vs optimum 0.6352); hazards in `scalarization_raw.json`.
* m = 4: loss 0.0226.
* A realisable 3-cycle (pairwise |D| edges 0.16, 0.13, 0.13 forming a cycle): every ordering has expected C between
  0.472 and 0.528; Borda picks 0.483 vs optimum 0.528. No scalar score can be consistent with the
  pairwise relation; the best scalar must break the cycle at its weakest edge.

These are existence results: they refute the claim that a latent pairwise average is
*generically* the right target, but the *magnitude* in a registry-like population is small (§4).

## 4. Headroom at registry scale (n = 300 synthetic, 2 axes, censoring ρ = 0.0007/d)

| early/late HR per SD | gain over PH projection: latent-D Borda | observed-W Borda | local-search optimum |
|---|---|---|---|
| 1.11 | −0.00001 | +0.00023 | +0.00023 |
| 1.22 | −0.00004 | +0.00102 | +0.00103 |
| 1.49 | +0.00017 | +0.00401 | +0.00405 |
| 1.82 | +0.00163 | +0.00934 | +0.00942 |
| 2.72 | +0.01252 | +0.02942 | +0.02964 |

Even a perfectly specified, perfectly estimated observed-W scalarisation yields ≈0.001–0.004 at
plausible effect sizes (HR ratio 1.2–1.5 per SD) — **below the project's resolution** — and
M26's latent-D functional captures a small fraction of it. Reference dependence is negligible
(Kendall τ 0.98 / 0.96 for a 0.5 / 1.0 SD reference shift at s = 0.3; exactly 1 under PH).

## 5. Verdict

* Scalar score is a legitimate object (the metric is a pairwise functional of a scalar rank), but
  **the M26 scalarisation is demonstrably suboptimal under crossing hazards with censoring**
  (F-03, VERIFIED_BY_DIAGNOSTIC), and the censoring-aware alternative is close to optimal.
* The attainable gain at realistic effect sizes is ≤ 0.004 (F-05). The objective-engineering
  branch of the roadmap has **low expected value**; it should not be the next milestone.

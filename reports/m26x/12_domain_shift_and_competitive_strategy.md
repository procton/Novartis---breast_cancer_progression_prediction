# 12 — Domain shift, transportability and competitive strategy

Constraints observed: no hidden-test covariate/outcome statistic, no leaderboard probing, no
patient-level linkage, masked codes opaque. Everything below is **registry evidence** on the 974
development patients (all registry; STUDYTYPE is constant) and is not a trial or combined score.

## 1. Arithmetic of the official score (VERIFIED_BY_DERIVATION)

S = 0.5·C_trial + 0.5·C_registry. Owner-reported public values (supplementary only): K03/K05 0.70;
best 0.82. With a registry-like C_registry ≈ 0.65 the implied C_trial for 0.70 is
T = 2S − R = 0.75; a score of 0.82 requires R ≥ 0.64 *and* T ≥ 0.98 (if R = 0.66, T = 0.98). Hence
**the registry half of the score is bounded around 0.65–0.66 for every plausible team; the headroom
that separates 0.70 from 0.82 lives almost entirely in the trial half**, which cannot be measured
locally (public score may also use a subset; uncertainty not resolvable here). Local registry
improvements of 0.002 move S by 0.001.

## 2. What the models rely on (existing validation-only stress arrays; no fitting)

Mean fold-C change when a block is made unavailable at validation time (trained model unchanged):

| block removed (scenario) | A0 (XGB-AFT) | B0 (XGB-Cox) | B2 (burden) | C7 (linear rank) |
|---|---|---|---|---|
| metastatic status unknown (`M21_S_METASTATIC_UNKNOWN`) | −0.0283 | −0.0300 | −0.0320 | −0.0270 |
| prior-history absent (`S05e` ≡ `M12C_S_PRIOR_MODALITIES_UNAVAILABLE`) | 0 | 0 | 0 | −0.0124 |
| longitudinal blocks absent (`S05d`) | −0.0044 | −0.0044 | −0.0022 | −0.0050 |
| ECOG longitudinal removed (`K01_S_ECOG_BASELINE_ONLY`) | −0.0046 | −0.0053 | −0.0041 | −0.0029 |
| ECG absent (`S05a`) | 0 | 0 | 0 | −0.0014 |
| QoL absent (`S05b`) | 0 | 0 | 0 | −0.0007 |
| receptor-status unknown (`M21_S_RECEPTOR_UNKNOWN`) | −0.0034 | −0.0017 | −0.0022 | +0.0005 |

Reading (VERIFIED_BY_DIAGNOSTIC for registry; transfer PLAUSIBLE_NOT_VERIFIED):

* The single most load-bearing block, by an order of magnitude, is *documented* metastatic
  status/slots (≈0.03 C). It is a registry-defined clinical descriptor; if its coding or
  distribution differs in the test populations (not knowable here), every component fails
  together — a **common-cause failure mode** that ensemble averaging does not diversify.
* Longitudinal blocks contribute ≈0.005, ECG and QoL ≤ 0.0014 in the registry (their registry
  coverage is 69% and 60%).

## 3. Schedule completeness is not a dose-response proxy (VERIFIED_BY_DIAGNOSTIC)

Completeness index = number of {ECOG, VS, ECG, QoL} modalities with at least one record in
Day (0, 99]. Within-stratum pairs only; K03 − A0 increment = gain of adding the 146-feature rank
member to the AFT tree (project reports +0.0071 overall; CI [−0.0009, +0.0154]):

| index | n | within-stratum pairs | C(A0) | C(K03) | increment (95% CI) |
|---|---|---|---|---|---|
| 0–1 | 103 | 1,689 | 0.511 | 0.538 | +0.027 (+0.001, +0.063) |
| 2 | 145 | 4,043 | 0.622 | 0.628 | +0.006 (−0.016, +0.029) |
| 3 | 371 | 26,829 | 0.655 | 0.661 | +0.006 (−0.009, +0.020) |
| 4 | 355 | 25,127 | 0.669 | 0.680 | +0.010 (−0.005, +0.025) |

Highest-minus-lowest increment −0.017 (CI [−0.054, +0.013]); Spearman of increment vs index −0.2.
Two things stand out: (i) discrimination rises strongly with completeness (0.54 → 0.68: sparse
records are hard to rank; they are a different population, not just "less data"); (ii) the
*rich-member increment does not grow with completeness*, so the registry gives **no support** for
the idea that the K02→K03 public jump (+0.04 vs +0.007 local) reflects a larger payoff of
longitudinal richness. Other explanations for that jump (prior-history coding, vitals, sampling
noise on the public subset, selection) remain open; the C member's registry reliance is on
prior history (−0.012), not on schedule richness.

## 4. Between- versus within-stratum pairs (VERIFIED_BY_DIAGNOSTIC; F8, registered post hoc)

REF_K05_P3, pooled comparable pairs; between-minus-within C (95% CI): therapy signature
+0.021 (−0.006, +0.048); age group +0.012 (−0.007, +0.032); initial stage +0.029 (+0.005, +0.052;
80% of pairs straddle strata); histologic grade +0.007; LOC +0.002. A part of the registry C
(≤ 0.01–0.03 for the strongest stratifier) is carried by coarse composition effects; a trial
(one design population) would lack it. This is a modest, not a dominant, effect.

## 5. Mechanistic transfer hypotheses (not testable locally)

* **H4 (exposure-linked ΔQTcF).** Registry univariate sign: larger first-post QTcF increase →
  later progression (C = 0.474, i.e. 0.526 inverted, SE 0.022, n = 346). Consistent with an
  exposure–response signal but registry patients differ in regimen; in a single-regimen trial
  the same quantity would measure exposure/adherence more cleanly. Unverifiable without trial
  outcomes → classified PLAUSIBLE_NOT_VERIFIED; any use requires the temporal guard and a
  matched negative control.
* **Prior-therapy interval.** Strongest univariate non-baseline signal in the registry
  (days since end of last prior medication: C = 0.592 inverted, n = 500) yet *no net value* when
  injected into the depth-2 AFT tree (`14`, DS1: −0.0034 vs reference; permuted control −0.0059):
  its information is largely absorbed by baseline covariates or lost to the feature-addition tax.

## 6. Strategy implications (what is and is not supportable)

1. Do not allocate scarce research to registry-only gains below ≈ 0.007 at ensemble level: they
   are neither resolvable (`11`) nor consequential for S (×0.5).
2. Preserve the *diversity of information routes* (A/B trees, C linear rank): because blocks
   are consumed differently, the ensemble is less exposed than any single model to a
   coding/distribution shift in one block; the metastatic block is the exception (common cause).
3. Treat every long-horizon statement as bounded by registry evidence; never tune on public
   feedback.
4. Prefer research designs whose *test statistic has power at n = 974* (`09`, `11`): the
   remaining scientific question is which information is not yet used, and that question is
   answerable with likelihood-based tests, not with ΔC gates.

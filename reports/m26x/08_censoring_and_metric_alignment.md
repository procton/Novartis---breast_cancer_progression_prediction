# 08 — Censoring, the official metric, and pair-mass structure

Evidence: `diagnostics/oof_diagnostics.py` (existing out-of-fold predictions only, no model fitted,
registered in `14a_diagnostic_registration.json` before computation; 35 s; 205 MB),
`diagnostics/info_audit.py`, `diagnostics/oracle_checks.py`. All numbers: 974 development
patients, 15 frozen folds, Harrell C exactly as the project (reproduction error ≤ 3e-7 for every
candidate; REF_K03/REF_K05_P3 1.1e-16).

## 1. What the official metric weighs

Comparable pairs per fold are pooled over the 15 folds. Share of comparable-pair mass
(patient-cluster bootstrap B = 1,000, seed 20261229 in `14_exploratory_diagnostics.json`):

| pair class (earlier member is the event) | share | C: REF_K03 | REF_K05_P3 | M26_TV_PAIR | M26_ENS_TV_PAIR |
|---|---|---|---|---|---|
| later member also an event (event/event) | 42.9% | 0.6055 | 0.6081 | 0.5907 | 0.6061 |
| later member censored after day 1095 | 45.0% | 0.6854 | 0.6872 | 0.6575 | 0.6848 |
| later member censored on/before day 1095 | 12.1% | 0.6768 | 0.6788 | 0.6514 | 0.6765 |

Earlier-event time bin share: <200 d 21.1%, 200–365 d 24.5%, 365–730 d 32.1%, 730–1095 d 14.4%,
≥1095 d 7.8%. Paired deltas M26_ENS_TV_PAIR − REF_K05_P3 by bin (95% CI): <200 d +0.0042
([−0.003, +0.011]); 200–365 d −0.0062 ([−0.012, −0.001]); 365–730 d −0.0045 ([−0.009, +0.0003]);
730–1095 d −0.0028; ≥1095 d +0.0032. Standalone M26_TV_PAIR is better than the reference only in
the shortest (+0.007, CI wide) and longest (+0.017, CI wide) bins and 0.03–0.04 worse in the middle bins.

**Interpretation.** (i) 43% of the official score is the ability to order two *events*
(C ≈ 0.61), which is the hardest sub-problem; (ii) almost half is "event versus long-term
survivor" (C ≈ 0.69); (iii) the registry score is dominated by pairs whose earlier event occurs
between 200 and 730 days (56.6%). Any claim about "early versus late" structure has to be tested
*inside these bins*; the M26 diagnostic did not.

## 2. Does the choice of C estimator change any conclusion? (No — VERIFIED_BY_DIAGNOSTIC)

| candidate | Harrell (full) | Harrell truncated, t_i ≤ 1095 | Uno IPCW, τ = 1095 |
|---|---|---|---|
| REF_K05_P3 | 0.65218 | 0.66347 | 0.65864 |
| REF_K03 | 0.64993 | 0.66066 | 0.65585 |
| M26_ENS_TV_PAIR | 0.64997 | 0.66081 | 0.65584 |
| M26_TV_PAIR | 0.62812 | 0.63597 | 0.63030 |

Deltas versus REF_K05_P3 (full / truncated / Uno) for M26_ENS_TV_PAIR: −0.0022 / −0.0027 / −0.0028;
for standalone M26_TV_PAIR: −0.0241 / −0.0275 / −0.0283. Ordering and approximate magnitude are
unchanged: the negative M26 result is **not** an artefact of Harrell's censoring-dependence.
(The Uno estimator here uses the validation fold's own censoring KM; it is a diagnostic, not
the official metric.)

## 3. Where M26's censoring diagnostic falls short (VERIFIED_BY_SOURCE_REVIEW + DERIVATION)

`src/novartis_pfs/m26/diagnostics.py` (censoring sensitivity) re-weights *reference* patients
by 1/G(τ_j) before averaging D(i,j). The test of interest is whether the *pair weight*
G_iG_j (II) changes the scalar ordering. The reference reweighting (i) is outcome-dependent
(weights come from reference patients' observed times; effective sample size 5.7%, maximum
weight ≈265 in the reported run), (ii) leaves the per-pair preference D untouched, and (iii)
cannot move a pair sign. It therefore cannot detect the effect shown in `07`. The correct
object is the censoring-weighted Borda, W_ij − W_ji with a training-only censoring estimate;
this was not implemented in M26 and is not implemented here (no model fitting beyond the
registered three).

## 4. Other metric-alignment facts

* Left-limit: G(t−) is the right convention on tied integer-day data (`05` §5).
* Event/event tie pairs are excluded; an event and a censoring at the same time are comparable
  with the censored member treated as longer: both reproduced by the independent counter.
* Registry evidence only. Registry folds say nothing about the trial's pair mix; a trial that
  is shorter, more event-dense or with fewer long-term censored subjects changes the weights
  of the three classes above. Because all candidates in the reference family have nearly the
  same class profile (§1), the *relative* ordering of registry candidates is likely more
  transportable than their absolute level (PLAUSIBLE_NOT_VERIFIED).

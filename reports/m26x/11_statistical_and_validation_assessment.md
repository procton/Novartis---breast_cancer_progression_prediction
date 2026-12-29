# 11 — Statistical and validation assessment

Evidence: `diagnostics/lrt_vs_deltac_power.py` (synthetic; 404 s; 521 MB), `oof_diagnostics.py`,
`prior_panel_diag.py` (3 registered model specifications; 27 s wall/32 s CPU; 227 MB),
project reports as cited. All real-data statements: 974 development patients, 15 frozen
folds, patient-cluster bootstrap (B = 1,000, seed 20261229). Registry only; no trial or combined score.

## 1. Resolution of the project's comparisons

| comparison (paired, patient-cluster bootstrap, 95% CI) | point | CI | implied SE | minimum detectable effect (80% power, 2-sided α=.05 ≈ 2.8 SE) |
|---|---|---|---|---|
| M26_ENS_TV_PAIR − REF_K05_P3 (project, ensemble level) | −0.0022 | [−0.0049, +0.0007] | ≈ 0.0014 | ≈ 0.004 |
| K03 with A→(A+TFI panel) − K03 (this audit, ensemble level) | −0.0012 | [−0.0052, +0.0024] | ≈ 0.0019 | ≈ 0.005 |
| K03 − A0 (adding the rank member to the AFT tree) | +0.0071 | [−0.0009, +0.0154] | ≈ 0.0042 | ≈ 0.012 |
| DS1 − A0 (component level, 6 added columns) | −0.0034 | [−0.0136, +0.0066] | ≈ 0.0052 | ≈ 0.015 |
| fold SD of C (single model) | 0.021–0.023 (ddof 1, 15 dependent folds) | | | |

Component-level contrasts are unresolvable below ≈ 0.012–0.015; ensemble-level below
≈ 0.004–0.005. The project's accepted gates (+0.001 mean with 4-of-5 folds non-negative;
+0.005 worst stress) sit **below** these resolutions: a candidate can pass them with
probability close to that of a null candidate (§2).

## 2. ΔC is the wrong test statistic for "does this block add information" (VERIFIED_BY_DIAGNOSTIC)

Synthetic cohort mimicking the development population (n = 974; baseline score with population
C ≈ 0.64; Weibull(1.2) times, independent exponential censoring; added marker z ~ N(0,1)
independent of the baseline score; 120 cohorts per row). Test (a): nested Cox partial-likelihood
LRT of z given the baseline score with a free slope (1 df). Test (b): paired patient-bootstrap
95% interval of the *apparent* ΔC (in-sample; this favours ΔC — a cross-validated ΔC has less
power) with B = 60. Truth is the population ΔC at n = 4,000 (3 replicates).

| log-HR of z per SD | population ΔC | (a) LRT power (α=.05) | (b) ΔC interval excludes 0 | P(apparent ΔC ≥ +0.001) |
|---|---|---|---|---|
| 0 (null) | 0.0000 | 0.058 (size) | 0.017 | 0.125 |
| 0.08 | +0.0026 | **0.542** | 0.108 | 0.558 |
| 0.14 | +0.0068 | **0.975** | 0.342 | 0.917 |
| 0.20 | +0.0124 | 1.000 | 0.692 | 0.983 |

Limitations of the simulation: censoring fraction 29% (development 47%, so absolute power for both
tests is optimistic); B = 60 percentile intervals are coarse; independent marker; no
heteroscedasticity. The *ratio* (≈ 5× power at ΔC = +0.0026, ≈ 3× at +0.0068) is the quantity of
interest and agrees with the incremental-value literature (`13` §D). An information block that raises
population C by +0.003 is detected about half the time by the likelihood test and about one time in
ten by ΔC; the lead cases the project examined (+0.001…+0.005) lie exactly in this range.
Consequence (finding F-07): **a large share of the project's "inconclusive/negative" information
results are better described as "untested at adequate power"** (HIGH).

## 3. Dependence, reuse and selection

* The 15 outer folds are 3 repeats of the same 974 patients: effective sample for any
  patient-level contrast is 974, not 15; fold SDs overstate the independent information
  (Nadeau & Bengio; Bates et al.).
* The same 5 repeat-2027 folds were reused for ~10 screens (M12B…M16.2); K05's +0.0025 over K03
  (CI [−0.0009, +0.0060]) lies inside the project's own simulated null-selection band
  (0.0011–0.0034 for 25 configurations; M23.1a).
* Confirmation partition (consumed, not re-accessed here): K03 0.6057 vs development 0.6499 —
  a 0.044 difference, ≈ 1.5 fold SDs, consistent with optimism + small-sample noise; the project
  correctly never re-used it.
* Public score is supplementary; K02→K03 local +0.007 vs public ≈ +0.04 is unexplained
  (`12` §3).

## 4. The "feature-addition tax" (PLAUSIBLE_NOT_VERIFIED)

Adding a 6-feature (+indicators) block to the depth-2 XGB-AFT at locked hyperparameters:
true-association panel −0.0034 ([−0.0136, +0.0066]); *same panel after one fixed row permutation*
(same dimension, marginals, missingness, no association) −0.0059 ([−0.0140, +0.0021]); the 18 M5
PriorMED aggregates −0.0101 ([−0.0205, +0.0003]). Panel − permuted = +0.0025
([−0.0098, +0.0135]); no pilot signal by the pre-declared rule (≥ +0.004 over both reference and
permuted). Interpretation: widening a locked tree learner costs a few thousandths even when the
added columns are pure noise. M9.2 (16-seed averaging, −0.0006 vs K03) suggests seed
instability is not the cause. This pattern predicts exactly the history of "information
injected into A/B with locked hyperparameters did not help" (M12C prior sequence −0.0008; M24A
ECG control −0.0075; M16.1): those tests could not have distinguished no information from
dilution. It is a **single-control, single-seed estimate with a CI that includes 0** — it
motivates, but does not establish, the tax.

## 5. What validation can and cannot say about transfer

All registry-based statements are conditional on the registry population; transportability to a
trial is **untestable locally** (no trial outcomes). The honest reporting standard is
"registry C ± patient-bootstrap CI, paired against matched references, with reliance and
completeness maps", which is what `12` provides.

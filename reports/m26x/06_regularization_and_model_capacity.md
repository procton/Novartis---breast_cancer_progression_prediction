# 06 — Regularisation, statistical capacity and what M26 could and could not detect

Evidence: `diagnostics/penalty_power_sims.py` (synthetic; n_train = 779 ≈ a development outer
training fold, n_test = 2,500, p = 12 covariates, 100 simulated cohorts per scenario; own
independent PEM fitter; 401 s; 266 MB). Scenarios s ∈ {0, 0.05, 0.1, 0.2, 0.3}: early/late log-HR
profile (+s, 0, −s) on *both* interaction axes (hazard-ratio early-to-late per SD: 1.00, 1.11,
1.22, 1.49, 1.82). Oracle gain is defined against the true PH projection.

## 1. The interaction penalty removes ≈75% of the signal (VERIFIED_BY_DIAGNOSTIC)

M26 uses λ_γ = 0.5 on an objective scaled by 1/n. In total-likelihood units the ridge
curvature on θ is n·λ_γ ≈ 390 for n = 779, against measured data information ≈ 0.12–0.19 per
patient per direction (≈ 94–150 in total). The ridge shrinkage factor per direction
d/(d + nλ) = 0.19–0.29, i.e. effective degrees of freedom ≈ 0.92 of 4. Simulated recovery slope
of true on estimated interaction coefficients at λ_γ = 0.5: 0.24 (s=0.05), 0.23 (0.1), 0.24
(0.2), 0.24 (0.3) — equal to the information-theoretic prediction. At λ_γ = 0.05 the slope is
0.73–0.79 and df ≈ 3.0; at λ_γ = 0 it is ≈1.0 (unbiased, noisy).

The project's own diagnostic (fitted interaction norm ≈1.85× that obtained with permuted
time labels, `reports/m26_hazard_diagnostics.json`) and the effective ECOG time-varying hazard ratios per SD
(1.18 / 1.11 / 1.20) are consistent with a small, heavily shrunken interaction.

## 2. Detection power and held-out value (VERIFIED_BY_DIAGNOSTIC)

| s | early/late HR per SD | unpenalised 4-df LRT power (α=.05) | ΔC (TV − PH, held-out) at λ_γ = 0 / 0.05 / **0.5** / 5 | oracle headroom (true-hazard pair vs true PH projection) |
|---|---|---|---|---|
| 0.00 | 1.00 | 0.07 (size) | −0.00003 / −0.00000 / +0.00001 / +0.00000 | 0 |
| 0.05 | 1.11 | 0.10 | −0.00035 / −0.00022 / −0.00005 / −0.00000 | −0.00003 |
| 0.10 | 1.22 | 0.43 | −0.00076 / −0.00051 / −0.00012 / −0.00001 | −0.00010 |
| 0.20 | 1.49 | 0.98 | −0.00196 / −0.00122 / **−0.00029** / −0.00004 | +0.00013 (SE 0.00008) |
| 0.30 | 1.82 | 1.00 | −0.00302 / −0.00175 / −0.00043 / −0.00006 | +0.00173 (SE 0.00015) |

Reading: (a) even a strong, correctly specified time-varying effect (HR ratio 1.5 per SD on two
axes) is detectable at n = 779 only by an *unpenalised* likelihood test; (b) the estimation
cost of fitting it exceeds its value: held-out ΔC (TV pair − PH) is **negative at every
penalty, every effect size** (best case λ_γ = 5, i.e. "do nothing"); (c) the oracle headroom of
the *latent pair functional* is ≤ 0.002 even at HR ratio 1.8. M26's negative result is
therefore the expected outcome *under both the null and a moderately strong alternative*:
it carries **almost no evidential weight against time-varying effects** (finding F-04).
The PH-fit estimation error itself (oracle PH projection minus fitted PH, 0.003–0.008) is an
order of magnitude larger than any non-PH headroom — the project's gate noise lives there.

## 3. Representation of the metastatic-site count (VERIFIED_BY_DIAGNOSTIC; inactive in dev)

`metastatic_site_count` enters the time axis as the sum of six METALOC slot columns, NaN if any
slot is NaN. In the 974-patient development population no slot is blank, so the branch is
inactive. But the representation is not equivalent to a hierarchical model with an explicit
count main effect: with the six slot columns in β and the count only in the zero-sum
interaction (arm A) versus an explicit count main effect (arm B), the fits coincide at
λ_β → 0 (max log-hazard difference 4.4e-7) but differ at λ_β = 0.1 (0.011; Kendall τ of the
PH linear predictors 0.99). With 3% MCAR-missing constituent slots, 14.8% of patients have a
missing slot and 9.6% would receive a count different from a slot-wise rule; the mean absolute
count error of the project rule in affected rows is 0.66 vs 0.09 for a slot-wise
treatment. Consequence: harmless in dev, a silent degradation on a population with partially
missing slots (the hidden test is a different population; no hidden-test statistic was used to
reach this statement).

## 4. Conclusions

* M26 was **not powered** to find a moderate time-varying effect (HR ratio ≲ 1.2 per SD) — and,
  at its penalty, could not have turned even a strong one into held-out C.
* The linear log-hazard function class on 39 columns excludes the interactions that carry the
  project's largest measured gain (depth-2 trees on the same 39 columns: +0.011 to +0.014).
* The right next question is not "is there a time-varying effect" but "which information is
  being missed at all" — `04`, `16`.

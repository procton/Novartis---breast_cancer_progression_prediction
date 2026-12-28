# M26 Mathematical Specification — Time-Dependent Integrated Pairwise Survival Ranking

Date: 2026-12-28 · Milestone M26 · Config SHA-256 `245b94a2a69a4fa5017cf3d090fd8c6663e35ebda4dbfe437ade9286e946f991` · Experiment fingerprint `9f176253bdc4dbb497e2c4d937abdd9e6c25935f903658bc8f90829ed6f368ba`

## 1. Time origin and fixed piecewise exposure

For development patient `i`, residual time is `tau_i = PROGRESSDAY_i - 99 > 0` and
`delta_i = PROGRESS_i in {0,1}`. Fixed intervals (in residual days) are
`I1=(0,266]`, `I2=(266,631]`, `I3=(631,infinity)` (original days `(99,365]`,
`(365,730]`, `(730,infinity)`). Exposure is
`exposure_ik = max(0, min(tau_i, upper_k) - lower_k)` with actual observed `tau_i`
as the upper bound for the open interval; interval event indicator is
`event_ik = 1[delta_i=1 and lower_k < tau_i <= upper_k]`. Thus
`sum_k exposure_ik = tau_i` and `sum_k event_ik = delta_i`; censoring contributes
exposure only until the observed censoring time and is never recoded as an event.

## 2. Predictor representation and predeclared time axes

`x_i` is the M5 `clinical_baseline + ecog` compact representation (30 raw columns)
expanded by the authoritative `M5ClinicalPreprocessor` with `clinical_value_focused`
policy, fitted only on the outer-training fold (training-only median imputation,
one-hot categorical encoding with deterministic reference/unseen handling,
support/constant/duplicate/linear-dependence filtering, training mean/std scaling,
no winsorization). No QoL, toxicity, prior-history or acquisition predictors enter
the new survival component.

Two predeclared time-dependent axes are used: `ecog_worst` (functional severity;
direct compact column) and `metastatic_site_count` (disease burden; authoritative
M5 definition = sum of six binary compact `metastatic_location_slot_1..6` columns,
NaN if any slot missing). Both are median-imputed and centered/scaled using
outer-training statistics only; missingness indicators are not used as axes. The
disease-burden axis is deterministically constructed from compact fields using
the documented M5 formula, with no anatomical identity inference and no new raw
data source.

## 3. Matched hazard models

Three intervals with intercepts `alpha_k` (unpenalized):

- **PH:** `log lambda_ik = alpha_k + x_i' beta`.
- **TV:** `log lambda_ik = alpha_k + x_i' beta + z_i' gamma_k`, where `z_i` contains
  the two standardized axes and `sum_{k=1}^3 gamma_k = 0` component-wise.

The zero-sum constraint is enforced by the orthonormal contrast basis
`C = [[1/sqrt(2), 1/sqrt(6)], [-1/sqrt(2), 1/sqrt(6)], [0, -2/sqrt(6)]]`, with
`C^T C = I_2`, `C^T 1_3 = 0`, `gamma_{a,k} = C[k,0] theta_{a,0} + C[k,1] theta_{a,1}`.
Hence `||gamma_a||_2^2 = ||theta_a||_2^2` exactly, preserving the intended penalty.

The objective is the exact right-censored piecewise-exponential negative
log-likelihood up to parameter-independent constants:

```
L = (1/n) sum_i sum_k [ exposure_ik * exp(eta_ik) - event_ik * eta_ik ]
    + (lambda_beta / 2) ||beta||^2
    + (lambda_gamma / 2) sum_k ||gamma_k||^2
```

with fixed `lambda_beta = 0.10`, `lambda_gamma = 0.50` (equivalent to
`(lambda_gamma/2) ||theta||^2`). Initialization uses `alpha_k = log(events_k /
exposure_k)`, other coefficients zero. Deterministic float64 SciPy L-BFGS-B with
analytical gradient is used; overflow is rejected explicitly, no hazards,
coefficients or probabilities are silently clipped. Support requires at least 20
observed progression events in every interval of every outer-training fold.

Analytic gradient:

```
dL/deta_ik = (exposure_ik exp(eta_ik) - event_ik)/n
dL/dalpha_k = sum_i dL/deta_ik
dL/dbeta = sum_i x_i (sum_k dL/deta_ik) + lambda_beta beta
dL/dtheta_{a,m} = sum_{i,k} dL/deta_ik z_{i,a} C[k,m] + lambda_gamma theta_{a,m}
```

## 4. Integrated pairwise survival functional

For individual constant interval hazards `lambda_ik`, with probability density
`f_i(t) = lambda_i(t) S_i(t)` and survival `S_i(t)`, define for query `i` and
reference `j`:

```
D(i,j) = integral_0^infinity [ f_i(t) S_j(t) - f_j(t) S_i(t) ] dt
       = P(T_i < T_j) - P(T_j < T_i)
```

for independent continuous event-time draws from the fitted piecewise-exponential
model. `D(i,j) > 0` means query `i` is predicted to progress earlier than `j`.
Under the model, with `h = lambda_ik + lambda_jk`, exact interval contributions are:

- finite interval width `w_k`: `S_i(a_k) S_j(a_k) * ((lambda_ik - lambda_jk)/h) * (1 - exp(-h w_k))`
  evaluated with `-expm1(-h w_k)` and zero-rate limit
  `S_i(a_k) S_j(a_k) (lambda_ik - lambda_jk) w_k`;
- infinite final interval (positive finite `h`):
  `S_i(a_631) S_j(a_631) * ((lambda_i3 - lambda_j3)/h)`, with zero-rate limit 0.

The reference-averaged score is
`R_PAIR(i) = (1/n_train) sum_{j in outer-training reference} D(i,j)`, where the
reference is the complete real outer-training covariate population with equal
weights, no subsampling, no validation patients, hazards from the same fitted
outer-training model, and no reference outcomes directly used in the inference
functional. No reference-averaged Bayes-optimality claim is made.

### Finite-horizon sensitivity and matched RMST

`R_PAIR_FINITE(i)` uses only `I1` and `I2` (truncated at residual day 631); pairs
unresolved at the horizon contribute zero net advantage and no conditional
renormalization is applied. The unresolved pair mass is `S_i(631) S_j(631)`.
From the identical TV hazards, negative restricted mean survival time is

```
R_RMST(i) = -integral_0^631 S_i(t) dt
          = -[ S_i(0) (1-exp(-lambda_i1*266))/lambda_i1
               + S_i(266) (1-exp(-lambda_i2*365))/lambda_i2 ]
```

with zero-rate limit interval width. Both matched comparators share the same
hazards and horizon 631.

## 5. Proportional-hazards identity

For PH hazards `lambda_k(x) = lambda_0k exp(x' beta) = lambda_0k r(x)` with
cumulative baseline hazard `H(t) -> infinity` as `t -> infinity` (true because the
last interval extends to infinity with positive finite hazard),

```
D_PH(i,j) = (r_i - r_j)/(r_i + r_j) = tanh((x_i' beta - x_j' beta)/2).
```

Therefore the reference average `R_PAIR_PH(i)` is strictly increasing in the PH
linear predictor `x_i' beta` up to floating-point saturation/ties; this identity is
verified numerically and a material ordering discrepancy would stop evaluation.

## 6. Complementary ensemble arithmetic

For each new component `s_new`, a deterministic training-reference step-ECDF
midrank `F_new(x) = (count(ref < x) + 0.5 count(ref == x))/n_ref` is fitted only on
the complete real outer-training predictions (for pairwise training scores the
complete outer-training reference including zero self-comparison is used). The
query normalized score is `F_new(s_new(i))`; validation predictions never fit the
ECDF. With `B(i) = REF_K05_P3(i)` on its native N07 scale:

```
ENS(i) = 0.80 * B(i) + 0.20 * F_new(i)
```

No rescaling/renormalization of `B` and no clipping/second normalization are used.
All four complementary ensembles share identical weights. Scale, dispersion,
covariance shares and effective contribution are reported because `B` and
`F_new` can have different dispersion.

## 7. Validation, uncertainty and limitations

All 11 rows are evaluated on all 15 frozen M3 outer folds (repeats 2027/2028/2029,
5 folds each) using the accepted official lifelines Harrell C-index per fold and
mean repeated-fold primary. Paired patient-level stratified bootstrap uses
`B=2000`, seed `3201`, fixed OOF predictions, common patient weights across all
candidates, folds and repeats. Comparisons use paired fold deltas, recovered/lost
equivalent comparable pairs, rank correlations and tie diagnostics. Robustness
uses 30 declared validation-only stresses (13 frozen, 7 schedule, 6 M12C
feature-block, 4 M25R.2 temporal) with one clean-fitted model state; declared and
unique-effective summaries are separated.

Limitations: model-based pair probabilities are not verified clinical event
probabilities; reference-averaged pair ranking is not universally Bayes-optimal
for the censored C-index; infinite-horizon summaries depend on extrapolation beyond
observed follow-up; marginal censoring sensitivity does not solve informative
censoring; repeated development folds have accumulated selection uncertainty; trial
outcomes are unavailable and registry-to-trial transportability remains the
principal scientific uncertainty. No causal or clinical claim is made.

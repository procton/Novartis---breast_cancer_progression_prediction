# M23.1 Public Leaderboard Plausibility Analysis

Status: **PASS_WITH_INTERPRETIVE_LIMITATIONS** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `c1115d3582020f7c74f61cb33ac10569e98217ccadae2ffaaaf927dd492f0e91` · Fingerprint `484bb7b07e39eaea925fd92917dc2e43b8878b82d50cdd758e6d9191d3e364d6`

## Scope and evidence separation
This report separates (1) **mathematical identities** of the official metric, (2) **empirical registry development resampling**, (3) **independent synthetic survival simulations** with known population parameters, and (4) **offline synthetic selection effects**. Public leaderboard observations (registry CV 0.63–0.66; models near 0.70 public; community-reported ~0.66 registry/0.74 trial; leading 0.80–0.82; possible small public trial sample ~121; construction/censoring/temporal questions) are unverified supplementary context only. No leaderboard API/probing/submission; no hidden/trial/confirmation access; no tuning; no model fitting. All scored data are either frozen development 974 synthetic or accepted registry OOF; synthetic cohorts contain no competition patients.

## Mathematical identities (Stage B1)
Official combined score = 0.5*C_registry + 0.5*C_trial, with each C computed separately by `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` within STUDY type and averaged. Because the metric averages two independent within-study Harrell C-indices, it requires **no cross-study patient comparisons** and is invariant to **strictly increasing study-specific transformations**; no common cross-study calibration is needed. Higher prediction means higher risk. Edge conventions verified against lifelines/project evaluator/oracle (event-event tied times excluded, event-censor equal-time included, risk ties 0.5).

Algebraically, `C_trial = 2*C_combined - C_registry`. Feasibility requires C_trial in [0,1]. In the predeclared 9×9 grid, 79 combinations are feasible and 2 are impossible (mostly low combined/very high registry combinations). For high public scores: 0.78 requires C_registry ≥ 0.56; 0.80 requires ≥ 0.60; 0.82 requires ≥ 0.64. Thus if registry truly were 0.66, implied trial C would be 0.90/0.94/0.98 for combined 0.78/0.80/0.82 — extremely high but not algebraically impossible. This does **not** establish that leading teams have registry 0.66; ±0.01 uncertainty in registry moves implied trial by ∓0.02. Published score rounding half-width ±0.005 expands implied trial interval by ±0.01; full matrix including rounding and sensitivity is in `m23_1_leaderboard_algebra.json`. Algebraic feasibility is only a consistency condition, not empirical plausibility or proof of leakage.

## Empirical patient-level resampling (Stage B2)
Frozen development 974 (515 events/459 censored) OOF predictions from checksum-verified M23 checkpoints, using within-fold predictions only (never pooling cross-fold score comparisons), patient-level sampling, subsampling without replacement and patient bootstrap, stratified by frozen M3 event×time-bin cells and unstratified. Primary valid replicates requested ≥5000 per scenario; invalid only when comparable-pair denominator zero. Selected 121-patient scenarios:

| Model | Mode | Stratification | Valid reps | Mean | SD | 95% | 99.9% |
|---|---|---|---:|---:|---:|---:|---:|
| V0_N00 | without_replacement | stratified_event_time_bin | 5000 | 0.6499 | 0.0303 | 0.6992 | 0.7347 |
| V4_N08 | without_replacement | stratified_event_time_bin | 5000 | 0.6523 | 0.0309 | 0.7032 | 0.7385 |
| V0_N00 | without_replacement | unstratified | 5000 | 0.6491 | 0.0304 | 0.6983 | 0.7346 |
| V4_N08 | without_replacement | unstratified | 5000 | 0.6513 | 0.0311 | 0.7025 | 0.7398 |
| V0_N00 | bootstrap_with_replacement | stratified_event_time_bin | 5000 | 0.6498 | 0.0409 | 0.7150 | 0.7615 |
| V4_N08 | bootstrap_with_replacement | stratified_event_time_bin | 5000 | 0.6523 | 0.0414 | 0.7188 | 0.7726 |
| V0_N00 | bootstrap_with_replacement | unstratified | 5000 | 0.6490 | 0.0414 | 0.7142 | 0.7634 |
| V4_N08 | bootstrap_with_replacement | unstratified | 5000 | 0.6513 | 0.0417 | 0.7176 | 0.7671 |

Full 20-scenario design (sizes 60/90/121/150/180, 2 modes, 2 stratifications, both models) with event/censor and pair distributions, quantiles, MC uncertainty, exceedance frequencies/upper bounds and fold/repeat dependence is in `m23_1_empirical_sampling_sensitivity.json`. Registry resampling is **not** an empirical trial performance distribution; it only characterizes finite-sample variability of within-registry ranking under accepted development OOF predictions.

## Synthetic survival sensitivity (Stage B3)
Independent synthetic proportional-hazards exponential event model on latent Z~N(0,1), independent random exponential censoring and administrative fixed-horizon censoring, plus bounded informative censoring sensitivity where censor hazard multiplier 0.5/2.0 depends on Z. Population discrimination is defined as PH uncensored population C = E[logistic(β|D|)] for D=Z_i-Z_j~N(0,2), numerically integrated; verified by large independent reference pairs (500,000 pairs per target; see JSON). This separates latent population C from finite-sample observed Harrell C under censoring. Predeclared target grid 0.60/0.65/0.70/0.74/0.78/0.82/0.86/0.90; registry n 120/180/250; trial n 60/90/121/150; censoring 20/40/60%; 200 reps/cell main grid, 2000 reps focused high-resolution, 500 informative sensitivity. All 336 main cells and focused/informative cells reported; no unfavorable/incompatible cell silently removed; invalid counts explicit; MC SE/zero-exceedance upper bounds recorded.

Selected synthetic cells (n=121 trial or n=90 fallback, independent random censoring):

| Population C | n | Censoring | Mechanism | Mean observed C | 95% | 99.9% | P(C>=0.82) freq |
|---:|---:|---:|---|---:|---:|---:|---:|
| 0.78 | 121 | 0.20 | independent_random_exponential | 0.7852 | 0.8229 | 0.8382 | 0.07 |
| 0.78 | 121 | 0.40 | independent_random_exponential | 0.7908 | 0.8366 | 0.8747 | 0.13 |
| 0.78 | 121 | 0.60 | independent_random_exponential | 0.8062 | 0.8527 | 0.8821 | 0.34 |
| 0.82 | 121 | 0.20 | independent_random_exponential | 0.8282 | 0.8596 | 0.8791 | 0.635 |
| 0.82 | 121 | 0.40 | independent_random_exponential | 0.8371 | 0.8779 | 0.8881 | 0.74 |
| 0.82 | 121 | 0.60 | independent_random_exponential | 0.8495 | 0.8911 | 0.9068 | 0.86 |
| 0.90 | 121 | 0.20 | independent_random_exponential | 0.9068 | 0.9250 | 0.9423 | 1.0 |
| 0.90 | 121 | 0.40 | independent_random_exponential | 0.9158 | 0.9362 | 0.9452 | 1.0 |
| 0.90 | 121 | 0.60 | independent_random_exponential | 0.9271 | 0.9506 | 0.9600 | 1.0 |

Selected proportional-hazards coefficients/hazard ratios per 1-SD latent Z at population C 0.70/0.78/0.82/0.90 (from calibrated beta): C=0.70: logHR/SD=0.8442, HR/SD=2.326; C=0.78: logHR/SD=1.4332, HR/SD=4.192; C=0.82: logHR/SD=1.8869, HR/SD=6.599; C=0.90: logHR/SD=3.7474, HR/SD=42.409. **There is no universal one-to-one C-index ↔ hazard-ratio conversion**: these values depend on assumed Z distribution, exponential PH event baseline, censoring mechanism/fraction and observation interval; other distributions or discretization yield different HR/C pairs. Informative censoring results are bounded sensitivity only.

Observed finite-sample C under censoring is typically lower and noisier than uncensored population C; at small trial n (60–121) high-censoring cells have wide sampling dispersion. Exact exceedance frequencies for combinations of threshold/size/censoring/mechanism are in the JSON; no reconstructed competition patients or hidden records are used.

## Selection effects (Stage B4)
Offline synthetic shared-latent binary outcome AUC-equivalent concordance, 2000 replicates per correlation (0.70/0.90/0.97/0.99), candidate counts 1/3/10/30/100, n_public_like=200, newly generated independent n_eval=200, realized candidate correlations computed and reported. No probing strategy or recommendation.

| Target ρ | Realized mean ρ | Candidates | Mean best public | Mean selection optimism (public − selected eval) | Winner curse (public − mean eval) |
|---:|---:|---:|---:|---:|---:|
| 0.70 | 0.6995 | 10 | 0.7331 | +0.0337 | +0.0347 |
| 0.70 | 0.6995 | 100 | 0.7544 | +0.0561 | +0.0561 |
| 0.90 | 0.8998 | 10 | 0.7474 | +0.0215 | +0.0212 |
| 0.90 | 0.8998 | 100 | 0.7599 | +0.0338 | +0.0337 |
| 0.97 | 0.9699 | 10 | 0.7454 | +0.0096 | +0.0096 |
| 0.97 | 0.9699 | 100 | 0.7527 | +0.0169 | +0.0169 |
| 0.99 | 0.9900 | 10 | 0.7444 | +0.0061 | +0.0062 |
| 0.99 | 0.9900 | 100 | 0.7487 | +0.0104 | +0.0104 |

Selection optimism grows with candidate count and candidate correlation dependence; candidate ranking on public sample does not guarantee independent-evaluation ranking. Full medians/quantiles/threshold frequencies/zero-exceedance 95% MC upper bounds and independent-eval selected distributions are in `m23_1_selection_optimism.json`.

## Statistical interpretation (B5)
1. **Under which explicit assumptions are combined 0.78/0.80/0.82 plausible?** They are algebraically feasible whenever implied C_trial = 2*C_combined - C_registry lies in [0,1]. Empirically they require high trial discrimination (and/or high registry discrimination) and are more plausible under larger trial sample/high true prognostic separation; under a true population C around 0.82, high observed scores near 0.82 are ordinary; under true population C ~0.70–0.74, public n≈121 scores of 0.80–0.82 are very rare in independent samples but selection over many correlated candidates can raise the best observed public score substantially.
2. **Sensitivity to censoring:** More censoring reduces effective comparable information, increases finite-sample variance and typically lowers/downshifts observed C relative to uncensored population C; informative censoring additionally biases observed ranking depending on mechanism. Results vary by mechanism and censor fraction; no single correction factor.
3. **Sensitivity to trial sample size:** Trial n=60–121 produces very wide C sampling distributions (95%/99.9% spans in JSON), so public scores can differ dramatically from true trial performance simply by sampling; n=150 and registry n=180–250 are tighter. With small public trial n≈121, public leaderboard ordering is especially noisy; public 35% vs private 65% adds generalization uncertainty even without construction differences.
4. **Selection optimism under correlated candidates:** In synthetic experiments, choosing best among 10–100 candidates with target correlation 0.70–0.99 yields non-negligible upward best-public bias; higher correlation reduces effective independent candidates but does not eliminate selection. Exact mean/median/upper quantiles are in JSON; zero-exceedance thresholds are reported only via valid MC upper bounds.
5. **What remains unidentified without trial outcomes?** True trial covariate distribution, true trial C for any team, true registry C for leaders, actual public/private trial sample sizes and event/censoring structure, whether public score is due to legitimate superiority, sampling luck, selection over correlated candidates, or hidden data-construction/temporal issues. No local evidence can identify leaderboard-generation mechanism.
6. **Can available evidence distinguish legitimate superiority, sampling variation, selection effects and data-construction problems?** **No.** Our analysis quantifies that all four can produce high public scores under some assumptions; it cannot attribute observed 0.80–0.82 to any one. Statistical implausibility alone would not establish leakage/misconduct; conversely plausibility does not prove legitimacy. No accusation is justified; no exploit is constructed or recommended.

## Deliverables
- `reports/m23_1_leaderboard_algebra.json`
- `reports/m23_1_empirical_sampling_sensitivity.json`
- `reports/m23_1_synthetic_survival_simulation.json`
- `reports/m23_1_selection_optimism.json`
- `reports/m23_1_leaderboard_plausibility.md`

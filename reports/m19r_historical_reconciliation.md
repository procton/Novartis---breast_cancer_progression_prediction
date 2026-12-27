# M19R Pass 2 — Reconciliation with the historical research program

## 1. Process and preservation

Pass 1 was frozen as `reports/m19r_first_principles_assessment.md`, SHA-256 **`e70d23a0b0078807e02295588dcd69dbe08ef79b7128ccde9e1ce8d319bc4763`**, before systematic review of campaign implementations and rankings. The hash and incomplete-blinding disclosure are stored in `reports/m19r_pass1_freeze.json`. Pass 1 has not been edited after historical review.

Pass 2 inspected original metric/validation/deployment/preprocessing code, representative campaign implementations, aggregate reports/configurations, existing OOF checkpoints, and the public notebook. No historical artifact was modified.

## 2. Pass-1 hypotheses versus evidence

### H-FP1 — Case-mix/pair-decomposition gap

**Initial hypothesis:** aggregate C may hide broad baseline separation versus within-group ordering, and case-mix-aware methods could improve transfer.

**Pass-2 finding:** genuinely underexplored. Historical pseudo-domain, S06, macro-domain, and complementarity analyses do not provide an explicit within/cross-group comparable-pair decomposition. M19R recomputation shows K03 within-stage-IV 0.59939 versus below-IV 0.66587, and 0–180-day concordance 0.55920 versus >730-day 0.70730. Event/event concordance is 0.60546 versus event/censor 0.68359.

**Disposition:** strengthened as a diagnostic and objective hypothesis. It remains post-hoc exploratory and does not establish that reweighting will help. M18B covariate weighting and M18C environment objectives were already negative, so the next experiment must target the measured pair structure rather than generic robustness.

### H-FP2 — Joint early-treatment state

**Initial hypothesis:** toxicity, ECOG/QoL, treatment, and prior response may interact, and block ablations may miss coherent signal.

**Pass-2 finding:** partly investigated but under restrictive conditions. M12C toxicity-coded features produced a small positive full-15-fold effect (+0.000470), while broad combined/interactions and history blocks were negative. M19 factorial replacements confirmed small asymmetric effects. The ten M12C interactions were evaluated in a broad combined candidate, not as isolated compact interactions.

**Disposition:** do not reopen broad combined features. A tiny predeclared latest-response/toxicity–current-state interaction panel remains defensible but lower priority than case-mix and normalization work.

### H-FP3 — Trajectory shape rather than endpoints

**Initial hypothesis:** actual-time functional/latent trajectories may retain information lost by baseline/latest/change.

**Pass-2 finding:** extensively investigated with mixed/negative results: M8C.4 fixed windows mostly negative; M16 joint EB failed its measurement gate; M16.1 independent EB improved reconstruction but not survival; M12B low-rank representation had a small unstable signal. Current features also contain substantial redundancy.

**Disposition:** generic trajectory modeling is not a top opportunity. The material alternative is compression and coherent-visit alignment before any new trajectory model. Late-only QoL composites remain inconclusive because early support is sparse.

### H-FP4 — Non-proportional/horizon-dependent risk

**Initial hypothesis:** early and late progression may have different predictors, and one scalar global/RMST risk may be suboptimal.

**Pass-2 finding:** M13 tested IPCW multi-horizon, exact-exposure PWE/Poisson, and pseudo-RMST; standalones were below K03 and fixed ensembles inconclusive. M8A tested survival-distribution and neural discrete-time approaches. Conditional-KM log-time imputation and a direct short-gap Harrell-pair objective were not cleanly tested. M8C.3's weights emphasize longer gaps, so they do not answer the short-gap question.

**Disposition:** broad additional horizons are not recommended. One short-gap/case-mix-aware objective or a clean conditional-KM log-time closure test remains distinct.

### H-FP5 — Anonymous low-rank category structure

**Initial hypothesis:** sparse anonymous categories may benefit from pooled structure without identity inference.

**Pass-2 finding:** M12B did not actually test masked categorical reconstruction; it appended rank-4 SVD of numeric covariates only. M12C expanded independent slots, with toxicity modestly positive and MH/CM negative. M19R development support audit shows 35 coded toxicity slot columns with only 1–4 positive patients.

**Disposition:** genuinely underexplored in the intended form. One fixed-rank anonymous category-set reconstruction with matched ordinary-SVD and duplication controls is defensible. It should not become an embedding/rank sweep.

### H-FP6 — Observation/censoring-aware robustness

**Initial hypothesis:** physiological and monitoring/censoring signal should be separated.

**Pass-2 finding:** the project correctly stresses acquisition sensitivity, but stress scenarios are constructed and often no-ops or extreme dropouts. M19R confirms much stronger event/censor than event/event discrimination, making censoring/case-mix composition central. M18 adaptation did not succeed.

**Disposition:** preserve acquisition governance but replace broad claims of trial robustness with explicit mechanistic limitations. Registry-only acquisition use requires separate routing approval; it is not justified as a shared clinical feature.

### H-FP7 — Registry-only auxiliary information with safe fallback

**Initial hypothesis:** registry-specific ECG/acquisition information could improve the registry half while trial inference remains unchanged.

**Pass-2 finding:** QRS/PR are deliberately excluded from shared features, and M15 performed only a prospective registry-routing assessment/fixture after no specialist qualified under global routes. No dedicated clean registry-only QRS/PR or acquisition-specialist campaign was found. The public notebook uses study-specific branches but with unacceptable score-derived weights and other mechanisms.

**Disposition:** genuinely unexplored architecture, but high governance risk and only half-weight potential. Requires separate scientific and competition-compliance approval, exact unchanged trial predictions, and registry-only acceptance criteria. Not the first experiment unless ECDF/pair diagnostics are considered complete.

## 3. Initial model choices versus historical evidence

Pass 1 proposed penalized Cox, discrete-time hazards, exact-pair ranking, shallow boosted AFT/Cox, and measurement-gated latent representations. History supports this general family set:

- penalized Cox and exact-pair ranking are useful controls/components;
- shallow boosted AFT/Cox became the strongest standalone family;
- discrete-time/horizon and neural approaches did not improve K03;
- joint latent reconstruction failed, and independent EB did not improve survival;
- kernels, foundation models, and broad ensemble additions did not produce a robust large gain.

The main independent disagreement with the research strategy is not the choice of model families; it is the repeated use of small aggregate-C routes to declare broad directions closed before understanding pair composition and representation loss.

## 4. Initial validation concerns confirmed

Pass 1 warned about adaptive reuse, first-repeat screening, constructed stress tests, bootstrap interpretation, and equal study weighting. Pass 2 confirmed each:

- K03's screening repeat is its best (0.656512 versus 0.650909/0.642361).
- M12B duplication controls and M19 permuted controls show non-null-looking tiny effects.
- M9.1 W10's positive development CI did not reproduce in confirmation.
- stress scenarios are not trial populations, and some are structural no-ops.
- the 172-patient confirmation is consumed, so no independent local registry confirmation remains.

The validation engineering should be preserved; the inferential language and research gates should be revised.

## 5. New findings not fully articulated in Pass 1

### Step-ECDF information loss

The deployed ECDF is non-strictly monotone and merges distinct validation scores. It creates 375/425/471 newly tied comparable pairs for A/B/C. The effect is bounded, but it is a direct implementation-level opportunity rather than another speculative model family.

### In-sample normalization-reference optimism

In-sample reference C exceeds validation by 0.048–0.062 on average. This motivates a separate cross-fitted-reference sensitivity, while recognizing that cross-fitting does not remove step ties.

### Positive-support filtering problem

Nonmissing numeric support is not positive clinical support. Sparse count features with 1–4 positive patients can survive. This is a concrete representation issue behind some sparse toxicity instability.

### M18 opportunity-matrix labeling error

M7 delta-vs-K02 values are placed in `clean_delta_vs_k03`. The matrix also mixes evaluation designs and is incomplete. It must not be used naively for research ranking.

### Public notebook bag-count and mechanism corrections

The actual Probit path uses 50 bag folds per member, not 25. The notebook also imputes missing medication ends as ongoing/Day0/Day1, uses a heuristic partial-interval censoring approximation, mixes time origins, and uses cohort-dependent ranks broadly beyond its live score solver. These details reinforce rejection of direct adoption while leaving a small clean interaction benchmark open.

## 6. Hypotheses adequately rejected

The following should not be reopened unchanged:

- SurvivalPFN/SurvPFN and small neural comparators;
- M7 observation-thinning/dropout augmentation;
- M8C.3 long-gap/uncertainty weighting;
- M9.2 seed/subsample bagging;
- M12B constrained/copula/local-interpolation augmentation;
- M14B strict-common PHILA transfer;
- M18B covariate-shift weighting and M18C environment-balanced/worst-environment ranking;
- M19B residual correction;
- repeated M9.1 W10/TabICL weight or normalization variations;
- repeated M12C independent toxicity slot expansions.

“Adequately rejected” applies to the tested configuration, not every theoretically related method.

## 7. Hypotheses only inconclusive or restrictively tested

- M12B low-rank representation (numeric SVD, not masked category reconstruction).
- M16.1 independent EB survival (measurement-qualified but simple two-feature basis and no Stage C).
- M8C.4 QoL harmonization (positive matched signal, sparse support and dropout weakness).
- M13 fixed multi-horizon ensembles (no Stage C).
- M15 conditional stacking (tiny signal, ECOG-only profile, no Stage C2).
- M9.3 native complementary ensembles (small positive ensemble signal but no route).
- M12C toxicity-coded representation (small positive full-fold effect but not independently established).
- M18D clean multi-family/view interactions (proposed, not executed).
- M8B GPU model performance (unexecuted, not negative).

## 8. Independent assessment of the Architect's strategy

### Decisions to preserve

- strict temporal/masked-code/privacy/competition governance;
- frozen M3 folds and fold-local preprocessing;
- K03/K04.1a as current references;
- simple censoring-aware baselines and matched comparisons;
- no leaderboard-driven tuning or public-notebook direct adoption;
- consumed-confirmation prohibition and artifact preservation;
- closure of clearly negative model/augmentation branches.

### Decisions to reconsider

- treating first-repeat route failure as broad family rejection;
- emphasizing additional model families before pair/case-mix diagnosis;
- accepting non-strict step-ECDF normalization without a tie-preserving control;
- evaluating sparse category representations mainly as independent slots;
- requiring a global promotion route before studying a registry-only specialist;
- using the M18 opportunity matrix as a consolidated historical ranking despite mislabeled/mixed deltas.

### Decisions to replace

- future campaign design should start with an information/error mechanism and one locked material intervention, followed by matched controls and pair decomposition—not a panel of loosely related algorithms with terminal first-repeat gates.

## 9. Remaining genuinely unexplored directions

1. Strictly monotone normalization interpolation and separate K03 reference cross-fitting.
2. Within/cross-clinical-group and short-gap pairwise objectives.
3. Anonymous joint baseline category patterns with fold-local rare pooling.
4. Prevalence-aware masked-set/toxicity composition and true masked category reconstruction.
5. Clean registry-only specialist with exact common trial fallback (requires approval).
6. Conditional-KM log-time regression and narrow multi-family interaction closure benchmark.

These are not claims of expected success. They are the directions for which prior evidence does not provide an adequate direct test.

## 10. Reconciliation conclusion

The historical program was thorough in engineering and broad in model coverage, but its negative results are not uniformly equally strong. The best next step is not another large search. It is a small set of targeted experiments addressing measured information loss and objective mismatch, with explicit post-hoc exploratory labeling and no production modification until independently reviewed.

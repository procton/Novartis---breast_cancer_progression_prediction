# M31A — Adversarial Review of Current K05/K06 Architecture

**Evidence base:** committed K05/K06 configs, M24B/M25R2/M27B/M28/M29/M29.1/M30 evidence, M31A public notebook audit and synthetic diagnostics. Classification labels distinguish verified implementation fact, mathematical consequence, empirical evidence, plausible hypothesis and unsupported speculation.

## 1. Is the three-family architecture unnecessarily correlated or restrictive?

- **[Verified implementation fact; confidence HIGH]** K06 is A0 XGBoost AFT on 26 neutral compact features + B2 XGBoost Cox on 34 compact/burden features + C7 projected pairwise Ridge on 141 P3 transfer features, equal thirds with training-reference ECDF A/B and raw C7; A0/B2 share compact features and tree family, C7 is different feature space/family.
- **[Empirical evidence; confidence MEDIUM]** M29.1 T02 clean 0.653702 vs REF_K05_P3 0.652184 (+0.001518) and M30 reference reconstruction exact; M30 complementarity shows K06 distinct from RMST components but none qualified. Component correlations not exhaustively quantified for all K06 components; M30 Spearman of ensembles vs K06 0.98-0.99.
- **[Plausible hypothesis; confidence MEDIUM]** Three-family design may be under-diversified relative to public LB0.74's 7+ block/multi-target ensemble and could benefit from continuous normalization/additional independent families; but adding more correlated weak families can also harm.
- **[Mathematical consequence; confidence HIGH]** Equal-weight averaging reduces variance but cannot create diversity if component errors are strongly correlated; raw C7 scale is unnormalized and may dominate effective variance.

## 2. Does the equal-weight design limit diversification?

- **[Verified implementation fact; confidence HIGH]** K06 N07 final = (step_ECDF_A + step_ECDF_B + c7_raw)/3; equal component weights are fixed, not learned.
- **[Mathematical consequence; confidence HIGH]** Equal weights are not optimal for arbitrary covariance/scale; raw C7 unnormalized can have disproportionate effective influence relative to bounded ECDF outputs.
- **[Empirical evidence; confidence MEDIUM]** M23/M29 compared normalization variants and accepted equal thirds; public uses multiple study-specific weights, mostly public-board fitted. No valid predeclared optimal-weight evidence exists under non-leaderboard constraints.
- **[Plausible hypothesis; confidence MEDIUM]** Predeclared fixed weights or rank-normalized components can improve robustness without searching; equal weight is conservative and defensible, not obviously broken.

## 3. Does ECDF normalization destroy useful ranking information through stepwise ties?

- **[Verified implementation fact; confidence HIGH]** K06 A/B use training-reference step ECDF midrank; final K06 prediction tie fraction in M30 15-fold tie stats is 0.0 because continuous raw C7 breaks final ties, but component-level A/B values are collapsed into steps.
- **[Mathematical consequence; confidence HIGH]** Step ECDF maps distinct model scores within an interval to identical values, discarding within-step ranking resolution; subsequent averaging with C7 can lose A/B ordering information.
- **[Empirical evidence; confidence MEDIUM]** M30 RMST12_PUBLIC_SAFE arithmetic step-ECDF aggregation 0.632498 vs probit 0.633745 (+0.001247) with zero ties for probit; M23 evaluated continuous/step references; small positive but below K06. M30 ENS_K06_RMST_PUBLIC 0.653024 (Δ K06 -0.000678) did not qualify.
- **[Plausible hypothesis; confidence MEDIUM]** Continuous/midrank reference normalization could recover modest ranking resolution, but magnitude likely small (~0.001 or less) and must be tested as separate candidate.

## 4. Do fixed feature spaces prevent useful model specialization?

- **[Verified implementation fact; confidence HIGH]** K06 fixes neutral 26 compact, 34 B2, 141 transfer + 15 categorical; public LB0.74 makes separate wide/probit/trio/domain_pair/recency/landmark/physiology tables per block.
- **[Empirical evidence; confidence MEDIUM]** M30 F3 safe public features RMST standalone 0.6325-0.6337 below K06 0.6537, but component-level public physiology/trajectory/prior not tested in broad ensemble; M12C/M22 feature research produced mixed/negative routes.
- **[Plausible hypothesis; confidence MEDIUM]** Feature/model specialization likely contributes in public solution; K06's fixed spaces may leave documented signals unused (especially treatment, physiology formulas, broad trajectory aggregates).

## 5. Is the same model for registry and trial patients an unjustified architectural assumption?

- **[Verified implementation fact; confidence HIGH]** K05/K06 apply one unified inference pipeline to both studies; public LB0.74 branches feature tables, model mixes, weights and final formulas by documented STUDYTPE.
- **[Mathematical consequence; confidence HIGH]** Official metric averages separate study C-indices; there is no requirement for one shared model or shared prediction scale, only within-study ranking per study.
- **[Empirical evidence; confidence LOW]** No local trial outcomes exist; public LB0.74 publicly reports 0.74 but cannot be decomposed into trial/registry; same displayed 0.70 for K03-K06 suggests unified architecture plateau but public score is noisy/rounded and not local evidence.
- **[Plausible hypothesis; confidence MEDIUM]** Study-specific routing could improve transportability by using portable features/regularization in trial while exploiting rich registry documentation; equally could overfit unverified trial assumptions.

## 6. Do treatment-feature exclusions improve portability or remove useful prognostic information?

- **[Verified implementation fact; confidence HIGH]** K06 excludes THERAPY1-4, derived therapy_class_* count/family T and treatment-dependent projection lineage; public LB0.74 uses THERAPY extensively in wide/probit/trio/domain and baseline treatment indicators.
- **[Empirical evidence; confidence MEDIUM]** M29.1 T02 treatment-neutral clean 0.653702 vs REF_K05_P3 0.652184 (+0.001518); T01 direct ablation 0.653717; no adjacent test of treatment-aware vs neutral within broader ensemble; M10 permutation found clinical baseline most important but did not isolate therapy.
- **[Mathematical consequence; confidence HIGH]** If baseline therapy is prognostic and documented similarly, removing it loses valid signal; if trial treatment distribution/documentation differs, including it can hurt portability.
- **[Plausible hypothesis; confidence MEDIUM]** Treatment-aware branch paired with neutral control is worth explicit test; K06 neutrality was small gain not proof treatment useless.

## 7. Does our validation framework favor registry-specific models disproportionately?

- **[Verified implementation fact; confidence HIGH]** All local outcomes are registry STUDYTYPE=2; trial labels absent; public leaderboard is external context only; 15-fold CV and 45 stress states are registry proxies.
- **[Mathematical consequence; confidence HIGH]** Registry CV can reward documentation-heavy features and cannot measure trial C-index; official combined metric weights trial 0.5.
- **[Empirical evidence; confidence MEDIUM]** K03-K06 local registry differences did not visibly change public 0.70; public author reports registry holdout gains not transferring public; transfer proxies emphasize portability but are simulated registry transforms, not trial labels.
- **[Plausible hypothesis; confidence HIGH]** Validation is inevitably registry-biased; study-specific architecture with portable trial branch can partially address without pretending validation; all M31B claims must remain registry/stress only.

## 8. Do current robustness gates systematically disadvantage alternative architectures?

- **[Verified implementation fact; confidence HIGH]** Routes A/B/C use fixed thresholds: clean delta +0.002, positive repeats/folds, transfer mean 0, worst frozen -0.003, schedule -0.002; Route C requires 5% disagreement and positive net pairs; thresholds unchanged since M30 config.
- **[Empirical evidence; confidence MEDIUM]** Many exploratory candidates failed routes with small positive deltas (e.g., M30 best ENS_K06_RMST_COMPACT -0.000609; M9.1 +0.001757; M9.3 +0.001955; M29 T02 +0.001518 passed Route A); strict gates rejected them. M28 matched controls made negative attribution explicit.
- **[Plausible hypothesis; confidence MEDIUM]** Thresholds calibrated on historical exploration may be too strict for small but real gains and not aligned with separate trial metric; however loosening post-hoc would increase false promotion risk.
- **[Mathematical consequence; confidence HIGH]** Fixed thresholds are decision rules, not significance tests; failure is not proof hypothesis false; passing small threshold with repeated folds still carries selection optimism.

## 9. Were historical negative results obtained with inappropriate matched controls?

- **[Verified implementation fact; confidence HIGH]** M28 included matched controls; M15/M16.2 approximated public kernel recipes and closed them; M30 difference matrix marks M16.2 approximate public recipes INSUFFICIENT_EVIDENCE; M13/M9.1/M9.3 tested different targets/models.
- **[Empirical evidence; confidence MEDIUM]** Some historical negative conclusions are valid for the exact tested configurations; but treating them as evidence against the complete public LB0.74 architecture is a false equivalence (e.g., single RMST model vs public 12-regressor study blend; CatBoost not tested; TabPFN never tested).
- **[Plausible hypothesis; confidence MEDIUM]** Exact public feature tables/interactions and multi-stage ensemble interactions were never reproduced safely; some hypotheses abandoned for engineering/dependency reasons rather than clean scientific falsification.

## 10. Does our inference design impose restrictions absent from legitimate competitive solutions?

- **[Verified implementation fact; confidence HIGH]** Project forbids test-row fitting, within-test-batch pre-ensemble ranks, public-leaderboard-derived weights/tuning, external models without approval, study-specific routing; public LB0.74 uses test-batch ranks, live trial solver/public score priors, public-board-solved/negative weights, TabPFN/SurvivalPFN.
- **[Mathematical consequence; confidence HIGH]** Fixed final monotone transforms preserve metric; batch-dependent component ranks and test-row fitting do not; public's score cannot be compared as if same constraints.
- **[Empirical evidence; confidence MEDIUM]** Public notebook warns public/private disagreement and local registry gain did not transfer; project restrictions are not merely conservative engineering but central to legitimate generalizable inference; some restrictions (treatment exclusion, ECDF step) are more debatable.
- **[Plausible hypothesis; confidence MEDIUM]** A legitimate safe architecture can still close some gap through study specialization, safer public features, normalization and multi-family diversity; public 0.74/0.86 should not be treated as target achievable legitimately.

## 11. Do public solutions exploit interactions between model families that isolated experiments failed to reproduce?

- **[Verified implementation fact; confidence HIGH]** Public LB0.74 is a multi-stage ensemble: seven rankers, probit, kernel K/W/P, PFT, nested stacks, trial solver, final cap; individual component weights and interactions are nonlinear (rank normalization, capped median).
- **[Empirical evidence; confidence MEDIUM]** M30 tested only RMST12 plus 0.75/0.25 reference blends; M29 tested isolated treatment variants; M16.2 approximate kernels; no historically locked multi-stage public-equivalent safe ensemble.
- **[Plausible hypothesis; confidence MEDIUM]** Ensemble interactions/diversity can produce gains not visible in isolated component tests; however public's largest score might still be driven by forbidden leaderboard weights/external pretrained models rather than legitimate interactions.

## 12. Does preserving K06 as the dominant ensemble component prevent meaningful diversity?

- **[Verified implementation fact; confidence HIGH]** K06 is deployed baseline and reference; M30 fixed ENS_K06 rows use 0.25 new/0.75 K06; no new candidate allowed to omit K06 under current panel patterns except M30 standalone RMST12/ENS_K05 pairs still include reference or not? M30 standalone independent rows existed but weaker; future architecture C explicitly requires no K05/K06 component.
- **[Mathematical consequence; confidence HIGH]** High-weight anchoring to K06 limits maximum achievable rank displacement; small gains can be masked if new component only modest and correlated.
- **[Empirical evidence; confidence MEDIUM]** M30 ENS_K06_RMST_COMPONENT delta K06 -0.0006 despite RMST standalone 0.640; 0.25 weight kept close to K06 but did not improve. M9.1/M9.3 small blend weights also modest gains; no reliable evidence anchoring always necessary.
- **[Plausible hypothesis; confidence HIGH]** A genuinely independent challenger (Architecture C) could reveal larger diversity/gain than anchored 0.25 blends; must be tested against K06 with matched controls.

## Overall adversarial conclusion

- K05/K06 are internally coherent, reproducible, and have honest validation evidence, but they are not obviously optimal for the official separate-study metric. The largest verified architectural gap versus public LB0.74 is study-specific routing plus broad documented feature/model differentiation; the largest compliance gaps are public-board weights, transductive batch ranks/test-row steps, external pretrained dependencies, masked identity features, and benchmark-unavailable CatBoost.
- Several self-imposed restrictions are scientific design choices, not competition rules: treatment-feature neutrality, acquisition/visit-frequency/missingness exclusion, step ECDF only, no study-specific routing, no external models, and strict route thresholds. Some are justified by leakage/transportability; others should be reviewed explicitly rather than treated as permanent truths.
- No public leaderboard score attribution is claimed; no single change is estimated to yield a specific score gain.

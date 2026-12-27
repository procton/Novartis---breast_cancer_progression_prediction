# M19R — Independent scientific review and recommendation to the Architect

**Principal status:** `M19R_COMPLETE_NEW_RESEARCH_DIRECTION_IDENTIFIED`  
**Starting checkpoint verified:** `420dc358df2f39eedf933748a308c570778efd76`  
**Previous status:** `M19_NEGATIVE_RESEARCH_RESULT`  
**Current deployment:** K03/K04.1a unchanged  
**Execution boundary:** independent review and bounded diagnostics only; no new survival training, candidate fitting/optimization, notebook, submission, confirmation access, or full-data refit

## 1. Executive judgment

The project has strong engineering, leakage controls, and unusually broad model coverage. K03 is a reasonable champion, and K04.1a is a careful native-runtime deployment. The historical program should not be criticized for lack of effort or rigor in implementation.

The central scientific limitation is different: **the research program has repeatedly optimized and screened on aggregate registry C without fully decomposing what drives it, while treating several first-repeat or representation-specific failures as broad negative conclusions.** Existing evidence does not justify another large model-family campaign. It does justify a small number of targeted experiments addressing measurable weaknesses.

The most important new findings are:

1. K03's concordance is much weaker on short-gap and within-stage-IV pairs than on long-gap/cross-group pairs.
2. Step-ECDF normalization creates avoidable ties, and in-sample normalization references are optimistic; these are separate issues.
3. Baseline information is underrepresented as anonymous joint patterns; sparse toxicity slots need prevalence-aware set representations.
4. Several “negative” branches are inconclusive or were not tested in the intended form, particularly masked-category low-rank reconstruction.
5. The M18 opportunity matrix mislabels M7 delta-vs-K02 values as delta-vs-K03 and mixes evaluation designs.
6. The public notebook's reported score cannot be attributed to clean survival modeling because it includes public-score-solved weights, live trial-cohort adaptation, masked clinical mappings, and cohort-dependent transformations.

I identify five new, operationally specific CPU-native research directions. The primary is **pair-stratified concordance learning** for short-gap and within-clinical-group pairs.

## 2. Two-pass independent process

### Pass 1

`reports/m19r_first_principles_assessment.md` was frozen before systematic campaign review. SHA-256:

`e70d23a0b0078807e02295588dcd69dbe08ef79b7128ccde9e1ce8d319bc4763`

The freeze is recorded in `reports/m19r_pass1_freeze.json`. Blinding is incomplete because mandatory governance documents exposed historical headline results; this is disclosed rather than claiming independence from prior conclusions.

### Pass 2

`reports/m19r_historical_reconciliation.md` compares every Pass-1 hypothesis with subsequent code/evidence. It preserves all historical artifacts and distinguishes adequately rejected, inconclusive, restrictive, unexplored, blocked, and successful families.

Specialist reviews are consolidated in:

- `reports/m19r_metric_and_objective_audit.md`
- `reports/m19r_data_information_audit.md`
- `reports/m19r_current_architecture_review.md`
- `reports/m19r_validation_review.md`
- `reports/m19r_research_family_assessment.csv`
- `reports/m19r_independent_public_notebook_review.md`
- `reports/m19r_competitive_gap_analysis.md`

## 3. New quantitative diagnostics

All new patient-level computation was restricted to the frozen 974 development patients and existing checksum-verified OOF predictions. Public outputs are aggregate-only.

### 3.1 Pair decomposition

Across 15 folds, 183,536 comparable-pair instances were decomposed without pooling raw predictions across folds:

| Pair stratum | Pair count/share | K03 repeat-mean pair-weighted concordance |
|---|---:|---:|
| Event → later event | 78,758 / 42.91% | 0.60546 |
| Event → later/equal censor | 104,778 / 57.09% | 0.68359 |
| Gap 0–180 days | 30,062 / 16.38% | 0.55920 |
| Gap 181–365 | 26,627 / 14.51% | 0.59774 |
| Gap 366–730 | 42,535 / 23.18% | 0.63359 |
| Gap >730 | 84,312 / 45.94% | 0.70730 |
| Within initial stage IV | 22,228 / 12.11% | 0.59939 |
| Within below-IV | 67,011 / 36.51% | 0.66587 |
| Cross initial-stage group | 93,926 / 51.18% | 0.65079 |

This is post-hoc exploratory evidence. Later-censor gaps are lower bounds. Pair totals repeat development patients across three repeats and are not independent observations.

### 3.2 ECDF information loss and reference optimism

| Component | Mean normalized tie-excess | New tied comparable pairs | Mean in-sample C | Mean validation C |
|---|---:|---:|---:|---:|
| A AFT | 0.18299 | 375 | 0.69426 | 0.64287 |
| B Cox | 0.18511 | 425 | 0.68956 | 0.64114 |
| C ranking | 0.19977 | 471 | 0.69154 | 0.62985 |

The ranking component has zero raw validation ties but 584 normalized tie-excess values. The newly tied pair fractions are only 0.204–0.257%, so the expected effect of repair is small. Cross-fitting references would not itself remove step-ECDF ties.

### 3.3 Development information coverage

- 291 main candidate columns audited; no post-Day-99 supplementary rows.
- Development ECOG coverage 891/974; VS 953; ECG 793; QS1 763; QS2 761; PriorMED 519; PriorRAD 498; PriorSUR 607.
- CTCCOUNT positive 317/974; SAECOUNT positive 149/974.
- 35 coded toxicity slot columns have only 1–4 positive development patients (CTCSOC/CTCHLG/SAESOC/SAEHLG: 1/9/3/22).
- Existing review diagnostics found 67 feature pairs with |r|≥0.85 and near-deterministic ECG/vital relationships, showing that exact linear filtering leaves considerable redundancy.

Sources: `reports/m19r_development_diagnostic_results.json` and `reports/m19r_development_feature_coverage.csv`.

## 4. Scientific and implementation weaknesses

### 4.1 Metric and objectives

The official metric implementation is correct. AFT bounds, Cox labels, exact pair construction, prediction direction, and equal study weighting are also correct. The weakness is estimand mismatch: models optimize partial likelihood, AFT likelihood, or uniform smooth pair loss, while deployment C is censoring/case-mix-weighted and heavily influenced by long-gap/event-censor pairs.

M8C.3's long-gap-saturating weights do not test a short-gap objective. M13's horizon/RMST models do not answer within/cross-clinical-group ranking. These mechanisms remain open.

### 4.2 Current architecture

K03/K04.1a has excellent fail-closed inference and native-runtime engineering. It does not use transductive test ranks. K04 changes only training membership and learned consequences; previous confirmation is not independent for K04.

Limitations:

- non-strict step ECDF;
- in-sample normalization references;
- A/B Spearman correlation 0.92557 and duplicate compact representation;
- linear component C with mostly independent baseline slots;
- positive-support filtering based on nonmissing rather than positive counts;
- substantial residual feature redundancy;
- no explicit case-mix/short-gap objective.

These are not reasons to modify production without a locked experiment.

### 4.3 Validation

Repeated folds are useful but not independent replications. K03's screening repeat is its best: 0.656512 versus 0.650909/0.642361. The same 974 outcomes have been adaptively reused across many campaigns. Bootstrap intervals condition on fixed OOF predictions and exclude refitting/research-selection/trial shift.

The independent confirmation contrast is sobering: K03 0.649928 development versus 0.605684 confirmation; M9.1 W10 0.651639 versus 0.604105, challenger delta −0.001579 with CI including zero. K04 consumed that partition, so no new independent registry confirmation is available.

### 4.4 Historical interpretation

Many exact configurations are adequately negative and should stay closed: SurvivalPFN/SurvPFN, observation-removal augmentation, long-gap weighting, seed/subsample searches, constrained/copula augmentation, strict-common PHILA transfer, environment weighting, and residual correction.

Other branches are not adequately closed:

- M12B masked representation was numeric-only SVD, not masked category reconstruction.
- M16.1 independent EB was measurement-qualified but survival-negative/inconclusive with a simple basis.
- QoL harmonization had a small positive matched effect with sparse support.
- M13 ensembles and M15 stacking did not receive full Stage C2 evaluation.
- M18D clean integrated interactions were proposed, not executed.
- M8B GPU performance is unexecuted, not negative.

### 4.5 Reporting correction

`src/novartis_pfs/m18/strategic.py:99` maps M7 delta-vs-K02 into `clean_delta_vs_k03`. K02 appears as +0.014300 instead of correct K02−K03 −0.007061. The matrix is incomplete and mixes full-15-fold and repeat-2027 references. It should not drive rankings without this M19R correction.

## 5. Public notebook assessment

The notebook hash matched. Independent source review confirms legitimate ideas: heterogeneous Cox/AFT/ranking/horizon models, kernels, bagging, multi-view omission, normal-score aggregation, martingale and conditional-KM targets.

Direct adoption is rejected because it also contains:

- inferred masked METALOC/RECSTATUS/PTMEDNAM clinical identities;
- public-score-solved weights and embedded score/order constraints;
- live trial-cohort correlation/score optimization;
- test-cohort rank/probit transformations before blending;
- unsupported missing-end imputations as ongoing/Day0/Day1;
- runtime package installation, blocked/external assets, and fail-open fallbacks.

Additional corrections: the executed Probit path uses 50 bag folds per member; its interval-hazard implementation lacks partial-exposure/IPCW handling; time origins are mixed; no-comparable-pair diagnostics return 0.5; optimizer success is often unchecked.

Most individual mechanisms have already had negative or inconclusive clean tests. A small native multi-family interaction/conditional-KM log-time closure benchmark remains valid but should not precede the newly identified normalization and pair-objective experiments.

## 6. Competitive gap

The 0.70 versus 0.82 public gap may reflect legitimate feature/architecture advantages, case mix, censoring, study shift, external information, ensemble interactions, sampling variation, or public-score adaptation. There is no evidence supporting one dominant explanation and no basis for assigning a theoretical performance ceiling.

A large clean gain is possible but not demonstrated. Another hyperparameter/seed/model sweep is unlikely to explain +0.12. The public notebook's 0.73 is not clean evidence because of its score-driven and transductive mechanisms.

The most defensible local opportunities are joint clinical representations, short-gap/within-group objectives, normalization repair, and optionally a carefully governed registry specialist. None has a fabricated leaderboard improvement estimate.

## 7. Ranked research directions

### 1. H1 — Pair-stratified concordance learning

**Priority: primary; post-hoc exploratory.** Fit linear exact-pair ranking with `0.50*global + 0.25*short-gap + 0.25*within-stage` softplus loss, L2=1, max_iter=400. Include global-only and separate short/within ablations on all 15 folds. No horizon/group/weight sweep.

Why first: it addresses a large measured weakness with a metric-aligned objective, uses existing native code/features, has matched controls, and can reveal whether residual fine-ordering signal exists before investing in more representations.

### 2. H2 — Anonymous joint baseline patterns

Encode receptor/metastatic/therapy/initial-baseline-stage tuples with fold-local minimum support 20 and separate missing patterns. Compare against independent slots using the same uniform ranker and a tree control. This targets the dominant data block with genuinely new structure.

### 3. H3 — Prevalence-aware toxicity masked sets

Use totals, shares, maximum share, entropy/effective breadth, detail coherence, and one fixed rank-2 SVD of masked-set counts. Compare against original B, raw-coded B, and no-SVD controls. This addresses sparse positive support rather than adding more slots.

### 4. H4 — Strict ECDF interpolation and reference sensitivity

Use one fixed strictly increasing piecewise-linear/exponential-tail transform and separately compare in-sample versus inner-cross-fitted references. Expected effect is small, but implementation is cheap and the current information loss is directly measured.

### 5. H5 — Registry-only QRS/PR specialist

Add QRS/PR baseline/latest/change only to component C for registry inference while preserving bit-identical K03 trial predictions. This requires separate STUDYTYPE routing and competition-compliance approval before any execution. Registry delta below +0.003 would not justify the architecture.

Full 20-field specifications, controls, resource estimates, risks, and falsification/stopping rules are in `reports/m19r_original_research_hypotheses.md`; structured machine-readable entries are in `reports/m19r_recommendation_registry.json`.

## 8. Detailed primary recommendation

Authorize only H1 initially, with the following locked protocol:

1. Preserve exact K03 and uniform component-C references.
2. Use accepted transfer features and fold-local preprocessing.
3. Fit composite `0.50 global + 0.25 short(d≤365) + 0.25 within-initial-stage` pairwise logistic ranking, with identical L2/budget.
4. Include separate short-only and within-only ablations to identify the mechanism.
5. Evaluate all 15 folds, official fold C, pair decomposition, 13 frozen and 7 schedule scenarios, and paired bootstrap.
6. Stop if targeted strata do not improve, overall loss exceeds 0.002, or standalone gain is <+0.001 without consistent pair-level benefit.
7. Do not vary the 365-day cutoff, groups, L2, model family, or ensemble weights.
8. Do not consider deployment unless clean delta is at least +0.003 with acceptable robustness; no automatic promotion.

H1 should precede H2/H3 because it tests whether the current features contain residual signal that a better estimand can exploit. H4 can be a low-cost separate follow-up but should not distract from the more consequential objective question. H5 should remain gated until the simpler shared-information questions are resolved.

## 9. Decisions to preserve, reconsider, replace, remove, and investigate

### Preserve

- competition/privacy/temporal/masked-code governance;
- frozen M3 splits, exact metric, fold-local preprocessing and artifact integrity;
- K03/K04.1a as current solutions;
- censoring-aware AFT/Cox/ranking components and simple matched controls;
- native-runtime registry and no-extra-dependency deployment;
- confirmation-access prohibition and immutable historical evidence;
- closure of clearly negative model/augmentation branches.

### Reconsider

- first-repeat terminal rejection of entire families;
- non-strict step-ECDF as a neutral normalization;
- independent sparse slots as the default masked-set representation;
- global promotion routes as prerequisites for studying a registry-only branch;
- broad stress counts as evidence of trial generalization;
- the M18 matrix as a reliable consolidated ranking.

### Replace

- large multi-family panels with a small number of mechanism-driven experiments using matched controls and pair decomposition;
- aggregate-only robustness language with explicit within/cross-group, event/censor, time-gap, and acquisition distinctions.

### Remove

- additional seed/bagging/weight/horizon/augmentation searches without new information;
- direct public-notebook mechanisms involving masked mappings, public-score weights, test-cohort fitted ranks, runtime installs, or fail-open exports;
- any interpretation of bootstrap frequencies as posterior superiority probabilities.

### Investigate further

- H1 pair-stratified objective;
- H2/H3 compact clinical representations;
- H4 normalization repair;
- clean multi-family conditional-KM interaction only after the above;
- H5 registry routing only with separate approval;
- M8B GPU performance only as an unexecuted direction requiring separate resources/governance.

## 10. Explicit answers to the Architect's ten questions

### Q1. If I had designed the project independently, what would I have done differently?

I would have started with exact Harrell/Cox/AFT controls, then immediately decomposed comparable pairs by time gap, event/censor status, and clinical within/cross-group membership before expanding model families. I would have used strictly monotone training-reference normalization from the first ensemble, prevalence-aware sparse-set representations, and fewer predeclared hypotheses evaluated on all repeats. I would not have used terminal first-repeat screening to close broad branches.

### Q2. What is the strongest assumption that may be incorrect?

That a single global model selected by registry-wide random-CV C and acquisition stresses is an adequate surrogate for the equal-weight trial+registry objective and for clinically meaningful within-group ranking. This assumption is unverified and partly contradicted by the large development-confirmation drop and heterogeneous pair-level performance.

### Q3. What is the largest potentially unused source of legitimate predictive information?

Anonymous joint baseline/disease-history patterns—receptor, metastatic, therapy, and initial/baseline-stage constellations—are the largest shared-information opportunity. Registry-only QRS/PR and acquisition data are additional potentially large but higher-transfer/governance-risk information, not shared features.

### Q4. Which previous negative result deserves the most serious reconsideration, and why?

M12B low-rank/masked representation, because the implementation was numeric-only rank-4 SVD rather than an actual masked categorical/category-set reconstruction. Its small robust signal does not test the intended hypothesis. M16.1 EB and M15 stacking are secondary reconsiderations, but their negative survival evidence is more direct.

### Q5. Is the current validation strategy aligned with the actual competition objective?

It is aligned with registry discrimination and strong on leakage control, but cannot measure the equal-weight trial+registry objective. It is only partially aligned with model selection because aggregate fold C hides case-mix, censoring, and within/short-gap behavior, and repeated development reuse has accumulated selection bias.

### Q6. What is the most promising CPU-compatible experiment not yet adequately tested?

H1: the locked global+short-gap+within-clinical-group exact-pair objective. It targets a measured large weakness, is distinct from prior weighting, requires no new feature/dependency, and has direct matched controls and falsification criteria.

### Q7. What would I recommend abandoning immediately?

Broad algorithm/representation sweeps and further seed, bagging, ensemble-weight, horizon, synthetic-augmentation, and residual-correction searches without a new information mechanism. Also abandon interpreting first-repeat route failures or bootstrap CIs as definitive family-level evidence.

### Q8. If only one additional research experiment were available, what would I choose and why?

H1, because it changes the scientific estimand rather than rebranding a previously negative model, addresses short-gap and within-stage weaknesses affecting substantial pair fractions, and can be executed cheaply with clear ablations and stopping rules.

### Q9. What evidence would change that recommendation?

If H1 fails its locked falsification criteria, I would not vary it; I would move to H2 joint baseline patterns as the best information-based alternative. A demonstrated implementation defect with larger impact than the pair objective, or strong independent evidence that joint patterns or registry-specific information materially improves performance, would also change the priority. H4 would move up only if normalization diagnostics showed a larger robust effect than the small pair fractions suggest.

### Q10. Which previous Architect/Executor conclusions do I disagree with?

- That many first-repeat negative routes constitute adequate rejection of an entire family.
- That current step-ECDF normalization is information-preserving out of sample; it is monotone but creates ties.
- That the M18 historical opportunity matrix can be interpreted as delta-vs-K03 without correction.
- That masked low-rank representation was adequately tested by numeric-only SVD.
- That no qualified registry specialist can be inferred solely from global promotion-route failure; a registry-only architecture needs its own scientific and compliance criterion.

I do not disagree with the decisions to retain K03, close clearly negative branches, prohibit confirmation reuse, or reject direct public-notebook adoption.

## 11. Limitations and unresolved questions

- Pass 1 was not completely blinded.
- M19R pair and subgroup findings are post-hoc and repeatedly reuse development outcomes.
- No trial outcomes/distributions or hidden pair compositions are available.
- ECDF effects are small; no large improvement should be inferred.
- Coverage/correlation findings show possible information loss, not guaranteed gains.
- The independent notebook's advertised score was not reproduced.
- Not every historical source file was read exhaustively; the evidence index identifies reviewed and unreviewed limitations.
- No new experiment has been authorized or performed, so H1–H5 remain hypotheses.

## 12. Final recommendation

Proceed only with Architect/Owner review of H1. Keep K03/K04.1a and all historical evidence unchanged. If H1 fails, close it rather than tuning; then consider H2. H4 is a low-cost engineering-scientific follow-up, H3 is conditional on transfer-sensitive evidence, and H5 remains separately gated. Do not advance automatically to a training milestone, notebook, submission, or full-data refit.

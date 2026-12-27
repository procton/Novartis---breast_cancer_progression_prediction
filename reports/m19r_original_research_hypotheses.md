# M19R — Original, operationally specific research hypotheses

## 1. Scope and evidentiary status

These are proposals for a later, separately authorized milestone. No candidate was fitted or selected in M19R. All five can be implemented with the current NumPy/pandas/SciPy/XGBoost CPU-native stack and no additional Kaggle dependencies. Hypotheses H1–H4 were informed by development outcomes/OOF diagnostics and are therefore **post-hoc exploratory research**, not independent validation. H5 arises primarily from metric/feature governance but also references historical development results and is likewise exploratory.

Priority order:

1. **H1 — pair-stratified concordance learning (primary).**
2. H2 — anonymous joint baseline/disease-history patterns.
3. H3 — prevalence-aware toxicity/masked-set representation.
4. H4 — strict monotone ECDF interpolation with separate reference cross-fitting.
5. H5 — clean registry-only QRS/PR specialist with unchanged trial fallback (requires additional routing approval).

H4 is the cheapest and most deterministic repair, but H1 has greater potential information value because it addresses a much larger measured weakness.

---

# H1 — Pair-stratified concordance learning for short-gap and within-clinical-group pairs

## 1. Scientific motivation

K03's aggregate C conceals weak discrimination on the pairs most likely to require fine clinical ordering. Existing OOF pair decomposition shows 0–180-day concordance 0.55920 versus >730-day 0.70730, and within-initial-stage-IV 0.59939 versus below-IV 0.66587. A single uniform global ranking objective can improve long-gap/case-mix ordering while leaving these pairs weak. A smooth objective that retains the official global term but adds explicit short-gap and within-group terms could learn residual structure without introducing subgroup-specific deployment rules.

## 2. Exact novelty

M6 introduced exact comparable-pair linear ranking. M8C.3 used weights `0.25+0.75*min(gap/H,1)`, emphasizing longer gaps. M15 stacked global/ECOG-conditional component weights. M18 optimized macro/worst clinical-environment performance. None directly optimized a composite of global, short-gap, and within-clinical-group pair losses with the M19R decomposition as secondary evaluation. No new feature search is required.

## 3. Supporting evidence

- 16.38% of pairs have observed gap ≤180 days; K03 concordance there is 0.55920.
- 45.94% have gap >730 days; concordance is 0.70730.
- Within-stage-IV pairs comprise 12.11% and have concordance 0.59939.
- Uniform pairwise ranking is already an effective K03 component and provides a matched implementation.

## 4. Contradicting evidence

- M8C.3 weighting produced neutral results, although its direction and estimand differ.
- M15 conditional stacking and M18 environment objectives did not yield robust gains.
- Short-gap weighting may sacrifice the long pairs that drive overall C.
- The hypothesis is post-hoc and may overfit repeatedly analyzed development outcomes.

## 5. Mathematical formulation

For exact comparable training pair `(i,j)`, let `m_ij = softplus(r_j-r_i)` and `d_ij=T_j-T_i`. Define fixed, training-independent strata:

- `S_short: d_ij <= 365` days;
- `S_within: initial_stage(i)=initial_stage(j)`, using documented stage IV versus non-IV/missing categories.

Fit a linear score `r_i=x_i^T beta` by minimizing:

`L(beta) = 0.50*mean_all(m_ij) + 0.25*mean_short(m_ij) + 0.25*mean_within(m_ij) + 0.5*lambda*||beta||²`.

Use `lambda=1.0` and max 400 L-BFGS iterations, identical to K03 component C. Strata are computed on each outer-training partition only; no validation pair enters fitting. A censored later patient's `d_ij` is explicitly treated as a lower bound, not a known latent event gap.

## 6. Inputs and temporal semantics

Primary representation is the existing 146-feature `F_SHARED_TRANSFER_V2` matrix with accepted fold-local preprocessing and no new raw features. Initial stage is used only to construct training-pair strata, never as a post-Day-99 variable or routing label. All predictors remain Day-99 eligible.

## 7. Censoring treatment

Use the exact existing `build_comparable_pairs`: observed event anchor, later observed event or later/equal censor. Event/event ties excluded; event/censor equal-time pairs included. No censored patient becomes an event and no censoring time is fabricated.

## 8. Architecture

One regularized linear pairwise ranker. Secondary evaluation may replace K03 component C with this ranker while keeping accepted A/B components and equal 1/3 weights. The standalone ranker is the primary scientific test; the ensemble is secondary.

## 9. Training algorithm

Reuse the existing analytic softplus gradient, with stratum-specific normalized sums. Fit fresh on every outer-training partition using the locked L2 and iteration budget. Fail on nonconvergence, nonfinite parameters, empty stratum, or changed validation outcomes. No hyperparameter or time-horizon sweep.

## 10. Validation design

Use all 15 frozen outer folds; no terminal repeat-2027 gate. Primary: standalone mean-of-repeat mean fold C. Secondary: paired delta versus uniform component C and K03 replacement, paired patient bootstrap B=2000 seed=3201, per-fold signs, event/censor, time-gap, and within/cross-stage concordance. Report the repeat means and accumulated-selection limitation.

## 11. Matched controls

1. Exact uniform component C with identical features/preprocessing/L2/budget.
2. `0.75*global + 0.25*short` ablation to isolate time weighting.
3. `0.75*global + 0.25*within` ablation to isolate clinical-group weighting.
4. K03 with unchanged component C as the ensemble reference.

These are mechanism ablations, not a parameter grid.

## 12. Leakage protections

Pair strata and preprocessing are outer-training-only. Validation outcomes are used only after locked predictions. No ensemble-weight learning, patient-ID features, confirmation access, new random confirmation splits, or public-score inputs.

## 13. Robustness and transferability

Run all 13 frozen and 7 schedule scenarios with clean-fitted states. Emphasize that stage/case-mix reweighting may reduce rather than improve trial transportability. Do not route predictions by stage; only the training objective changes. Assess whether within-group gains persist under longitudinal/prior-history absence.

## 14. Implementation complexity

Moderate-low: extend the existing pairwise objective to three fixed sums and add pair-decomposition reporting. No new package or model class is needed.

## 15. CPU runtime and memory

Estimated 1–3 minutes for 15 folds and controls on the existing CPU, below 1 GiB RSS, based on prior linear-ranking campaigns. Measure rather than claim.

## 16. Kaggle-native compatibility

Pure NumPy/pandas/SciPy plus the existing XGBoost A/B components; no additional Kaggle dependencies.

## 17. Key failure modes

- gains on short/within pairs but overall C declines;
- validation group composition differs from training;
- overfitting a post-hoc subgroup identified from development outcomes;
- later-censor gaps distort the intended short-gap mechanism;
- small sample/empty stratum in a fold.

## 18. Falsification criteria

The mechanism is falsified if the composite does not improve short-gap or within-stage concordance relative to uniform ranking, or if those gains are offset by overall clean C loss >0.002. It is not supported if full-15-fold standalone delta versus uniform C is <+0.001 and there is no consistent pair-stratum benefit.

## 19. Stopping criteria

Stop after the locked 15-fold panel and bootstrap. Do not vary 365 days, L2, group definitions, or ensemble weights. No deployment consideration unless clean delta is at least +0.003 with no worst-frozen or schedule delta below −0.002 and a consistent pair-level mechanism. Otherwise record negative/inconclusive evidence and close.

## 20. Potential impact

**Moderate.** It targets a large measured weakness with a metric-aligned intervention and could change fine ordering, but prior reweighting failures and post-hoc selection limit expected value. This is the best first experiment because it tests a new estimand rather than another model family.

---

# H2 — Anonymous joint baseline and disease-history patterns

## 1. Scientific motivation

Baseline clinical variables dominate predictive sensitivity, but component C encodes receptors, metastatic sites, and therapies mostly as independent slots. Joint anonymous patterns can represent disease/treatment constellations without inferring any masked identity. This may add information to the linear model that shallow trees already partially exploit.

## 2. Exact novelty

M5/M12C expanded individual features and selected interactions; M19 replaced model blocks. A compact joint categorical encoding of the entire receptor/metastatic/therapy pattern plus initial×baseline-stage history, with fold-local rare-pattern pooling and a matched independent-slot linear control, was not identified in prior campaigns.

## 3. Supporting evidence

- M10 baseline grouped permutation drop 0.114991, positive in all folds.
- Development data contain 15 receptor, 37 metastatic, and 9 therapy joint patterns.
- Component C is linear and particularly weak within initial-stage-IV pairs (0.56517).
- Baseline stage is nearly constant, so initial×baseline history may be more informative than another stage-gap transform.

## 4. Contradicting evidence

- A/B trees can already learn interactions.
- Many joint levels are rare and may increase variance.
- M12C broad interactions were negative, although not isolated in this compact form.
- Coding/missingness patterns may be study-specific.

## 5. Mathematical formulation

Construct fixed categorical tuples:

- `R = (RECSTATUS1,RECSTATUS2,RECSTATUS3)` with a separate missing-pattern indicator;
- `M = (METALOC1,...,METALOC6)`;
- `T = (THERAPY1,...,THERAPY4)`;
- `S = (STAGEINIT,STAGEBSL)`.

Within each outer-training partition, retain levels with at least 20 patients; pool other observed levels as `OTHER_SUPPORTED_PATTERN`. Preserve missing/unknown patterns separately. Fit the same uniform pairwise logistic ranker as K03 C with L2=1. Replace independent slot columns with these joint dummies while retaining the accepted longitudinal/prior features. The objective remains mean softplus over exact comparable pairs plus ridge.

## 6. Inputs and temporal semantics

Only baseline main-table fields plus the accepted transfer features. No masked labels are assigned clinical identities. Missing values are preserved as patterns, not median-imputed into fake joint categories. No post-Day-99 information.

## 7. Censoring treatment

Exact uniform Harrell pairs as in component C; no modification to outcomes or censoring.

## 8. Architecture

Primary: linear pairwise ranker with joint-pattern baseline encoding. Secondary: one shallow XGBoost Cox compact control to determine whether the representation adds anything beyond tree interactions. No deep embedding.

## 9. Training algorithm

Fit rare-level mapping and preprocessing on each outer-training partition only, then fit the locked ranking model. The tree control uses accepted component-B parameters. No rare-threshold or model sweep.

## 10. Validation design

All 15 frozen folds, paired against exact current component C and K03. Primary standalone C; secondary K03 replacement and within/cross-stage pair decomposition. Include bootstrap and all standard robustness scenarios.

## 11. Matched controls

1. Independent-slot uniform component C.
2. Joint-pattern model without the S history tuple (ablation).
3. Current component B tree model versus the same tree with joint patterns.
4. K03 unchanged.

## 12. Leakage protections

Rare-level pooling is training-only. Missing-pattern construction is patient-local and outcome-independent. No category identities, support estimates from validation/test, or outcome-selected patterns.

## 13. Robustness and transferability

Evaluate unseen/pooled patterns, missing receptor/stage patterns, longitudinal dropout, and unsupported-category handling. Joint coding could be more fragile across studies; if gains depend on rare registry patterns, do not promote.

## 14. Implementation complexity

Moderate: four deterministic tuple encoders and fold-local category mapping, reusing existing ranking/preprocessing.

## 15. CPU runtime and memory

Estimated 1–3 minutes for the locked 15-fold panel; below 1 GiB RSS. Number of encoded levels is bounded by training counts and could be smaller than the current transfer matrix after pooling.

## 16. Kaggle-native compatibility

NumPy/pandas/SciPy and existing XGBoost control only; no additional dependency.

## 17. Key failure modes

- rare-pattern overfitting;
- pooling discards the most informative pattern;
- no gain beyond trees;
- joint missingness acts as an acquisition proxy;
- unstable levels across folds/runtime.

## 18. Falsification criteria

Falsified if joint patterns do not exceed independent slots by at least +0.001 on full 15-fold standalone C or improve within-stage ordering without overall loss, and if the tree control shows no material benefit. A gain driven only by one rare level is not robust support.

## 19. Stopping criteria

Stop after one locked threshold/panel. Do not sweep thresholds, tuple combinations, or model families. Deployment consideration requires +0.003 clean, acceptable robustness, and evidence that gains are not concentrated in unsupported/rare patterns.

## 20. Potential impact

**Moderate to high information potential, moderate overfitting risk.** It targets the dominant data block with genuinely new structure, but rare categories and prior negative broad interactions limit confidence.

---

# H3 — Prevalence-aware toxicity and masked-set representation

## 1. Scientific motivation

Grade >=3 toxicity burden is documented, but independent sparse SOC/HLG slots conflate physiology, coding breadth, pruning, and unstable positive support. A set-level representation can separate total burden, composition, breadth, and documentation coherence without assigning category identities.

## 2. Exact novelty

M12C tested compact and independent coded slots; M19 replaced A/B with those features. M12B's SVD used numeric covariates, not a masked category reconstruction. A fixed representation using normalized category shares, entropy/effective breadth, prevalence pooling, and one low-rank masked-set reconstruction with matched raw-slot controls has not been evaluated.

## 3. Supporting evidence

- M12C coded toxicity: full-15-fold ΔK03 +0.000470; M19 B_TOX standalone +0.002275.
- Development: 317/974 CTC-positive and 149/974 SAE-positive patients.
- M19R: 35 coded toxicity slot columns have only 1–4 positive development patients.
- Positive totals can lack complete detail, requiring explicit coherence variables.

## 4. Contradicting evidence

- Full-15-fold clean gain is small with CI crossing zero.
- Toxicity may be mostly surveillance/coding intensity and fail trial transfer.
- Broad history/medication category blocks were negative.
- Low-rank SVD may capture only prevalence/acquisition rather than physiology.

## 5. Mathematical formulation

For each family `g∈{CTC,SAE}` and patient with slot counts `x_1,...,x_K`, construct:

- total `N=sum(x)`, `log1p(N)`, any-positive, number of positive slots;
- detail-total coherence: positive total with blank/all-zero detail, detail present with zero total;
- shares `p_k=x_k/max(N,1)` only when N>0;
- maximum share, entropy `-sum(p_k log p_k)` and effective breadth `exp(entropy)`, with a separate no-detail state;
- one fixed rank-2 truncated SVD of `log1p(x)` fitted on the outer-training category matrix with deterministic component signs; scores are unsupervised masked-set coordinates, not named categories.

Primary model is accepted component-B XGBoost Cox with identical parameters and the new representation replacing raw slots. The objective is native right-censored Cox likelihood. Component C and A remain unchanged for the secondary ensemble.

## 6. Inputs and temporal semantics

CTCCOUNT/CTCSOC/CTCHLG and SAECOUNT/SAESOC/SAEHLG observation-window fields only. No exact onset, grade, parent-child hierarchy, or masked identity is inferred. Prior documentation/pruning states are retained explicitly.

## 7. Censoring treatment

Native XGBoost `survival:cox` with positive event/negative censor labels, exactly as accepted B. No pseudo-outcomes.

## 8. Architecture

One component-B replacement with set-level toxicity features, followed by the fixed equal-weight K03 ensemble as secondary evaluation. No deep autoencoder or learned embedding network.

## 9. Training algorithm

Fit support summaries and rank-2 SVD on outer-training rows only, transform validation with frozen basis, then fit the accepted B model. Use deterministic sign conventions and fail on nonfinite/degenerate bases. No rank, regularization, or feature sweep.

## 10. Validation design

All 15 folds; compare standalone B and K03 replacement against original B, M12C raw-coded B, and K03. Include paired bootstrap, 13 frozen + 7 schedule + toxicity-detail-absence scenarios, and acquisition-ablation sensitivity. Report within/cross-group pair results to detect case-mix-only gains.

## 11. Matched controls

1. Original B without toxicity.
2. M12C B with independent raw coded slots.
3. Simple totals/breadth-only model without SVD (isolates low-rank increment).
4. K03 unchanged.

## 12. Leakage protections

All SVD/support/preprocessing is training-only. No category identities or outcome-selected slots. SVD is covariate-only and no validation/test covariance enters the basis.

## 13. Robustness and transferability

Explicitly distinguish clinical burden from documentation/monitoring. Test complete toxicity absence and detail pruning. If gains vanish under documentation stress or are driven by presence alone, do not interpret as transferable physiology.

## 14. Implementation complexity

Moderate: deterministic set summaries plus small SVD and matched B pipeline. No new dependency.

## 15. CPU runtime and memory

Estimated 2–5 minutes for the full matched panel, below 1 GiB RSS; SVD on at most 95 columns and <800 training rows per fold is small.

## 16. Kaggle-native compatibility

NumPy/pandas/SciPy/XGBoost only; no additional Kaggle dependencies.

## 17. Key failure modes

- sparse prevalence dominates latent coordinates;
- SVD adds only acquisition information;
- raw coded slots outperform pooled representation;
- toxicity absence causes large degradation;
- small overall effect is indistinguishable from adaptive noise.

## 18. Falsification criteria

Falsified if the set representation does not outperform both original B and raw-coded B by at least +0.001 standalone, or if SVD adds no gain over totals/breadth and the K03 delta remains <+0.001. Negative toxicity-absence delta beyond −0.005 is a transfer failure.

## 19. Stopping criteria

Stop after the fixed rank-2 panel. Do not increase rank, add MH/CM categories, tune XGBoost, or search subsets. Deployment consideration requires +0.003 clean and acceptable toxicity/documentation stress.

## 20. Potential impact

**Moderate.** It addresses a concrete sparse-representation defect with prior weak positive evidence, but transfer confounding and small effects make a large gain unlikely.

---

# H4 — Strict monotone ECDF interpolation and reference cross-fitting

## 1. Scientific motivation

K03's step ECDF merges distinct validation scores before equal-weight aggregation, and its references are in-sample model predictions. Strict interpolation can preserve all raw query ordering, while cross-fitted references can reduce reference optimism. These are separate normalization questions requiring separate controls.

## 2. Exact novelty

M7/K03 fixed midrank ECDF. M9.1 documented stepwise query tie-excess for TabICL but did not repair K03 normalization. M9.1/M15 built cross-fitted references for other purposes. No matched K03 evaluation of strictly monotone interpolation and separate A/B/C reference cross-fitting was found.

## 3. Supporting evidence

- Normalized validation tie-excess means 0.183/0.185/0.200 for A/B/C.
- Step ECDF creates 375/425/471 newly tied comparable pairs; C has zero raw validation ties.
- In-sample reference C exceeds validation by 0.051/0.048/0.062.
- Only 4/2/7 validation scores are out of reference range, so catastrophic tail mismatch is not evident.

## 4. Contradicting evidence

- Newly tied pairs are only ~0.20–0.26% of all pairs; expected effect is small.
- Any monotone transform can change ensemble spacing and worsen order even when standalone ranks are unchanged.
- Cross-fitting reduces reference sample size and may increase variability.
- Existing equal-weight K03 already outperforms its components.

## 5. Mathematical formulation

Given sorted unique reference knots `x_0<...<x_{K-1}` and their midrank values `y_0<...<y_{K-1}`, use piecewise-linear interpolation between knots. Let `s` be the median positive adjacent-knot spacing. For tails use:

- `F(x)=y_0*exp((x-x_0)/s)` for `x<x_0`;
- `F(x)=y_{K-1}+(1-y_{K-1})*(1-exp(-(x-x_{K-1})/s))` for `x>x_{K-1}`.

This is continuous, finite, strictly increasing, and bounded to (0,1) for nondegenerate references. At knots it reduces to midrank ECDF. No scale is tuned. Constant references fail explicitly. The final ensemble remains equal 1/3 weights.

Reference sensitivity independently replaces in-sample scores with strict inner-cross-fitted scores, using frozen inner folds and no outer-validation outcome.

## 6. Inputs and temporal semantics

Existing raw component predictions and training outcomes only for reference cross-fitting. No features or survival targets change; no test/validation predictions fit a reference.

## 7. Censoring treatment

No change to component objectives or outcomes. Cross-fitted A/B/C models use their accepted censoring-aware fits.

## 8. Architecture

Stage 1 changes only the normalization function. Stage 2 changes only the reference-prediction provenance. The three model families/features/weights remain locked.

## 9. Training algorithm

First, in an authorized OOF-only diagnostic, apply the locked transform to existing verified raw OOF arrays without any fitting/weight search. If not harmful, verify with deterministic fold-local refits. For reference cross-fitting, fit each component only on inner-training partitions, predict held-out inner-training patients, concatenate exactly one score per outer-training patient, then freeze the reference and transform outer-validation raw scores.

## 10. Validation design

Primary comparison is current step-ECDF/in-sample reference versus strict interpolation/in-sample reference on all 15 folds. Cross-fit is a separate paired sensitivity, not a third weight candidate. Report tie counts, newly created ties (expected zero for distinct raw scores), C deltas, rank changes, tail stability, and robustness scenarios.

## 11. Matched controls

1. Current step ECDF/in-sample reference.
2. Strict interpolation/in-sample reference.
3. Current step ECDF/cross-fitted reference (isolates reference provenance).
4. Strict interpolation/cross-fitted reference (joint sensitivity only after the two main contrasts).

## 12. Leakage protections

No validation/test scores fit normalization. Inner references exclude the patient being predicted and all outer-validation/confirmation patients. No ensemble-weight optimization or transform selection beyond this predeclared panel.

## 13. Robustness and transferability

Strict interpolation can exaggerate raw-score spacing near sparse knots and tails. Inspect fold stability, extreme scores, and native-runtime differences. This is not probability calibration and should not be interpreted as such.

## 14. Implementation complexity

Low for interpolation; moderate for strict cross-fitting because accepted inner component refits and integrity checks are required.

## 15. CPU runtime and memory

OOF interpolation diagnostic: seconds and <0.5 GiB. Deterministic refits: about a minute. Full cross-fit sensitivity: a few minutes and <1 GiB based on prior M15/M19 inner fits.

## 16. Kaggle-native compatibility

Pure NumPy/pandas/SciPy plus existing XGBoost; no additional dependency.

## 17. Key failure modes

- ensemble C declines despite fewer ties;
- tail extrapolation introduces extreme spacing;
- cross-fit references increase variance;
- evaluating four rows becomes an implicit normalization search;
- numerical rank changes are mistaken for better clinical information.

## 18. Falsification criteria

The strict-interpolation hypothesis is falsified if it produces no tie reduction or reduces clean C by >0.001 without a robust offset. Cross-fitting is not supported if it adds variance or lowers C without reducing reference-distribution mismatch. No large effect should be claimed from pair-tie counts alone.

## 19. Stopping criteria

Stop after the four locked normalization conditions; no alternative transforms, tail scales, weights, or knot grids. Consider production only if a predeclared clean improvement is consistent across folds and robustness, with exact local/notebook parity. Otherwise retain current K03.

## 20. Potential impact

**Low expected magnitude but high certainty and very low cost.** It is a principled repair and diagnostic, not a plausible explanation for the full public-score gap.

---

# H5 — Registry-only QRS/PR specialist with exact unchanged trial fallback

## 1. Scientific motivation

The official score averages registry and trial C equally. Shared-feature governance deliberately excludes QRSINTERV/PRINTERV because they are trial-absent. A registry-only branch could use those legitimate registry measurements while leaving the trial model and predictions exactly unchanged. This is different from adding STUDYTYPE as a predictor or degrading the shared model for registry-only gain.

## 2. Exact novelty

M3/M5 defined registry-only candidates but no dedicated clean QRS/PR registry-specialist campaign was found. M15 evaluated prospective routing only after no globally qualified specialist, with a synthetic routing fixture. The public notebook uses study-specific branches but is not clean evidence. This proposal isolates QRS/PR clinical values without acquisition features or public-score weights.

## 3. Supporting evidence

- Registry ECG contains QRS/PR baseline/latest/change information; trial absence is structural rather than a missing clinical measurement.
- Official registry contribution can improve independently of trial if trial predictions are identical.
- Existing F_REGISTRY specifications and routing isolation utilities provide a starting point.

## 4. Contradicting evidence

- QRS/PR predictive value is unestablished and may be weak/noisy.
- Registry CV cannot validate routing compliance or trial performance.
- STUDYTYPE routing requires separate scientific and competition-compliance approval.
- A registry gain contributes only half as much to the official score even under unchanged trial performance.

## 5. Mathematical formulation

Let `K(x)` be unchanged K03 predictions. For registry patients, use `R(x)=(A(x)+B(x)+C_QRS(x))/3`, where A/B are accepted components and C_QRS is accepted component C augmented only with QRS/PR baseline/latest/change. For trial patients, output `K(x)` exactly. The local development comparison is `C_registry(R)` versus `C_registry(K)`. No official combined score is computed locally.

If trial predictions and performance are truly unchanged, an official-score change would mathematically be `0.5*(C_registry(R)-C_registry(K))`; this is a deduction, not a measured trial result.

## 6. Inputs and temporal semantics

Add QRSINTERV and PRINTERV using the accepted baseline ≤0, latest ≤99, and valid distinct-day change rules. No acquisition counts, batch statistics, STUDYTYPE predictor, or synthetic-placeholder support inference.

## 7. Censoring treatment

Component C uses exact comparable pairs with right censoring; A/B retain their accepted AFT/Cox objectives. No outcome modification.

## 8. Architecture

A metadata-routed two-branch inference wrapper: common K03 for trial, specialist K03 with modified C only for registry. All training data remain registry; the common branch is trained identically to K03. Routing is not learned and is not a model feature.

## 9. Training algorithm

Fit only component C_QRS with the accepted uniform pairwise objective, L2=1, max_iter=400, fold-local preprocessing. Refit A/B only for fold parity verification, not new tuning. No acquisition-aware variant in the first experiment.

## 10. Validation design

All 15 registry development folds; primary registry C delta versus exact K03. Include paired bootstrap, ECG-missingness stress, all standard scenarios, and a synthetic mixed-study routing fixture proving bit-identical trial predictions and row-order/batch invariance. No trial C or combined-score estimate.

## 11. Matched controls

1. K03 common model on both branches.
2. Specialist with QRS-only and PR-only ablations to identify whether one measurement drives the result.
3. Component-C-only specialist versus all-component unchanged reference.
4. Registry specialist without any acquisition indicators, which is the only permitted first form.

## 12. Leakage protections

Before execution, a separate written routing/compliance assessment must approve STUDYTYPE use as inference metadata. No test-cohort fitting, manual trial labels, masked mapping, post-Day-99 values, or acquisition features. Trial fixture predictions must be exactly identical to K03.

## 13. Robustness and transferability

QRS/PR can be missing in registry too; use accepted missingness handling and measure registry ECG-absence fallback. Trial patients never depend on these columns. A registry gain is potentially more relevant than prior global candidates because it does not sacrifice shared trial behavior, but this remains unverified.

## 14. Implementation complexity

Moderate: extend component C features and add a small routing wrapper with strict parity fixtures. No new model package.

## 15. CPU runtime and memory

Estimated 1–3 minutes for the 15-fold component-C panel and controls; below 1 GiB RSS. Deployment remains similar to K03 plus six raw features.

## 16. Kaggle-native compatibility

NumPy/pandas/SciPy/XGBoost only; no additional Kaggle dependency. Routing uses existing STUDYTYPE metadata.

## 17. Key failure modes

- no QRS/PR predictive signal;
- registry gain too small to justify architectural complexity;
- missing ECG drives registry instability;
- accidental trial-feature dependency or branch mismatch;
- governance determines routing is not acceptable despite technical feasibility.

## 18. Falsification criteria

Falsified if full-15-fold registry delta is <+0.003 (maximum implied combined contribution +0.0015 under unchanged trial performance), if trial predictions differ by any nonzero amount, or if registry ECG-absence stress falls below K03 by >0.002. Any unresolved compliance issue blocks the experiment regardless of metrics.

## 19. Stopping criteria

Stop after the locked QRS/PR panel. Do not add acquisition variables, registry-specific weight fitting, trial-specific models, or further specialist features. Deployment requires separate Architect/Owner approval after reviewing both metric and routing evidence.

## 20. Potential impact

**Moderate but capped and governance-sensitive.** It could exploit deliberately unused registry information without harming the trial branch, but the official effect is halved and QRS/PR signal is unproven.

---

## 2. Cross-hypothesis experimental discipline

- Do not combine H1–H5 initially; each needs an attributable matched control.
- Use all 15 folds for these post-hoc hypotheses rather than terminal first-repeat elimination.
- Preserve the primary official fold-level C; pair-stratum results are secondary mechanisms, not new leaderboard surrogates.
- Report negative and inconclusive outcomes. Do not relax routes after seeing results.
- Do not reopen consumed confirmation or create a claim of independent confirmation from new development splits.
- No Kaggle notebook, production inference modification, full-data refit, or submission without a separate locked campaign.

## 3. Higher-complexity alternatives not prioritized

A clean native multi-family/conditional-KM log-time closure benchmark remains scientifically valid and is documented in the independent notebook review. M8B GPU candidate performance also remains unexecuted rather than negative. Neither should precede H1–H4 because their mechanisms are less directly tied to the newly quantified weaknesses. Any future GPU or external-asset experiment requires separate dependency, licensing, resource, and runtime approval.

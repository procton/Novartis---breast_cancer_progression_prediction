# M19R — Independent static review of the public notebook

## 1. Scope and identity

Reviewed source: `other/day-99-a-second-opinion-beyond-0-73.ipynb`  
Observed SHA-256: `6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076` (exact expected match)  
Size: 171,873 bytes; 42 cells (25 code, 17 Markdown); 3,035 code-source lines.

I inspected the original JSON cells before using the earlier M16.2/M18D conclusions. Cell references below are zero-based JSON cell indices; `33.207` means cell 33, source line 207. The notebook was not executed, imported, modified, or copied. No dependencies or checkpoints were installed/acquired, and no confirmation or hidden-test outcomes were accessed. Saved outputs are six-placeholder aggregate logs, not hidden-population evidence.

**Verdict:** direct adoption is not scientifically or contractually defensible. The notebook combines legitimate survival-learning ideas with public-score-derived weights, live hidden-cohort adaptation, unsupported masked-code mappings, test-cohort transformations, blocked/external assets, and fail-open fallbacks. A narrow clean closure benchmark of a few remaining interactions is defensible, but broad reproduction is not.

## 2. Actual architecture

The notebook fits all 1,146 labeled registry patients. Cell 3 loads train/test plus eight tables and constructs `T, E`; there is no frozen 974/172 development protocol or independent evaluation of the deployed formula. Internal folds support bagging rather than honest final-architecture validation. `USUBJID` is used for joins/export, and `STUDYTYPE` routes inference rather than entering as an ordinary model column.

Major model groups are:

- cell 10: ridge Cox, XGBoost Cox/AFT, ExtraTrees on Nelson–Aalen martingale residuals;
- cells 12/15/16: boosted clinical ensembles, polynomial/RBF/Laplacian/additive kernels, CatBoost AFT, TabPFN pseudo-target models;
- cell 21: `ProbitEnsemble` with poly/spline/sparse/Cox/CatBoost rankers and fold bags;
- cell 26: horizon classifiers, SurvivalPFN, `IntervalHazard`, `BaggedHazard`;
- cells 28/30/32/33/35: nested rank ensembles, modality omissions, offline weights, live trial re-solving, registry adjustment, and export.

Feature builders produce hundreds of columns (saved placeholder log: 506 initial, 363 usable; `DOM` 94, `V1` 348, `WIDE` 387). These are schema counts, not evidence of useful independent information.

### Correction to the previous static runtime summary

The actual executed `PublicBlend` path uses **50 Probit bag folds per member**, not 25:

- `28.97`: `PublicBlend.fit(..., repeats=10)`;
- `28.114`: `ProbitEnsemble(repeats).fit(...)`;
- `37.3`: `PublicBlend().fit(...)` inherits that default;
- `21.287`: `make_folds(T, E, 5, self.repeats, 2026)`.

Thus the actual path is 5 folds × 10 repeats = 50 bags plus a full fit per ranker. `BaggedHazard` separately has 25 fold bags. The class-level five-repeat default is overridden and should not be used to describe the deployed runtime.

## 3. Feature engineering and temporal eligibility

### Contract-dependent Day-99 enforcement

The main feature path does not consistently filter to Day 99: `trajectory()` (`7.45–59`) uses supplied rows and `build_features()` (`7.183–195`) has no upper-day filter. The secondary `_inputs()` path does filter non-prior tables (`23.44–45`). The prior raw-schema audit found no supplied feature days above 99, so this is a robustness/contract-enforcement weakness rather than evidence of actual post-Day-99 leakage in the supplied files.

Temporal definitions vary materially:

- `trajectory()`: baseline up to Day 14, late observation from Day 56, all-record slope;
- `by_day()`: history clipped before Day −365, baseline through Day 14, recent after Day 14;
- `domain_pair_table()`: baseline last observation ≤Day 7 with first-observation fallback;
- `landmark_table()`: fixed `[-45,14]` and `[56,99]` windows and selected prior-treatment restrictions.

These fixed choices can be studied, but they are not one coherent landmark measurement policy. Same-day row-order invariance is not uniformly established because parts of `trajectory()` sort only by patient/day before first/last operations.

### Unsupported temporal imputation

The notebook goes beyond preserving missingness:

- `7.122`: missing medication end is treated as ongoing;
- `7.157`: missing end is imputed to Day 0 for accumulated endocrine duration;
- `7.163–166`: missing end is imputed to Day 1 for adjuvant gap/relapse features;
- `7.155`: a recency-derived resistance proxy can convert missingness into a negative value.

These operations create durations, relapse/resistance indicators, and treatment-line constructs from unverified assumptions. They must not be carried into a clean benchmark.

### Prohibited masked clinical mappings

The code assigns undocumented identities to masked variables and uses them in predictors:

- METALOC4 as liver (`14.46–49`, `20.42–49`);
- METALOC2 as bone (`7.179`, `14.85`, `20.72–75`);
- METALOC1/3/4/5 as visceral sites (`14.82–84`, `20.67–70`);
- RECSTATUS2/3 as PR/ER (`14.48`, `14.87–93`, `20.48–51`, `20.77–81`);
- PTMEDNAM classes 1–4 as endocrine-like and 5–6 as chemotherapy-like (`7.144–173`).

These are operational features, not comments. They are rejected regardless of any empirical benefit.

### Legitimate feature ideas mixed with acquisition information

Potentially legitimate fixed mechanisms include observed-history recency decay, pulse pressure, shock index, body-surface area, mean arterial pressure, QT/RR-derived summaries, fixed-window ECOG/QoL changes, and anonymous treatment-slot/response summaries. They are mixed with visit/day counts, schedule spans, post-Day-14 counts, generic missingness flags, sparse recording blocks, and structurally fragile ECG variables. A clean experiment must separate clinical values from monitoring/documentation intensity rather than reuse the full matrices.

## 4. Preprocessing and cohort dependence

Individual `Scaler`, `Prep`, `ProbitScale`, and `Filled` classes implement recognizable median fill, clipping, missing flags, scaling, or training-reference rank-Gaussian transforms. They are fit on all 1,146 patients without outer-fold evaluation of the final ensemble.

More importantly:

- `domain_pair_table()` computes cohort percentile ranks for CTC/SAE/MH counts (`25.211–214`);
- many ensemble layers call `rank01()`, `probit()`, or `scores_of()` on the current study-specific inference batch before blending.

A final within-study rerank would leave that study's C-index unchanged. Here, ranks are computed **before weighted aggregation**, so batch size and composition can alter the final order. This is transductive/cohort-dependent normalization, not a fixed training-reference transformation. It is incompatible with the project's inference protocol and prevents attributing performance solely to patient-level survival models.

## 5. Targets and censoring

### Correct or defensible elements

- `PairEngine` (cell 5) uses the correct basic Harrell orientation and event/censor tie conventions, with prediction ties receiving half credit. Its no-comparable-pair return of 0.5 (`5.20–22`) is a diagnostic weakness; the project correctly fails explicitly instead.
- XGBoost Cox uses negative times for censoring.
- XGBoost AFT uses `t=T-99`, event lower=upper=`t`, censored lower=`t`, upper=∞, and negative predicted time as risk.
- Horizon classifiers exclude patients censored before the horizon rather than labeling them non-events.
- Martingale residuals and KM pseudo-targets are recognizable prognostic surrogates, provided they are constructed training-only and not interpreted as calibrated outcomes.
- CatBoost AFT's censored upper-bound convention is coherent with its API.

### Mixed time origins

Only some models use `T-99`: XGBoost AFT (`10.134`), SurvivalPFN (`26.205`), and interval hazard (`26.227`). CatBoost AFT (`15.136`), `ScaledTimes` (`21.222`), horizon classifiers, `tgt_rmst()`, and `tgt_logt()` use raw `T`. This is not leakage, and Cox risk sets are shift-invariant, but AFT/horizon targets are not one uniform residual-time model.

### Interval-hazard limitations

`IntervalHazard.learn()` (`26.226–234`) constructs person-period rows with `np.nonzero(t[:,None] > edges[:-1])` and labels the final row by whether an event occurs in the interval. It does not use fractional exposure or IPCW for within-interval censoring. This can approximate interval-end censoring, but that assumption is unstated and weaker than M13's exact-exposure Poisson/PWE and explicit IPCW implementations. Its early-weighted survival sum is a heuristic risk score, not exact RMST integration.

### Conditional-KM log-time target

`tgt_logt()` imputes censored log-times using conditional KM and a tail value `log(ut[-1]*1.5)` (`16.53`). The target family is a legitimate hypothesis, but this arbitrary tail rule can materially change censored targets and needs a predeclared sensitivity/control. Previous KM-RMST and martingale experiments do not test this exact target.

## 6. Study-specific behavior and public-score dependence

Study metadata selects different component shares, `ClinicalTrio.mix` maps, trial/registry prediction branches, ranking lists, weights, live solving, and registry adjustment. Routing itself is not the central violation; the problem is that trial-specific choices cannot be validated locally and several were derived from public scores.

Direct evidence includes:

- cell 32, line 1: “Weights solved offline from our own public scores,” including large positive and negative coefficients;
- `L26_SCORES` (`33.42–58`): 15 historical public-score observations;
- `L26_ORDER` (`33.59–65`): five board-order constraints;
- `L26_SENT` (`33.66–75`): two sent weight vectors;
- seven additional score constraints at 0.72 (`33.114–116`);
- `l26_levels()` (`33.97–161`): 4,000 Gibbs iterations plus burn-in;
- `l26_weights()` (`33.164–188`): SLSQP inferred-score optimization;
- `l26_apply()` (`33.191–229`): activates at ≥100 trial rows, uses the trial-cohort correlation matrix and shrinkage, and accepts mixes based on inferred gain/correlation;
- `REGISTRY_PULL=0.08` and probe-driven `V1LP` additions.

The saved placeholder had too few trial rows for live solving, but the real path would activate on a sufficiently large cohort. Optimizer `.success` is generally unchecked, and the fallback route further obscures which model produced a valid file. These procedures prevent any clean attribution of the advertised 0.73 to the underlying predictive mechanisms.

## 7. Reproducibility and native CPU compatibility

Metadata records Python 3.13.18, CPU-only, internet disabled, and 2,605.48 seconds (~43.4 minutes) for a six-placeholder run. That does not establish runtime/memory for ~920 hidden patients or the live trial solver.

The notebook is not compatible with the native-runtime policy as written:

- runtime offline `pip install --no-index --no-deps` (`1.16–27`);
- CatBoost, PyTorch, TabPFN, SurvivalPFN, external wheels/checkpoints;
- TabPFN v2 remains blocked by project licensing governance;
- TabPFN checkpoint discovery lacks the required locked checksum verification;
- SurvivalPFN mutates `sys.path` for external source import;
- package versions are not comprehensively pinned;
- broad exception handlers can export backup or reduced models;
- warnings are globally suppressed and optimizer convergence is often ignored.

The export functions do check IDs, finiteness, nonconstant scores, exact header, and atomic UTF-8 output. Those are good contracts, but a valid CSV does not prove the intended model executed. The backup Cox/fixed-weight behavior is fail-open relative to the project's fail-closed standard.

## 8. Which mechanisms were actually tested previously?

| Mechanism | Clean prior evidence | Remaining distinction |
|---|---|---|
| Kernel Cox/ranking | M16.2 tested central `L+0.3L²`, rank-Gaussian preprocessing, matched linear controls; all below K03 | Poly3/RBF/Laplacian/additive and spline/sparse variants are secondary, not a wholly untested central hypothesis |
| Degree-balanced/opponent ranking | M16.2 directly tested; balanced rank below uniform, opponent Cox improved over its linear control but below K03 | Alternative exponents would be another search, not justified by current evidence |
| Seed/fold bagging | M9.2: A16−A0 −0.000434, C16−C0 +0.001040, R16−R0 −0.000548; no route | Exact 50-fold+full Probit blend and interaction with a broader normal-score ensemble |
| Interval/discrete hazards | M13 IPCW multi-horizon and exact-exposure PWE/Poisson plus pseudo-RMST all below K03; M8A discrete NN also below | Exact early-weighted classifier and its fixed combination with continuous-time models |
| Five-view omission | M16.2 exact same views/weights on K03: 0.656022 vs 0.656512, Δ−0.000490 | Applying omission to a broader ensemble; not a first test of the mechanism |
| Fixed/learned rank ensembles | K03 successful; M9 additions small; M15 conditional stacking only +0.000574 and 2/5 nonnegative folds | Exact heterogeneous multi-family/multi-view fixed ensemble, without score-derived weights |
| Martingale trees | M16.2 standalone 0.646226, below K03; ensemble also below | ExtraTrees variant/broader blends, but target family is not new |
| CatBoost survival | M9.3 best standalone 0.643688; best ensemble ΔK03 +0.001956, CI included zero | Multi-scale/multi-seed variant; additional dependency not needed for first closure test |
| Conditional-KM log-time | Related KM-RMST and martingale targets were negative/inconclusive | Exact log-time imputation and tail sensitivity remain untested |
| SurvivalPFN/TabPFN | SurvivalPFN compact 0.607937 in M8A; TabPFN v2 blocked | No justified SurvivalPFN rerun; TabPFN is an approval issue, not a clean candidate |

The genuinely untested part is therefore chiefly the **specific interaction** of heterogeneous models, views, and bagging—not the individual algorithms. The M18 integrated audit's four remaining interaction hypotheses are correctly identified: multi-family/multi-view fixed rank averaging, interval-hazard/continuous-model interaction, omission beyond K03, and conditional-KM log-time regression.

## 9. Is a clean benchmark worthwhile?

**Broad reproduction: no.** It would revisit many negative branches, mix mechanisms with prohibited mappings, require non-native dependencies, obscure attribution, and still provide no trial-outcome validation.

**Narrow closure experiment: conditionally yes.** The useful question is whether a fixed clean heterogeneous multi-family ensemble improves over K03 and a matched tree+linear/kernel control on frozen development folds. A minimal authorized future panel could include:

1. exact K03 reference;
2. accepted AFT+Cox+linear rank plus one locked kernel-rank model;
3. each new standalone hazard/log-target component;
4. panel 2 plus one fixed interval-hazard component;
5. panel 2 plus one fixed conditional-KM log-target component;
6. optionally one predeclared multi-family view-omission average.

Required controls: frozen 974 development patients; no inferred masked mappings; fold-local preprocessing/targets; training-reference normalization only; no public scores/order constraints/sent vectors/probe constants; no live solver; fixed weights; no kernel/horizon/seed/feature/weight sweep; native NumPy/pandas/SciPy/XGBoost first; fail-closed convergence/schema checks; matched standalone and ablation controls.

This should be lower priority than repairing the directly quantified ECDF tie information loss in the current architecture. Even a positive result would be exploratory registry evidence and would not validate the advertised public score, trial-specific weights, or official combined performance.

## 10. Evidence and limitations

Primary source reviewed in full: `other/day-99-a-second-opinion-beyond-0-73.ipynb`.

Historical comparisons reviewed: `reports/M18D_public_notebook_static_methodology_audit.md`, `reports/m18_public_notebook_integrated_audit.json`, `reports/m18_public_notebook_benchmark_proposal.json`, `reports/M16_2_kernel_multiview_survival.md`, `reports/M13_multihorizon_survival_learning.md`, `reports/M15_cross_fitted_concordance_stacking.md`, `reports/M9_2_variance_reduced_survival_ensemble.md`, `reports/M9_3_complementary_survival_models.md`, and `reports/M8A_foundation_model_research.md`.

No third-party code was run and no advertised score was independently reproduced. The six saved placeholder outputs cannot establish hidden-cohort behavior, runtime, predictive performance, or trial/registry subscores.

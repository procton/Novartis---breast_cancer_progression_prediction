# M19R — Competition metric and training-objective audit

## 1. Official target and implementation verdict

The competition asks for within-study Harrell concordance of documented progression after a Day-99 landmark. The official local formula is correctly reproduced as:

`lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)`

and the official combined score is `0.5*C_trial + 0.5*C_registry`. It is not a pooled C-index, not a sample-size-weighted average, and not estimable locally because trial outcomes are unavailable.

Authoritative references reviewed:

- `docs/COMPETITION.md:5–14` — target, study-specific scoring, submission contract.
- `src/novartis_pfs/validation/metric.py:199–278` — independent pair construction and diagnostics.
- `src/novartis_pfs/validation/metric.py:281–448` — lifelines wrapper, registry and domain-stratified scoring.
- `src/novartis_pfs/modeling/m6_models.py:48–73` — exact comparable-pair construction for ranking.
- `reports/m3_metric_verification.json` — 21 deterministic cases and zero observed lifelines/oracle discrepancies in the documented randomized checks.

I found **no sign, tie, comparable-pair, or study-aggregation defect** in the authoritative metric implementation. Risk direction is consistent throughout: higher prediction means earlier progression; the lifelines call negates that prediction because its predicted-score convention is longer survival.

## 2. Pair and censoring conventions

For an ordered pair `(i,j)`, the pair is admissible only when `i` has an observed event and either:

1. `j` has an observed event at a strictly later time; or
2. `j` is right-censored at `T_j >= T_i`.

Concordance requires `r_i > r_j`; equality contributes 0.5. Therefore:

- event/event equal-time pairs are excluded;
- an equal-time event/censor pair is comparable and treats the censored patient as longer-observed;
- censor-before-event, censored/censored, and reverse event pairs are not comparable;
- a constant score gives 0.5 when comparable pairs exist;
- a stratum with no comparable pairs must fail explicitly for combined scoring rather than silently receive 0.5.

M19R synthetic checks in `src/novartis_pfs/m19r/diagnostics.py:verify_metric_and_landmark_semantics` reconfirmed these rules. The public notebook's `PairEngine` returning 0.5 for no comparable pairs is not suitable for official fail-closed diagnostics.

## 3. Landmark-relative versus absolute times

For every patient, `tau_i = PROGRESSDAY_i - 99`. Subtracting the same positive constant preserves all time orderings and equalities, so it leaves every admissible pair and every concordance decision unchanged. M19R recomputation on the first frozen OOF fold gave absolute-versus-relative C-index difference **0.0**.

The official evaluator must still receive original `PROGRESSDAY`. Landmark-relative time is valid for model fitting and is correctly used by K03 component A:

- `src/novartis_pfs/modeling/m6_models.py:915–962`: `tau = time - 99`, positive finite check, event lower=upper=`tau`, censored lower=`tau`, upper=∞.
- `src/novartis_pfs/modeling/m6_models.py:900–912`: risk is negative predicted survival time.

Cox risk sets and exact comparable pairs are also invariant to a common offset. AFT and horizon models are not conceptually interchangeable between raw `T` and residual `tau` without documenting the origin, even though scoring order is unaffected once predictions exist.

## 4. What Harrell C actually optimizes

Harrell C is a ratio over **observed event-anchored comparable pairs**, not a uniform metric over latent progression-time pairs. Censoring controls both which patients can serve as later survivors and the time-gap distribution. Consequently:

- censoring can change the effective objective even if covariates and event mechanism remain fixed;
- discrimination is case-mix dependent;
- long-gap pairs can dominate aggregate C;
- event/censor pairs need not have the same difficulty as event/event pairs;
- better partial likelihood, AFT likelihood, calibration, or RMST prediction need not improve C.

M19R analyzed existing verified OOF predictions only. Across 15 folds there are **183,536 comparable-pair instances** (each development patient appears once per repeat, so these are not independent pairs):

| Decomposition | Pair share | K03 repeat-mean pair-weighted concordance |
|---|---:|---:|
| Event → later event | 78,758 / 183,536 = 42.91% | 0.60546 |
| Event → later/equal censor | 104,778 / 183,536 = 57.09% | 0.68359 |
| Observed gap 0–180 days | 30,062 = 16.38% | 0.55920 |
| Gap 181–365 | 26,627 = 14.51% | 0.59774 |
| Gap 366–730 | 42,535 = 23.18% | 0.63359 |
| Gap >730 | 84,312 = 45.94% | 0.70730 |

For later-censored patients, a gap is only a lower bound on the latent progression-time separation. The 70 equal-time event/censor pairs are correctly included but comprise only 0.038% of pairs.

The same diagnostic shows case-mix sensitivity:

- initial-stage-IV within-group pairs: 22,228 (12.11%), concordance **0.59939**;
- below-IV within-group pairs: 67,011 (36.51%), **0.66587**;
- cross-stage-group pairs: 93,926 (51.18%), **0.65079**.

Aggregate C therefore conceals substantially weaker within-stage-IV ordering. Existing pseudo-domain C-indices do not provide this within/cross pair decomposition. Source: `reports/m19r_development_diagnostic_results.json`, generated by `src/novartis_pfs/m19r/diagnostics.py:build_pair_decomposition`.

## 5. Alignment of current training objectives

### 5.1 Penalized Cox partial likelihood

Cox partial likelihood is censoring-aware and targets risk-set ordering. It is well aligned in direction but not identical to global Harrell C: the baseline hazard and risk-set composition matter, proportional hazards is an assumption, and the objective need not weight time gaps or clinical pair strata as the evaluator does. Ridge/Efron remains an appropriate transparent reference.

### 5.2 Exact comparable-pair logistic ranking

K03 component C minimizes mean `softplus(r_j-r_i)` over exact comparable pairs plus `0.5*l2*||w||²` (`m6_models.py:205–224,268–343`). This is the most directly metric-aligned current objective: it uses the same admissible-pair convention, and prediction direction is correct.

Differences from the official metric remain:

- softplus is a smooth surrogate, not the 0/1 concordance loss;
- every training pair has equal weight, whereas deployment study/case-mix/censoring composition can differ;
- a linear score cannot represent feature interactions unless they are supplied;
- minimizing pairwise logistic loss does not guarantee improved C on validation, especially with regularization and distribution shift.

M8C.3 tested gap-saturating weights `0.25 + 0.75*min(gap/H,1)`, which emphasize longer rather than shorter gaps. Those neutral results do **not** reject a short-gap-focused or case-mix-standardized objective.

### 5.3 XGBoost native Cox

Component B uses positive event times and negative censored times with `survival:cox`, hazard-scale predictions. This is a legitimate right-censored objective and correct risk orientation. Shallow trees capture nonlinear interactions, but tree likelihood optimization remains distinct from validation concordance and may overfit coarse registry-specific splits.

### 5.4 XGBoost AFT

Component A uses a normal AFT likelihood with exact event intervals and right-censored lower/upper bounds. It handles censoring correctly. Its predicted survival-time ordering targets a parametric time distribution, not Harrell C directly; distribution misspecification and the tail behavior of censored patients can affect ranking. The strong K02 result shows empirical usefulness, not theoretical superiority.

### 5.5 Horizon classification and survival-curve/RMST ranking

Proper horizon classification must exclude patients censored before the horizon rather than label them negative. M13 did this with IPCW, and also used exact-exposure Poisson/PWE and KM pseudo-RMST. These are defensible but optimize different functionals:

- horizon AUC is not global Harrell C;
- one RMST horizon compresses a curve into a scalar and can discard order changes across horizons;
- monotone survival projection can alter pair ordering;
- pseudo-observations add KM/non-informative-censoring assumptions and tail variance.

The negative M13/M8A results do not imply likelihood objectives are universally inferior, only that those implementations/horizons did not improve development concordance.

### 5.6 Martingale, ranking, and other alternatives

Nelson–Aalen martingale residuals are legitimate prognostic surrogates but depend on a reference cumulative-hazard estimate and are not observed event times. Kernel, opponent-weighted, balanced, and conditional-KM log-time targets remain different objectives, not interchangeable reparameterizations. Any future comparison needs matched features, regularization, and validation to separate objective from model capacity.

## 6. Missing follow-up, assessment schedules, and event measurement

Documented progression is typically assessment-driven, so times can be interval-censored or coarsened even when stored as exact days. Right censoring may depend on treatment, health, site, and study. This creates several risks:

- learning follow-up intensity can improve observed C without learning biology;
- event/censor pairs may be easier than event/event pairs because censoring itself is prognostic;
- registry-to-trial differences in assessment can change both pair composition and feature-outcome association;
- thinning/removing existing visits does not reproduce a new assessment/censoring process;
- perturbing outcome times measures sensitivity to timing error, not transportability to a new study.

Current robustness scenarios are valuable sensitivity checks but cannot identify `C_trial` or disentangle progression from documentation/censoring mechanisms. M18B covariate-weighting and M18C environment objectives already showed that simple reweighting is not a reliable remedy.

## 7. Does local validation favor particular families?

Yes, potentially:

1. **Long-gap/case-mix advantage.** Models that separate broad baseline risk and long-term survivors can score well without strong short-gap or within-stage-IV discrimination.
2. **Acquisition/censoring advantage.** Models using documentation intensity may exploit registry censoring and be penalized only by constructed stresses that cannot recreate trial acquisition.
3. **Compact nonlinear advantage.** K02/K03's shallow AFT/Cox trees align with coarse interactions and outperform many higher-dimensional linear/representation models.
4. **Small-effect uncertainty.** First-repeat screening uses K03's most favorable repeat (0.656512 versus 0.650909/0.642361), so terminal five-fold gates can distort family conclusions.
5. **Repeated-development selection.** Many models have been compared on the same 974 outcomes; apparent stability is not independent replication.
6. **No trial feedback.** There is no local way to select for actual trial generalization. A less acquisition-sensitive model is a reasoned deployment preference, not a measured trial advantage.

## 8. Additional M19R normalization finding relevant to objectives

The ensemble's step-ECDF transform is monotonic nondecreasing, not strictly increasing. It can collapse distinct validation scores between adjacent reference values. Existing OOF diagnostics show:

| Component | Mean validation normalized tie-excess fraction | Newly tied comparable pairs created by ECDF | Mean in-sample reference C | Mean validation component C |
|---|---:|---:|---:|---:|
| A AFT | 0.18299 | 375 (0.204% of all pairs) | 0.69426 | 0.64287 |
| B Cox | 0.18511 | 425 (0.232%) | 0.68956 | 0.64114 |
| C linear ranking | 0.19977 | 471 (0.257%) | 0.69154 | 0.62985 |

The ranking component has zero raw validation ties but 584 normalized validation tie-excess values across 15 folds. The effect on total C is bounded and should not be exaggerated, but it is avoidable information loss before equal-weight aggregation. In-sample reference C exceeds validation by 0.051/0.048/0.062 on average, a separate reason to compare cross-fitted references. Cross-fitting alone would not eliminate step-ECDF ties; a strictly monotone interpolation control is also needed.

## 9. Mathematical/implementation issues and disposition

### Confirmed implementation/reporting issues

1. **Step-ECDF information loss:** `TrainingReferenceECDF.transform` (`m7_models.py:196–204`) creates ties between reference knots. This is a real but small architecture weakness, not a metric bug.
2. **M18 opportunity-matrix labeling error:** `src/novartis_pfs/m18/strategic.py:99` maps M7 `delta_vs_REF_K02_AFT_ECOG_CLEAN` into a column named `clean_delta_vs_k03`. For example, K02 appears as +0.014300 instead of its correct K02−K03 value −0.007061. Historical files should remain unchanged; downstream ranking must not use that column naively.
3. **Support is not positive-support filtering:** `preprocessing_m5.py:350–377` filters numeric features on nonmissing count, not number of nonzero/clinically positive patients. Sparse count slots can survive with only 1–4 positive patients. This is a representation risk, not leakage.

### No defect found

- official lifelines invocation and independent oracle;
- event/event and event/censor tie conventions;
- AFT bounds and negative risk direction;
- exact comparable-pair ranking construction;
- equal study weighting and no-pair failure behavior;
- constant-landmark offset for scoring;
- training-only normalization restriction.

## 10. Recommendations for future objective comparisons

- Retain official fold-level C as primary, but report event/event vs event/censor, time-gap, and within/cross-clinical-group pair decompositions for every materially new objective.
- Use matched controls for objective, features, regularization, and normalization; do not infer objective superiority from likelihood.
- Test one predeclared short-gap/case-mix-aware objective only if scientifically justified by this post-hoc decomposition; do not repeat M8C.3's long-gap weighting.
- Evaluate a strictly monotone training-reference interpolation versus step ECDF, and separately compare in-sample versus cross-fitted references. Do not optimize ensemble weights as part of that repair.
- Treat all proposed effects as post-hoc exploratory development hypotheses until independently supported; no new random split of the same development set is independent confirmation.

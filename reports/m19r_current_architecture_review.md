# M19R — Current K03/K04/K04.1a architecture review

## 1. Scope and overall verdict

I reviewed authoritative source, locked configurations, accepted OOF checkpoints, and production/native-runtime evidence for K03, K04, and K04.1a. The review did not refit a model or modify inference.

**Overall:** the deployment implementation is unusually strong in input/target separation, deterministic feature construction, dynamic cohort handling, target semantics, submission validation, provenance, and runtime parity. I found no evidence of outcome leakage, incorrect censoring bounds, reversed predictions, cohort-fitted normalization, or silent full-data changes in the reviewed deployment path. The important weaknesses are scientific rather than gross implementation failures: avoidable step-ECDF ties, optimistic in-sample normalization references, substantial representation redundancy, correlated compact components, nonpositive-support filtering, and an objective/architecture that does not address case-mix or time-gap heterogeneity.

K03/K04.1a should remain unchanged pending a separate authorized experiment; this review does not recommend an unvalidated production patch.

## 2. K03 architecture as implemented

### Components

`configs/k03_calibration.json` and `src/novartis_pfs/deployment/k03_pipeline.py` lock:

- **A — XGBoost AFT:** 30 raw clinical baseline+ECOG features; normal AFT, depth 2, eta 0.05, 100 rounds, `tau=PROGRESSDAY-99`; risk = negative predicted time.
- **B — XGBoost Cox:** same 30 raw features; depth 2, eta 0.05, 100 rounds, stronger regularization; positive event time/negative censoring time; positive hazard risk.
- **C — linear pairwise survival ranking:** 146 raw `F_SHARED_TRANSFER_V2` features, exact comparable pairs, L2=1, max 400 iterations.

Each component is fit independently with fold-/training-local preprocessing. A/B use 39 encoded features on the production development fit; C uses 151. The final risk is an equal 1/3 arithmetic mean of component-specific training-reference ECDF-midrank-normalized risks (`k03_pipeline.py:668–766,787–881`).

### Evidence-based behavior

Accepted OOF reconstruction in M19R exactly reproduced clean primary **0.6499275292421289**. Component primaries are A **0.6428796864**, B **0.6411423821**, and C **0.6299027105**. C is weakest standalone but adds complementary information; removing it would not be justified by standalone score alone.

M15 reports within-fold Spearman correlations:

- A–B **0.92557**;
- A–C **0.68006**;
- B–C **0.68525**.

Thus two-thirds of the equal-weight architecture is assigned to highly correlated compact representations, while the broader linear transfer representation receives one-third. This is not automatically suboptimal—the accepted ensemble improves over K02 by 0.007061—but it motivates matched representation/diversity controls rather than more highly correlated seeds. M9.2's seed bagging results support that judgment.

## 3. Target construction and censoring: correct

### AFT

`m6_models.py:915–1031` validates `tau>0`, assigns observed event lower=upper=`tau`, censored lower=`tau`/upper=∞, and negates predicted survival time. K03 validates objective, fixed rounds, no early stopping, and label convention (`k03_pipeline.py:526–567`). This is correct right-censored AFT handling.

### Cox

The K03 path validates `survival:cox`, positive event/negative censor labels, finite positive hazard predictions, fixed rounds, and no early stopping (`k03_pipeline.py:568–603`). Direction is correct.

### Pairwise ranking

`m6_models.py:48–73` uses exact Harrell pairs; `205–224` computes softplus ranking loss and analytic gradient; `292–311` requires optimizer success. K03 additionally requires convergence and uniform official-metric pairs (`k03_pipeline.py:604–642`). No event/censor fabrication or no-pair silent fallback was found.

## 4. ECDF normalization: two distinct issues

### 4.1 Step-function information loss

`TrainingReferenceECDF.transform` (`m7_models.py:196–204`) computes:

`F(x) = (count(ref < x) + 0.5*count(ref == x))/n_ref`.

This preserves training-reference ranks and is monotone nondecreasing, but between two adjacent unique reference scores every query value receives the same output. It is not strictly monotone out of sample. Before equal-weight averaging, this can destroy component-specific ordering that could break ties in the ensemble.

M19R used the existing 45 checksum-verified M7 component checkpoints and no new fitting:

| Diagnostic across 15 OOF folds | A AFT | B Cox | C ranking |
|---|---:|---:|---:|
| Mean validation normalized tie-excess fraction | 0.18299 | 0.18511 | 0.19977 |
| Raw validation tie-excess total | 87 | 51 | **0** |
| Normalized validation tie-excess total | 535 | 541 | **584** |
| Newly tied comparable pairs from ECDF | 375 | 425 | 471 |
| New ties as fraction of 183,536 pairs | 0.204% | 0.232% | 0.257% |
| Validation scores outside training-reference range | 4 | 2 | 7 |

This is a confirmed, quantified limitation. Its small pair fraction means a large performance gain should not be promised. A strictly monotone piecewise-linear training-reference interpolation is a clean matched control; cross-fitting the reference does not itself solve step ties.

### 4.2 In-sample reference optimism

References are predictions on the same patients used to fit each model. Mean in-sample reference C versus mean validation component C is:

- A: **0.69426 vs 0.64287**, gap 0.05139;
- B: **0.68956 vs 0.64114**, gap 0.04842;
- C: **0.69154 vs 0.62985**, gap 0.06169.

The normalized validation means are nevertheless close to 0.5 on average (0.5028/0.4999/0.5017), with fold variation, and very few scores fall outside the reference range. Therefore there is no evidence of catastrophic reference mismatch, but the reference score distribution can still be overfit in spacing/tails even when its median is stable.

Cross-fitted training references would estimate the normalization distribution on out-of-fold predictions and may better match deployment generalization. They would require strict inner-fold isolation and would change the learned artifact, not merely the evaluation. M9.1 already demonstrates the required cross-fit machinery for TabICL; M15 demonstrates inner component cross-fitting. K03's current A/B/C production references remain in-sample by design.

### 4.3 What ECDF does and does not preserve

- It preserves component rank order on the training reference.
- It preserves validation order except when it merges adjacent values.
- It does not produce probabilities or calibrated progression risks.
- It does not preserve raw relative hazards/time ratios.
- It makes component scales comparable but chooses a particular spacing that affects equal-weight ensemble order.
- It is fitted on training predictions only; unlike the public notebook's batch ranks, it is not transductive.

A future repair should separate **strict interpolation** from **reference cross-fitting**, with the current step-ECDF/in-sample reference as a matched control and no ensemble-weight optimization.

## 5. Preprocessing and information loss

`M5ClinicalPreprocessor` correctly fits medians, category levels, missingness handling, optional winsorization, support filters, exact duplicate/linear filters, and scaling only on training rows (`preprocessing_m5.py:326–668`). Transform reconstructs the fitted schema and fails on missing encoded columns. No blanket zero imputation is used.

Scientific limitations:

1. **Nonmissing support is not positive support.** Numeric raw support uses nonmissing count and ≥2 unique values (`350–377`). A count variable with many zeros and only 1–4 positive patients can pass; arbitrary numeric counts do not undergo the dummy/indicator minimum-positive filter. The M19R development coverage CSV identifies 35 coded toxicity slot columns with only 1–4 positive development patients (CTCSOC/CTCHLG/SAESOC/SAEHLG: 1/9/3/22). This motivates prevalence-aware pooling, not leakage concerns.
2. **Only exact algebraic redundancy is removed.** Sequential Gram–Schmidt removes linear dependence (`577–598`) but leaves high clinical redundancy. Existing development diagnostics found 67 feature pairs with |r|≥0.85, weight summaries often >0.99, and near-deterministic ECG relationships.
3. **Temporal summaries are not a coherent joint state.** Each channel's baseline/latest/change is constructed separately, potentially on different days. Products of such values would not necessarily represent a simultaneous patient state.
4. **Trees receive standardized matrices.** This is harmless for parity but does not address nonlinear preprocessing or support instability.
5. **Linear filtering is feature-order dependent.** The retained representative of an exact linearly dependent set depends on candidate order. It is deterministic and documented, but not a clinical selection principle.
6. **Missingness suppression is not absolute.** Baseline missing indicators remain, and nonbaseline categorical missing/unseen levels can remain and be tagged for S03. This is intentional, but transfer interpretation should not describe all missingness information as eliminated.

K04's component C encoded count changes from 151 to 150 when all 1,146 patients are used: `stage_initial_baseline_gap__missing` is added while `priormed_recorded_class_count` and `vs_pulse_pressure_latest` are removed by deterministic support rules. This is consistent with the authorized full-data learned-support change, not evidence of an implementation defect.

## 6. Feature-space and objective limitations

- A/B share exactly the same 30 raw features and are highly correlated. More seeds of these models are unlikely to add much information (M9.2 agrees).
- C uses a broad but linear representation; joint receptor/metastatic/therapy patterns are mostly independent slots, with only limited interactions such as age×metastatic.
- Component C is particularly weak within initial-stage-IV pairs (M19R concordance 0.56517 versus A 0.60830 and B 0.60310). The ensemble's within-IV concordance is 0.59939, compared with 0.66587 below IV.
- All three objectives produce one global risk score. None explicitly targets short-gap pairs, within-group concordance, or case-mix-standardized performance.
- K03's strongest performance is on long-gap and event/censor pairs. This is compatible with the official metric but may hide residual within-group information.

These are opportunities for materially different objectives/representations, not evidence that equal weights should be optimized on existing OOF arrays. M15 already showed that learned global/conditional stacking produced only tiny unstable changes.

## 7. K04 full-data refit

`src/novartis_pfs/deployment/k04_pipeline.py` and `configs/k04_full_data_refit.json` preserve the K03 scientific definition and change only training membership to all 1,146 labeled registry patients plus the deterministic learned consequences. The scientific-definition hash matches accepted K03. There is no outer-fold model averaging or second normalization.

The previous 172 confirmation patients are now training members. The historical K03 confirmation C-index **0.6056842105** is not independent evidence for K04 and was not rescored. K04 parity, model fingerprints, and runtime tests are engineering evidence, not a new generalization estimate.

## 8. K04.1a native runtime

K04.1a matches actual native runtimes against independently validated registry profiles before training and requires no Kaggle Install dependencies. The reviewed `reports/k04_1a_cross_environment_parity.json` records:

- raw/encoded feature values and missingness exact;
- component B raw prediction differences up to 0.001801 across XGBoost versions but normalized ensemble differences 0.0 on observed cohorts;
- same-runtime local/notebook exact parity;
- dynamic placeholder, synthetic, structural-missingness, row-order, and batch-composition checks passing.

The zero observed ensemble differences do not prove universal version invariance. They establish tested compatibility only. Component-level model fingerprints and raw predictions can differ across runtimes even when final normalized ranks agree. The registry-based fail-actionably design is appropriate and should be preserved.

## 9. Dynamic inference and missing modalities

The K03/K04 inference path dynamically reads IDs and tables, preserves exact string IDs, handles missing supplementary tables as empty where accepted, transforms each cohort independently with frozen training artifacts, validates finite normalized risks, and writes exact `USUBJID,prediction` UTF-8 output. Row-order and batch-composition tests confirm inference does not depend on the test cohort distribution.

This contrasts appropriately with the public notebook's cohort rank transforms. Current deployment should not be criticized for transduction; the normalization reference is training-only.

Missing-modality behavior is deterministic but not clinically adaptive: models apply the same fitted imputation/category rules when entire modalities are absent. Robustness scenarios quantify degradation but do not learn a new domain-specific model. S05d longitudinal absence is K03's worst frozen scenario (0.642222758886 versus clean 0.649927529242).

## 10. Issues classified by severity

### Confirmed, actionable scientific weaknesses

1. **Step-ECDF ties:** direct evidence; small bounded pair impact; strict interpolation control warranted.
2. **In-sample ECDF references:** direct optimism; cross-fitted-reference sensitivity warranted separately.
3. **Positive-support instability:** sparse numeric count slots can survive with 1–4 positive patients; prevalence-aware representation warranted.
4. **M18 matrix mislabeled M7 deltas:** `src/novartis_pfs/m18/strategic.py:99` writes delta-vs-K02 into `clean_delta_vs_k03`; this is a reporting/analysis hazard, not a deployed model defect.
5. **Objective blind spot:** current evaluation/architecture does not directly address within-group or short-gap ordering.

### Design tradeoffs, not defects

- equal weights rather than learned weights;
- high A/B correlation;
- acquisition-restricted shared features;
- one global score rather than subgroup specialists;
- full-data K04 refit after confirmation consumption;
- native-runtime component differences within tested final-rank tolerances;
- no learned adaptation under missing modalities.

### Strengths to preserve

- strict fold-local/target/metadata separation;
- exact censoring and risk semantics;
- fail-closed convergence and prediction validation;
- training-only normalization;
- dynamic, batch-independent inference;
- deterministic feature manifests/provenance;
- native-runtime registry and no-extra-dependency K04.1a deployment;
- historical confirmation and artifact immutability.

## 11. Recommended architecture experiments, without modifying production

1. **First:** evaluate one locked strictly monotone training-reference interpolation on existing OOF arrays as a diagnostic, then verify it with fixed fold-local refits if authorized. Separately evaluate cross-fitted references. No weight search.
2. **Second:** test a materially different case-mix/short-gap objective with matched controls and the M19R pair decomposition.
3. **Third:** test compact joint baseline patterns and prevalence-aware masked-set representations, rather than more sparse slots or seeds.
4. **Optional, separately authorized:** a clean registry-only specialist for registry-unavailable-in-trial information, with exact unchanged trial fallback and explicit STUDYTYPE routing compliance assessment.

No current notebook, config, champion, or full-data artifact should be changed before these experiments are reviewed.

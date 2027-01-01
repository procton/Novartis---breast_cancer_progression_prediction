# Novartis — Breast Cancer Progression Prediction

A reproducible, leakage-controlled survival-ranking solution for the Kaggle **Novartis — Breast Cancer Progression Prediction** competition.

- **Adopted architecture:** `K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE` — the accepted M29.1 `T02_COMPLETE_BASELINE_THERAPY_ABLATION` treatment-neutral three-family survival architecture, refit on all 1,146 labeled registry patients.
- **Final leaderboard score (public, Owner-reported):** **0.70** — K03, K04.1a, K05 and K06 all display 0.70 on the public leaderboard; K01 and K02 displayed 0.66. Best observed public score was 0.86 (Owner-reported). The private leaderboard score/rank is not recorded in this repository. Public scores are supplementary external evidence only and were never used as a tuning oracle.
- **Local registry evidence (15 repeated outer folds, 974 development patients):** clean Harrell C-index **0.6537023243669238** vs reference `REF_K05_P3` **0.6521840059161509** (paired delta **+0.001518318451**; 95% bootstrap CI includes zero).
- **Current release status:** `K06_READY_FOR_MANUAL_KAGGLE_EXECUTION` — current experimental competitive release; not automatically promoted, not clinically validated, and not an official combined trial/registry score claim.

> Registry outcomes are the only competition outcomes available locally. Trial progression outcomes are unavailable, so local evidence cannot measure the official `0.5 * C_trial + 0.5 * C_registry` score. Registry CV, robustness stresses, transfer proxies and pseudo-domains are **registry evidence only**.

---

## 1. Competition task and official metric

The task is Day-99 landmark progression-risk ranking for advanced breast-cancer patients receiving ribociclib-based regimens.

- **Population:** 1,146 labeled registry training patients (`STUDYTYPE=2`, `PROGRESSDAY > 99`), 606 observed progression events and 540 right-censored observations. All included subjects remain under observation past Day 99.
- **Landmark:** only information available by **Day 99 inclusive** may be used. Negative day values may represent legitimate prior history. Post-Day-99 values, future start dates and outcome information are prohibited.
- **Target:** `PROGRESS=1` is documented progression; `PROGRESSDAY` is days from baseline to progression or censoring. Predicting residual time `PROGRESSDAY - 99` is mathematically equivalent for ranking and preserves time order/ties; the official metric uses original `PROGRESSDAY`.
- **Official score:**

  ```text
  official_score = 0.5 * C_trial + 0.5 * C_registry
  C = lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)
  ```

  The two studies are scored separately and averaged equally; they are never pooled. Higher prediction means higher/earlier progression risk. Only comparable pairs count; prediction ties contribute 0.5. Public/private leaderboard split is 35%/65%, stratified by study; the private leaderboard determines ranking.
- **Output contract:** UTF-8 `submission.csv` with exact header `USUBJID,prediction`, one finite numeric non-Boolean/non-complex prediction per test patient, exact string IDs, no duplicates, extras or missing IDs. Predictions are ranking scores, not calibrated probabilities or predicted survival days; finite negative and >1 values are valid and preserved.

---

## 2. Final leaderboard result and release lineage

### 2.1 Leaderboard summary

| Release | Architecture | Local registry evidence | Owner-reported public LB |
|---|---|---|---:|
| K01 / K01.2 | Pure NumPy/SciPy Efron Ridge Cox on clinical+ECOG compact features | clean 0.628566167345 | 0.66 |
| K02 | XGBoost AFT on compact clinical+ECOG features | clean 0.642866029254 | 0.66 |
| K03 | Three-family ensemble `ENS_K02_XGBCOX_RANK` | clean 0.649927529242 | 0.70 (rank 2068 reported) |
| K04 / K04.1 / K04.1a | K03 architecture refit on all 1,146 registry patients; native Kaggle runtime compatibility | full-data refit of K03; reference deployment | 0.70 |
| K05 | Enhanced three-family ensemble `V4_N07` (pre-treatment-neutral) | development clean 0.652473955657 | 0.70 |
| **K06 (adopted)** | **Treatment-neutral T02 three-family ensemble** | **development clean 0.6537023243669238** | **0.70** |

**Final score on the leaderboard: 0.70 public (Owner-reported, supplementary external evidence only).**

Notes:
- K03 is the immutable historical scientific reference; K04.1a is the immutable accepted full-data deployment reference; K05 is preserved unchanged as historical experimental calibration; K06 is the current experimental competitive release.
- K06 was executed/submitted manually by the Owner; no automatic Kaggle execution or submission is performed by the repository tooling.
- Public leaderboard feedback is not a tuning signal. The repository contains no Kaggle submission receipts and `docs/SUBMISSIONS.md` remains a submission-log template.

### 2.2 What was not adopted

The public `0.74` reference notebook (`other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb`, Apache-2.0 source, SHA-256 `930bd134...`) was statically audited (M31A/M34A) but **not adopted or reproduced**. Its score is materially entangled with public-leaderboard-solved fixed coefficients, a live public-score trial solver, transductive batch ranks, unavailable/license-blocked TabPFN v2 and SurvivalPFN assets, runtime pip installation, masked-field usage and P3-unsafe linked fields. Status `M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION`; no K07 notebook was generated. The later `M34A.1` runtime preflight diagnostic is research-only and does not change the adopted architecture.

---

## 3. Adopted architecture — K06 treatment-neutral T02 three-family ensemble

### 3.1 Release identity and locks

| Item | Value |
|---|---|
| Release identifier | `K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE` |
| Selected accepted research candidate | `T02_COMPLETE_BASELINE_THERAPY_ABLATION` (M29.1 status `M29_1_CORRECTED_MULTIPLE_CANDIDATES_IDENTIFIED`) |
| Release status | `K06_READY_FOR_MANUAL_KAGGLE_EXECUTION` |
| Locked config | `configs/k06_treatment_neutral_ensemble.json` |
| Config file SHA-256 | `056a715a5e0f69d9e9790d55ae3017fd58055dc9df94485912f94b8c05019f9b` |
| Config canonical SHA-256 | `175fa788fb9f69d425d06ddf70eeeaff48dc4eba8293850dfc790fb0108e0379` |
| Scientific-definition SHA-256 | `fc5600f320807128cc8d0a45991a327315d431aee09283ef9165f5ec75a7b318` |
| Implementation combined SHA-256 | `5c473a0232f4ab6d74869af64725028bede79cd92ed07b54b72a03583b835eab` |
| Notebook | `notebooks/releases/k06_treatment_neutral_ensemble.ipynb` |
| Notebook SHA-256 / size | `058b00100b1bc0c0318813ba0569f7cb60d1ba912ed7647d6d67fc5be1f929e8` / 688,175 bytes |
| Notebook structure | 73 cells: 19 Markdown + 54 plain-Python code; 338 authoritative source definitions from 21 source files; deterministic human-readable generation, no stored outputs or runtime installs |
| Evidence | `reports/K06_treatment_neutral_release_readiness.md`, `reports/k06_*` (11 JSON reports), ADR-102 |

### 3.2 Training population and data integrity

- **Fit population:** all **1,146** labeled registry patients (`STUDYTYPE=2`, `PROGRESSDAY > 99`): **606 observed events**, **540 right-censored**; membership SHA-256 `628c7186...`.
- The previously consumed 172-patient confirmation partition is included in training only. It was consumed once in authorized M9.4B and is **not** an independent validation set for K06; no confirmation rescoring or in-sample concordance is claimed.
- All 9 training file hashes are verified at fit; all 19 tracked raw CSVs remain unchanged.
- The model is **study-agnostic at inference**: one unified model and one identical prediction rule are used for both study populations. `STUDYTYPE` is never a predictor and there is no study-specific routing or weighting.

### 3.3 Pipeline

```text
Raw competition tables (main + ECG, ECOG, VS, QS1, QS2, PriorMED, PriorRAD, PriorSUR)
        │
        ▼
Fail-closed Day-99 temporal validation (P3 PriorMED linked-field exclusion; reject future/blank/out-of-window timestamps)
        │
        ▼
Treatment-neutral feature construction (baseline THERAPY1–5 lineage removed; P3 historical prior features preserved)
        │
        ├──► Component A0: XGBoost AFT on 26 compact neutral features
        ├──► Component B2: XGBoost Cox on 26 compact + 8 M22 toxicity-burden features
        └──► Component C7: projected pairwise Ridge ranking on 141 neutral transfer features + 15 categorical fields
        │
        ▼
Training-reference step-ECDF midrank normalization for A and B only; C7 raw (not normalized)
        │
        ▼
prediction = (F_A(a_raw) + F_B(b_raw) + c7_raw) / 3      (N07 formula; no clipping)
        │
        ▼
Validated submission.csv (USUBJID,prediction), dynamic test cohort
```

### 3.4 Components

| Component | Family / objective | Features | Key parameters | Normalization |
|---|---|---|---|---|
| **A0** (`component_a_aft_neutral`) | XGBoost `survival:aft`, `aft_loss_distribution=normal`, scale 1.0 | 26 raw → 35 encoded neutral compact features (`clinical_baseline + ECOG`, treatment-neutral) | `max_depth=2`, `eta=0.05`, 100 rounds, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `reg_alpha=0.0`, seed 0, CPU `hist`, `nthread=2`, target offset 99 days | Training-reference step-ECDF midrank `F(z) = (count(ref<z) + 0.5*count(ref==z)) / n_ref` |
| **B2** (`component_b_xgbcox_burden_neutral`) | XGBoost `survival:cox` | 34 raw → 43 encoded neutral compact features plus 8 documented M22 `B02_BURDEN` toxicity features from `CTCCOUNT`/`SAECOUNT` observation-window CTCAE Grade ≥3 aggregates (no `AEACNRIB` predictor) | `max_depth=2`, `eta=0.05`, 100 rounds, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=10.0`, `reg_alpha=0.0`, seed 0, CPU `hist`, `nthread=2` | Training-reference step-ECDF midrank |
| **C7** (`component_c_projected_pairwise_rank_neutral`) | Projected pairwise Ridge linear ranking | 141 raw → 142 encoded neutral P3-safe transfer features + 15 categorical fields; rare-category support minimum 20; training-only mean/population-SD scaling; projected design `[X, XB]` with `B = pinv(X) Z`; no residual categorical directions | Uniform full comparable-pair softplus pairwise logistic objective + `0.5 * 1.0 * ||w||^2`; all exact oracle-comparable training pairs in deterministic row-major order; SciPy L-BFGS-B (`max_iter=400`, `ftol=1e-13`, `gtol=1e-8`, `maxls=50`, zero initial weights) | **None** — raw C7 risk score used directly in N07 |

**N07 aggregation:** `prediction(x) = (F_A_training(a_raw(x)) + F_B_training(b_raw(x)) + c7_raw(x)) / 3`, with exactly equal one-third nominal weights. There is no clipping and no second normalization. Query-dependent transforms and validation/test normalization are prohibited.

**Preprocessing:** accepted M5 `clinical_value_focused` policy (`m5-preprocessing-v1`), fitted on the training population only: minimum raw/encoded support 5, no missing indicator for longitudinal features, training-only scaling, no validation/test fitting.

### 3.5 Treatment neutrality

The adopted T02 architecture removes all baseline-therapy lineage from features and learned geometry:

- Removed source columns: `THERAPY1–THERAPY5`.
- Removed derived/direct treatment features: `therapy_class_serd`, `therapy_class_nsai`, `therapy_class_sai`, `therapy_class_chemotherapy`, `therapy_class_count`.
- Removed treatment-specific missingness, interactions, categorical family T and treatment-dependent projection geometry.
- Preserved P3 historical features: prior medication classes/settings/valid durations/days-since, prior radiotherapy and prior surgery summaries.
- Verified exact equality (`max_abs_diff = 0.0`) under training-time and inference-time baseline-treatment perturbations (all-zero, all-active, individual flips, coherent tuple permutation, missing values, `THERAPY5` active).
- Treatment neutrality is a scientific design choice, not a competition requirement; no trial/clinical claim is made.

### 3.6 Temporal, leakage and privacy safeguards

- Fail-closed Day-99 validation before feature construction: explicit future PriorMED/PriorRAD/PriorSUR starts >99 rejected; linked future ends rejected; endpoints >99 masked; Day-100+ or blank required longitudinal timestamps rejected; Day 99 included; negative historical days preserved.
- P3 PriorMED linked response/reason fields excluded: `priormed_response_favorable`, `priormed_response_progression`, `priormed_response_stable`, `priormed_reason_progression_induced`.
- No identifier, outcome, row-order or `STUDYTYPE` predictor; no masked-code identity inference; no hidden-cohort normalization; no test-row fitting or transductive batch ranks.
- All committed reports are aggregate-only and contain no patient identifiers. Raw data and patient-level artifacts stay local and ignored.

### 3.7 Native Kaggle runtime and submission contract

The **Kaggle Native Runtime First Policy** (ADR-057/ADR-058, registry-based extension) is permanent and mandatory: preserve Kaggle preinstalled native libraries, leave **Install dependencies completely empty**, never modify/reinstall base libraries, never use runtime pip/overlays, discover and validate the actual native runtime against the versioned registry `configs/kaggle_native_runtime_profile_registry.json`, and fail closed to Architect review on unsupported profiles.

Supported independently validated CPU profiles for K06:

1. `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` — Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.18.1, XGBoost 3.5.0 (K04.1 profile).
2. `kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1` — Python 3.13.x, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, XGBoost 3.4.1 (K04.1a profile).

Manual Kaggle execution contract:
- Accelerator **CPU** (no GPU required), Internet **disabled**, no external models/checkpoints, **Install dependencies empty**.
- Default competition root `/kaggle/input/competitions/novartis-breastcancer` (overrides `K06_DATA_ROOT`, `K06_INFERENCE_ROOT`, `K06_INFERENCE_SPLIT`, `K06_SUBMISSION_PATH`).
- Run all notebook cells top-to-bottom in a fresh kernel; expected markers: `K06_RUNTIME_VERIFIED`, `K06_TRAINING_COMPLETE`, `K06_TREATMENT_NEUTRALITY_VERIFIED`, `K06_INFERENCE_COMPLETE`, `K06_SUBMISSION_VALIDATED`, `K06_NOTEBOOK_EXECUTION_COMPLETE`.
- Output `/kaggle/working/submission.csv`; strict dynamic cohort validation applies (placeholder 6-row, synthetic 37-row, structural-missingness 23-row, missing optional files, all-empty supplementary tables, 1-patient, 1,000-patient, row-order/batch invariance, future-leakage rejection). If runtime verification fails: stop, do not install or alter packages/models, and request Architect review.

---

## 4. Validation outcomes

### 4.1 Evaluation protocol

- **Frozen development partition:** 974 patients (515 events, 459 censored) with 15 repeated outer folds (5 folds × seeds 2027/2028/2029) and 3 inner folds, defined in `configs/m3_validation.json` and `reports/m3_fold_manifest.json`.
- **Preprocessing/fitting:** training-only within each fold; no validation/test preprocessing fitting.
- **Stresses:** 45 accepted states for competitive campaigns (clean + 44 stress/removal/schedule scenarios as applicable); M29.1 evaluated all accepted states with explicit fail-closed scenario dispatch.
- **Uncertainty:** paired patient-level stratified bootstrap, B=2000, seed=3201, fixed out-of-fold common weights. Bootstrap frequencies are descriptive, not posterior probabilities; intervals including zero establish no superiority.
- **Predeclared qualification:** Route A/B/C thresholds locked before results; no post-result threshold weakening.

### 4.2 Accepted M29.1 research outcome (T02 vs reference)

| Metric | `REF_K05_P3` | `T02_COMPLETE_BASELINE_THERAPY_ABLATION` | Delta vs reference |
|---|---:|---:|---:|
| Clean registry C-index | 0.6521840059161509 | **0.6537023243669238** | **+0.001518318451** |
| Clean 95% paired bootstrap CI | — | — | `[-0.001246319331, +0.004640912744]` |
| Corrected transfer-proxy mean | 0.648423570046 | 0.649726871383 | +0.001303301337 |
| Corrected worst frozen stress delta | — | — | +0.001795464077 |
| Corrected mean schedule stress delta | — | — | +0.001333350958 |
| Repeat means (2027 / 2028 / 2029) | — | 0.659387 / 0.655873 / 0.645847 | repeats deltas +0.001466 / +0.001753 / +0.001337 |
| Fold wins/losses/ties vs reference | — | — | 8 / 7 / 0 |

**Qualification:** Route A **PASS**; Route B **FAIL**; Route C **FAIL / insufficient transfer support**. Clean and transfer bootstrap intervals include zero; no statistical superiority, trial performance or clinical utility is claimed. Other M29.1 candidates passing Route A: `T01_DIRECT_BASELINE_THERAPY_ABLATION` (0.653717394934) and `T05_TEACHER_NEUTRAL_ENSEMBLE` (0.653302588892). T02 was selected for K06 because it is fully treatment-neutral and exact accepted research architecture is preserved.

### 4.3 K06 production verification

| Check | Result |
|---|---|
| Stage A research-to-production parity, all 15 development folds | **PASS** — primary `0.6537023243669238`, abs diff `0.0`; component max diffs `A0_norm/B2_norm/C7_raw = 0.0`; 8 sentinel scenarios × 15 folds max diff `0.0`; 0 metadata mismatches |
| Full-data fit on 1,146 patients (606 events / 540 censored) | **PASS** — deterministic independent refits exact across all arrays/fingerprints; A0 26/35, B2 34/43, C7 141/142; C7 net encoded `-1` vs development due training support (documented, raw columns unchanged) |
| Treatment neutrality / P3 temporal contract | **PASS** — exact training and inference invariance under all controlled treatment perturbations (`max_abs_diff=0.0`); future/linked exclusions enforced |
| Native runtime compatibility | **PASS** — both validated native CPU profiles; empty Install dependencies; required API/CPU probes pass |
| Cross-environment parity | **PASS** — both native profiles: max final prediction diff `7.772e-16`, min evaluable Spearman `0.9999999999999998`, rank equality true (thresholds ≤0.002 / ≥0.999) |
| Local notebook / dynamic cohort parity | **PASS** — 48 clean-process executions; 24 fixtures A–L + invariance/batch cohorts; same-runtime diff ≤1e-12 (observed exact); strict submission validation |
| Determinism / protected evidence / privacy | **PASS** — deterministic regeneration; raw CSVs 19/19 unchanged; M9.4B hash-only 4/4; third-party notebooks unchanged; clean reports; no root `submission.csv` |
| Local resources (CPU-only) | Campaign wall `578.29 s` (budget 3,600 s); peak RSS `905,472 KiB` (~0.864 GiB; target <2 GiB, hard ceiling 10 GiB); measured locally, not a Kaggle guarantee |
| Local regression | Full authorized suite at K06: 988 passed, 0 failed, 0 skipped (349.30 s, CPU-only) |

### 4.4 Confirmation partition outcome (M9.4B — consumed once)

Before K06 absorbed the 172-patient confirmation partition into full-data training, M9.4B executed the single predeclared confirmation evaluation on the frozen development-fitted candidates:

- `CTRL_K03` C-index **0.6056842105263158**; `CHALLENGER_M9_1_W10` **0.6041052631578947**; paired delta **-0.0015789473684211242**; 95% paired bootstrap CI `[-0.006700755447, +0.003263469299]`; 9,500 comparable pairs; recommendation **`RECOMMEND_RETAIN_K03`** (`inconclusive=true`).
- This partition is now exhausted; no further confirmation access, rescoring or inspection is authorized. K06's full-data fit does not provide independent confirmation performance.

### 4.5 Key limitations

- Registry-to-trial transportability is the principal uncertainty; trial outcomes are unavailable locally.
- Repeated-fold dependence, accumulated development reuse and selection optimism remain; bootstrap intervals are conditional on frozen predictions and exclude refit/selection uncertainty.
- Full-data K06 has no independent holdout (confirmation consumed and absorbed).
- Target distributions and documentation shift between registry and trial; stress/transfer proxies are registry proxies, not trial outcomes.
- No causal, clinical or calibrated-probability claim is made.

---

## 5. Research program and outcome summary

The repository preserves a complete audit trail of positive, negative and blocked milestones. Full detail is in `docs/STATUS.md`, `docs/EXPERIMENTS.md`, `docs/DECISIONS.md` and `reports/`.

### 5.1 Foundations and submission releases

| Milestone | Outcome |
|---|---|
| M1–M5 | Data/schema audit (19 CSVs), frozen M3 validation (974 dev / 172 confirmation; 15 repeated folds), M4 nested baselines, M5 feature engineering (`clinical_value_focused`); registry-only CV established. |
| K01 / K01.1 / K01.2 | First calibration submission; pure NumPy/SciPy Efron Ridge Cox; human-readable plain-Python notebook; local clean 0.628566; **public 0.66**. |
| M6 / K02 | XGBoost AFT and pairwise/parametric candidates; K02 XGBoost AFT calibration; local clean 0.642866; **public 0.66**. |
| M7 / K03 | Domain generalization/robustness; K03 three-family equal-weight ECDF ensemble `ENS_K02_XGBCOX_RANK`; local clean 0.649927; **public 0.70 (rank 2068 reported)**. |
| M8B.1 series | Research-notebook vs submission-notebook separation; GPU research infrastructure, native runtime alignment, approved-model asset resolution, size hotfix; K03 retained. |
| M8C.1–M8C.4 | Clinical domain generalization, prior-regularized survival, uncertainty-aware ranking and temporal harmonization all below K03; no promotion. |
| M9.1–M9.3 | Foundation-augmented ensembles, variance reduction and complementary native models improved modestly but failed predeclared routes; negative screening; K03 retained. |
| M9.4A / M9.4A.1 / M9.4B | Rewritten candidate lock, fail-closed confirmation execution safety and single authorized confirmation batch; **K03 0.605684** vs challenger 0.604105; retained K03; confirmation consumed. |
| M10 | K03 interpretability and robustness audit: clinical baseline block dominant permutation importance; step-ECDF creates small new ties; robustness documented; production-ready with limitations. |
| M11 / K04 | Full-data refit of K03 architecture on 1,146 patients (606 events/540 censored); deterministic refit/parity; notebook `k04_full_data_three_family_ensemble.ipynb`. |
| K04.1 / K04.1a | Kaggle Native Runtime First Policy and registry-based native profile alignment; immutable deployment reference K04.1a; **public 0.70**. |
| M25A/B / K05 | Enhanced three-family `V4_N07` (M22 toxicity-burden B2; raw C7 unnormalized); full-data refit; human-readable release notebook; local development 0.652474; **public 0.70**; preserved as historical experimental calibration. |
| M25R / M25R.2 / M25R.3 | Independent first-principles audit; PriorMED P1/P2/P3 temporal eligibility verification (P3 cost ~0.00029, conditionally non-inferior); compact governance, release inventory and historical-snapshot verification recovery. |
| M26 | Time-dependent integrated pairwise survival ranking: negative/inconclusive result; no promotion. |
| M27A / M27A.R / M27B | Synthetic block-information statistical engine and independent statistical audit; targeted ECOG change correction negative (`M27B_COMPETITIVE_PRIORITY_NOT_SUPPORTED`). |
| M28 | Cross-fitted survival knowledge distillation: `M28_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`; high teacher-student fidelity did not translate into outcome gain. |
| M29 / M29.1 | Treatment-conditional survival learning; stress-inference integrity correction; corrected status `M29_1_CORRECTED_MULTIPLE_CANDIDATES_IDENTIFIED`: T01, T02, T05 pass Route A; matched treatment-stratified/within-treatment attribution negative; Route B/C unsupported. |
| **K06** | **Adopted release:** exact accepted T02 treatment-neutral architecture on all 1,146 patients; deterministic refit, treatment/P3 invariance, dual native-runtime compatibility, notebook/dynamic-cohort parity; `K06_READY_FOR_MANUAL_KAGGLE_EXECUTION`; **public 0.70**. |
| M30 / M30.1 | Public-notebook forensic audit and independent RMST12 reconstruction; all candidates failed routes (`M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`); bootstrap reporting correction left decision unchanged and added cross-report verifier. |
| M31A / M31B | Static audit of 3 public notebooks (LB0.71 source missing locally); LB0.74 materially non-transferable/leaderboard-entangled; independent study-specialized and multi-family challengers all negative (`M31B_NO_COMPETITIVE_ARCHITECTURE_IDENTIFIED`). |
| M32A / M32B | Foundation-model/dependency reassessment; TabPFN blocked, SurvivalPFN/TabICL/Mitra not justified; CatBoost/kernel campaign negative (`M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`). |
| M33A / M33B | Outcome-blind cross-modal temporal information discovery identified distinct representations; incremental survival correction did not generalize beyond K06 (`M33B_DISTINCT_INFORMATION_WITHOUT_COMPETITIVE_GAIN`). |
| M34A / M34A.1 | Faithful audit of the public 0.74 reference: compliance/authorization blocked (`M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION`), no K07 generated; M34A.1 Kaggle runtime preflight diagnostic created for pending Owner discovery (`M34A_1_READY_FOR_KAGGLE_DISCOVERY`). |

### 5.2 Additional completed research branches (negative/blocked/diagnostic)

- **M12A / M12A.1** — external-data feasibility audit and authoritative semantic corrections for `CTCCOUNT`/`CTCSOC`/`CTCHLG` (CTCAE Grade ≥3 observation-window aggregates), `RADIOLOC` categories and permanent confidentiality/external-data governance (ADR-060). **M12B** survival-aware augmentation negative screening. **M12C** external E03 incompatibility and clinical representation recovery no route.
- **M13** multi-horizon/censoring-aware survival learning negative screening.
- **M14A / M14B** external cohort feasibility (PHILA/T-DXd/Maribor) and supervised transfer learning negative screening.
- **M15** cross-fitted concordance stacking/registry specialization negative screening.
- **M16 / M16.1 / M16.2** empirical-Bayes measurement reconstruction and screening, independent EB and kernel/multiview survival learning negative/blocked.
- **M17A** targeted CDK4/6 external dataset qualification not feasible/blocked.
- **M18D** local public notebook availability and static audit: reference-only, rejected for direct adoption.
- **M18** strategic reset / domain-shift-aware learning: `M18_NO_QUALIFIED_RESEARCH_DIRECTION`.
- **M19 / M19R** asymmetric feature-specialized ensembles and residual learning negative; independent scientific review produced ranked hypotheses and validation critique.
- **M20** pair-stratified ranking and validation-protocol revision: negative screening; M18.1 comparison-matrix erratum.
- **M21 / M21.1 / M21.1a / M21.2** anonymous phenotype representations negative; regularization/categorical decomposition promising mechanism; erratum preserved; explicit complementarity ranking negative.
- **M22 / M22.1** prevalence-aware toxicity representation promising (B02_BURDEN mechanism qualified; later adopted into K05/K06 B2); documentation comparator erratum.
- **M23 / M23.1 / M23.1a** score normalization/integration promising (`V4_N07`/`V4_N08`); leaderboard-plausibility/temporal/domain-shift audit identified distinct transfer hypothesis; statistical corrections preserved conclusions.
- **M24A / M24B** registry QRS/PR recovery negative; trial-oriented distributionally robust learning diagnostic-only.
- **M25B.1** release-inventory isolation and historical verification regression repair; release paths under `notebooks/releases/`.
- **M27A.R** independent statistical inference audit and calibration review.

---

## 6. Repository map

| Path | Contents |
|---|---|
| `AGENTS.md` | Compact operational governance contract (authoritative). |
| `docs/STATUS.md` | Current project state (top block: M34A.1) and preserved milestone records. |
| `docs/COMPETITION.md` | Competition, metric and data contract. |
| `docs/ARCHITECTURE.md`, `docs/VALIDATION.md` | Technical architecture and validation/metric contracts (historical detail preserved with current pointers). |
| `docs/DECISIONS.md`, `docs/EXPERIMENTS.md`, `docs/ROADMAP.md` | ADR register, experiment records and roadmap. |
| `docs/GOVERNANCE.md`, `docs/PROJECT_MAP.md` | Detailed governance and authoritative navigation/reading paths. |
| `configs/` | Locked configs per milestone; live notebook inventory `configs/notebook_release_registry.json`; native runtime registry `configs/kaggle_native_runtime_profile_registry.json`. |
| `src/novartis_pfs/` | Authoritative Python package: data/features/validation, modeling, deployment pipelines (`deployment/k06_*`), campaign packages (`m*`), governance validators. |
| `notebooks/releases/` | Current governed release notebooks (`k06_treatment_neutral_ensemble.ipynb`, historical `k05_enhanced_three_family_ensemble.ipynb`, research diagnostic `m34a_1_kaggle_runtime_preflight.ipynb`). |
| `notebooks/` | Frozen historical K01–K04.1a notebooks. |
| `notebooks/research/` | Research-only notebooks (never submitted). |
| `reports/` | Aggregate-only evidence; K06 evidence in `K06_treatment_neutral_release_readiness.md` and `k06_*`. |
| `data/` | Local competition data (19 CSVs, tracked unchanged; never redistribute). |
| `artifacts/`, `experiments/`, `other/` | Ignored local private artifacts/experiments/third-party reference material; not committed. |
| `tests/` | Regression, metric, leakage, determinism, submission-contract, privacy and governance tests. |

---

## 7. Setup, usage and verification

Local environment used for research/reproduction (CPU-first; Python 3.13; pinned in `pyproject.toml`):

```bash
uv venv --python /usr/bin/python3.13 .venv
uv pip install --python .venv/bin/python -e ".[test]"
```

Common checks:

```bash
.venv/bin/novartis-pfs --version
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_project_governance.py
```

K06 production/verification entry points:

```bash
.venv/bin/python scripts/generate_k06_notebook.py
.venv/bin/python scripts/verify_k06_parity.py
.venv/bin/python scripts/audit_k06_release.py
```

Do not execute the K06 notebook locally on competition data to regenerate submitted outputs outside the authorized release process; Owner manually runs `notebooks/releases/k06_treatment_neutral_ensemble.ipynb` in Kaggle with CPU, Internet off, empty Install dependencies and the competition dataset attached.

---

## 8. Governance, privacy and compliance summary

- **Roles:** Owner authorizes milestones/submissions and manually executes Kaggle notebooks; Architect sets specifications/reviews evidence read-only; Executor implements locally, records aggregate evidence, commits and pushes authorized artifacts.
- **Data privacy:** raw data and patient-level derived artifacts stay in the Owner-approved local environment/private repository; committed reports are aggregate-only with no patient identifiers. Masked codes are opaque; no identity inference, de-identification attempts, external linkage or test-label reconstruction.
- **Historical preservation:** accepted historical configs, reports, notebooks, raw CSVs and M3 artifacts are immutable; historical-snapshot verification is separated from live release verification via `configs/m25r_3_historical_migration.json` and explicit migration entries.
- **Notebook governance:** research notebooks live under `notebooks/research/`; production/research diagnostics use `notebooks/releases/`; all tracked notebooks must match `configs/notebook_release_registry.json` exactly. Notebooks must be deterministic, human-readable plain Python with no encoded/compressed payloads, runtime reconstruction, `exec()`, runtime pip installs or local project imports.
- **External data/models:** require published-rule/license/competition-use/independence/privacy clearance, Architect review and explicit Owner authorization; none are used by K06.
- **CPU/GPU:** current operational policy is CPU-only for local work; K06 requires CPU only and no GPU/CUDA/Torch/TensorFlow dependencies. `Kaggle Native Runtime First Policy` (`configs/kaggle_native_runtime_profile_registry.json`) remains permanent.
- **Reproducibility:** hypotheses, candidate IDs, configs, folds, metrics, guardrails and budgets are locked before execution; failed/negative/inconclusive results are reported honestly; cross-report numerical consistency is verified.

Key governance references: `AGENTS.md`, `docs/GOVERNANCE.md`, `docs/PROJECT_MAP.md`, `docs/DECISIONS.md` (ADR-001–ADR-112), `reports/m25r_3_governance_and_regression_recovery.md`.

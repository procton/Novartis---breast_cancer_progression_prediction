# M30 — Competitive Reference Reconstruction and Independent Model Diversification

**Final scientific status:** `M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED` · Date 2026-12-30

- Starting checkpoint: `da9f176ec6bbfd71c3d5efeed8471d5756550171`
- Config file SHA-256: `8ce35b6b47892428bc3dbf41d2d110eba8d760f6a0a0d43b7cd9caf7685cb2da` · Experiment fingerprint: `b60cc703b3fe885f3926069f046566429aafe6a6425bfb73c4e4b4489c34cf2d`
- Implementation combined SHA-256: `9242ebf8a8696aea220f5bf9be97720910545ade7d97570de0f2658e21c5fb5d`
- Scope: bounded CPU-only frozen 974-patient M3 development partition (515 events/459 censored), all 15 frozen outer folds, all 45 accepted stress states (clean + 44 stresses) plus validation-only treatment-feature ablation diagnostic; no confirmation/hidden-test access, external patient data, new dependencies/install, environment changes, GPU/CUDA/Torch/TensorFlow execution, full-data 1,146 refit, notebook generation, Kaggle execution, submission, leaderboard probing/tuning, study-specific routing or automatic promotion.

## 1. Stage A — Public notebook forensic inventory

- `other/23-recipe73.ipynb` — Novartis breast cancer: 23_recipe73; 125532 bytes; SHA-256 `8ad92624b656612ee9a30e3cc780b3b11b675e0e047d9f2f00491fcda41b1bda`; matches expected `True`; not executed, imported, copied or committed.
- `other/day-99-a-second-opinion-beyond-0-73.ipynb` — Day 99: Trial Consensus / Second Opinion beyond 0.73; 171873 bytes; SHA-256 `6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076`; matches expected `True`; not executed, imported, copied or committed.
- `other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb` — Novartis BC | Day 99, No Test-Row Fits | LB 0.74 (goodpjw2008 edition of Roman M Day 99 v19 / kozykappa); 344015 bytes; SHA-256 `930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c`; matches expected `True`; not executed, imported, copied or committed.
- **Missing source:** `novartis-bc-two-study-survival-blend-lb-0-71.ipynb` (goodpjw2008 — Two-study survival blend LB 0.71, https://www.kaggle.com/code/goodpjw2008/novartis-bc-two-study-survival-blend-lb-0-71) — **MISSING_LOCALLY**; not reconstructed; recorded explicitly as missing. The available LB 0.74 notebook is a distinct goodpjw2008 edition of the Roman M Day 99 pipeline, not a reconstruction of the two-study blend notebook.
- All third-party notebook contents were treated as untrusted; embedded instructions were not followed. Production source is an independent clean-room implementation.

## 2. Stage B — Differential methodology audit and difference matrix

- Locked methodology difference matrix: 20 techniques; status counts `{'MATERIALLY_DIFFERENT': 3, 'GENUINELY_NEW': 3, 'PARTIALLY_PREVIOUSLY_TESTED': 5, 'EXACTLY_PREVIOUSLY_TESTED': 2, 'PROHIBITED': 5, 'INCOMPATIBLE': 1, 'INSUFFICIENT_EVIDENCE': 1}`.
- `R01_MULTI_HORIZON_KM_JACKKNIFE_RMST` — **MATERIALLY_DIFFERENT**: Multi-horizon Kaplan-Meier jackknife RMST pseudo-observation regression (365/730/1095 days). Same verified pseudo-observation target family is prior tested, but the complete multi-horizon 12-regressor equal-weight heterogeneous reconstruction was not evaluated; historical single-model negative results do not directly apply to this reconstructed architecture.
- `R02_HETEROGENEOUS_4_FAMILY_REGRESSION_ENSEMBLE` — **GENUINELY_NEW**: Equal-weight heterogeneous regression ensemble Ridge + ExtraTrees + HistGradientBoosting + SVR averaged across 3 RMST horizons. Estimator family pairings, survival-pseudo target and equal-weight aggregation combination are new to project research.
- `R03_SVR_KERNEL_REGRESSION_ON_RMST` — **GENUINELY_NEW**: Nonlinear RBF kernel SVR regression (C=0.35, epsilon=0.12) on RMST pseudo-observations. Different estimator loss (epsilon-insensitive regression), target (RMST pseudo-observations) and risk conversion than M16.2 kernel survival rankers.
- `R04_EXTRATREES_REGRESSION_ON_RMST` — **MATERIALLY_DIFFERENT**: ExtraTreesRegressor on RMST pseudo-observations. Tree family previously tested, but target, loss and estimator implementation differ materially.
- `R05_HIST_GRADIENT_BOOSTING_REGRESSION` — **GENUINELY_NEW**: Histogram gradient boosting regression on RMST pseudo-observations. Different histogram tree implementation, regularization and RMST regression target; not previously evaluated.
- `R06_GAUSSIAN_PROBIT_RANK_AGGREGATION` — **PARTIALLY_PREVIOUSLY_TESTED**: Gaussian/probit aggregation of normalized risk rankings with finite endpoint protection. Gaussian/probit normalization and rank transforms were tested as preprocessing/normalization mechanisms, but not as this fixed equal-weight component aggregation with explicit training-reference ECDF and deterministic epsilon=1e-4 endpoint protection.
- `R17_M16_2_APPROXIMATED_PUBLIC_KERNEL_RECIPES` — **INSUFFICIENT_EVIDENCE**: M16.2 approximated public polynomial/RBF/additive kernel and opposition-rank recipe components. Exact public implementation was not faithfully reconstructed; historical M16.2 negative result cannot settle the exact public recipe hypothesis, but public recipe also contains prohibited leakage/leaderboard components for many parts.
- Rejected/prohibited external behaviors: public-leaderboard-solved weights (including negative coefficients), live trial transductive Gibbs/SLSQP weight solver, test-cohort rank/percentile normalization, test-row fitted students, masked-code identity inference, P3-linked PriorMED response/reason use, runtime pip wheel installation and blocked external checkpoints. None were reproduced in selectable candidates.

## 3. Stage C — Primary reconstruction and numerical/integrity verification

- Verified source methodology: public `ProgressionFreeTime` uses landmark-relative times `max(PROGRESSDAY-99,0)`, horizons 365/730/1095, Kaplan-Meier jackknife RMST pseudo-observations `(n*RMST_full-(n-1)*RMST_without_i)/h` with no clipping, training-only 15% support/constant removal/1st-99th percentile clipping/median imputation/standardization, and 12 regressors Ridge(alpha=25.0), ExtraTreesRegressor(160, min_samples_leaf=10, max_features=0.7, random_state=19+j), HistGradientBoostingRegressor(max_iter=130,max_leaf_nodes=7,min_samples_leaf=25,learning_rate=0.04,l2_regularization=7.0,random_state=19+j), SVR(C=0.35,epsilon=0.12).
- Independent implementation: `src/novartis_pfs/m30/`; fold-local outer-training/inner-training fits; inner 3-fold cross-fitted training-reference ECDF per regressor; no validation outcomes in targets/references/preprocessing; no self-target exposure; per-row deterministic transforms; no clipping of RMST pseudo-observations; risk direction higher=greater risk via ECDF of negative predicted pseudo-RMST.
- Representations: F1_COMPACT (30 columns), F2_SHARED_TRANSFER (146 P3 columns), F3_PUBLIC_REFERENCE_SAFE (48 columns: 30 safe public landmark features + 18 public physiology features; public linked PriorMED feature `pd` excluded under P3; unified non-study-specific view; no masked identity inference).
- Worker runtime: main `.venv` lacks scikit-learn (no installation/environment change performed); existing unchanged local CPU interpreter `experiments/local/m8a/venv/bin/python` used with sklearn 1.8.0; worker imports only numpy/pandas/scipy/sklearn + pure M30 rmst module; torch/tensorflow/xgboost attestations False; no estimator substitution.
- RMST numerical verification: 7 checks, failed `[]`, status **PASS** (KM oracle, naive leave-one-out, ties/censoring/boundaries/truncation/landmark, preprocessing/constant/missing/unsupported/finite, row-order/batch invariance, deterministic equal weights, probit endpoints, fold-local isolation, cross-fitting partitions, dispatch fail-closed/mutation).
- Reference verification: **PASS**; REF_K05_P3 clean `0.6521840059161509` (Δ `0.000e+00`); REF_K06 clean `0.6537023243669238` (Δ `0.000e+00`); M29.1 oracle checked 15 folds, max all-45-state prediction diffs `{'REF_K05_P3': 0.0, 'REF_K06': 0.0}`.
- Scenario dispatch verification: **PASS**; 2025 fold×state×representation records checked independently; fail-closed explicit frames; mutation probe detects clean-frame substitution for genuinely changed scenarios.

## 4. Clean 15-fold comparison (all 12 locked rows; primary comparator REF_K06)

| Row | Candidate | Clean C | Δ vs REF_K06 | Δ vs REF_K05_P3 | Positive repeats vs K06 | Nonneg folds vs K06 | Mean transfer | Transfer Δ vs K06 | Worst frozen Δ vs K06 | Mean schedule Δ vs K06 | Route A | Route B | Route C |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | `REF_K05_P3` | 0.652184005916 | -0.001518318451 | +0.000000000000 | 0 | 7 | 0.648423570046 | +0.000000000000 | +0.000000000000 | +0.000000000000 | REF/DIAG | REF/DIAG | NOT_ELIGIBLE/REF |
| 2 | `REF_K06` | 0.653702324367 | +0.000000000000 | +0.001518318451 | 0 | 15 | 0.649726871383 | +0.000000000000 | +0.000000000000 | +0.000000000000 | REF/DIAG | REF/DIAG | NOT_ELIGIBLE/REF |
| 3 | `RMST12_COMPACT` | 0.640234467087 | -0.013467857280 | -0.011949538830 | 0 | 1 | 0.638915665802 | -0.010811205581 | -0.012058256379 | -0.013004299796 | False | False | NOT_ELIGIBLE/REF |
| 4 | `RMST12_TRANSFER` | 0.626680582739 | -0.027021741628 | -0.025503423178 | 0 | 1 | 0.625567819242 | -0.024159052141 | -0.036619830511 | -0.024065629256 | False | False | NOT_ELIGIBLE/REF |
| 5 | `RMST12_PUBLIC_SAFE` | 0.632498234239 | -0.021204090128 | -0.019685771677 | 0 | 4 | 0.631772290071 | -0.017954581312 | -0.022545432677 | -0.019328240069 | False | False | NOT_ELIGIBLE/REF |
| 6 | `RMST12_PUBLIC_SAFE_PROBIT` | 0.633745362195 | -0.019956962172 | -0.018438643722 | 0 | 4 | 0.632282747905 | -0.017444123477 | -0.020945500942 | -0.018890839152 | False | False | NOT_ELIGIBLE/REF |
| 7 | `ENS_K05_RMST_COMPACT` | 0.652140118239 | -0.001562206128 | -0.000043887677 | 1 | 6 | 0.649206708418 | -0.000520162965 | -0.000573963168 | -0.001163589581 | False | False | False |
| 8 | `ENS_K05_RMST_TRANSFER` | 0.649741206685 | -0.003961117682 | -0.002442799231 | 0 | 4 | 0.646661559300 | -0.003065312083 | -0.003258976414 | -0.003260379566 | False | False | False |
| 9 | `ENS_K05_RMST_PUBLIC` | 0.651878820594 | -0.001823503773 | -0.000305185322 | 0 | 5 | 0.648695829317 | -0.001031042066 | -0.001019088172 | -0.001221850820 | False | False | False |
| 10 | `ENS_K06_RMST_COMPACT` | 0.653093006369 | -0.000609317998 | +0.000909000453 | 1 | 6 | 0.650209660533 | +0.000482789150 | +0.000530882658 | -0.000235572459 | False | False | False |
| 11 | `ENS_K06_RMST_TRANSFER` | 0.651263957555 | -0.002438366812 | -0.000920048361 | 0 | 4 | 0.648054892229 | -0.001671979154 | -0.001954163563 | -0.001857224028 | False | False | False |
| 12 | `ENS_K06_RMST_PUBLIC` | 0.653024317239 | -0.000678007128 | +0.000840311323 | 1 | 7 | 0.649893176444 | +0.000166305061 | +0.000612648440 | -0.000002642614 | False | False | False |

| Candidate | Comparator | Clean Δ | 95% CI | Transfer mean Δ | 95% CI | Spearman | Pair disagreement | Recovered/Lost net eq |
|---|---|---:|---|---:|---|---:|---:|---:|
| `RMST12_COMPACT` | `REF_K05_P3` | -0.011949538830 | [-0.024347799410, -0.000358062885] | -0.011949538830 | [-0.020889812741, +0.001331022754] | 0.872971 | 0.150646 | -2207.5 |
| `RMST12_COMPACT` | `REF_K06` | -0.013467857280 | [-0.026462449418, -0.001206382900] | -0.013467857280 | [-0.023029683176, +0.000519961828] | 0.862381 | 0.156808 | -2488.5 |
| `RMST12_TRANSFER` | `REF_K05_P3` | -0.025503423178 | [-0.038076368244, -0.012452524970] | -0.025503423178 | [-0.034249530675, -0.011063975691] | 0.842527 | 0.163347 | -4684.5 |
| `RMST12_TRANSFER` | `REF_K06` | -0.027021741628 | [-0.040299166195, -0.013417052587] | -0.027021741628 | [-0.036063395719, -0.012356317144] | 0.838388 | 0.167215 | -4965.5 |
| `RMST12_PUBLIC_SAFE` | `REF_K05_P3` | -0.019685771677 | [-0.033266167664, -0.005822233301] | -0.019685771677 | [-0.028263766704, -0.004166925908] | 0.824656 | 0.178880 | -3617.5 |
| `RMST12_PUBLIC_SAFE` | `REF_K06` | -0.021204090128 | [-0.035423675093, -0.007114615725] | -0.021204090128 | [-0.030091427626, -0.004896338119] | 0.814399 | 0.184590 | -3898.5 |
| `RMST12_PUBLIC_SAFE_PROBIT` | `REF_K05_P3` | -0.018438643722 | [-0.032060355809, -0.004673103009] | -0.018438643722 | [-0.027775083874, -0.003426165353] | 0.824103 | 0.177093 | -3389.0 |
| `RMST12_PUBLIC_SAFE_PROBIT` | `REF_K06` | -0.019956962172 | [-0.033879775319, -0.005822843334] | -0.019956962172 | [-0.029481446491, -0.004351889866] | 0.814102 | 0.182722 | -3670.0 |
| `ENS_K05_RMST_COMPACT` | `REF_K05_P3` | -0.000043887677 | [-0.003510474113, +0.003198045306] | -0.000043887677 | [-0.002181234946, +0.003663416522] | 0.990989 | 0.037284 | -7.5 |
| `ENS_K05_RMST_COMPACT` | `REF_K06` | -0.001562206128 | [-0.006219728899, +0.002860701368] | -0.001562206128 | [-0.004910785636, +0.003767611369] | 0.982133 | 0.052665 | -288.5 |
| `ENS_K05_RMST_TRANSFER` | `REF_K05_P3` | -0.002442799231 | [-0.006028488748, +0.001154178002] | -0.002442799231 | [-0.004715780311, +0.001276367708] | 0.989114 | 0.040395 | -441.0 |
| `ENS_K05_RMST_TRANSFER` | `REF_K06` | -0.003961117682 | [-0.008556890564, +0.000492186960] | -0.003961117682 | [-0.007318173208, +0.000857793107] | 0.981798 | 0.053728 | -722.0 |
| `ENS_K05_RMST_PUBLIC` | `REF_K05_P3` | -0.000305185322 | [-0.004054932608, +0.003662733884] | -0.000305185322 | [-0.002773640430, +0.003636566042] | 0.987841 | 0.043931 | -52.0 |
| `ENS_K05_RMST_PUBLIC` | `REF_K06` | -0.001823503773 | [-0.006676199397, +0.002978073813] | -0.001823503773 | [-0.005599405329, +0.003387650165] | 0.978887 | 0.057929 | -333.0 |
| `ENS_K06_RMST_COMPACT` | `REF_K05_P3` | +0.000909000453 | [-0.002866454330, +0.004522369283] | +0.000909000453 | [-0.001587082601, +0.005028062205] | 0.987099 | 0.044487 | +169.5 |
| `ENS_K06_RMST_COMPACT` | `REF_K06` | -0.000609317998 | [-0.004136560108, +0.002659044623] | -0.000609317998 | [-0.002634141141, +0.003376116398] | 0.990438 | 0.038951 | -111.5 |
| `ENS_K06_RMST_TRANSFER` | `REF_K05_P3` | -0.000920048361 | [-0.005100437078, +0.003219841684] | -0.000920048361 | [-0.004014483208, +0.003317683247] | 0.983889 | 0.048977 | -165.0 |
| `ENS_K06_RMST_TRANSFER` | `REF_K06` | -0.002438366812 | [-0.006030539587, +0.001373236042] | -0.002438366812 | [-0.004760127083, +0.001374694159] | 0.988991 | 0.041409 | -446.0 |
| `ENS_K06_RMST_PUBLIC` | `REF_K05_P3` | +0.000840311323 | [-0.003331493774, +0.005328657371] | +0.000840311323 | [-0.002077779268, +0.005155677384] | 0.983977 | 0.050497 | +159.5 |
| `ENS_K06_RMST_PUBLIC` | `REF_K06` | -0.000678007128 | [-0.004513540757, +0.003202358292] | -0.000678007128 | [-0.003032589598, +0.003512205127] | 0.987447 | 0.045168 | -121.5 |

- Paired bootstrap B=2000, seed=3201, valid `2000/2000`; common patient-level resampling weights; fixed OOF predictions. Intervals exclude refitting, model-selection and population-transfer uncertainty; improvement frequencies are descriptive, not posterior probabilities.

## 5. Robustness, transfer-proxy, pseudo-domain and complementarity

- Evaluated all 45 accepted states (clean + 13 frozen + 6 M12C + 7 schedule + 4 M21 + 6 M22 toxicity + 8 held-out shift) validation-only with clean-fitted states; all eight M29.1 transfer-proxy scenarios reported separately; accepted M8C pseudo-domain diagnostics computed descriptively.
- Group scenario primaries, per-scenario deltas, rank stability, no-op scenarios and treatment-feature ablation diagnostic are in `reports/m30_robustness_results.json`, `reports/m30_transfer_proxy_results.json` and `reports/m30_complementarity.json`.
- Complementarity rows: 10 candidates × both references; metrics include within-fold Spearman/Kendall, disagreement fraction, recovered/lost/net equivalent pairs, disagreement-pair concordance, event/event and event/censor concordance, follow-up interval strata, missing-modality stability, treatment-feature ablation and transfer-proxy sensitivity.
- Component diagnostics: 3 representations × 15 folds; individual regressor, horizon mean, family mean, leave-one-regressor-out and leave-one-horizon-out descriptive C-indices recorded; no selection or additional ensembles constructed.

## 6. Predeclared routes and final status

- Primary comparator: `REF_K06` (accepted clean `0.6537023243669238` verified); secondary comparator: `REF_K05_P3` (accepted clean `0.6521840059161509` verified).
- Fixed thresholds: Route A `{'clean_delta_vs_k06_min': 0.002, 'positive_repeat_delta_min': 2, 'nonnegative_folds_min': 9, 'mean_transfer_proxy_delta_min': 0.0, 'worst_frozen_delta_min': -0.003, 'mean_schedule_delta_min': -0.002}`; Route B `{'clean_delta_vs_k06_min': -0.0015, 'mean_transfer_proxy_delta_min': 0.003, 'worst_frozen_delta_min': 0.0, 'mean_schedule_delta_min': 0.0, 'positive_transfer_proxy_repeat_delta_min': 2}`; Route C `{'clean_delta_vs_k06_min': 0.001, 'positive_repeat_delta_min': 3, 'mean_transfer_proxy_delta_min': 0.001, 'worst_frozen_delta_min': -0.002, 'require_positive_net_equivalent_pair_improvement': True, 'independent_component_disagreement_vs_k06_min': 0.05}` (ensembles only).
- Qualified Route A vs K06: `[]`; Route B: `[]`; Route C: `[]`; any route: `[]`.
- **Final scientific status: `M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`**. Thresholds were exploratory decision rules, not significance tests; failing them is not proof that the underlying hypothesis is false; no automatic promotion or production routing.

## 7. Runtime, memory, protected evidence and limitations

- CPU-only campaign wall `733.98 s` (budget 7200 s), peak main-process RSS `1074620` KiB (~`1.025` GiB; target 2.0 GiB, hard ceiling 10.0 GiB); stage/timing breakdown in `reports/m30_runtime_resources.json`; first-fold feasibility recorded before remaining folds.
- Protected evidence: **PASS**; raw CSV files `19/19` unchanged; private M9.4B hash-only artifacts `4/4`; third-party notebooks unchanged `True`; root submission absent `True`; report privacy scan clean `True`.
- All committed reports are aggregate-only with no patient identifiers; patient-level predictions/checkpoints live only under ignored `artifacts/m30/`.
- Limitations: registry development evidence only; repeated-fold dependence and accumulated development reuse; fixed-OOF bootstrap excludes refitting/selection/transfer uncertainty; registry-to-trial transportability remains the principal uncertainty; public leaderboard 0.70/0.86 referenced only as external context, never as tuning target; trial outcomes unavailable locally; no public notebook executed, imported or adopted; missing two-study LB 0.71 notebook not reconstructed.
- Stop after M30: no K07, full-data refit, Kaggle execution, submission, production routing or M31 without separate Owner authorization.


## 8. Final verification and disposition

- Focused M30 tests: `tests/test_m30_support.py` + `tests/test_m30_evidence.py` -> **15 passed, 0 failed, 0 skipped** in 4.11 s (CPU-only); includes config mutation guard, KM/RMST naive oracle checks, preprocessing/constant/missing/unsupported/finite/row-order/batch invariance, deterministic arithmetic/probit aggregation and endpoint stability, F3 P3/temporal checks, fail-closed scenario dispatch + clean-frame substitution mutation probe, worker environment/no-torch attestation and tiny synthetic worker job, deliverable/privacy/deterministic regeneration and historical protection checks.
- Complete local regression suite (`pytest -q`): **1003 passed, 0 failed, 0 skipped, 0 deselected** in 361.03 s (CPU-only; two pre-existing pandas `PerformanceWarning`s in M24B tests); `git diff --check` clean; dedicated project governance verifier PASS (protected evidence PASS, 19/19 raw CSVs, 4/4 private M9.4B hash-only, M30 deliverables 19/19 exact paths with 17/17 reports verified, 15 registered notebooks including three untracked third-party references).
- Protected historical evidence remains unchanged; third-party notebooks remain ignored/untracked in `other/` and were never executed/imported/copied; root `submission.csv` absent; all committed M30 reports aggregate-only with privacy scan clean; private patient-level predictions/checkpoints only under ignored `artifacts/m30/`.
- Starting checkpoint `da9f176ec6bbfd71c3d5efeed8471d5756550171`; commit and normal push to private `origin/master` performed after this report generation; final repository SHA is reported in the mission completion report. Stop after M30; no K07, full-data refit, Kaggle execution, submission, production routing or M31.

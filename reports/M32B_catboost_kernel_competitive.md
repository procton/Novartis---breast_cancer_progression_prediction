# M32B Native CatBoost Survival Learning and Competitive Kernel Reconstruction

**Final status:** `M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`
**Milestone:** M32B | **Date:** 2026-12-30 | **Starting checkpoint:** `ee1ec71ba31020c820522ec761c051a6fde02cf9`
**Config SHA-256:** `4892a0e66713b02d64ab1923bed425a7938fa035ac36df1c483ca2f15e0815ab` | **Experiment fingerprint:** `8be19d4d04a1820f18f810859826ef66e5d589f628cc9b218f061905d87f3e95` | **Implementation combined SHA-256:** `2bc1cd6afecbdf954b2d3ffffa647d8b515bf4bbd22c0f85cc98285cb171ade4`
**Aggregate-only registry development evidence; no patient identifiers.** Frozen 974-patient development partition (515 events / 459 censored), 15 outer folds, 3 inner folds, 45 states. No confirmation/hidden-test access, no full 1,146 refit, no GPU, no package installation, no LightGBM training, no notebook/Kaggle execution/submission, no automatic promotion. H3 TabPFN remains blocked and was not used.

## Executive assessment (candid)

1. **Did CatBoost outperform the matched XGBoost control?** CB_COX_NUMERIC clean `0.634774176394` vs CTRL_XGB_MATCHED `0.639281639320`, delta `-0.004507462926` (bootstrap 95% CI `[-0.013814736380, +0.005158351079]`) — No established improvement (point estimate negative; CI includes zero/threshold). CB_COX_CATEGORICAL vs XGBoost delta `-0.003610036944` (CI `[-0.012437211051, +0.005168389063]`) — No established improvement (point estimate negative; CI includes zero/threshold).
2. **Did native categorical handling help?** CB_COX_CATEGORICAL minus CB_COX_NUMERIC clean delta `+0.000897425983` (bootstrap 95% CI `[-0.010331251944, +0.012385956301]`; folds 6/9/0) — Native categorical handling did not establish a positive clean registry gain (bootstrap 95% CI includes zero or median delta non-positive).
3. **Did discrete hazard learning provide complementary signal?** CB_DISCRETE_HAZARD standalone clean `0.618971635171` (delta vs REF_K06 `-0.034730689196`); CB_SURVIVAL_TRIO clean `0.637564195447` (delta vs REF_K06 `-0.016138128920`; vs discrete hazard `+0.018592560276`). Candid answer: discrete hazard was the weakest CatBoost component and did not provide competitive complementary signal; the trio was far below K06.
4. **Did the materially different kernels improve over M16.2?** Poly3 `-0.002423936324` (CI `[-0.005571781188, +0.000466946595]`), RBF `-0.003165751011` (CI `[-0.006811772551, +0.000235890038]`), additive `-0.001264316577` (CI `[-0.006738223415, +0.004225049263]`) vs matched CTRL_KERNEL_M16 on identical F4/folds. Candid result: none of the three materially different public-style kernels improved over the matched M16.2-style poly2 control; all three point estimates are lower and all CIs include zero. Public kernel attribution still cannot be assumed.
5. **Did the independent CatBoost/kernel ensemble outperform K06?** INDEPENDENT_CB_KERNEL clean `0.643379207125`, delta vs REF_K06 `-0.010323117242` (CI `[-0.019620580923, -0.000500066764]`). Candid answer: **No** — the independent ensemble did not outperform K06 (point delta negative and clean bootstrap 95% CI strictly below zero); no automatic promotion.
6. **Did the fixed complementary ensemble improve K06?** K06_CB_KERNEL_COMPLEMENT clean `0.652863490922`, delta vs REF_K06 `-0.000838833445` (CI `[-0.003176024749, +0.001666726932]`; folds 4/10/1) — No established improvement (point estimate negative; CI includes zero/threshold). It did not improve on K06.
7. **Is any candidate scientifically suitable for K07 review?** Route A qualifiers: `[]`; Route B: `[]`; Route C: `[]`; final status `M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`. No automatic K07, promotion, or submission is authorized; any K07 review requires Architect/Owner decision and target numerical verification.
8. **Does LightGBM warrant a separate experiment?** Not within M32B (no training). The historical novelty review finds LightGBM was never evaluated and no project survival objective/native categorical work exists; a future separately authorized matched diagnostic (custom Cox gradient/Hessian or discrete hazard with native categorical handling vs XGBoost/CatBoost controls) is materially plausible but conditional on review. See `reports/m32b_lightgbm_novelty_review.md`.

## 1. Locked architecture, scope and identity
- **H1 CatBoost**: CB_COX_NUMERIC and CB_COX_CATEGORICAL on F2_COMPACT_NEUTRAL_TOX (34 raw fields); CB_AFT on F1_COMPACT_NEUTRAL (26); CB_DISCRETE_HAZARD on F2 with six intervals (0,90,180,365,540,730,1095]; CB_HORIZON on F1 with horizons 180/365/730. CatBoost worker is existing isolated local M8B CPU env (Python 3.12.12, catboost 1.2.10) with no installation/modification, task_type CPU, thread_count=1, allow_writing_files=False.
- **H2 kernels**: pure NumPy/SciPy public-style spectral kernel Cox on F4_KERNEL_PUBLIC_SAFE (44 public-safe neutral columns) with poly2 M16 control, poly3 g=0.5 l2=.02, RBF g=.2 l2=.004, additive-pair g=.5 l2=.015; public rank-Gaussian preprocessing eps1e-3/midrank/clip±4 and relative eigen threshold; M16 control uses M16-style preprocessing eps1e-6/no clip/absolute threshold 1e-8. XGBoost Cox matched control on F2 numeric one-hot.
- **Aggregation/normalization**: step-ECDF primary; CB_SURVIVAL_TRIO equal mean of categorical Cox/AFT/discrete hazard; KERNEL_COMPOSITE equal mean of poly3/RBF/additive; INDEPENDENT_CB_KERNEL 0.5/0.5; K06_CB_KERNEL_COMPLEMENT 0.75 step-normalized REF_K06 (M30 fold training-reference ECDF) + 0.25 INDEPENDENT_CB_KERNEL. No validation-batch fitting, no outcome tuning.
- **Owner runtime observation**: `OWNER_OBSERVED_IMPORT_COMPATIBILITY` (Python 3.13.18, CatBoost 1.2.10, LightGBM 4.6.0, XGBoost 3.4.1, sklearn 1.6.1, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, torch 2.11.0+cpu, CUDA unavailable; import checks PASS; tabpfn/tabicl/survivalpfn missing; Install dependencies empty). **Independent numerical compatibility status:** `NOT_ESTABLISHED_FUTURE_REQUIRED`; deployment parity NOT claimed. Historical runtime registry preserved byte-identical; additive companion `configs/kaggle_native_runtime_owner_observations.json` SHA-256 `6890442a8b36314617eece4307659fd9ca4443c2d6b01f9fcb0eb244c26402bf`.

## 2. Feature representations and temporal/P3 governance
| Representation | Columns | Blocks |
|---|---:|---|
| F1_COMPACT_NEUTRAL | 26 | clinical_baseline:19, ecog:7 |
| F2_COMPACT_NEUTRAL_TOX | 34 | clinical_baseline:19, ecog:7, toxicity:8 |
| F3_TRANSFER_NEUTRAL | 141 | clinical_baseline:19, clinical_enhancements:3, ecg:14, ecog:7, prior_med:18, prior_rad:16, prior_sur:6, qs1:15, qs2:10, vitals:33 |
| F4_KERNEL_PUBLIC_SAFE | 44 | public_safe:44 |

Every feature has source table/columns, temporal eligibility, semantic type, missingness handling, availability, treatment neutrality, historical difference and public correspondence metadata in `reports/m32b_feature_manifest.json`. F4 is the bounded 44-column public-kernel-safe space (no treatment, no P3-linked fields, no visit/acquisition/missingness proxies, no masked identity mapping, no leaderboard/test-row features). All preprocessing is training-only and fold-local. Synth-worker checks cover unseen categories, missing categoricals, numeric missingness, determinism, row-order and batch invariance; kernel preprocessing checks cover training-only references/order/batch invariance.

## 3. Reference reconstruction (Stage A, no refit)
| Reference | Clean C | Expected | Abs diff | Max fold diff vs M30 | Max scenario diff vs M30 |
|---|---:|---:|---:|---:|---:|
| REF_K06 | 0.653702324367 | 0.653702324367 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| REF_K05_P3 | 0.652184005916 | 0.652184005916 | 0.000e+00 | 0.000e+00 | 0.000e+00 |

All 15 outer folds and 45 states per reference verified from checksum-verified M30 checkpoints; patient/fold alignment and reference training-ECDF fingerprints verified; tolerance `1e-10`; status `PASS`. Reference transfer-proxy means: REF_K06 `0.649726871383`, REF_K05_P3 `0.648423570046`; worst frozen REF_K06 `0.647190002612` (`S05d_longitudinal_absent`), REF_K05_P3 `0.645394538535`; schedule means `0.651967869155` / `0.650634518197`.

## 4. Objective, integrity and numerical verification
- **CatBoost verification** (`reports/m32b_catboost_objective_verification.json`): `PASS`. Worker env Python `3.12.12`, catboost module/distribution `1.2.10/1.2.10`, NumPy `2.5.5`, pandas `2.3.3`, SciPy `1.18.1`, CPU; no installation. Synthetic Cox/AFT/hazard/horizon/categorical checks PASS; risk correlations 0.9447/0.9526/0.8303/0.9320; determinism/row-order/batch max diffs `0.0e+00`/`0.0e+00`/`0.0e+00`; `catboost_info` absent.
- **Kernel verification** (`reports/m32b_kernel_objective_verification.json`): `PASS`. Cox finite-difference max error `4.364e-10`, pairwise `6.485e-11`; basis reconstruction diff `1.332e-14`; out-of-sample centering diff `2.220e-16`; public vs M16 preprocessing max diff `0.152346`; all kernel PSD checks PASS.
- **Inner cross-fit integrity** (`reports/m32b_inner_crossfit_integrity.json`): `PASS`; 10 raw components × 15 folds × 3 inner folds; outer isolation `True`; self-target exposure prevented; confirmation excluded.
- **Independent numerical oracle** (embedded in `reports/m32b_inner_crossfit_integrity.json` under `independent_numerical_verification`): `PASS`; 10800 fold-score cells checked, max C diff `0.000e+00`, 122 bootstrap intervals checked, max field diff `0.000e+00`, independent valid replicates `2000`.
- **Cross-report consistency** (`reports/m32b_cross_report_consistency.json`): `PASS`; failures `[]`.

## 5. Complete sixteen-row clean performance comparison
| Row | Candidate | Clean C | Delta vs REF_K06 | Delta vs REF_K05_P3 | Mean transfer proxy | Positive clean repeats vs K06 | Nonnegative folds vs K06 | Worst frozen delta vs K06 | Mean schedule delta vs K06 | Route A | Route B | Route C |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | REF_K06 | 0.653702324367 | +0.000000000000 | +0.001518318451 | 0.649726871383 |  |  | NA | NA | REFERENCE | REFERENCE | REFERENCE |
| 2 | REF_K05_P3 | 0.652184005916 | -0.001518318451 | +0.000000000000 | 0.648423570046 | 0 | 7 | NA | NA | REFERENCE | REFERENCE | REFERENCE |
| 3 | CTRL_XGB_MATCHED | 0.639281639320 | -0.014420685047 | -0.012902366596 | 0.637190612117 | 0 | 1 | NA | NA | CONTROL | CONTROL | CONTROL |
| 4 | CB_COX_NUMERIC | 0.634774176394 | -0.018928147973 | -0.017409829522 | 0.633391321634 | 0 | 3 | -0.016451838282 | -0.017653329946 | False | False | False |
| 5 | CB_COX_CATEGORICAL | 0.635671602377 | -0.018030721990 | -0.016512403539 | 0.633441989148 | 0 | 2 | -0.016495630615 | -0.017492746803 | False | False | False |
| 6 | CB_AFT | 0.632073779039 | -0.021628545328 | -0.020110226877 | 0.629690337257 | 0 | 1 | -0.021218183967 | -0.022177981447 | False | False | False |
| 7 | CB_DISCRETE_HAZARD | 0.618971635171 | -0.034730689196 | -0.033212370745 | 0.617836982247 | 0 | 0 | -0.031462038296 | -0.033609645682 | False | False | False |
| 8 | CB_HORIZON | 0.647975378123 | -0.005726946244 | -0.004208627793 | 0.645768896071 | 0 | 3 | -0.006968709271 | -0.004900266019 | False | False | False |
| 9 | CTRL_KERNEL_M16 | 0.631604172389 | -0.022098151978 | -0.020579833527 | 0.631621104998 | 0 | 4 | NA | NA | CONTROL | CONTROL | CONTROL |
| 10 | KERNEL_POLY3 | 0.629180236065 | -0.024522088302 | -0.023003769851 | 0.629826726450 | 0 | 1 | -0.035389939155 | -0.021463862731 | False | False | False |
| 11 | KERNEL_RBF | 0.628438421378 | -0.025263902989 | -0.023745584538 | 0.629150153934 | 0 | 2 | -0.036977618869 | -0.023175223656 | False | False | False |
| 12 | KERNEL_ADDITIVE | 0.630339855811 | -0.023362468556 | -0.021844150105 | 0.629752098866 | 0 | 4 | -0.033024354340 | -0.022471446898 | False | False | False |
| 13 | CB_SURVIVAL_TRIO | 0.637564195447 | -0.016138128920 | -0.014619810469 | 0.635550487993 | 0 | 2 | -0.014873620991 | -0.015864139874 | False | False | False |
| 14 | KERNEL_COMPOSITE | 0.630163027431 | -0.023539296936 | -0.022020978486 | 0.630209832990 | 0 | 3 | -0.034595733341 | -0.021677520235 | False | False | False |
| 15 | INDEPENDENT_CB_KERNEL | 0.643379207125 | -0.010323117242 | -0.008804798791 | 0.640835149100 | 0 | 3 | -0.012586216613 | -0.010103464867 | False | False | False |
| 16 | K06_CB_KERNEL_COMPLEMENT | 0.652863490922 | -0.000838833445 | +0.000679485006 | 0.649486070589 | 0 | 5 | +0.000162334974 | -0.000583601361 | False | False | False |

Full per-fold/repeat scores are in `reports/m32b_cv_results.json`; full comparison CSV is `reports/m32b_candidate_comparison.csv`.

## 6. Fold/repeat consistency and paired bootstrap (B=2000, seed=3201)
| Candidate | Comparator | Clean delta | 95% CI low | 95% CI high | Repeat deltas (2027/2028/2029) | Fold W/L/T | Transfer mean delta | Transfer 95% CI | Spearman | Pair disagreement | Net equiv pairs |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| CTRL_XGB_MATCHED | REF_K06 | -0.014420685047 | -0.023910821056 | -0.004925917740 | -0.014331/-0.015203/-0.013729 | 1/14/0 | -0.012536259266 | [-0.021243560313, -0.004144342574] | 0.917228 | 0.122646 | -2663.0 |
| CTRL_XGB_MATCHED | REF_K05_P3 | -0.012902366596 | -0.022918352856 | -0.002820284816 | -0.012865/-0.013450/-0.012392 | 2/13/0 | -0.011232957929 | [-0.020484508695, -0.001933957809] | 0.910417 | 0.127158 | -2382.0 |
| CB_COX_NUMERIC | REF_K06 | -0.018928147973 | -0.031079922004 | -0.007565848709 | -0.019942/-0.018087/-0.018756 | 3/12/0 | -0.016335549749 | [-0.026647089550, -0.006479132143] | 0.866343 | 0.159707 | -3454.5 |
| CB_COX_NUMERIC | REF_K05_P3 | -0.017409829522 | -0.029513838708 | -0.005489180147 | -0.018476/-0.016334/-0.017419 | 2/13/0 | -0.015032248412 | [-0.025981967411, -0.004243020977] | 0.856107 | 0.165079 | -3173.5 |
| CB_COX_CATEGORICAL | REF_K06 | -0.018030721990 | -0.028644975613 | -0.007997171687 | -0.019615/-0.014979/-0.019498 | 2/13/0 | -0.016284882235 | [-0.025866551156, -0.007293726006] | 0.876904 | 0.148559 | -3350.5 |
| CB_COX_CATEGORICAL | REF_K05_P3 | -0.016512403539 | -0.027576718007 | -0.005756559922 | -0.018149/-0.013226/-0.018162 | 2/13/0 | -0.014981580898 | [-0.025112616737, -0.005305127767] | 0.870770 | 0.153000 | -3069.5 |
| CB_AFT | REF_K06 | -0.021628545328 | -0.034865390164 | -0.009138012506 | -0.023621/-0.019535/-0.021730 | 1/14/0 | -0.020036534126 | [-0.031750585877, -0.008931697054] | 0.874323 | 0.149415 | -3978.5 |
| CB_AFT | REF_K05_P3 | -0.020110226877 | -0.033501212264 | -0.007567214753 | -0.022155/-0.017782/-0.020393 | 1/14/0 | -0.018733232789 | [-0.030451715418, -0.007278611483] | 0.866210 | 0.154624 | -3697.5 |
| CB_DISCRETE_HAZARD | REF_K06 | -0.034730689196 | -0.049938596998 | -0.018923382973 | -0.030102/-0.035634/-0.038456 | 0/15/0 | -0.031889889136 | [-0.046344716743, -0.017150212705] | 0.786798 | 0.199154 | -6387.0 |
| CB_DISCRETE_HAZARD | REF_K05_P3 | -0.033212370745 | -0.048258417624 | -0.017199330476 | -0.028636/-0.033882/-0.037120 | 0/15/0 | -0.030586587800 | [-0.045311955237, -0.015317543148] | 0.778419 | 0.202200 | -6106.0 |
| CB_HORIZON | REF_K06 | -0.005726946244 | -0.015439108002 | +0.003954986313 | -0.008382/-0.004456/-0.004343 | 3/12/0 | -0.003957975312 | [-0.012714737826, +0.004799634627] | 0.899500 | 0.132317 | -1045.0 |
| CB_HORIZON | REF_K05_P3 | -0.004208627793 | -0.014371890497 | +0.005520393841 | -0.006916/-0.002703/-0.003006 | 5/10/0 | -0.002654673975 | [-0.011609035580, +0.006207754653] | 0.893417 | 0.136709 | -764.0 |
| CTRL_KERNEL_M16 | REF_K06 | -0.022098151978 | -0.036610016762 | -0.006388622941 | -0.020842/-0.023491/-0.021961 | 4/11/0 | -0.018105766385 | [-0.030382232352, -0.005242144417] | 0.807463 | 0.191031 | -4077.0 |
| CTRL_KERNEL_M16 | REF_K05_P3 | -0.020579833527 | -0.034864046757 | -0.005185424332 | -0.019377/-0.021739/-0.020624 | 3/12/0 | -0.016802465048 | [-0.029226828578, -0.003756320221] | 0.801711 | 0.192099 | -3796.0 |
| KERNEL_POLY3 | REF_K06 | -0.024522088302 | -0.039237650140 | -0.009013912822 | -0.023439/-0.025748/-0.024380 | 1/14/0 | -0.019900144933 | [-0.032386567957, -0.006667403616] | 0.804571 | 0.193428 | -4528.0 |
| KERNEL_POLY3 | REF_K05_P3 | -0.023003769851 | -0.037854117901 | -0.007376103714 | -0.021973/-0.023996/-0.023043 | 3/12/0 | -0.018596843596 | [-0.031184391802, -0.005523211339] | 0.799859 | 0.193760 | -4247.0 |
| KERNEL_RBF | REF_K06 | -0.025263902989 | -0.039951245295 | -0.009791871008 | -0.023335/-0.027019/-0.025438 | 2/13/0 | -0.020576717449 | [-0.033119334432, -0.007388461655] | 0.809639 | 0.190306 | -4657.5 |
| KERNEL_RBF | REF_K05_P3 | -0.023745584538 | -0.038511785317 | -0.008262013549 | -0.021869/-0.025267/-0.024101 | 2/13/0 | -0.019273416112 | [-0.031989878376, -0.005892383089] | 0.805161 | 0.190649 | -4376.5 |
| KERNEL_ADDITIVE | REF_K06 | -0.023362468556 | -0.038282969371 | -0.007530721763 | -0.022102/-0.024124/-0.023861 | 4/11/0 | -0.019974772517 | [-0.032522194828, -0.006746316124] | 0.809309 | 0.190775 | -4317.0 |
| KERNEL_ADDITIVE | REF_K05_P3 | -0.021844150105 | -0.036903814115 | -0.006190311807 | -0.020637/-0.022372/-0.022524 | 3/12/0 | -0.018671471180 | [-0.031594061500, -0.005624774022] | 0.804462 | 0.191619 | -4036.0 |
| CB_SURVIVAL_TRIO | REF_K06 | -0.016138128920 | -0.026033484307 | -0.006372784159 | -0.014219/-0.014928/-0.019268 | 2/13/0 | -0.014176383390 | [-0.022929891625, -0.005551185063] | 0.911368 | 0.124700 | -2977.5 |
| CB_SURVIVAL_TRIO | REF_K05_P3 | -0.014619810469 | -0.024990221005 | -0.004141758862 | -0.012753/-0.013175/-0.017931 | 2/13/0 | -0.012873082053 | [-0.022098326753, -0.003560918050] | 0.903054 | 0.130508 | -2696.5 |
| KERNEL_COMPOSITE | REF_K06 | -0.023539296936 | -0.038274236663 | -0.007984776232 | -0.021968/-0.024663/-0.023986 | 3/12/0 | -0.019517038393 | [-0.032081503967, -0.006456547954] | 0.811496 | 0.188437 | -4348.0 |
| KERNEL_COMPOSITE | REF_K05_P3 | -0.022020978486 | -0.036931289804 | -0.006522035086 | -0.020503/-0.022911/-0.022650 | 3/12/0 | -0.018213737056 | [-0.030946982416, -0.004812235287] | 0.806747 | 0.188944 | -4067.0 |
| INDEPENDENT_CB_KERNEL | REF_K06 | -0.010323117242 | -0.019620580923 | -0.000500066764 | -0.007291/-0.010351/-0.013327 | 3/12/0 | -0.008891722283 | [-0.016876021817, -0.000659893049] | 0.922189 | 0.117241 | -1924.0 |
| INDEPENDENT_CB_KERNEL | REF_K05_P3 | -0.008804798791 | -0.018484177354 | +0.001705029565 | -0.005825/-0.008599/-0.011991 | 6/9/0 | -0.007588420946 | [-0.016275593095, +0.001454135657] | 0.915124 | 0.120946 | -1643.0 |
| K06_CB_KERNEL_COMPLEMENT | REF_K06 | -0.000838833445 | -0.003176024749 | +0.001666726932 | -0.000036/-0.001370/-0.001111 | 4/10/1 | -0.000240800794 | [-0.002252524772, +0.001744024600] | 0.995228 | 0.027319 | -157.0 |
| K06_CB_KERNEL_COMPLEMENT | REF_K05_P3 | +0.000679485006 | -0.002788715102 | +0.004548562336 | +0.001430/+0.000383/+0.000226 | 8/7/0 | +0.001062500543 | [-0.002284654257, +0.004670745315] | 0.986991 | 0.043147 | 124.0 |

### Matched mechanism comparisons
| Matched ID | Candidate | Comparator | Clean delta | 95% CI low | 95% CI high | Repeat deltas | Fold W/L/T | Spearman | Pair disagreement | Net equivalent pairs |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| catboost_categorical_vs_numeric_control | CB_COX_CATEGORICAL | CB_COX_NUMERIC | +0.000897425983 | -0.010331251944 | +0.012385956301 | +0.000327/+0.003108/-0.000742 | 6/9/0 | 0.853634 | 0.167286 | 104.0 |
| catboost_cox_numeric_vs_xgboost_matched | CB_COX_NUMERIC | CTRL_XGB_MATCHED | -0.004507462926 | -0.013814736380 | +0.005158351079 | -0.005611/-0.002884/-0.005027 | 7/8/0 | 0.892170 | 0.140703 | -791.5 |
| catboost_cox_categorical_vs_xgboost_matched | CB_COX_CATEGORICAL | CTRL_XGB_MATCHED | -0.003610036944 | -0.012437211051 | +0.005168389063 | -0.005284/+0.000224/-0.005770 | 5/10/0 | 0.900940 | 0.131854 | -687.5 |
| kernel_poly3_vs_m16_control | KERNEL_POLY3 | CTRL_KERNEL_M16 | -0.002423936324 | -0.005571781188 | +0.000466946595 | -0.002596/-0.002257/-0.002418 | 5/10/0 | 0.991210 | 0.031934 | -451.0 |
| kernel_rbf_vs_m16_control | KERNEL_RBF | CTRL_KERNEL_M16 | -0.003165751011 | -0.006811772551 | +0.000235890038 | -0.002492/-0.003528/-0.003477 | 2/13/0 | 0.988449 | 0.037126 | -580.5 |
| kernel_additive_vs_m16_control | KERNEL_ADDITIVE | CTRL_KERNEL_M16 | -0.001264316577 | -0.006738223415 | +0.004225049263 | -0.001260/-0.000633/-0.001900 | 6/9/0 | 0.974964 | 0.063481 | -240.0 |
| cb_trio_vs_categorical_cox | CB_SURVIVAL_TRIO | CB_COX_CATEGORICAL | +0.001892593070 | -0.005587042064 | +0.009424942950 | +0.005397/+0.000051/+0.000230 | 10/5/0 | 0.937167 | 0.102579 | 373.0 |
| cb_trio_vs_aft | CB_SURVIVAL_TRIO | CB_AFT | +0.005490416408 | -0.003490405750 | +0.014946632610 | +0.009402/+0.004607/+0.002462 | 12/3/0 | 0.922505 | 0.114430 | 1001.0 |
| cb_trio_vs_discrete_hazard | CB_SURVIVAL_TRIO | CB_DISCRETE_HAZARD | +0.018592560276 | +0.008517161144 | +0.028652446888 | +0.015883/+0.020706/+0.019188 | 14/1/0 | 0.913165 | 0.124205 | 3409.5 |
| cb_trio_vs_numeric_cox | CB_SURVIVAL_TRIO | CB_COX_NUMERIC | +0.002790019053 | -0.008253900686 | +0.013570122182 | +0.005723/+0.003159/-0.000512 | 8/7/0 | 0.875145 | 0.152570 | 477.0 |
| cb_trio_vs_horizon | CB_SURVIVAL_TRIO | CB_HORIZON | -0.010411182676 | -0.020094032986 | -0.000959406417 | -0.005837/-0.010472/-0.014925 | 3/12/0 | 0.912237 | 0.121507 | -1932.5 |
| kernel_composite_vs_poly3 | KERNEL_COMPOSITE | KERNEL_POLY3 | +0.000982791366 | -0.001790254716 | +0.003670927225 | +0.001470/+0.001085/+0.000393 | 11/4/0 | 0.994153 | 0.031209 | 180.0 |
| kernel_composite_vs_rbf | KERNEL_COMPOSITE | KERNEL_RBF | +0.001724606053 | -0.000261729173 | +0.003782467619 | +0.001366/+0.002356/+0.001451 | 11/4/0 | 0.996548 | 0.022557 | 309.5 |
| kernel_composite_vs_additive | KERNEL_COMPOSITE | KERNEL_ADDITIVE | -0.000176828381 | -0.003482496971 | +0.003168128487 | +0.000134/-0.000539/-0.000125 | 7/8/0 | 0.991230 | 0.037709 | -31.0 |
| kernel_composite_vs_m16_control | KERNEL_COMPOSITE | CTRL_KERNEL_M16 | -0.001441144958 | -0.004785280897 | +0.001735333471 | -0.001126/-0.001172/-0.002025 | 6/9/0 | 0.990177 | 0.032707 | -271.0 |
| independent_vs_catboost_trio | INDEPENDENT_CB_KERNEL | CB_SURVIVAL_TRIO | +0.005815011678 | -0.003714819847 | +0.016066468818 | +0.006928/+0.004577/+0.005941 | 8/7/0 | 0.919685 | 0.118887 | 1053.5 |
| independent_vs_kernel_composite | INDEPENDENT_CB_KERNEL | KERNEL_COMPOSITE | +0.013216179695 | +0.004416762843 | +0.021917412741 | +0.014677/+0.014312/+0.010659 | 12/3/0 | 0.934637 | 0.109842 | 2424.0 |
| k06_complement_vs_REF_K06 | K06_CB_KERNEL_COMPLEMENT | REF_K06 | -0.000838833445 | -0.003176024749 | +0.001666726932 | -0.000036/-0.001370/-0.001111 | 4/10/1 | 0.995228 | 0.027319 | -157.0 |

All intervals are descriptive fixed-OOF paired patient-level stratified bootstrap intervals (B=2000, seed=3201, common weights, 2000/2000 valid); they exclude refit/selection/transport uncertainty and are not posterior probabilities.

## 7. Robustness, transfer proxies and complementarity
| Row | Clean C | Transfer mean | Transfer worst | Worst frozen delta vs K06 | Mean frozen delta vs K06 | Mean schedule delta vs K06 | Positive/44 scenarios vs K06 |
|---|---:|---:|---:|---:|---:|---:|---:|
| REF_K06 | 0.653702324367 | 0.649726871383 | 0.647190002612 | +0.000000000000 | +0.000000000000 | +0.000000000000 | 44 |
| REF_K05_P3 | 0.652184005916 | 0.648423570046 | 0.645394538535 | -0.001795464077 | -0.001332941872 | -0.001333350958 | 3 |
| CTRL_XGB_MATCHED | 0.639281639320 | 0.637190612117 | 0.632850954209 | -0.014832767165 | -0.013049268083 | -0.013857387941 | 0 |
| CB_COX_NUMERIC | 0.634774176394 | 0.633391321634 | 0.630614839877 | -0.019380368562 | -0.017431913952 | -0.017653329946 | 0 |
| CB_COX_CATEGORICAL | 0.635671602377 | 0.633441989148 | 0.629592665381 | -0.019492470997 | -0.017025754612 | -0.017492746803 | 0 |
| CB_AFT | 0.632073779039 | 0.629690337257 | 0.625971818645 | -0.024215024349 | -0.021002284524 | -0.022177981447 | 0 |
| CB_DISCRETE_HAZARD | 0.618971635171 | 0.617836982247 | 0.613912479503 | -0.034836015555 | -0.031920381913 | -0.033609645682 | 0 |
| CB_HORIZON | 0.647975378123 | 0.645768896071 | 0.640936496457 | -0.009449360924 | -0.005794522945 | -0.004900266019 | 0 |
| CTRL_KERNEL_M16 | 0.631604172389 | 0.631621104998 | 0.613868324161 | -0.034777577595 | -0.019693832801 | -0.019695387124 | 0 |
| KERNEL_POLY3 | 0.629180236065 | 0.629826726450 | 0.611800063457 | -0.036845838299 | -0.021743863162 | -0.021463862731 | 0 |
| KERNEL_RBF | 0.628438421378 | 0.629150153934 | 0.610212383743 | -0.038433518012 | -0.022684188763 | -0.023175223656 | 0 |
| KERNEL_ADDITIVE | 0.630339855811 | 0.629752098866 | 0.614165648272 | -0.034480253484 | -0.021299237416 | -0.022471446898 | 0 |
| CB_SURVIVAL_TRIO | 0.637564195447 | 0.635550487993 | 0.630886442976 | -0.017870461373 | -0.014442069731 | -0.015864139874 | 0 |
| KERNEL_COMPOSITE | 0.630163027431 | 0.630209832990 | 0.612594269271 | -0.036051632484 | -0.021240645398 | -0.021677520235 | 0 |
| INDEPENDENT_CB_KERNEL | 0.643379207125 | 0.640835149100 | 0.634603785999 | -0.014042115757 | -0.009386244389 | -0.010103464867 | 0 |
| K06_CB_KERNEL_COMPLEMENT | 0.652863490922 | 0.649486070589 | 0.646937551211 | -0.001293564169 | -0.000336876668 | -0.000583601361 | 8 |

All 45 states are evaluated with explicit frozen scenario frames and fail-closed M29.1 dispatch inherited from context; registry stress proxies are not trial outcomes. Detailed per-scenario values are in `m32b_robustness_results.json` and `m32b_transfer_proxy_results.json`; paired mechanism metrics (Spearman, Kendall tau-b, pair disagreement/recovered/lost/net equivalent pairs, event/event and event/censor concordance, follow-up intervals) are in `m32b_paired_comparisons.json` and `m32b_complementarity.json`.

## 8. CatBoost categorical handling, kernel geometry and diagnostics
- **Categorical pair** (CB_COX_CATEGORICAL vs CB_COX_NUMERIC): numeric one-hot width [72, 74], native categorical width [34, 34]; declared nominal fields ['age_group', 'menopausal_status', 'ethnicity', 'stage_initial', 'stage_baseline', 'metastatic_location_slot_1', 'metastatic_location_slot_2', 'metastatic_location_slot_3', 'metastatic_location_slot_4', 'metastatic_location_slot_5', 'metastatic_location_slot_6', 'receptor_status_slot_1', 'receptor_status_slot_2', 'receptor_status_slot_3', 'ecog_baseline']; clean C 0.634774176394 vs 0.635671602377; delta +0.000897425983; CI `[-0.010331251943603102, 0.012385956301306136]`; native categorical significant improvement `False`. Native categorical handling did not establish a positive clean registry gain (bootstrap 95% CI includes zero or median delta non-positive). Full details `reports/m32b_categorical_handling.json`.
- **Kernel geometry/preprocessing diagnostics (clean only, non-selectable)**:
| Diagnostic variant | Clean C mean over folds | Min | Max | Isolates |
|---|---:|---:|---:|---|
| DIAG_LINEAR_PUBLIC_PREP_REL | 0.631580618282 | 0.594016013485 | 0.683513938291 | linear geometry matched linear reference |
| DIAG_PAIRWISE_POLY3_PUBLIC_PREP_REL | 0.632304834624 | 0.588790560472 | 0.690214244354 | comparable-pair pairwise ranking objective on poly3 |
| DIAG_POLY3_M16_PREP_ABS | 0.631734036509 | 0.593678887484 | 0.689717925387 | M16-style preprocessing plus absolute eigen cutoff on poly3 geometry |
| DIAG_POLY3_PUBLIC_PREP_ABS | 0.629240338108 | 0.590139064475 | 0.681776821904 | public preprocessing with absolute eigen cutoff |
| DIAG_POLY3_PUBLIC_PREP_REL_NOCLIP | 0.631473686213 | 0.594437420986 | 0.688311688312 | public preprocessing without +-4 clipping |

Diagnostic isolates definition: DIAG_LINEAR_PUBLIC_PREP_REL: linear geometry matched linear reference; DIAG_PAIRWISE_POLY3_PUBLIC_PREP_REL: comparable-pair pairwise ranking objective on poly3; DIAG_POLY3_M16_PREP_ABS: M16-style preprocessing plus absolute eigen cutoff on poly3 geometry; DIAG_POLY3_PUBLIC_PREP_ABS: public preprocessing with absolute eigen cutoff; DIAG_POLY3_PUBLIC_PREP_REL_NOCLIP: public preprocessing without +-4 clipping.

Kernel basis diagnostics per component: CTRL_KERNEL_M16: rank 773, min eig 1.281e-15, threshold 1.000e-08, obj 5.950999; KERNEL_ADDITIVE: rank 296, min eig -3.006e-13, threshold 8.322e-06, obj 5.962766; KERNEL_POLY3: rank 773, min eig -6.233e-16, threshold 6.513e-06, obj 5.947316; KERNEL_RBF: rank 773, min eig -9.554e-14, threshold 1.674e-06, obj 5.964506 (first fold; all folds in `m32b_family_diagnostics.json`/`m32b_kernel_objective_verification.json`).

## 9. Qualification routes and final decision
- **Route A (registry improvement)** thresholds `{"clean_delta_vs_ref_min": 0.002, "mean_schedule_delta_min": -0.002, "mean_transfer_proxy_delta_min": -0.001, "nonnegative_folds_min": 9, "positive_clean_repeat_deltas_min": 2, "worst_frozen_delta_min": -0.003}`; qualifiers `[]`.
- **Route B (portability evidence)** thresholds `{"clean_delta_vs_ref_min": -0.002, "mean_schedule_delta_min": -0.001, "mean_transfer_proxy_delta_min": 0.0025, "positive_transfer_proxy_repeat_deltas_min": 2, "worst_frozen_delta_min": 0.0}`; qualifiers `[]`.
- **Route C (experimental submission review, eligible new candidates only)** thresholds `{"clean_delta_vs_ref_min": -0.0015, "clean_repeat_deltas_ge_minus_0_002_count_min": 2, "comparable_pair_disagreement_vs_ref_min": 0.05, "mean_schedule_delta_min": -0.002, "mean_transfer_proxy_delta_min": -0.0005, "mean_within_fold_spearman_vs_ref_max": 0.98, "worst_frozen_delta_min": -0.003}`; qualifiers `[]`.
- **Recommendations:** A `NO_CANDIDATE_QUALIFIES_ROUTE_A`, B `NO_CANDIDATE_QUALIFIES_ROUTE_B`, C `NO_CANDIDATE_QUALIFIES_ROUTE_C`.
- **Final scientific status:** `M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED` (deterministic precedence: blocked integrity/runtime > partial campaign resumable > multiple > registry > portability > experimental > no competitive candidate). Controls and references are not route eligible; no automatic promotion/K07/submission; route C is exploratory review eligibility only, not non-inferiority or leaderboard proof.

## 10. LightGBM novelty review
Owner confirmed native LightGBM 4.6.0. No LightGBM training occurred in M32B. Source-level review determined: never evaluated in project; no native survival objective; no prior custom Cox/pairwise/discrete hazard/native categorical implementation; no prior dependency-based rejection (appeared only as M32A TabPFN dependency metadata). A future separately authorized matched experiment is materially plausible conditional on review. Full report: `reports/m32b_lightgbm_novelty_review.md`.

## 11. Runtime, protected evidence, tests and limitations
- **Runtime/resources** (`reports/m32b_runtime_resources.json`): CPU-only; no package installation/environment modification/GPU/LightGBM training; measured campaign wall, parent/worker peak RSS, combined observed-maxima bound and all stage timings are recorded in `reports/m32b_runtime_resources.json` and the final completion report (values are non-deterministic run telemetry, excluded from deterministic report regeneration checks).
- **Protected evidence and privacy** (`reports/m32b_protected_evidence.json`): status `PENDING`; raw CSVs 19/19 unchanged; private M9.4B 4/4 hash-only; third-party notebooks 3/3 unchanged/untracked; historical runtime registry byte-identical; M29.1/M30/M30.1/M31A/M31B/M32A evidence unchanged; local external checkpoint assets unchanged/not deserialized; no root submission.csv; privacy scan clean; aggregate-only reports.
- **Validation limitations / strongest counterevidence:** registry-only fixed-OOF evidence on 974 patients/15 repeated folds; trial outcomes unavailable, no official combined/trial score claim; repeated folds dependent; bootstrap intervals exclude refit/selection/transport; public kernel/categorical performance attribution impossible; kernel M16 control uses M16-style preprocessing on F4 rather than original M16.2 transfer space; single fixed 2-seed averages for Cox/AFT and single seed for hazard/horizon chosen within bounded budget (never selected by validation); LightGBM/tabpfn not executed; CatBoost Kaggle import compatibility observed by Owner but independent numerical parity not yet established; negative/inconclusive results reported honestly.

## 12. Artifact index
Config `configs/m32b_catboost_kernel_competitive.json`; owner observation companion `configs/kaggle_native_runtime_owner_observations.json`; reports `reports/M32B_catboost_kernel_competitive.md`, `reports/m32b_*.json`, `reports/m32b_candidate_comparison.csv`, `reports/m32b_lightgbm_novelty_review.md`; implementation `src/novartis_pfs/m32b/`; script `scripts/run_m32b_campaign.py`; tests `tests/test_m32b_*.py`; private checkpoints/jobs only ignored `artifacts/m32b/`. No K07/full-data refit/notebook/Kaggle execution/submission.

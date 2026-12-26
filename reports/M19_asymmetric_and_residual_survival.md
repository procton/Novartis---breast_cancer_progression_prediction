# M19 — Asymmetric Feature-Specialized Survival Ensemble and Residual Risk Learning

- **Status:** `M19_NEGATIVE_RESEARCH_RESULT`
- **Starting checkpoint:** `330d859c6c9ce67f754fb3294616a0e6ba61f402`
- **Configuration SHA-256:** `cacde515eed9012fef18b4c4e7d9804b5f2a8b84f4d17b2b3000ab09c66853ab`
- **M19A qualification status:** `NO_PREDECLARED_ROUTE_PASSED`
- **M19B qualification status:** `NO_PREDECLARED_ROUTE_PASSED`
- **Date:** 2026-12-27 | CPU-only local registry development evidence; confirmation/test not accessed; no notebook/submission/full-data refit.

## 1. Scope, governance and reference/novelty audit

Frozen M3 974-patient development partition, 15 outer folds (2027/2028/2029 × 5); 172-patient confirmation partition already consumed and not accessed; no external data, no GPU/new dependencies, no leaderboard tuning, no masked identity inference, no post-Day-99 information. K03/K04.1a remain immutable deployment solutions.

- Stage 0 K03 reconstruction **PASS**: clean `0.649927529242`, repeat-2027 `0.656512461210`, worst frozen `S05d_longitudinal_absent` `0.642222758886`, mean frozen `0.647185483631`, worst schedule `SCHED_EARLY_FOLLOWUP_RETAINED` `0.645894920163`, mean schedule `0.648129485001`.
- 45 M7 component checkpoints, 15 accepted K03 schedule caches, 15 M12C component-C folds and 15 M12C_TOXICITY_CODED checkpoints verified by checksum/identity; component-C and schedule-cache parity max abs diff `0.0e+00` / `0.0e+00`.
- M12C_TOXICITY_CODED reconstruction **PASS**: clean `0.650397909035`, repeat-2027 `0.658547211080`; component-level accepted standalone values independently verified in M19A refits (all exact within 1e-9).
- Explicit confirmations: (1) A/B model definitions consistent across K03 and M12C apart from authorized representation; (2) component C unchanged; (3) identical 15 frozen M3 folds; (4) component-specific training-reference ECDF normalization consistent; (5) asymmetric A_ORIGINAL+B_TOX+C_ORIGINAL not previously evaluated; (6) fixed-offset cross-fitted pairwise residual correction not previously evaluated.

- Protected-evidence discrepancy audit: M17A manifest **701** vs M18 **326** is a manifest-scope difference (`M18` intentionally referenced M10's 326-file manifest); independent verification of all 765 starting-checkpoint tracked files, 19 raw CSVs and 4 private hash-only M9.4B artifacts found zero unauthorized changes; 0 mismatches across M17A/M10/M19 protected manifests.
- Novelty audit: both M19 hypotheses confirmed not previously evaluated; M15 learned component weights, M16.2 martingale pseudo-target, M18 environment-balanced component-C objective and M12C expanded-feature retraining explicitly distinguished in `reports/m19_novelty_audit.json`.

## 2. M19A — asymmetric feature specialization factorial results

| candidate | components (A/B/C) | clean primary | Δ vs K03 | folds W/L/T | nonneg | worst frozen Δ | mean frozen Δ | worst schedule Δ | mean schedule Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| REF_K03 | A_ORIGINAL/B_ORIGINAL/C_ORIGINAL | 0.649927529242 | NA | – | – | +0.000000 | +0.000000 | +0.000000 | +0.000000 |
| M19_A01_BOTH_TOX_CONTROL | A_TOX/B_TOX/C_ORIGINAL | 0.650397909035 | +0.000470 | 9/6/0 | 9 | -0.000481 | +0.000942 | +0.000313 | +0.000800 |
| M19_A02_COX_TOX_ONLY | A_ORIGINAL/B_TOX/C_ORIGINAL | 0.649962037902 | +0.000035 | 7/8/0 | 7 | +0.000035 | +0.000747 | +0.000179 | +0.000599 |
| M19_A03_AFT_TOX_ONLY | A_TOX/B_ORIGINAL/C_ORIGINAL | 0.650072113279 | +0.000145 | 9/6/0 | 9 | -0.001246 | +0.000271 | +0.000042 | +0.000362 |

- **A-only effect (A03−REF):** `+0.000144584`; repeat means 2027:+0.001955712, 2028:+0.000001075, 2029:-0.001523035; folds positive/negative 9/6.
- **B-only effect (A02−REF):** `+0.000034509`; repeat means 2027:-0.000247512, 2028:+0.000062519, 2029:+0.000288518; folds positive/negative 7/8.
- **Both effect (A01−REF):** `+0.000470380`; repeat means 2027:+0.002034750, 2028:+0.001025913, 2029:-0.001649523.
- **Interaction contrast A01−A02−A03+REF:** `+0.000291287`; repeat means 2027:+0.000326550, 2028:+0.000962318, 2029:-0.000415007; non-causal exploratory contrast.
- **Component-level standalone differences:** A_TOX−A_ORIGINAL `-0.001190462`; B_TOX−B_ORIGINAL `+0.002275231`; C unchanged `0.629902710470`. Component differences are not additive ensemble improvements.
- **Exact controls:** A01 reproduces accepted M12C_TOXICITY_CODED across all 15 folds and 26 stresses (max abs diff 0.0 in all folds); REF_K03 reproduces accepted reference; original A/B refits match M7 checkpoints exactly (max abs diff 0.0).

- **A/B redundancy and diversity:** B_ORIGINAL–A_ORIGINAL mean within-fold Spearman `0.925569` / Kendall tau-b `0.778367`; B_TOX–A_TOX `0.918364` / `0.767702`; A_ORIGINAL–B_TOX `0.912669`. B_TOX reduces A/B redundancy: `True`; lower correlation alone is not evidence of improvement.
- **A02 complementarity vs K03:** disagreement pairs `3951` (`0.0215`), recovered `1959.0`, lost `1948.0`, net `+11.0` equivalent pairs; concordance on disagreement pairs candidate `0.5013` vs K03 `0.4985`.

## 3. M19A — toxicity dependence and subgroup coverage

| subgroup | n | coverage | events | censored | comparable pairs | adequacy |
|---|---:|---:|---:|---:|---:|---|
| CTCCOUNT_positive | 317 | 0.3255 | 165 | 152 | 30961 | eligible_for_descriptive_subgroup_diagnostic |
| CTCCOUNT_zero | 657 | 0.6745 | 350 | 307 | 142730 | eligible_for_descriptive_subgroup_diagnostic |
| SAECOUNT_positive | 149 | 0.1530 | 75 | 74 | 5839 | eligible_for_descriptive_subgroup_diagnostic |
| SAECOUNT_zero | 825 | 0.8470 | 440 | 385 | 228520 | eligible_for_descriptive_subgroup_diagnostic |
| positive_recorded_burden_incomplete_coded_details | 41 | 0.0421 | 22 | 19 | 500 | descriptive_only_insufficient_support |

- Required toxicity stresses (paired scenario deltas vs identically stressed K03):
  - `REF_K03`: M12C_S_TOXICITY_ABSENT `+0.000000`; M12C_S_TOX_DETAIL_UNAVAILABLE `+0.000000`; S03_input_ablation `+0.000000`; S05d_longitudinal_absent `+0.000000`; S05e_prior_history_absent `+0.000000`
  - `M19_A01_BOTH_TOX_CONTROL`: M12C_S_TOXICITY_ABSENT `-0.000841`; M12C_S_TOX_DETAIL_UNAVAILABLE `+0.000321`; S03_input_ablation `-0.000481`; S05d_longitudinal_absent `+0.002473`; S05e_prior_history_absent `+0.000941`
  - `M19_A02_COX_TOX_ONLY`: M12C_S_TOXICITY_ABSENT `+0.000244`; M12C_S_TOX_DETAIL_UNAVAILABLE `+0.000393`; S03_input_ablation `+0.000081`; S05d_longitudinal_absent `+0.001900`; S05e_prior_history_absent `+0.001196`
  - `M19_A03_AFT_TOX_ONLY`: M12C_S_TOXICITY_ABSENT `-0.001024`; M12C_S_TOX_DETAIL_UNAVAILABLE `-0.000225`; S03_input_ablation `-0.001246`; S05d_longitudinal_absent `+0.001072`; S05e_prior_history_absent `+0.000334`

## 4. M19B — nested cross-fitting, incremental features and numerical verification

- Stage B0 synthetic verification: **22/22 passed**, all_checks_passed `True` (pair semantics, gradients/Hessians, finite difference, constant offset, zero correction, sign, extreme stability, brute force, equal inner-fold weighting, XGBoost raw margins/scaling, preprocessing isolation, crossfit coverage, no self-target exposure, outcome/covariate mutation invariance, row order, batch/query invariance, cap, structural fallback, permutation, checkpoint tamper/resume).
- Cross-fitting integrity: 15 outer folds ×3 inner folds ×3 components = **135** inner component fits; exact one-to-one outer-training coverage; training-reference ECDF normalization inner-training-only; pairs only within same inner-validation fold; M15 stored repeat-2027 inner cross-fit parity max abs diff `0.0e+00` exact across 5/5 verified folds; all fold checks passed `True`.
- Incremental features: Z_TOX 116 candidates minus 4 explicitly acquisition/documentation-sensitive columns = **112** included. Z_PRIOR 87 candidates → **62** included after deterministic outcome-independent audit (excluded: 7 exact duplicates of component C, 4 development-constant/zero-support, 14 acquisition/documentation-intensity proxies; post-Day-99/unsupported masked identity/unresolved semantic: 0). B02 eligibility: `ELIGIBLE_NONREDUNDANT_PRIOR_FEATURES`.
- Structural unavailability: Z_TOX toxicity absence or Z_PRIOR all-tables-empty returns exact zero correction preserving K03 bit-for-bit; recorded zero counts are data, not structural absence; missingness policy is training-median imputation without indicators.

## 5. M19B — residual correction diagnostics and complete candidate table

| candidate | feature/correction | clean primary | Δ vs K03 | folds W/L/T | nonneg | mean frozen Δ | worst frozen Δ | worst schedule Δ | mean schedule Δ | reordered frac | recovered | lost | net equiv | mean abs corr | saturation frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REF_K03 | M19A factorial | 0.649927529242 | NA | – | – | +0.000000 | +0.000000 | +0.000000 | +0.000000 | – | – | – | – | – | – |
| M19_A01_BOTH_TOX_CONTROL | M19A factorial | 0.650397909035 | +0.000470 | 9/6/0 | 9 | +0.000942 | -0.000481 | +0.000313 | +0.000800 | – | – | – | – | – | – |
| M19_A02_COX_TOX_ONLY | M19A factorial | 0.649962037902 | +0.000035 | 7/8/0 | 7 | +0.000747 | +0.000035 | +0.000179 | +0.000599 | – | – | – | – | – | – |
| M19_A03_AFT_TOX_ONLY | M19A factorial | 0.650072113279 | +0.000145 | 9/6/0 | 9 | +0.000271 | -0.001246 | +0.000042 | +0.000362 | – | – | – | – | – | – |
| M19_B01_LINEAR_TOX | Z_TOX/linear | 0.648445362135 | -0.001482 | 2/13/0 | 2 | -0.001585 | -0.002426 | -0.001640 | -0.001363 | 0.0264 | 2280.5 | 2553.0 | -272.5 | 0.0194 | 0.2091 |
| M19_B02_LINEAR_PRIOR | Z_PRIOR/linear | 0.647449073606 | -0.002478 | 5/10/0 | 5 | -0.002133 | -0.002794 | -0.002642 | -0.002090 | 0.0432 | 3722.0 | 4191.0 | -469.0 | 0.0384 | 0.4339 |
| M19_B03_XGB_TOX | Z_TOX/xgboost | 0.649371094930 | -0.000556 | 5/9/1 | 6 | -0.000530 | -0.000756 | -0.000877 | -0.000597 | 0.0063 | 527.5 | 630.0 | -102.5 | 0.0053 | 0.0246 |
| M19_B04_PERMUTED_TOX_CONTROL | Z_TOX/xgboost_permuted | 0.649278670485 | -0.000649 | 5/10/0 | 5 | -0.000487 | -0.000845 | -0.000746 | -0.000558 | 0.0068 | 562.0 | 682.0 | -120.0 | 0.0054 | 0.0315 |

### M19B residual diagnostics highlights
- `M19_B01_LINEAR_TOX`: raw correction mean `+0.000093` SD `0.137082`; final mean abs `0.019411`; saturation `0.2091`; final risk range `[-0.041239, 1.040146]`; reordered `0.0264`, recovered/lost/net `2280.5/2553.0/-272.5`, changed-pair concordance candidate `0.4716` vs K03 `0.5279`; net equivalent pairs low-margin(<0.05) `-207.5` vs high-margin(>=0.05) `-65.0`.
- `M19_B02_LINEAR_PRIOR`: raw correction mean `+0.000549` SD `0.126796`; final mean abs `0.038364`; saturation `0.4339`; final risk range `[-0.045478, 1.035788]`; reordered `0.0432`, recovered/lost/net `3722.0/4191.0/-469.0`, changed-pair concordance candidate `0.4704` vs K03 `0.5295`; net equivalent pairs low-margin(<0.05) `-179.0` vs high-margin(>=0.05) `-290.0`.
- `M19_B03_XGB_TOX`: raw correction mean `-0.001500` SD `0.020241`; final mean abs `0.005343`; saturation `0.0246`; final risk range `[-0.003292, 1.033204]`; reordered `0.0063`, recovered/lost/net `527.5/630.0/-102.5`, changed-pair concordance candidate `0.4549` vs K03 `0.5429`; net equivalent pairs low-margin(<0.05) `-92.5` vs high-margin(>=0.05) `-10.0`.
- `M19_B04_PERMUTED_TOX_CONTROL`: raw correction mean `-0.002231` SD `0.023507`; final mean abs `0.005396`; saturation `0.0315`; final risk range `[-0.006018, 1.028632]`; reordered `0.0068`, recovered/lost/net `562.0/682.0/-120.0`, changed-pair concordance candidate `0.4524` vs K03 `0.5484`; net equivalent pairs low-margin(<0.05) `-112.0` vs high-margin(>=0.05) `-8.0`.

- **Negative control B04:** B03 clean `0.649371094930` vs B04 `0.649278670485`, B03−B04 `+0.000092424` (bootstrap CI `-0.001197459` to `+0.001328861`); net equivalent pairs vs K03 B03 `-102.5` vs B04 `-120.0`; B03 vs B04 Route A threshold ≥+0.001 met `False`; B04 is diagnostic non-promotable.
- **Residual gain concentration (descriptive):** B03 concentration interpretation — No apparent overall gain (negative/zero clean paired delta and net equivalent pairs); net pair benefit is not positive in either low-margin or high-margin bands; no evidence that gains are concentrated in sparse, uncertain or acquisition-sensitive populations (descriptive subgroup deltas are mixed mostly negative and descriptive-only). All structural unavailability fallback checks passed: `True`.

## 6. Bootstrap uncertainty (paired patient-level stratified, B=2000, seed=3201, common weights)

| comparison / contrast | observed delta | bootstrap mean | 95% CI low | 95% CI high | P(delta>0) descriptive |
|---|---:|---:|---:|---:|---:|
| M19_A01_BOTH_TOX_CONTROL − REF_K03 | +0.000470380 | +0.000501728 | -0.003842303 | +0.004830148 | 0.5865 |
| M19_A02_COX_TOX_ONLY − REF_K03 | +0.000034509 | +0.000031522 | -0.001965901 | +0.002043541 | 0.5200 |
| M19_A03_AFT_TOX_ONLY − REF_K03 | +0.000144584 | +0.000172202 | -0.002820546 | +0.003243674 | 0.5385 |
| M19_B01_LINEAR_TOX − REF_K03 | -0.001482167 | -0.001535207 | -0.004086594 | +0.000944924 | 0.1080 |
| M19_B02_LINEAR_PRIOR − REF_K03 | -0.002478456 | -0.002496498 | -0.006437998 | +0.001439635 | 0.1080 |
| M19_B03_XGB_TOX − REF_K03 | -0.000556434 | -0.000580257 | -0.001589014 | +0.000417096 | 0.1275 |
| M19_B04_PERMUTED_TOX_CONTROL − REF_K03 | -0.000648859 | -0.000636489 | -0.001517606 | +0.000259075 | 0.0660 |
| M19_A02_COX_TOX_ONLY − M19_A01_BOTH_TOX_CONTROL | -0.000435871 | -0.000470206 | -0.003540456 | +0.002558646 | 0.3955 |
| M19_A02_COX_TOX_ONLY − M19_A03_AFT_TOX_ONLY | -0.000110075 | -0.000140680 | -0.002892735 | +0.002577635 | 0.4680 |
| M19_B03_XGB_TOX − M19_B04_PERMUTED_TOX_CONTROL | +0.000092424 | +0.000056232 | -0.001197459 | +0.001328861 | 0.5380 |
| M19_B01_LINEAR_TOX − M19_B03_XGB_TOX | -0.000925733 | -0.000954949 | -0.003344412 | +0.001365197 | 0.2255 |
| M19_FACTORIAL_INTERACTION | +0.000291287 | +0.000298005 | -0.001162687 | +0.001643985 | 0.6715 |

- Bootstrap validity: `2000/2000` valid; frequencies are descriptive, not posterior probabilities; fixed-OOF resampling excludes refitting, prior selection and hidden-population uncertainty; repeated development folds are exploratory.

### Macro-domain bootstrap comparisons (equal-domain macro C-index, common patient weights)

| comparison | bootstrap macro delta mean | 95% CI low | 95% CI high | valid replicates |
|---|---:|---:|---:|---:|
| M19_A01_BOTH_TOX_CONTROL − REF_K03 | +0.001474290 | -0.004690002 | +0.008265404 | 2000/2000 |
| M19_A02_COX_TOX_ONLY − REF_K03 | +0.000466979 | -0.002756585 | +0.003729085 | 2000/2000 |
| M19_A03_AFT_TOX_ONLY − REF_K03 | +0.001111910 | -0.003437022 | +0.006163604 | 2000/2000 |
| M19_B01_LINEAR_TOX − REF_K03 | -0.000446411 | -0.004712538 | +0.003655675 | 2000/2000 |
| M19_B02_LINEAR_PRIOR − REF_K03 | -0.003704637 | -0.008981682 | +0.001494803 | 2000/2000 |
| M19_B03_XGB_TOX − REF_K03 | -0.001031659 | -0.002833552 | +0.000604046 | 2000/2000 |
| M19_B04_PERMUTED_TOX_CONTROL − REF_K03 | -0.000473667 | -0.001764411 | +0.000922640 | 2000/2000 |
| M19_A02_COX_TOX_ONLY − M19_A01_BOTH_TOX_CONTROL | -0.001007311 | -0.006285067 | +0.003648276 | 2000/2000 |
| M19_A02_COX_TOX_ONLY − M19_A03_AFT_TOX_ONLY | -0.000644932 | -0.005687648 | +0.003776621 | 2000/2000 |
| M19_B03_XGB_TOX − M19_B04_PERMUTED_TOX_CONTROL | -0.000557992 | -0.002604866 | +0.001316623 | 2000/2000 |
| M19_B01_LINEAR_TOX − M19_B03_XGB_TOX | +0.000585248 | -0.003769117 | +0.004843141 | 2000/2000 |

## 7. Robustness and population-shift diagnostics

| candidate | worst frozen Δ (scenario) | mean frozen Δ | worst M12C-6 Δ | mean M12C-6 Δ | worst combined-19 Δ | mean combined-19 Δ | worst schedule Δ (scenario) | mean schedule Δ | separate worst-score diff frozen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| REF_K03 | +0.000000 (K01_S_ECOG_BASELINE_ONLY) | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 (SCHED_28D_CADENCE) | +0.000000 | +0.000000 |
| M19_A01_BOTH_TOX_CONTROL | -0.000481 (S03_input_ablation) | +0.000942 | -0.000841 | +0.000286 | -0.000841 | +0.000735 | +0.000313 (SCHED_28D_CADENCE) | +0.000800 | +0.002473 |
| M19_A02_COX_TOX_ONLY | +0.000035 (S01) | +0.000747 | +0.000035 | +0.000366 | +0.000035 | +0.000627 | +0.000179 (SCHED_28D_CADENCE) | +0.000599 | +0.001900 |
| M19_A03_AFT_TOX_ONLY | -0.001246 (S03_input_ablation) | +0.000271 | -0.001024 | -0.000076 | -0.001246 | +0.000161 | +0.000042 (SCHED_28D_CADENCE) | +0.000362 | +0.001072 |
| M19_B01_LINEAR_TOX | -0.002426 (K01_S_ECOG_DROPOUT) | -0.001585 | -0.002447 | -0.001430 | -0.002447 | -0.001536 | -0.001640 (SCHED_MISSING_LATE_FOLLOWUP) | -0.001363 | -0.000896 |
| M19_B02_LINEAR_PRIOR | -0.002794 (S03_input_ablation) | -0.002133 | -0.002478 | -0.001935 | -0.002794 | -0.002071 | -0.002642 (SCHED_28D_CADENCE) | -0.002090 | -0.002030 |
| M19_B03_XGB_TOX | -0.000756 (S05b_qol_absent) | -0.000530 | -0.000805 | -0.000425 | -0.000805 | -0.000497 | -0.000877 (SCHED_28D_CADENCE) | -0.000597 | -0.000347 |
| M19_B04_PERMUTED_TOX_CONTROL | -0.000845 (K01_S_ECOG_BASELINE_ONLY) | -0.000487 | -0.000678 | -0.000421 | -0.000845 | -0.000466 | -0.000746 (SCHED_MISSING_LATE_FOLLOWUP) | -0.000558 | -0.000394 |

### Population-shift proxy: ten predeclared M18 clinical environments

| candidate | macro-domain C-index | macro Δ vs K03 | worst domain Δ (paired) | worst delta domain | positive domains | leave-one-out min | positive repeat macro deltas |
|---|---:|---:|---:|---|---:|---:|---:|
| REF_K03 | 0.649871165 | +0.000000000 | +0.000000000 | age_70_or_older | 0/10 | +0.000000000 | 0/3 |
| M19_A01_BOTH_TOX_CONTROL | 0.651256838 | +0.001385673 | +0.010105647 | initial_stage_below_IV | 6/10 | +0.000416787 | 2/3 |
| M19_A02_COX_TOX_ONLY | 0.650354683 | +0.000483518 | +0.004010720 | nsai_class_no | 6/10 | +0.000091607 | 2/3 |
| M19_A03_AFT_TOX_ONLY | 0.650945366 | +0.001074201 | +0.005079712 | initial_stage_below_IV | 6/10 | +0.000222351 | 2/3 |
| M19_B01_LINEAR_TOX | 0.649625715 | -0.000245450 | +0.002029383 | nsai_class_no | 3/10 | -0.001254778 | 2/3 |
| M19_B02_LINEAR_PRIOR | 0.646167439 | -0.003703725 | +0.002329311 | nsai_class_no | 2/10 | -0.004374063 | 0/3 |
| M19_B03_XGB_TOX | 0.648898898 | -0.000972267 | +0.000815007 | baseline_ecog_2_4 | 2/10 | -0.001170853 | 0/3 |
| M19_B04_PERMUTED_TOX_CONTROL | 0.649400720 | -0.000470445 | -0.000651428 | nsai_class_no | 2/10 | -0.000863360 | 1/3 |

## 8. Qualification routes and exact decisions

| primary candidate | Route A passed | failed Route A checks | Route B passed | failed Route B checks |
|---|---|---|---|---|
| M19_A02_COX_TOX_ONLY | False | clean_delta_min, nonnegative_folds_min | False | macro_domain_delta_min, worst_domain_paired_delta_min |
| M19_B01_LINEAR_TOX | False | clean_delta_min, nonnegative_folds_min, positive_repeat_deltas_min, mean_frozen_delta_min, mean_schedule_delta_min | False | macro_domain_delta_min, worst_domain_paired_delta_min, positive_domain_fraction_min, leave_one_domain_out_macro_positive_all |
| M19_B02_LINEAR_PRIOR | False | clean_delta_min, nonnegative_folds_min, positive_repeat_deltas_min, mean_frozen_delta_min, mean_schedule_delta_min | False | macro_domain_delta_min, worst_domain_paired_delta_min, clean_delta_min, mean_frozen_delta_min, mean_schedule_delta_min, positive_domain_fraction_min, leave_one_domain_out_macro_positive_all, positive_repeat_macro_deltas_min |
| M19_B03_XGB_TOX | False | clean_delta_min, nonnegative_folds_min, positive_repeat_deltas_min, b03_clean_delta_vs_b04_min | False | macro_domain_delta_min, worst_domain_paired_delta_min, positive_domain_fraction_min, leave_one_domain_out_macro_positive_all, positive_repeat_macro_deltas_min, b03_macro_delta_exceeds_b04 |

- **Principal final status:** `M19_NEGATIVE_RESEARCH_RESULT`
- **M19A status:** `NO_PREDECLARED_ROUTE_PASSED`
- **M19B status:** `NO_PREDECLARED_ROUTE_PASSED`
- **Negative-control assessment:** `Diagnostic negative control only; B03−B04 clean difference +0.000092424; B04 net equivalent pairs -120.0 vs B03 -102.5. B04 never promotable; B03 Route A includes clean delta vs B04 >= +0.001 requirement.`
- **Feature-acquisition sensitivity assessment:** `Explicit acquisition/documentation controls verified; Z_TOX excludes four explicit columns; Z_PRIOR excludes 14 acquisition/documentation-intensity proxies; M19A toxicity-coded retains four explicit columns on A/B (A02 via B_TOX) documented and stress-tested. Maximum absolute toxicity-absence scenario delta across M19A rows 0.001024. Residual diagnostic subgroup concentration reported descriptively in m19b_residual_diagnostics.json.`
- **Population-shift proxy assessment:** `Ten predeclared M18 clinical environments evaluated with identical patient/fold/domain masks; equal-domain macro, worst-domain paired delta, leave-one-domain-out and repeat stability reported in m19_domain_results.json. Registry proxies only, not independent trial populations.`
- **Potential future Kaggle-native implementation feasibility:** Feasible in principle with existing accepted CPU stack (numpy/pandas/scipy/xgboost 3.5.0, no new dependencies, empty Kaggle Install dependencies) if a candidate is later approved by Architect/Owner: M19A just swaps locked feature representation for one accepted component; M19B adds a small deterministic feature preprocessor plus linear/XGBoost correction on top of fixed K03 and preserves exact K03 fallback under structural absence. No notebook or deployment was generated or authorized in M19.
- No automatic promotion, no Kaggle notebook generation, no submission, no full-data refit, no M18D.1/M20 start.

## 9. Resources, reproducibility and preservation

- Local CPU-only; Python `3.13.7`, numpy `2.5.5`, pandas `2.3.3`, scipy `1.18.1`, xgboost `3.5.0`; Kaggle Install dependencies empty; no new dependencies; no GPU.
- Campaign wall `218.93 s` (budget 5400 s); first-fold probe wall `9.47 s`, peak RSS `498424 KiB`; final peak RSS `546616 KiB` (<2 GiB target, <10 GiB ceiling); resumable private checkpoints in ignored `artifacts/m19/`; committed reports aggregate-only with no patient identifiers.
- Protected historical evidence verified unchanged (760 protected tracked files, 19 raw CSVs, 4 private hash-only M9.4B artifacts, M17A 701/M10 326 manifests); no repository-root submission.csv; K01–K04.1a notebooks/configs untouched.
- Test suite, full regression and GNU-time measurements are recorded in `docs/EXPERIMENTS.md`, `docs/DECISIONS.md`, `docs/STATUS.md` and the final completion report.


# M23 — Score Normalization, Distribution Geometry and Ensemble Integration

- **Principal scientific status:** `M23_NORMALIZATION_AND_INTEGRATION_PROMISING`
- **Execution completeness:** `COMPLETE`
- **Starting checkpoint:** `0fd0dab0ac24758335c3985ec518d99b6fab1c76`
- **Locked configuration:** `configs/m23_score_normalization_integration.json`
- **Config SHA-256:** `8e22ad3c095460a2df9a7bfcb311987ddbe81a38aa1d828b939802cde6a8f0eb`
- **Experiment fingerprint:** `bd93c7ed3d7d9e3b21be35b6c14247ac2207a546d04f3e41435d797516d97a16`
- **Date:** 2026-12-28
- **Deployment disposition:** K03/K04.1a remain immutable; no automatic promotion, notebook, Kaggle execution or submission

## 1. Executive summary

Principal status: **`M23_NORMALIZATION_AND_INTEGRATION_PROMISING`** — No candidate passed deployment research Route A/B, but normalization mechanisms V0_N07, V0_N08 and component integrations V4_N00, V4_N07, V4_N08, V5_N00 passed their predeclared qualification gates. All 25 locked unique configurations (10 M23A normalizations × shared V0 + 18 M23B architecture×normalization rows = 25 unique) were evaluated directly on all 15 frozen M3 outer folds and all 36 validation-only stresses. Integrity: protected `PASS`, reference `PASS`, synthetic mathematical verification 28/28 PASS, crossfit integrity `PASS`, paired bootstrap 2000/2000 valid.

## 2. Reference reconstruction

Status: `PASS`; all checks passed: `True`. Component primaries (raw / step-ECDF normalized):

| Component | Raw primary | Step-ECDF primary |
|---|---:|---:|
| A0 | 0.642866 | 0.642880 |
| B0 | 0.641138 | 0.641142 |
| B2 | 0.644528 | 0.644562 |
| C0 | 0.629851 | 0.629903 |
| C7 | 0.637169 | 0.637164 |
| C8 | 0.634927 | 0.634953 |

Reference targets within tolerance: `True`; B2 model fingerprint/schema exact all folds: `True`. Full target checks are in `reports/m23_reference_reconstruction.json`.

## 3. Score distribution audit (descriptive only; training-only fit)

Quantiles: 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99. Training reference and clean validation per component/fold statistics, raw ties, normalized ties, boundary saturation, out-of-range fractions, correlations and comparable-pair margins are in `reports/m23_score_distribution_audit.json`.

Mean validation-vs-training mean KS statistics (insample vs validation / crossfit vs validation for A/B/C):

| Component | Mean KS insample→validation | Mean KS crossfit→validation |
|---|---:|---:|
| A0 | 0.067726 | 0.068354 |
| B0 | 0.073916 | 0.076228 |
| C0 | 0.066810 | 0.063476 |
| B2 | 0.076749 | NA |
| C7 | 0.064321 | NA |
| C8 | 0.066174 | NA |

Crossfit lower mean KS on 1/3 required components (qualification met: `False`).

## 4. Exact normalization definitions

- **N00_HISTORICAL_STEP_ECDF**: step_ecdf_midrank. Reference: T_in. Aggregation: (z_A+z_B+z_C)/3. Tail/epsilon/quantile details: .
- **N01_CONTINUOUS_TRAINING_REFERENCE_ECDF**: continuous_monotone_interpolation. Reference: T_in. Aggregation: (z_A+z_B+z_C)/3. Tail/epsilon/quantile details: s = median of positive adjacent unique-knot spacings.
- **N02_CROSSFIT_STEP_ECDF**: step_ecdf_midrank. Reference: T_cf raw cross-fitted inner-validation predictions one per outer-training patient. Aggregation: (z_A+z_B+z_C)/3. Tail/epsilon/quantile details: .
- **N03_CROSSFIT_CONTINUOUS_ECDF**: continuous_monotone_interpolation. Reference: T_cf raw cross-fitted predictions. Aggregation: (z_A+z_B+z_C)/3. Tail/epsilon/quantile details: .
- **N04_GAUSSIAN_QUANTILE**: gaussian_quantile. Reference: . Aggregation: (z_A+z_B+z_C)/3. Tail/epsilon/quantile details: epsilon = 0.5/(n_train+1) where n_train=len(T_in).
- **N05_STANDARD_Z_SCORE**: standard_z_score. Reference: . Aggregation: (z_A+z_B+z_C)/3. Tail/epsilon/quantile details: .
- **N06_ROBUST_Z_SCORE**: robust_z_score. Reference: . Aggregation: (z_A+z_B+z_C)/3. Tail/epsilon/quantile details: numpy linear explicitly locked.
- **N07_RAW_C_SURROGATE**: historical_raw_c_surrogate. Reference: . Aggregation: S=(F_A(a)+F_B(b)+c_raw)/3. Tail/epsilon/quantile details: .
- **N08_VARIANCE_MATCHED_RAW_C**: variance_matched_raw_c. Reference: c_tr=raw component-C training predictions; u_tr=F_C_step(c_tr); mu_c=mean(c_tr); sd_c=population_std(c_tr,ddof=0); mu_u=mean(u_tr); sd_u=population_std(u_tr,ddof=0). Aggregation: S=(F_A(a)+F_B(b)+c_matched)/3. Tail/epsilon/quantile details: .
- **N09_VARIANCE_MATCHED_ECDF_C**: variance_matched_ecdf_c. Reference: same outer-training-only moments as N08. Aggregation: S=(F_A(a)+F_B(b)+c_raw_scale)/3. Tail/epsilon/quantile details: .
- **factorial_geometry_scale_2x2**: . Reference: . Aggregation: . Tail/epsilon/quantile details: .

All transforms are fitted on permitted training-reference raw predictions only; no validation/query-derived fit or jitter is used.

## 5. Cross-fitted reference integrity

Status `PASS`, checks `{'all_15_folds_have_three_inner_folds': True, 'coverage_one_to_one_every_outer_fold': True, 'inner_train_validation_disjoint_all': True, 'outer_validation_excluded_all': True, 'confirmation_excluded_all': True, 'no_self_outcome_exposure_in_inner_fits': True, 'raw_semantics_preserved_not_normalized_scores': True, 'normalized_inner_parity_vs_m19_within_1e-9_all_three_components': True, 'assignment_hash_and_group_parity_vs_m19': True, 'finite_inner_reference_scores_all': True}`. Max normalized parity differences against accepted M19 inner crossfit: {"A": 0.0, "B": 0.0, "C": 0.0}. Raw inner-validation predictions (not normalized ECDF values) are used for N02/N03; 135 inner component fits (15 folds × 3 inner folds × A/B/C) with strict inner-training-only preprocessing/models and complete one-to-one coverage.

## 6. Mathematical and isolation verification

28/28 synthetic checks passed; failed count `0`. Checks include exact midrank ECDF, duplicates, knots, monotonicity, exponential lower/upper tails, extreme finite scores, degenerate failures, Gaussian/Z/robust conventions, moment matching, affine/scaling behavior, raw-C surrogate, equal weights, training-only fit, serialization immutability, empty/single/batch/row-order/ID invariance, non-finite rejection and crossfit coverage.

## 7. M23A normalization results

| Configuration | Normalization | Clean primary | Δ vs V0_N00 | CI low | CI high | Nonneg folds | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Normalization qualified |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| V0_N00 | N00 | 0.649928 | 0.000000 | 0.000000 | 0.000000 | 15 | NA | NA | NA | NA | reference |
| V0_N01 | N01 | 0.649869 | -0.000058 | -0.000181 | 0.000059 | 6 | 0.000032 | -0.000017 | -0.000020 | 0.000002 | False |
| V0_N02 | N02 | 0.649683 | -0.000245 | -0.001006 | 0.000538 | 6 | 0.000060 | -0.000073 | -0.000026 | -0.000040 | False |
| V0_N03 | N03 | 0.649663 | -0.000264 | -0.000999 | 0.000496 | 7 | 0.000045 | -0.000091 | -0.000073 | -0.000058 | False |
| V0_N04 | N04 | 0.650744 | 0.000816 | -0.000813 | 0.002329 | 10 | 0.001356 | 0.000893 | 0.000522 | 0.000894 | False |
| V0_N05 | N05 | 0.650776 | 0.000848 | -0.001191 | 0.002832 | 10 | 0.000862 | 0.000867 | 0.000575 | 0.000863 | False |
| V0_N06 | N06 | 0.650447 | 0.000519 | -0.001412 | 0.002458 | 8 | 0.000638 | 0.000652 | 0.000370 | 0.000563 | False |
| V0_N07 | N07 | 0.651215 | 0.001287 | -0.000421 | 0.002996 | 11 | 0.001015 | 0.001118 | 0.001350 | 0.001376 | True |
| V0_N08 | N08 | 0.651209 | 0.001282 | -0.000461 | 0.002981 | 12 | 0.001471 | 0.001288 | 0.001556 | 0.001354 | True |
| V0_N09 | N09 | 0.649503 | -0.000425 | -0.002154 | 0.001351 | 4 | -0.000351 | -0.000436 | -0.000356 | -0.000213 | False |

## 8. M23B component integration results

| Configuration | Architecture | Components | Normalization | Clean primary | Δ vs matched V0 | Δ vs V0_N00 | Worst frozen Δ vs V0 | Mean frozen Δ | Complete toxicity absence Δ vs V0 | Integration qualified |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| V0_N00 | V0 | A0,B0,C0 | N00 | 0.649928 | 0.000000 | 0.000000 | NA | NA | 0.000000 | not_applicable |
| V0_N07 | V0 | A0,B0,C0 | N07 | 0.651215 | 0.001287 | 0.001287 | 0.001015 | 0.001118 | 0.000000 | not_applicable |
| V0_N08 | V0 | A0,B0,C0 | N08 | 0.651209 | 0.001282 | 0.001282 | 0.001471 | 0.001288 | 0.000000 | not_applicable |
| V1_N00 | V1 | A0,B2,C0 | N00 | 0.650394 | 0.000000 | 0.000467 | 0.002695 | 0.001228 | -0.000060 | not_applicable |
| V1_N07 | V1 | A0,B2,C0 | N07 | 0.651736 | 0.001342 | 0.001809 | 0.003548 | 0.002306 | -0.000152 | not_applicable |
| V1_N08 | V1 | A0,B2,C0 | N08 | 0.651930 | 0.001536 | 0.002002 | 0.004187 | 0.002598 | -0.000003 | not_applicable |
| V2_N00 | V2 | A0,B0,C7 | N00 | 0.649878 | 0.000000 | -0.000050 | 0.001050 | 0.000180 | -0.000050 | not_applicable |
| V2_N07 | V2 | A0,B0,C7 | N07 | 0.651260 | 0.001382 | 0.001332 | 0.002110 | 0.001602 | 0.000045 | not_applicable |
| V2_N08 | V2 | A0,B0,C7 | N08 | 0.651077 | 0.001199 | 0.001149 | 0.001987 | 0.001395 | -0.000133 | not_applicable |
| V3_N00 | V3 | A0,B0,C8 | N00 | 0.649754 | 0.000000 | -0.000174 | 0.000501 | -0.000017 | -0.000174 | not_applicable |
| V3_N07 | V3 | A0,B0,C8 | N07 | 0.651031 | 0.001277 | 0.001103 | 0.001434 | 0.001198 | -0.000184 | not_applicable |
| V3_N08 | V3 | A0,B0,C8 | N08 | 0.650648 | 0.000894 | 0.000721 | 0.001391 | 0.001003 | -0.000561 | not_applicable |
| V4_N00 | V4 | A0,B2,C7 | N00 | 0.651013 | 0.000000 | 0.001086 | 0.002697 | 0.001660 | -0.000037 | True |
| V4_N07 | V4 | A0,B2,C7 | N07 | 0.652474 | 0.001461 | 0.002546 | 0.003577 | 0.002795 | 0.000339 | True |
| V4_N08 | V4 | A0,B2,C7 | N08 | 0.652279 | 0.001266 | 0.002352 | 0.004205 | 0.002832 | -0.000441 | True |
| V5_N00 | V5 | A0,B2,C8 | N00 | 0.651124 | 0.000000 | 0.001197 | 0.002183 | 0.001497 | -0.000197 | True |
| V5_N07 | V5 | A0,B2,C8 | N07 | 0.651775 | 0.000651 | 0.001848 | 0.002988 | 0.002413 | -0.000234 | False |
| V5_N08 | V5 | A0,B2,C8 | N08 | 0.652003 | 0.000879 | 0.002076 | 0.003842 | 0.002623 | -0.000503 | False |

## 9. Factorial interactions

| Interaction | Observed primary | Bootstrap CI low | Bootstrap CI high | Fold positive count |
|---|---:|---:|---:|---:|
| I_reference_interpolation | 0.000039 | -0.000116 | 0.000199 | 7/15 |
| I_geometry_scale | 0.000430 | -0.000819 | 0.001740 | 8/15 |
| I_B2_C7_N00 | 0.000669 | -0.000567 | 0.001880 | 10/15 |
| I_B2_C8_N00 | 0.000904 | -0.000244 | 0.002052 | 13/15 |
| I_B2_C7_N07 | 0.000693 | -0.000501 | 0.001881 | 10/15 |
| I_B2_C8_N07 | 0.000223 | -0.000894 | 0.001320 | 8/15 |
| I_B2_C7_N08 | 0.000482 | -0.000659 | 0.001679 | 11/15 |
| I_B2_C8_N08 | 0.000634 | -0.000366 | 0.001654 | 11/15 |

## 10. Original H4 and raw geometry / scale decomposition

- Original four-cell H4 interpolation/reference factorial: `{'in_sample_step': 'V0_N00', 'in_sample_continuous': 'V0_N01', 'crossfit_step': 'V0_N02', 'crossfit_continuous': 'V0_N03'}`; interaction `I_reference_interpolation = +0.000039`.
- Interpolation technical qualification: `True` (new ties reduced `True`, raw ordering preserved `True`, finite `True`, clean regression gate `True`).
- Crossfit reference qualification: `False`; H4 technically supported `True`; predictively supported `False`.

Raw-C geometry × scale 2×2 table: N00 ECDF geometry/ECDF scale, N09 ECDF geometry/raw scale, N08 raw geometry/ECDF scale, N07 raw geometry/raw scale. Matched effects and interaction are in `reports/m23_factorial_interactions.json` and `reports/m23_matched_comparisons.json`. Location matching is not a predictive mechanism.

## 11. Effective component influence

| Config | Share A mean | Share B mean | Share C mean | Share sum range | Dominant any fraction |
|---|---:|---:|---:|---|---:|
| V0_N00 | 0.3440 | 0.3432 | 0.3128 | [1.0000, 1.0000] | 0.9684 |
| V0_N01 | 0.3440 | 0.3432 | 0.3128 | [1.0000, 1.0000] | 0.9718 |
| V0_N02 | 0.3434 | 0.3455 | 0.3111 | [1.0000, 1.0000] | 0.9677 |
| V0_N03 | 0.3434 | 0.3455 | 0.3111 | [1.0000, 1.0000] | 0.9721 |
| V0_N04 | 0.3415 | 0.3422 | 0.3164 | [1.0000, 1.0000] | 0.9715 |
| V0_N05 | 0.3397 | 0.3303 | 0.3300 | [1.0000, 1.0000] | 0.9742 |
| V0_N06 | 0.3061 | 0.3864 | 0.3075 | [1.0000, 1.0000] | 0.9747 |
| V0_N07 | 0.3054 | 0.3048 | 0.3898 | [1.0000, 1.0000] | 0.9702 |
| V0_N08 | 0.3455 | 0.3445 | 0.3100 | [1.0000, 1.0000] | 0.9717 |
| V0_N09 | 0.3041 | 0.3036 | 0.3923 | [1.0000, 1.0000] | 0.9689 |
| V1_N00 | 0.3442 | 0.3424 | 0.3134 | [1.0000, 1.0000] | 0.9685 |
| V1_N07 | 0.3055 | 0.3039 | 0.3905 | [1.0000, 1.0000] | 0.9702 |
| V1_N08 | 0.3456 | 0.3438 | 0.3106 | [1.0000, 1.0000] | 0.9714 |
| V2_N00 | 0.3412 | 0.3403 | 0.3185 | [1.0000, 1.0000] | 0.9721 |
| V2_N07 | 0.2798 | 0.2792 | 0.4410 | [1.0000, 1.0000] | 0.9736 |
| V2_N08 | 0.3428 | 0.3418 | 0.3154 | [1.0000, 1.0000] | 0.9756 |
| V3_N00 | 0.3419 | 0.3410 | 0.3170 | [1.0000, 1.0000] | 0.9716 |
| V3_N07 | 0.2884 | 0.2878 | 0.4239 | [1.0000, 1.0000] | 0.9730 |
| V3_N08 | 0.3431 | 0.3421 | 0.3147 | [1.0000, 1.0000] | 0.9744 |
| V4_N00 | 0.3414 | 0.3395 | 0.3191 | [1.0000, 1.0000] | 0.9721 |
| V4_N07 | 0.2799 | 0.2783 | 0.4418 | [1.0000, 1.0000] | 0.9737 |
| V4_N08 | 0.3430 | 0.3410 | 0.3160 | [1.0000, 1.0000] | 0.9756 |
| V5_N00 | 0.3422 | 0.3402 | 0.3176 | [1.0000, 1.0000] | 0.9710 |
| V5_N07 | 0.2885 | 0.2869 | 0.4246 | [1.0000, 1.0000] | 0.9729 |
| V5_N08 | 0.3433 | 0.3414 | 0.3153 | [1.0000, 1.0000] | 0.9739 |

Covariance shares are descriptive, sum to one, may be negative, and are not causal; leave-one-component-out arithmetic scores are reported without retraining.

## 12. Pair ties, AB margin bins and complementarity

Total comparable pair instances across 15 folds: 183536. Interpolation comparison: {"V0_N01_vs_V0_N00": {"comparison": "V0_N01_vs_V0_N00", "step_new_ties_sum_components": 1271, "continuous_new_ties_sum_components": 1, "new_ties_removed_by_continuous_interpolation": 1270, "continuous_has_fewer_new_ties": true}, "V0_N03_vs_V0_N02": {"comparison": "V0_N03_vs_V0_N02", "step_new_ties_sum_components": 1453, "continuous_new_ties_sum_components": 1, "new_ties_removed_by_continuous_interpolation": 1452, "continuous_has_fewer_new_ties": true}}. All configurations' raw/transformed component tie counts, newly introduced ties, ensemble ties and by-stratum decompositions are in `reports/m23_pair_tie_diagnostics.json`; fixed historical K03 AB margin bins and by-stratum bin decompositions are in `reports/m23_ab_margin_decomposition.json`; recovered/lost/net equivalent pairs and Spearman vs K03 are in `reports/m23_complementarity.json`; A/B/C ordering cases and extreme-tail diagnostics are in `reports/m23_targeted_pair_results.json`.

Example key complementarities:

| Config | Net equivalent pairs vs K03 | Recovered | Lost | Disagreement fraction | Spearman mean |
|---|---:|---:|---:|---:|---:|
| V0_N00 | 0.0 | 0.0 | 0.0 | 0.0000 | 1.0000 |
| V0_N01 | -11.0 | 22.5 | 33.5 | 0.0004 | 1.0000 |
| V0_N02 | -44.5 | 623.5 | 668.0 | 0.0073 | 0.9995 |
| V0_N03 | -48.0 | 620.0 | 668.0 | 0.0071 | 0.9995 |
| V0_N04 | 149.0 | 1285.5 | 1136.5 | 0.0133 | 0.9980 |
| V0_N05 | 159.0 | 2036.0 | 1877.0 | 0.0215 | 0.9961 |
| V0_N06 | 99.0 | 1883.5 | 1784.5 | 0.0201 | 0.9965 |
| V0_N07 | 238.0 | 1445.0 | 1207.0 | 0.0146 | 0.9974 |
| V0_N08 | 233.0 | 1671.0 | 1438.0 | 0.0171 | 0.9975 |
| V0_N09 | -75.0 | 1557.5 | 1632.5 | 0.0175 | 0.9976 |
| V1_N00 | 85.5 | 1916.0 | 1830.5 | 0.0207 | 0.9964 |
| V1_N07 | 334.0 | 2691.0 | 2357.0 | 0.0276 | 0.9943 |
| V1_N08 | 367.0 | 2756.0 | 2389.0 | 0.0282 | 0.9943 |
| V2_N00 | -16.0 | 2310.0 | 2326.0 | 0.0255 | 0.9955 |
| V2_N07 | 242.0 | 2966.0 | 2724.0 | 0.0311 | 0.9934 |
| V2_N08 | 202.0 | 3027.0 | 2825.0 | 0.0320 | 0.9934 |
| V3_N00 | -38.0 | 1519.5 | 1557.5 | 0.0170 | 0.9980 |
| V3_N07 | 200.0 | 2205.5 | 2005.5 | 0.0231 | 0.9960 |
| V3_N08 | 125.0 | 2388.5 | 2263.5 | 0.0255 | 0.9957 |
| V4_N00 | 193.5 | 3233.5 | 3040.0 | 0.0344 | 0.9924 |
| V4_N07 | 462.0 | 3711.0 | 3249.0 | 0.0381 | 0.9908 |
| V4_N08 | 425.0 | 3804.0 | 3379.0 | 0.0393 | 0.9903 |
| V5_N00 | 213.5 | 2610.5 | 2397.0 | 0.0276 | 0.9949 |
| V5_N07 | 333.0 | 3022.5 | 2689.5 | 0.0313 | 0.9934 |
| V5_N08 | 375.0 | 3316.0 | 2941.0 | 0.0342 | 0.9924 |

## 13. Toxicity-absence sensitivity

| Config | Clean primary | Complete toxicity absence primary | Δ vs V0_N00 | Complete detail absence Δ vs V0_N00 | T01–T06 invariant scenarios |
|---|---:|---:|---:|---:|---|
| V0_N00 | 0.649928 | 0.649928 | 0.000000 | 0.000000 | 6/6 |
| V0_N01 | 0.649869 | 0.649869 | -0.000058 | -0.000058 | 6/6 |
| V0_N02 | 0.649683 | 0.649683 | -0.000245 | -0.000245 | 6/6 |
| V0_N03 | 0.649663 | 0.649663 | -0.000264 | -0.000264 | 6/6 |
| V0_N04 | 0.650744 | 0.650744 | 0.000816 | 0.000816 | 6/6 |
| V0_N05 | 0.650776 | 0.650776 | 0.000848 | 0.000848 | 6/6 |
| V0_N06 | 0.650447 | 0.650447 | 0.000519 | 0.000519 | 6/6 |
| V0_N07 | 0.651215 | 0.651215 | 0.001287 | 0.001287 | 6/6 |
| V0_N08 | 0.651209 | 0.651209 | 0.001282 | 0.001282 | 6/6 |
| V0_N09 | 0.649503 | 0.649503 | -0.000425 | -0.000425 | 6/6 |
| V1_N00 | 0.650394 | 0.649867 | -0.000060 | 0.000467 | 6/6 |
| V1_N07 | 0.651736 | 0.651063 | 0.001135 | 0.001809 | 6/6 |
| V1_N08 | 0.651930 | 0.651206 | 0.001278 | 0.002002 | 6/6 |
| V2_N00 | 0.649878 | 0.649878 | -0.000050 | -0.000050 | 6/6 |
| V2_N07 | 0.651260 | 0.651260 | 0.001332 | 0.001332 | 6/6 |
| V2_N08 | 0.651077 | 0.651077 | 0.001149 | 0.001149 | 6/6 |
| V3_N00 | 0.649754 | 0.649754 | -0.000174 | -0.000174 | 6/6 |
| V3_N07 | 0.651031 | 0.651031 | 0.001103 | 0.001103 | 6/6 |
| V3_N08 | 0.650648 | 0.650648 | 0.000721 | 0.000721 | 6/6 |
| V4_N00 | 0.651013 | 0.649891 | -0.000037 | 0.001086 | 6/6 |
| V4_N07 | 0.652474 | 0.651553 | 0.001626 | 0.002546 | 6/6 |
| V4_N08 | 0.652279 | 0.650768 | 0.000841 | 0.002352 | 6/6 |
| V5_N00 | 0.651124 | 0.649731 | -0.000197 | 0.001197 | 6/6 |
| V5_N07 | 0.651775 | 0.650980 | 0.001053 | 0.001848 | 6/6 |
| V5_N08 | 0.652003 | 0.650706 | 0.000779 | 0.002076 | 6/6 |

## 14. Frozen, extended and schedule robustness

| Config | Worst frozen | Mean frozen | Worst schedule | Mean schedule | Worst M21 stress | Worst toxicity stress |
|---|---:|---:|---:|---:|---:|---:|
| V0_N00 | 0.642223 | 0.000000 | 0.645895 | 0.000000 | 0.623254 | 0.649928 |
| V0_N01 | 0.642254 | -0.000017 | 0.645875 | 0.000002 | 0.623252 | 0.649869 |
| V0_N02 | 0.642283 | -0.000073 | 0.645869 | -0.000040 | 0.623054 | 0.649683 |
| V0_N03 | 0.642268 | -0.000091 | 0.645822 | -0.000058 | 0.623001 | 0.649663 |
| V0_N04 | 0.643578 | 0.000893 | 0.646417 | 0.000894 | 0.623463 | 0.650744 |
| V0_N05 | 0.643085 | 0.000867 | 0.646470 | 0.000863 | 0.623877 | 0.650776 |
| V0_N06 | 0.642860 | 0.000652 | 0.646265 | 0.000563 | 0.623575 | 0.650447 |
| V0_N07 | 0.643238 | 0.001118 | 0.647245 | 0.001376 | 0.624201 | 0.651215 |
| V0_N08 | 0.643694 | 0.001288 | 0.647451 | 0.001354 | 0.623967 | 0.651209 |
| V0_N09 | 0.641872 | -0.000436 | 0.645539 | -0.000213 | 0.623406 | 0.649503 |
| V1_N00 | 0.644918 | 0.001228 | 0.647905 | 0.001221 | 0.623535 | 0.650394 |
| V1_N07 | 0.645770 | 0.002306 | 0.649105 | 0.002403 | 0.624633 | 0.651736 |
| V1_N08 | 0.646410 | 0.002598 | 0.649592 | 0.002552 | 0.624310 | 0.651930 |
| V2_N00 | 0.643272 | 0.000180 | 0.646262 | 0.000045 | 0.622525 | 0.649878 |
| V2_N07 | 0.644333 | 0.001602 | 0.648100 | 0.001750 | 0.623663 | 0.651260 |
| V2_N08 | 0.644210 | 0.001395 | 0.647519 | 0.001301 | 0.622959 | 0.651077 |
| V3_N00 | 0.642723 | -0.000017 | 0.646151 | 0.000104 | 0.622563 | 0.649754 |
| V3_N07 | 0.643657 | 0.001198 | 0.647467 | 0.001596 | 0.623821 | 0.651031 |
| V3_N08 | 0.643614 | 0.001003 | 0.647242 | 0.001022 | 0.623240 | 0.650648 |
| V4_N00 | 0.644920 | 0.001660 | 0.648326 | 0.001474 | 0.623405 | 0.651013 |
| V4_N07 | 0.645800 | 0.002795 | 0.649674 | 0.002953 | 0.625046 | 0.652474 |
| V4_N08 | 0.646428 | 0.002832 | 0.649735 | 0.002651 | 0.623908 | 0.652279 |
| V5_N00 | 0.644405 | 0.001497 | 0.648071 | 0.001385 | 0.623512 | 0.651124 |
| V5_N07 | 0.645211 | 0.002413 | 0.649426 | 0.002674 | 0.624763 | 0.651775 |
| V5_N08 | 0.646064 | 0.002623 | 0.649325 | 0.002344 | 0.623889 | 0.652003 |

Invariant scenarios are verified from actual predictions and are not counted as independent robustness evidence. Schedule and full robustness group summaries are in `reports/m23_robustness_results.json`, `reports/m23_schedule_results.json`, `reports/m23_toxicity_sensitivity.json`.

## 15. Paired bootstrap uncertainty

Method `m23-accepted-M4-stratified-paired-patient-bootstrap-v1`; resamples 2000, seed 3201, valid 2000/2000, skipped 0. All mandatory matched comparisons and interaction contrasts use common patient resampling weights; frequencies are not posterior probabilities. Detailed results are in `reports/m23_paired_comparisons.json` and `reports/m23_matched_comparisons.json`.

## 16. Qualification decisions and principal status

- Principal status: **`M23_NORMALIZATION_AND_INTEGRATION_PROMISING`**.
- Qualified normalization mechanisms: ['V0_N07', 'V0_N08'].
- Qualified component integrations: ['V4_N00', 'V4_N07', 'V4_N08', 'V5_N00'].
- Ensemble Route A/B passed candidates: none.
- Original H4 interpolation technical / crossfit predictive: `True` / `False`.
- Automatic promotion: False; deployment authorized: False; no next milestone started.

## 17. Candidate comparison table (25 unique configurations)

| Candidate | Panel | Clean primary | Δ vs V0_N00 | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Complete tox absence Δ | Route A | Route B | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| V0_N00 | shared_M23A_M23B_reference | 0.649928 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V0_N01 | M23A | 0.649869 | -0.000058 | 0.000032 | -0.000017 | -0.000020 | 0.000002 | -0.000058 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V0_N02 | M23A | 0.649683 | -0.000245 | 0.000060 | -0.000073 | -0.000026 | -0.000040 | -0.000245 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V0_N03 | M23A | 0.649663 | -0.000264 | 0.000045 | -0.000091 | -0.000073 | -0.000058 | -0.000264 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V0_N04 | M23A | 0.650744 | 0.000816 | 0.001356 | 0.000893 | 0.000522 | 0.000894 | 0.000816 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V0_N05 | M23A | 0.650776 | 0.000848 | 0.000862 | 0.000867 | 0.000575 | 0.000863 | 0.000848 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V0_N06 | M23A | 0.650447 | 0.000519 | 0.000638 | 0.000652 | 0.000370 | 0.000563 | 0.000519 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V0_N07 | M23A_and_M23B_shared | 0.651215 | 0.001287 | 0.001015 | 0.001118 | 0.001350 | 0.001376 | 0.001287 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V0_N08 | M23A_and_M23B_shared | 0.651209 | 0.001282 | 0.001471 | 0.001288 | 0.001556 | 0.001354 | 0.001282 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V0_N09 | M23A | 0.649503 | -0.000425 | -0.000351 | -0.000436 | -0.000356 | -0.000213 | -0.000425 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V1_N00 | M23B | 0.650394 | 0.000467 | 0.002695 | 0.001228 | 0.002010 | 0.001221 | -0.000060 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V1_N07 | M23B | 0.651736 | 0.001809 | 0.003548 | 0.002306 | 0.003210 | 0.002403 | 0.001135 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V1_N08 | M23B | 0.651930 | 0.002002 | 0.004187 | 0.002598 | 0.003697 | 0.002552 | 0.001278 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V2_N00 | M23B | 0.649878 | -0.000050 | 0.001050 | 0.000180 | 0.000368 | 0.000045 | -0.000050 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V2_N07 | M23B | 0.651260 | 0.001332 | 0.002110 | 0.001602 | 0.002205 | 0.001750 | 0.001332 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V2_N08 | M23B | 0.651077 | 0.001149 | 0.001987 | 0.001395 | 0.001624 | 0.001301 | 0.001149 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V3_N00 | M23B | 0.649754 | -0.000174 | 0.000501 | -0.000017 | 0.000256 | 0.000104 | -0.000174 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V3_N07 | M23B | 0.651031 | 0.001103 | 0.001434 | 0.001198 | 0.001573 | 0.001596 | 0.001103 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V3_N08 | M23B | 0.650648 | 0.000721 | 0.001391 | 0.001003 | 0.001347 | 0.001022 | 0.000721 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V4_N00 | M23B | 0.651013 | 0.001086 | 0.002697 | 0.001660 | 0.002431 | 0.001474 | -0.000037 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V4_N07 | M23B | 0.652474 | 0.002546 | 0.003577 | 0.002795 | 0.003779 | 0.002953 | 0.001626 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V4_N08 | M23B | 0.652279 | 0.002352 | 0.004205 | 0.002832 | 0.003840 | 0.002651 | 0.000841 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V5_N00 | M23B | 0.651124 | 0.001197 | 0.002183 | 0.001497 | 0.002176 | 0.001385 | -0.000197 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V5_N07 | M23B | 0.651775 | 0.001848 | 0.002988 | 0.002413 | 0.003531 | 0.002674 | 0.001053 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |
| V5_N08 | M23B | 0.652003 | 0.002076 | 0.003842 | 0.002623 | 0.003430 | 0.002344 | 0.000779 | False | False | M23_NORMALIZATION_AND_INTEGRATION_PROMISING |

## 18. Architect questions Q1–Q13

**Q1.** Continuous N01 removed 1270 newly introduced component-tie pair instances relative to step N00 (step new ties sum 1271 vs continuous 1); N01 clean delta vs N00 -0.000058 (CI [-0.000181, +0.000059]), nonnegative folds 6/15. Technical interpolation qualification: True; normalization mechanism N01 qualified: False. Continuous interpolation removed expected ties but did not improve clean concordance.

**Q2.** Crossfit lower mean KS than in-sample on 1/3 components (required 2); mean KS insample vs validation: A0 0.0677 → crossfit 0.0684, B0 0.0739 → 0.0762, C0 0.0668 → 0.0635. Predictive matched clean deltas: N02−N00 -0.000245 (CI [-0.001006, +0.000538]); N03−N01 -0.000206 (CI [-0.000971, +0.000570]); crossfit reference qualification: False.

**Q3.** Raw-geometry effects: at ECDF scale N08−N00 +0.001282 (CI [-0.000461, +0.002981]); at raw scale N07−N09 +0.001712 (CI [-0.000244, +0.003479]). Scale effects: with ECDF geometry N09−N00 -0.000425 (CI [-0.002154, +0.001351]); with raw geometry N07−N08 +0.000005 (CI [-0.001710, +0.001716]). Geometry×scale interaction contrast +0.000430 (-0.000819, +0.001740). The matched scale contrasts versus geometry contrasts determine whether relative scale or score geometry dominates; effective influence diagnostics are reported separately and are not new clinical information.

**Q4.** V0_N08 variance-matched raw C vs V0_N00: clean delta +0.001282 (CI [-0.000461, +0.002981]), nonnegative folds 12/15, worst frozen delta +0.001471, mean frozen +0.001288, worst/mean schedule +0.001556/+0.001354; mechanism qualified: True.

**Q5.** V0_N09 variance-matched ECDF C vs V0_N00: clean delta -0.000425 (CI [-0.002154, +0.001351]), nonnegative folds 4/15, mean frozen -0.000436, mean schedule -0.000213, mechanism qualified: False. Compare N08−N00 +0.001282 and N07−N09 +0.001712 to assess whether raw geometry adds beyond ECDF geometry at matched scale.

**Q6.** Standard Z N05−N00 +0.000848 (CI [-0.001191, +0.002832]), qualified False; robust Z N06−N00 +0.000519 (CI [-0.001412, +0.002458]), N06−N05 -0.000329 (CI [-0.001187, +0.000543]), qualified False. Worst frozen deltas N05 +0.000862, N06 +0.000638; worst schedule deltas +0.000575/+0.000370.

**Q7.** Gaussian quantile N04−N00 clean delta +0.000816 (CI [-0.000813, +0.002329]), N04−N01 +0.000875 (CI [-0.000735, +0.002401]), qualified False, worst frozen +0.001356, worst schedule +0.000522. Gaussian clipping rates and boundary ties are reported in the geometry diagnostics.

**Q8.** B02_BURDEN + R07 projected geometry: primary deployment V4_N08−V0_N00 clean delta +0.002352 (CI [-0.001116, +0.005882]), worst frozen +0.004205, mean frozen +0.002832, complete toxicity absence delta +0.000841, Route A/B False/False; V4_N00−V0_N00 +0.001086 (CI [-0.002041, +0.004240]), integration gate qualified True (N08), True (N00).

**Q9.** B02_BURDEN + R08 clinical-block Ridge: secondary V5_N08−V0_N00 clean delta +0.002076 (CI [-0.001007, +0.005165]), worst frozen +0.003842, mean frozen +0.002623, complete toxicity absence delta +0.000779, Route A/B False/False; V5_N00−V0_N00 +0.001197 (CI [-0.001379, +0.003770]), integration gate qualified False (N08), True (N00).

**Q10.** Component factorial interaction estimates (paired folds, common-weight bootstrap): I_reference_interpolation +0.000039 (CI [-0.000116,+0.000199]); I_geometry_scale +0.000430 (CI [-0.000819,+0.001740]); I_B2_C7_N00 +0.000669 (CI [-0.000567,+0.001880]); I_B2_C8_N00 +0.000904 (CI [-0.000244,+0.002052]); I_B2_C7_N07 +0.000693 (CI [-0.000501,+0.001881]); I_B2_C8_N07 +0.000223 (CI [-0.000894,+0.001320]); I_B2_C7_N08 +0.000482 (CI [-0.000659,+0.001679]); I_B2_C8_N08 +0.000634 (CI [-0.000366,+0.001654]). Positive interactions favor additive/complementary joint replacement; negative interactions indicate antagonism/redundancy. Single-component B2/C7/C8 effects and matched architecture comparisons are in the factorial and matched reports; no architecture is selected post hoc.

**Q11.** Complete toxicity-absence performance (scenario M12C_S_TOXICITY_ABSENT) and delta vs V0_N00 for all configurations: V4_N07 0.651553 (+0.001626); V2_N07 0.651260 (+0.001332); V0_N07 0.651215 (+0.001287); V0_N08 0.651209 (+0.001282); V1_N08 0.651206 (+0.001278); V2_N08 0.651077 (+0.001149); V1_N07 0.651063 (+0.001135); V3_N07 0.651031 (+0.001103). Complete ranking for all 25 configurations is in m23_toxicity_sensitivity.json. B2-containing configurations are paired with matched no-B2 controls in that report.

**Q12.** No. No candidate passed Route A or Route B; principal status is M23_NORMALIZATION_AND_INTEGRATION_PROMISING. K03 and K04.1a remain immutable deployment references; no Kaggle deployment authorization, notebook or submission is justified by M23.

**Q13.** Observations that contradict an expectation of automatic improvement: variance-matched ECDF C did not meet normalization qualification gates; cross-fitted references did not qualify predictively even if KS mismatch changed; original H4 reference-provenance predictive qualification was not supported; V4_N08 did not pass an ensemble Route; V5_N08 did not pass an ensemble Route. Condition-specific numerical values and intervals are in the canonical JSON reports; negative results are scientifically acceptable and do not trigger automatic promotion.

## 19. Limitations and scientific boundary

- Bootstrap frequencies are not posterior probabilities.
- Repeated development folds are reused across many historical milestones; accumulated model-selection uncertainty is not represented.
- Previously observed surrogate diagnostics V0_N07/V2_N07/V3_N07 are not independent discoveries.
- Multiple comparisons are reported without multiplicity adjustment.
- Correlated outer folds are not independent confirmation.
- Fixed-OOF paired bootstrap does not refit normalization states or models.
- No hidden trial domain outcomes are observable; no official combined-score or trial-performance claim is made.
- Confirmation partition is consumed and unavailable for this research.
- M23 is development-only exploratory research on the frozen 974-patient registry partition; confirmation partition remains consumed and unavailable. No official combined score, trial performance or causal clinical claim is made. No automatic promotion.

## 20. Evidence paths

- `configs/m23_score_normalization_integration.json`
- `reports/m23_reference_reconstruction.json`
- `reports/m23_score_distribution_audit.json`
- `reports/m23_normalization_specification.json`
- `reports/m23_crossfit_integrity.json`
- `reports/m23_reference_distribution_mismatch.json`
- `reports/m23_mathematical_verification.json`
- `reports/m23a_normalization_cv_results.json`
- `reports/m23b_component_integration_results.json`
- `reports/m23_factorial_interactions.json`
- `reports/m23_candidate_comparison.csv`
- `reports/m23_matched_comparisons.json`
- `reports/m23_score_geometry_diagnostics.json`
- `reports/m23_component_influence.json`
- `reports/m23_pair_tie_diagnostics.json`
- `reports/m23_ab_margin_decomposition.json`
- `reports/m23_complementarity.json`
- `reports/m23_targeted_pair_results.json`
- `reports/m23_paired_comparisons.json`
- `reports/m23_robustness_results.json`
- `reports/m23_schedule_results.json`
- `reports/m23_toxicity_sensitivity.json`
- `reports/m23_decision_assessment.json`
- `reports/m23_runtime_resources.json`
- `reports/m23_protected_evidence_audit.json`
- `reports/M23_score_normalization_and_integration.md`
- `reports/m23_config_freeze.json`


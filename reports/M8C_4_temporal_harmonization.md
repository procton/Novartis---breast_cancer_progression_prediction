# M8C.4 — Temporal Feature Harmonization and Schedule-Robust Survival Prediction

- **Status:** COMPLETE locally; run on local isolated CPU environment; awaiting Architect review and Owner authorization.
- **Starting accepted checkpoint:** `1303e5e6f102c6c045d041499a338127dca25e24`
- **Date:** 2026-12-24
- **Locked configuration:** `configs/m8c4_temporal_harmonization.json` (SHA-256 `23d77c605440dc88b5087f71097a66b0ead585102f92525b4cd14735a300e717`)
- **Experiment fingerprint:** `fbd3680d42317a77f2b7ac610d79b6bd544bda74db6b4d3d1d7f92c55c9f542f`
- **Deployment champion:** K03 `ENS_K02_XGBCOX_RANK` remains unchanged; no candidate promoted and no M9/deployment weight optimization.
- **Scope:** frozen 974-patient development partition only across 15 frozen M3 outer folds; 172-patient confirmation partition and hidden test data untouched.

## 1. Objective and starting reference

Bounded feature-representation experiment testing whether clinically meaningful fixed-window temporally harmonized longitudinal features (ECOG, body weight, QoL; bounded secondary HR/BP) improve registry survival ranking and robustness to outcome-independent hypothetical assessment-schedule differences, using locked K02 XGBoost AFT and K03 XGBoost Cox component configurations with no architecture or hyperparameter search.

K03 immutable reference: clean `0.649927529242`, same-fold 2027 `0.656512461210`, worst 13-scenario stress `0.642222758886`, mean stressed `0.647185483631`. Owner-reported public score `0.70` is supplementary external evidence only, never used for tuning.

## 2. Outcome-independent temporal coverage and feature design

Coverage audit on 974 development patients only (no outcomes used; synthetic test placeholders and confirmation partition excluded):

| Measurement | Baseline <=0 | Recent baseline [-28,0] | W28 [14,42] | W56 [43,69] | W84 [70,99] | Baseline & W84 | W28 & W56 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ECOG.ECOG | 855 | 855 | 693 | 638 | 638 | 618 | 578 |
| VS.WEIGHT | 907 | 902 | 718 | 642 | 651 | 627 | 569 |
| VS.HRTRATE | 748 | 746 | 646 | 542 | 540 | 496 | 474 |
| VS.SYSBP | 735 | 733 | 637 | 542 | 550 | 497 | 469 |
| VS.DIABP | 735 | 733 | 637 | 542 | 550 | 497 | 469 |
| QS1.SCORE1 | 446 | 446 | 68 | 13 | 499 | 271 | 0 |
| QS1.SCORE2 | 457 | 457 | 70 | 13 | 505 | 277 | 0 |
| QS1.SCORE3 | 457 | 457 | 70 | 13 | 505 | 277 | 0 |
| QS2.SCORE4 | 461 | 460 | 64 | 13 | 503 | 284 | 0 |
| QS2.SCORE5 | 457 | 456 | 64 | 13 | 502 | 281 | 0 |

ECOG/weight have substantial multi-window support; QoL W28/W56 baseline-paired coverage is only about 2–4 patients, so early-window QoL changes are not constructed. Late W84 QoL baseline levels/changes are supported.

Planned 48 harmonized feature groups and expected representation dimensions:

| Representation | Kind | Expected raw features | Groups / legacy blocks |
|---|---|---:|---|
| A_CLINICAL_BASELINE | m5_legacy | 23 | clinical_baseline |
| B_LEGACY_ECOG | m5_legacy | 30 | clinical_baseline, ecog |
| C_HARMONIZED_ECOG | harmonized | 35 | ecog |
| D2_LEGACY_ECOG_WEIGHT_HRBP | m5_legacy | 50 | clinical_baseline, ecog, vitals |
| D_LEGACY_ECOG_WEIGHT | m5_legacy | 38 | clinical_baseline, ecog, vitals |
| E2_HARMONIZED_ECOG_WEIGHT_HRBP | harmonized | 56 | ecog, weight, secondary_vitals |
| E_HARMONIZED_ECOG_WEIGHT | harmonized | 47 | ecog, weight |
| F_LEGACY_ECOG_QOL | m5_legacy | 55 | clinical_baseline, ecog, qs1, qs2 |
| G_HARMONIZED_ECOG_QOL | harmonized | 50 | ecog, qol |
| H_HARMONIZED_COMBINED | harmonized | 62 | ecog, weight, qol |

All 48 planned harmonized features pass the predeclared fold-local support rule (min outer-training nonmissing across folds = 206; threshold 100; >=2 unique values): **True**.

Temporal harmonization rules: baseline = latest valid patient-day aggregate with day <=0; fixed windows W28 [14,42] anchor 28, W56 [43,69] anchor 56, W84 [70,99] anchor 84.5, each selecting the existing patient-day value closest to anchor with earlier-day tie-break; missing windows stay missing (no forward/backward fill/extrapolation); accepted same-day continuous median and ordinal conflict rules reused. Weight relative change uses baseline>0 finite endpoints; rate per 28 observed days uses actual endpoint separation >=14 days (observed normalized rate, not extrapolated measurement). QoL uses documented directions and only baseline/W84 levels and baseline-to-W84 changes (no higher-order trajectories/slopes).

Acquisition-proxy restrictions: raw visit counts, visit days, window-availability indicators and recording-frequency features are not exposed in harmonized representations; non-baseline missingness indicators are not generated under clinical_value_focused preprocessing. Residual dependence remains possible through missingness/imputation patterns and is documented in the manifest.

## 3. Stage A verification

**Stage A status: PASS** (synthetic and development predictor-only checks; outcomes not used).

| Check | Passed | Key detail |
|---|---|---|
| exact_temporal_boundaries_and_ties | True | baseline (0.0, 1.0), W28 (28.0, 2.0), W28 tie (14.0, 1.0), W84 tie (70.0, 7.0), missing returns NaN=True |
| no_post_day_99_access | True | day100 rejected=True; max raw dev day=99.0 |
| baseline_followup_separation_missing_and_formulas | True | formulas=True; missing=True; duplicate/conflict=True |
| row_order_invariance_target_independence_and_acquisition_restriction | True | row-order invariant=True; target independent=True; harmonized features=48; suspicious names=0 |
| fold_local_support_and_isolation | True | selected=['good']; dropped=['constant', 'low_support']; protected row rejected=True |
| schedule_stress_reproducibility_and_selection_only | True | 7/7 scenarios deterministic selection/removal-only with outcomes/main unchanged |
| existing_m5_and_k03_artifact_preservation | True | 7 protected artifacts hash-verified unchanged |

Reference checkpoint reconstruction verified K01/K02/K03 expected local metrics exactly. Representation parity check on candidate B (clinical baseline + existing M5 ECOG) with locked K02 AFT and K03 XGBoost Cox parameters against accepted reference components:

| Candidate B model | Reference | Folds | Max abs prediction diff | Max abs C-index diff | Passed |
|---|---|---:|---:|---:|---|
| M8C4_B_LEGACY_ECOG_AFT | REF_K02_AFT_XGB_ECOG_FIXED | 15 | 0.000e+00 | 0.000e+00 | True |
| M8C4_B_LEGACY_ECOG_XGBCOX | M7_XGBCOX_ECOG_CLEAN | 15 | 0.000e+00 | 0.000e+00 | True |

## 4. Stage B exploratory screening (repeat 2027)

K03 same-fold reference `0.656512461210`; all 20 new candidates complete 5/5 = True; Stage A/reference/parity checks = True.

Locked practical progression rule: for any matched harmonized-vs-legacy pair (same model kind), pass if clean delta >= `+0.003` OR (mean schedule-stress delta over 7 scenarios >= `+0.005` AND clean degradation <= `0.003`).

**Stage B proceed_to_stage_c: True**. Qualifying matched pairs: ['M8C4_MATCH_QOL_AFT'].

| Matched pair | Harmonized | Legacy | Clean delta | Mean schedule delta | Route clean | Route schedule | Qualifies |
|---|---|---|---:|---:|---|---|---|
| M8C4_MATCH_ECOG_AFT | M8C4_C_HARMONIZED_ECOG_AFT | M8C4_B_LEGACY_ECOG_AFT | -0.010639 | -0.009357 | False | False | False |
| M8C4_MATCH_WEIGHT_AFT | M8C4_E_HARMONIZED_ECOG_WEIGHT_AFT | M8C4_D_LEGACY_ECOG_WEIGHT_AFT | -0.007138 | -0.007223 | False | False | False |
| M8C4_MATCH_QOL_AFT | M8C4_G_HARMONIZED_ECOG_QOL_AFT | M8C4_F_LEGACY_ECOG_QOL_AFT | +0.004618 | +0.000279 | True | False | True |
| M8C4_MATCH_SECONDARY_HRBP_AFT | M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_AFT | M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_AFT | +0.002661 | +0.003341 | False | False | False |
| M8C4_MATCH_ECOG_XGBCOX | M8C4_C_HARMONIZED_ECOG_XGBCOX | M8C4_B_LEGACY_ECOG_XGBCOX | -0.004442 | -0.002412 | False | False | False |
| M8C4_MATCH_WEIGHT_XGBCOX | M8C4_E_HARMONIZED_ECOG_WEIGHT_XGBCOX | M8C4_D_LEGACY_ECOG_WEIGHT_XGBCOX | -0.010645 | -0.009219 | False | False | False |
| M8C4_MATCH_QOL_XGBCOX | M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX | M8C4_F_LEGACY_ECOG_QOL_XGBCOX | +0.000664 | -0.000203 | False | False | False |
| M8C4_MATCH_SECONDARY_HRBP_XGBCOX | M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_XGBCOX | M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_XGBCOX | -0.008291 | -0.008320 | False | False | False |

Top new candidates by repeat-2027 clean mean:

| Candidate | Clean 2027 | Delta vs K03 | Mean schedule stress |
|---|---:|---:|---:|
| M8C4_B_LEGACY_ECOG_XGBCOX | 0.645794 | -0.010718 | 0.643771 |
| M8C4_D_LEGACY_ECOG_WEIGHT_XGBCOX | 0.645288 | -0.011224 | 0.643795 |
| M8C4_B_LEGACY_ECOG_AFT | 0.642550 | -0.013962 | 0.641150 |
| M8C4_C_HARMONIZED_ECOG_XGBCOX | 0.641352 | -0.015161 | 0.641359 |
| M8C4_A_CLINICAL_BASELINE_XGBCOX | 0.640979 | -0.015533 | 0.640979 |
| M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_XGBCOX | 0.639958 | -0.016554 | 0.639170 |
| M8C4_D_LEGACY_ECOG_WEIGHT_AFT | 0.636484 | -0.020029 | 0.635790 |
| M8C4_A_CLINICAL_BASELINE_AFT | 0.636460 | -0.020052 | 0.636460 |

Repeat-2027 complementary ranking evidence vs K03 is in `reports/m8c4_stage_b_screening.json` (within-fold Spearman and K03-disagreement-pair concordance).

## 5. Stage C repeated validation (all 15 frozen folds)

All 23 predeclared candidates (3 fixed references + 20 new representation/model candidates) completed all 15 outer folds with finite deterministic predictions; no outcome-based shortlist selection.

| Candidate | Role | Model | Clean primary | Δ vs K03 | 95% CI vs K03 | P(Δ>0) | Worst stress | Mean stress | Mean schedule | Worst schedule |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | reference | k03_ensemble_from_m7_components | 0.649928 | +0.000000 | NA | NA | 0.642223 | 0.647185 | NA | NA |
| REF_K02_AFT_XGB_ECOG_FIXED | reference | xgboost_aft | 0.642866 | -0.007061 | [-0.015705, +0.000821] | 0.038000 | 0.638227 | 0.641170 | NA | NA |
| M8C4_B_LEGACY_ECOG_AFT | candidate | xgboost_aft | 0.642866 | -0.007061 | [-0.015705, +0.000821] | 0.038000 | 0.638227 | 0.641170 | 0.641207 | 0.639945 |
| M8C4_B_LEGACY_ECOG_XGBCOX | candidate | xgboost_cox | 0.641138 | -0.008789 | [-0.016954, -0.000895] | 0.014500 | 0.635798 | 0.639173 | 0.639447 | 0.637875 |
| M8C4_A_CLINICAL_BASELINE_AFT | candidate | xgboost_aft | 0.638649 | -0.011279 | [-0.023217, +0.000609] | 0.038000 | 0.638649 | 0.638649 | 0.638649 | 0.638649 |
| M8C4_C_HARMONIZED_ECOG_XGBCOX | candidate | xgboost_cox | 0.637848 | -0.012079 | [-0.022048, -0.001904] | 0.009000 | 0.636362 | 0.637718 | 0.637755 | 0.636601 |
| M8C4_A_CLINICAL_BASELINE_XGBCOX | candidate | xgboost_cox | 0.637539 | -0.012388 | [-0.024982, +0.000547] | 0.031500 | 0.637539 | 0.637539 | 0.637539 | 0.637539 |
| M8C4_C_HARMONIZED_ECOG_AFT | candidate | xgboost_aft | 0.637125 | -0.012803 | [-0.023378, -0.002358] | 0.009500 | 0.635570 | 0.636883 | 0.636683 | 0.635703 |
| M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX | candidate | xgboost_cox | 0.635098 | -0.014829 | [-0.026529, -0.003049] | 0.007000 | 0.634368 | 0.634999 | 0.634709 | 0.631584 |
| M8C4_D_LEGACY_ECOG_WEIGHT_XGBCOX | candidate | xgboost_cox | 0.634657 | -0.015270 | [-0.024821, -0.005515] | 0.000500 | 0.629175 | 0.633450 | 0.633831 | 0.631102 |
| M8C4_E_HARMONIZED_ECOG_WEIGHT_XGBCOX | candidate | xgboost_cox | 0.630602 | -0.019326 | [-0.031340, -0.006753] | 0.000500 | 0.629174 | 0.630728 | 0.631457 | 0.629238 |
| M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_XGBCOX | candidate | xgboost_cox | 0.629881 | -0.020047 | [-0.031969, -0.008453] | 0.000500 | 0.620622 | 0.628600 | 0.630119 | 0.628050 |
| M8C4_D_LEGACY_ECOG_WEIGHT_AFT | candidate | xgboost_aft | 0.629660 | -0.020267 | [-0.031805, -0.008983] | 0.000000 | 0.625059 | 0.628943 | 0.628559 | 0.626183 |
| M8C4_F_LEGACY_ECOG_QOL_XGBCOX | candidate | xgboost_cox | 0.628868 | -0.021060 | [-0.031644, -0.009714] | 0.000000 | 0.624505 | 0.630116 | 0.629773 | 0.626787 |
| REF_K01_ECOG_FIXED | reference | ridge_cox | 0.628566 | -0.021361 | [-0.035358, -0.007655] | 0.000500 | 0.620933 | 0.626055 | NA | NA |
| M8C4_E_HARMONIZED_ECOG_WEIGHT_AFT | candidate | xgboost_aft | 0.628515 | -0.021413 | [-0.035470, -0.007044] | 0.001000 | 0.626634 | 0.628716 | 0.628806 | 0.625758 |
| M8C4_H_HARMONIZED_COMBINED_XGBCOX | candidate | xgboost_cox | 0.625890 | -0.024038 | [-0.037080, -0.010600] | 0.000000 | 0.625387 | 0.627250 | 0.627462 | 0.625952 |
| M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_XGBCOX | candidate | xgboost_cox | 0.625684 | -0.024243 | [-0.037617, -0.010531] | 0.000500 | 0.624922 | 0.626279 | 0.626346 | 0.624722 |
| M8C4_G_HARMONIZED_ECOG_QOL_AFT | candidate | xgboost_aft | 0.624286 | -0.025642 | [-0.039287, -0.011975] | 0.000000 | 0.622962 | 0.625477 | 0.625227 | 0.620047 |
| M8C4_F_LEGACY_ECOG_QOL_AFT | candidate | xgboost_aft | 0.621790 | -0.028138 | [-0.040695, -0.016205] | 0.000000 | 0.619611 | 0.624488 | 0.624335 | 0.620546 |
| M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_AFT | candidate | xgboost_aft | 0.621183 | -0.028745 | [-0.041390, -0.015917] | 0.000000 | 0.616651 | 0.621038 | 0.620837 | 0.617803 |
| M8C4_H_HARMONIZED_COMBINED_AFT | candidate | xgboost_aft | 0.620928 | -0.029000 | [-0.044010, -0.013951] | 0.000000 | 0.620627 | 0.621901 | 0.621747 | 0.619725 |
| M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_AFT | candidate | xgboost_aft | 0.620062 | -0.029866 | [-0.044866, -0.014856] | 0.000000 | 0.619046 | 0.621132 | 0.621497 | 0.617728 |

Best new candidate by clean primary: **M8C4_B_LEGACY_ECOG_AFT** = 0.642866029254 (Δ vs K03 -0.007061, 95% CI [-0.015705, +0.000821]). K03 clean primary remains `0.649927529242`.

## 6. Matched representation comparisons (Stage C, paired bootstrap B=2000 seed=3201)

| Matched pair | Harm | Legacy | Clean delta | 95% CI clean | P(Δ>0) | Schedule mean delta | Clean Δ vs K03 (harm) |
|---|---|---|---:|---|---:|---:|---:|
| M8C4_MATCH_ECOG_AFT | M8C4_C_HARMONIZED_ECOG_AFT | M8C4_B_LEGACY_ECOG_AFT | -0.005741 | [-0.013285, +0.002038] | 0.076500 | -0.004524 | -0.012803 |
| M8C4_MATCH_WEIGHT_AFT | M8C4_E_HARMONIZED_ECOG_WEIGHT_AFT | M8C4_D_LEGACY_ECOG_WEIGHT_AFT | -0.001145 | [-0.010236, +0.008206] | 0.409500 | +0.000246 | -0.021413 |
| M8C4_MATCH_QOL_AFT | M8C4_G_HARMONIZED_ECOG_QOL_AFT | M8C4_F_LEGACY_ECOG_QOL_AFT | +0.002496 | [-0.007593, +0.012450] | 0.672000 | +0.000893 | -0.025642 |
| M8C4_MATCH_SECONDARY_HRBP_AFT | M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_AFT | M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_AFT | -0.001121 | [-0.012521, +0.009698] | 0.419000 | +0.000660 | -0.029866 |
| M8C4_MATCH_ECOG_XGBCOX | M8C4_C_HARMONIZED_ECOG_XGBCOX | M8C4_B_LEGACY_ECOG_XGBCOX | -0.003290 | [-0.010280, +0.003760] | 0.182500 | -0.001692 | -0.012079 |
| M8C4_MATCH_WEIGHT_XGBCOX | M8C4_E_HARMONIZED_ECOG_WEIGHT_XGBCOX | M8C4_D_LEGACY_ECOG_WEIGHT_XGBCOX | -0.004056 | [-0.012909, +0.004656] | 0.196000 | -0.002374 | -0.019326 |
| M8C4_MATCH_QOL_XGBCOX | M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX | M8C4_F_LEGACY_ECOG_QOL_XGBCOX | +0.006231 | [-0.002537, +0.015544] | 0.915000 | +0.004936 | -0.014829 |
| M8C4_MATCH_SECONDARY_HRBP_XGBCOX | M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_XGBCOX | M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_XGBCOX | -0.004197 | [-0.013934, +0.005609] | 0.202000 | -0.003773 | -0.024243 |

Supplementary combined-representation comparisons (H vs E and H vs G):

| Supplementary pair | Clean delta left-right | Mean schedule delta left-right |
|---|---:|---:|
| M8C4_SUPP_H_VS_E_AFT | -0.007587 | -0.007058 |
| M8C4_SUPP_H_VS_G_AFT | -0.003358 | -0.003480 |
| M8C4_SUPP_H_VS_E_XGBCOX | -0.004712 | -0.003995 |
| M8C4_SUPP_H_VS_G_XGBCOX | -0.009209 | -0.007247 |

## 7. Schedule-shift robustness (7 hypothetical selection/removal stresses)

| Candidate | Clean | Mean schedule | Delta vs clean | Worst schedule | Scenario | Worst delta |
|---|---:|---:|---:|---:|---|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | 0.649928 | NA | NA | NA | NA | NA |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.642866 | NA | NA | NA | NA | NA |
| M8C4_B_LEGACY_ECOG_AFT | 0.642866 | 0.641207 | -0.001659 | 0.639945 | SCHED_EARLY_FOLLOWUP_RETAINED | -0.002921 |
| M8C4_B_LEGACY_ECOG_XGBCOX | 0.641138 | 0.639447 | -0.001691 | 0.637875 | SCHED_EARLY_FOLLOWUP_RETAINED | -0.003263 |
| M8C4_A_CLINICAL_BASELINE_AFT | 0.638649 | 0.638649 | +0.000000 | 0.638649 | SCHED_28D_CADENCE | +0.000000 |
| M8C4_C_HARMONIZED_ECOG_XGBCOX | 0.637848 | 0.637755 | -0.000093 | 0.636601 | SCHED_MISSING_LATE_FOLLOWUP | -0.001247 |
| M8C4_A_CLINICAL_BASELINE_XGBCOX | 0.637539 | 0.637539 | +0.000000 | 0.637539 | SCHED_28D_CADENCE | +0.000000 |
| M8C4_C_HARMONIZED_ECOG_AFT | 0.637125 | 0.636683 | -0.000441 | 0.635703 | SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY | -0.001421 |
| M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX | 0.635098 | 0.634709 | -0.000389 | 0.631584 | SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY | -0.003514 |
| M8C4_D_LEGACY_ECOG_WEIGHT_XGBCOX | 0.634657 | 0.633831 | -0.000826 | 0.631102 | SCHED_EARLY_FOLLOWUP_RETAINED | -0.003556 |
| M8C4_E_HARMONIZED_ECOG_WEIGHT_XGBCOX | 0.630602 | 0.631457 | +0.000855 | 0.629238 | SCHED_EARLY_FOLLOWUP_RETAINED | -0.001363 |
| M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_XGBCOX | 0.629881 | 0.630119 | +0.000238 | 0.628050 | SCHED_56D_CADENCE | -0.001831 |
| M8C4_D_LEGACY_ECOG_WEIGHT_AFT | 0.629660 | 0.628559 | -0.001101 | 0.626183 | SCHED_EARLY_FOLLOWUP_RETAINED | -0.003477 |
| M8C4_F_LEGACY_ECOG_QOL_XGBCOX | 0.628868 | 0.629773 | +0.000906 | 0.626787 | SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY | -0.002080 |
| REF_K01_ECOG_FIXED | 0.628566 | NA | NA | NA | NA | NA |
| M8C4_E_HARMONIZED_ECOG_WEIGHT_AFT | 0.628515 | 0.628806 | +0.000291 | 0.625758 | SCHED_LATE_FOLLOWUP_RETAINED | -0.002756 |
| M8C4_H_HARMONIZED_COMBINED_XGBCOX | 0.625890 | 0.627462 | +0.001572 | 0.625952 | SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY | +0.000062 |
| M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_XGBCOX | 0.625684 | 0.626346 | +0.000662 | 0.624722 | SCHED_56D_CADENCE | -0.000963 |
| M8C4_G_HARMONIZED_ECOG_QOL_AFT | 0.624286 | 0.625227 | +0.000942 | 0.620047 | SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY | -0.004238 |
| M8C4_F_LEGACY_ECOG_QOL_AFT | 0.621790 | 0.624335 | +0.002545 | 0.620546 | SCHED_28D_CADENCE | -0.001244 |
| M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_AFT | 0.621183 | 0.620837 | -0.000345 | 0.617803 | SCHED_LATE_FOLLOWUP_RETAINED | -0.003379 |
| M8C4_H_HARMONIZED_COMBINED_AFT | 0.620928 | 0.621747 | +0.000820 | 0.619725 | SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY | -0.001203 |
| M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_AFT | 0.620062 | 0.621497 | +0.001436 | 0.617728 | SCHED_LATE_FOLLOWUP_RETAINED | -0.002334 |

Matched schedule-stress deltas (harmonized minus legacy, per scenario and mean):

| Matched pair | SCHED_28D_CADENCE | SCHED_56D_CADENCE | SCHED_EARLY_FOLLOWUP_RETAINED | SCHED_LATE_FOLLOWUP_RETAINED | SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY | SCHED_MISSING_LATE_FOLLOWUP | SCHED_COMPLETE_QOL_DROPOUT | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M8C4_MATCH_ECOG_AFT | -0.004317 | -0.004356 | -0.002958 | -0.005333 | -0.004774 | -0.004187 | -0.005741 | -0.004524 |
| M8C4_MATCH_WEIGHT_AFT | +0.000450 | -0.002135 | +0.002281 | -0.000999 | +0.001658 | +0.001615 | -0.001145 | +0.000246 |
| M8C4_MATCH_QOL_AFT | +0.003740 | +0.002815 | +0.003283 | -0.000387 | -0.001066 | +0.001990 | -0.004126 | +0.000893 |
| M8C4_MATCH_SECONDARY_HRBP_AFT | +0.001067 | +0.000684 | +0.003279 | -0.000076 | +0.001033 | -0.000247 | -0.001121 | +0.000660 |
| M8C4_MATCH_ECOG_XGBCOX | -0.002175 | -0.002149 | -0.000640 | -0.000082 | -0.001481 | -0.002029 | -0.003290 | -0.001692 |
| M8C4_MATCH_WEIGHT_XGBCOX | -0.002718 | -0.002068 | -0.001864 | -0.001049 | -0.002560 | -0.002302 | -0.004056 | -0.002374 |
| M8C4_MATCH_QOL_XGBCOX | +0.007441 | +0.006859 | +0.006833 | +0.005488 | +0.004796 | +0.006337 | -0.003206 | +0.004936 |
| M8C4_MATCH_SECONDARY_HRBP_XGBCOX | -0.002996 | -0.003328 | -0.003660 | -0.004465 | -0.004148 | -0.003615 | -0.004197 | -0.003773 |

Coverage changes under schedule stresses (full development partition, outcome-independent):

| Scenario | Rows before | Rows after | Removed | Harmonized zero-nonmissing features | QoL legacy zero-nonmissing |
|---|---:|---:|---:|---:|---:|
| SCHED_28D_CADENCE | 14248 | 12262 | 1986 | 0 | 0 |
| SCHED_56D_CADENCE | 14248 | 11412 | 2836 | 0 | 0 |
| SCHED_EARLY_FOLLOWUP_RETAINED | 14248 | 9738 | 4510 | 33 | 0 |
| SCHED_LATE_FOLLOWUP_RETAINED | 14248 | 9514 | 4734 | 15 | 0 |
| SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY | 14248 | 9852 | 4396 | 5 | 0 |
| SCHED_MISSING_LATE_FOLLOWUP | 14248 | 11770 | 2478 | 28 | 0 |
| SCHED_COMPLETE_QOL_DROPOUT | 14248 | 11953 | 2295 | 15 | 25 |

All stresses retain only existing observations (deterministic selection/removal), never move observation days, invent measurements or alter outcomes; clean-fitted pipelines are reused unchanged. These are hypothetical sensitivity checks and do not reproduce hidden trial assessment schedules. Full per-feature availability is in `reports/m8c4_schedule_robustness.json`.

## 8. Thirteen frozen robustness scenarios

| Candidate | Clean primary | Worst stressed | Worst scenario | Worst stress delta | Mean stressed | Mean stress delta |
|---|---:|---:|---|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | 0.649928 | 0.642223 | S05d_longitudinal_absent | -0.007705 | 0.647185 | -0.002742 |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.642866 | 0.638227 | K01_S_ECOG_BASELINE_ONLY | -0.004639 | 0.641170 | -0.001696 |
| M8C4_B_LEGACY_ECOG_AFT | 0.642866 | 0.638227 | K01_S_ECOG_BASELINE_ONLY | -0.004639 | 0.641170 | -0.001696 |
| M8C4_B_LEGACY_ECOG_XGBCOX | 0.641138 | 0.635798 | K01_S_ECOG_BASELINE_ONLY | -0.005340 | 0.639173 | -0.001965 |
| M8C4_A_CLINICAL_BASELINE_AFT | 0.638649 | 0.638649 | K01_S_ECOG_BASELINE_ONLY | +0.000000 | 0.638649 | +0.000000 |
| M8C4_C_HARMONIZED_ECOG_XGBCOX | 0.637848 | 0.636362 | S02_75pct | -0.001486 | 0.637718 | -0.000130 |
| M8C4_A_CLINICAL_BASELINE_XGBCOX | 0.637539 | 0.637539 | K01_S_ECOG_BASELINE_ONLY | +0.000000 | 0.637539 | +0.000000 |
| M8C4_C_HARMONIZED_ECOG_AFT | 0.637125 | 0.635570 | K01_S_ECOG_BASELINE_ONLY | -0.001554 | 0.636883 | -0.000242 |
| M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX | 0.635098 | 0.634368 | K01_S_ECOG_FOLLOWUP_ONLY | -0.000731 | 0.634999 | -0.000099 |
| M8C4_D_LEGACY_ECOG_WEIGHT_XGBCOX | 0.634657 | 0.629175 | K01_S_ECOG_DROPOUT | -0.005482 | 0.633450 | -0.001208 |
| M8C4_E_HARMONIZED_ECOG_WEIGHT_XGBCOX | 0.630602 | 0.629174 | K01_S_ECOG_DROPOUT | -0.001428 | 0.630728 | +0.000127 |
| M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_XGBCOX | 0.629881 | 0.620622 | S02_75pct | -0.009259 | 0.628600 | -0.001281 |
| M8C4_D_LEGACY_ECOG_WEIGHT_AFT | 0.629660 | 0.625059 | K01_S_ECOG_BASELINE_ONLY | -0.004601 | 0.628943 | -0.000717 |
| M8C4_F_LEGACY_ECOG_QOL_XGBCOX | 0.628868 | 0.624505 | K01_S_ECOG_BASELINE_ONLY | -0.004362 | 0.630116 | +0.001249 |
| REF_K01_ECOG_FIXED | 0.628566 | 0.620933 | K01_S_ECOG_BASELINE_ONLY | -0.007634 | 0.626055 | -0.002511 |
| M8C4_E_HARMONIZED_ECOG_WEIGHT_AFT | 0.628515 | 0.626634 | K01_S_ECOG_DROPOUT | -0.001881 | 0.628716 | +0.000201 |
| M8C4_H_HARMONIZED_COMBINED_XGBCOX | 0.625890 | 0.625387 | K01_S_ECOG_FOLLOWUP_ONLY | -0.000502 | 0.627250 | +0.001360 |
| M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_XGBCOX | 0.625684 | 0.624922 | S02_75pct | -0.000763 | 0.626279 | +0.000594 |
| M8C4_G_HARMONIZED_ECOG_QOL_AFT | 0.624286 | 0.622962 | K01_S_ECOG_FOLLOWUP_ONLY | -0.001323 | 0.625477 | +0.001192 |
| M8C4_F_LEGACY_ECOG_QOL_AFT | 0.621790 | 0.619611 | K01_S_ECOG_FOLLOWUP_ONLY | -0.002179 | 0.624488 | +0.002698 |
| M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_AFT | 0.621183 | 0.616651 | S02_75pct | -0.004532 | 0.621038 | -0.000145 |
| M8C4_H_HARMONIZED_COMBINED_AFT | 0.620928 | 0.620627 | K01_S_ECOG_FOLLOWUP_ONLY | -0.000301 | 0.621901 | +0.000973 |
| M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_AFT | 0.620062 | 0.619046 | K01_S_ECOG_FOLLOWUP_ONLY | -0.001016 | 0.621132 | +0.001070 |

Full per-scenario/per-fold robustness details including S03, S06 subgroup diagnostics and paired scenario deltas are in `reports/m8c4_cv_results.json`.

## 9. Complementarity and M8C clinical pseudo-domain diagnostics

| Candidate | Mean within-fold Spearman vs K03 | Mean rank disagreement | Disagreement pairs | Candidate concordance on disagreement | K03 concordance on disagreement | Mean eligible within-domain C |
|---|---:|---:|---:|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | 1.000000 | 0.000000 | 0 | NA | NA | 0.648555 |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.944766 | 0.055234 | 17701 | 0.462996 | 0.537145 | 0.639156 |
| M8C4_B_LEGACY_ECOG_AFT | 0.944766 | 0.055234 | 17701 | 0.462996 | 0.537145 | 0.639156 |
| M8C4_B_LEGACY_ECOG_XGBCOX | 0.945825 | 0.054175 | 17629 | 0.453656 | 0.546174 | 0.641073 |
| M8C4_A_CLINICAL_BASELINE_AFT | 0.860375 | 0.139625 | 28842 | 0.463369 | 0.536960 | 0.634803 |
| M8C4_C_HARMONIZED_ECOG_XGBCOX | 0.910961 | 0.089039 | 22214 | 0.449986 | 0.550149 | 0.638475 |
| M8C4_A_CLINICAL_BASELINE_XGBCOX | 0.868073 | 0.131927 | 27568 | 0.458339 | 0.541534 | 0.637458 |
| M8C4_C_HARMONIZED_ECOG_AFT | 0.896916 | 0.103084 | 24607 | 0.452026 | 0.547893 | 0.635680 |
| M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX | 0.865574 | 0.134426 | 27719 | 0.450900 | 0.549226 | 0.635663 |
| M8C4_D_LEGACY_ECOG_WEIGHT_XGBCOX | 0.919041 | 0.080959 | 21876 | 0.435340 | 0.564546 | 0.632886 |
| M8C4_E_HARMONIZED_ECOG_WEIGHT_XGBCOX | 0.863238 | 0.136762 | 28972 | 0.438613 | 0.561266 | 0.631253 |
| M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_XGBCOX | 0.870607 | 0.129393 | 27501 | 0.431893 | 0.568088 | 0.631452 |
| M8C4_D_LEGACY_ECOG_WEIGHT_AFT | 0.872727 | 0.127273 | 26611 | 0.429841 | 0.570215 | 0.625716 |
| M8C4_F_LEGACY_ECOG_QOL_XGBCOX | 0.881230 | 0.118770 | 26319 | 0.426726 | 0.573464 | 0.630070 |
| REF_K01_ECOG_FIXED | 0.841764 | 0.158236 | 31208 | 0.436779 | 0.563253 | 0.627316 |
| M8C4_E_HARMONIZED_ECOG_WEIGHT_AFT | 0.820585 | 0.179415 | 32456 | 0.439195 | 0.560759 | 0.624376 |
| M8C4_H_HARMONIZED_COMBINED_XGBCOX | 0.838050 | 0.161950 | 31417 | 0.429704 | 0.570328 | 0.626100 |
| M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_XGBCOX | 0.822958 | 0.177042 | 32677 | 0.431129 | 0.568840 | 0.628578 |
| M8C4_G_HARMONIZED_ECOG_QOL_AFT | 0.817463 | 0.182537 | 33136 | 0.429020 | 0.571101 | 0.622159 |
| M8C4_F_LEGACY_ECOG_QOL_AFT | 0.850015 | 0.149985 | 29295 | 0.411674 | 0.588326 | 0.617647 |
| M8C4_D2_LEGACY_ECOG_WEIGHT_HRBP_AFT | 0.835277 | 0.164723 | 30473 | 0.412890 | 0.586979 | 0.615292 |
| M8C4_H_HARMONIZED_COMBINED_AFT | 0.780752 | 0.219248 | 35980 | 0.425862 | 0.574291 | 0.618097 |
| M8C4_E2_HARMONIZED_ECOG_WEIGHT_HRBP_AFT | 0.772342 | 0.227658 | 36997 | 0.425670 | 0.574506 | 0.618561 |

Disagreement-pair concordance quantifies complementary correction of K03 ordering errors; no ensemble weights or M9 promotion were optimized. Clinical pseudo-domains are descriptive registry proxies only.

## 10. Resources, integrity and tests

- New candidate fit + 13-scenario robustness + 7-scenario schedule runtime from checkpoints: 41.04 s. Cached-checkpoint report rebuild reused existing stress raw frames.
- Stage C folds computed this run: 0; reused: 300.
- Initial fresh full CPU campaign observed (/usr/bin/time -v, all 20 new candidates across 5 Stage B + 15 Stage C folds from scratch): wall 277.07 s; max RSS 789472 KiB; user 342.81 s; system 0.99 s. The cached-checkpoint rebuild subsequently reused all 300 Stage C fold checkpoints.
- Local regression tests: 254 passed, 0 failed, 0 skipped in 171.31 s (GNU wall 171.72 s; max RSS 388,900 KiB; CPU-only)
- Integrity: 19 raw CSVs, frozen M3 partitions/fingerprints, M1–M8C.3 evidence, M8B artifacts/configs, K01–K03 configs/notebooks and existing M5 feature semantics preserved; confirmation partition and hidden test untouched; no synthetic hidden-trial patients, masked-code mapping, transductive pseudo-labeling, deployment weight optimization, notebook generation, GPU execution, submission or M9 advancement.
- Patient-level checkpoints remain only under ignored `artifacts/m8c4/`; committed reports are aggregate-only and contain no patient identifiers.

## 11. Interpretation and recommended next action

- K03 remains the immutable deployment champion (`0.649927529242` clean; `0.647185483631` mean 13-scenario stress). The strongest new candidate by clean primary is `M8C4_B_LEGACY_ECOG_AFT` (`0.642866029254`), with matched representation effects reported above.
- Matched harmonized-vs-legacy evidence: best clean delta `+0.006231` for M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX vs M8C4_F_LEGACY_ECOG_QOL_XGBCOX (95% CI [-0.002537, +0.015544], P(Δ>0)=0.915000); best mean schedule-stress delta `+0.004936` for M8C4_MATCH_QOL_XGBCOX. The locked practical threshold is +0.003 clean or +0.005 schedule with clean degradation <=0.003.
- The best harmonized-representation candidate remains below K03 and below the legacy ECOG reference B: M8C4_C_HARMONIZED_ECOG_XGBCOX clean `0.637848233291` (Δ vs K03 `-0.012079`, worst stress `0.636362`, schedule mean `0.637755`). Harmonized ECOG, weight, secondary HR/BP and combined representations do not show meaningful clean or schedule-stress improvement over matched legacy comparators; ECOG/weight changes are negative on repeated CV.
- The only positive repeated-CV matched signal is the harmonized QoL representation for XGBoost Cox (+0.006231 clean; CI includes zero; schedule mean +0.004936, just below the +0.005 route threshold), which was not the Stage B qualifying pair and remains much weaker than K03/legacy ECOG; Stage B's qualifying QOL_AFT pair shrinks to +0.002496 clean in repeated CV. Overall evidence is mixed-to-negative for temporal harmonization as a route to improve registry prediction or schedule robustness; this is recorded without search expansion or promotion.
- No promotion, deployment ensemble weighting or M9 advancement is performed; K03 remains the immutable deployment champion and the next action is Architect review plus Owner authorization.
- Recommended next action: Architect review of M8C.4 evidence and Owner authorization decision; stop here and await review.

Deliverables: `configs/m8c4_temporal_harmonization.json`, `src/novartis_pfs/features/m8c4_temporal.py`, `src/novartis_pfs/features/m8c4_schedule.py`, `src/novartis_pfs/modeling/m8c4_runner.py`, `reports/m8c4_temporal_coverage.json`, `reports/m8c4_feature_manifest.json`, `reports/m8c4_cv_results.json`, `reports/m8c4_schedule_robustness.json`, `reports/m8c4_complementarity.json`, `reports/m8c4_candidate_comparison.csv`, `reports/M8C_4_temporal_harmonization.md`, tests `tests/test_m8c4_temporal.py` and `tests/test_m8c4_evidence.py`.

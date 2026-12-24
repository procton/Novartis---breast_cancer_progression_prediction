# M9.3 — Complementary Native Survival Model Research

**Status:** COMPLETE locally — awaiting Architect review and Owner authorization.  
**Starting checkpoint:** `940694739d7cc495bb5a2366130e4218f4bbe4b3`  
**Configuration:** `configs/m9_3_complementary_survival.json` SHA-256 `03f58d538fb8d66907ee5dfcfcb8cd0b132faf4eceb8c79649495acf18958ef0`  
**Date:** 2026-12-24  
**Deployment effect:** none — K03 (`ENS_K02_XGBCOX_RANK`) remains immutable reference champion; no M9.1 threshold changes, automatic promotion, full-data refit, confirmation/M10 evaluation, Kaggle notebook, GPU execution or submission.

## 1. Scope and compliance

- Evaluated only the frozen 974-patient development partition across 15 frozen outer folds; 172-patient confirmation partition untouched.
- Verified 41 protected artifact hashes and 19 raw CSV files unchanged.
- Exactly the eight accepted M8B CPU CatBoost/RSF/ExtraTrees candidates and the locked 26-row fixed panel were evaluated; no new hyperparameters, seeds, weights, subgroup routing, stacking, public-leaderboard tuning, TabICL retraining, ACA/confirmation/M10 work or notebook/GPU execution.
- All patient-level predictions, fitted model states and artifacts remain exclusively under ignored `artifacts/m9_3/`; committed reports are aggregate-only.

## 2. Stage A — Environment, adapter and reference verification

- Isolated CPU environment `experiments/local/m8b/venv_cpu`: Python `3.12.12`, packages `catboost==1.2.10, numpy==2.5.5, pandas==2.3.3, scikit-learn==1.9.1, scikit-survival==0.28.0, scipy==1.18.1, xgboost-cpu==3.5.0`; matches accepted smoke provenance and expected environment. Main accepted environment observed unchanged and was not modified.
- M8B config `configs/m8b_gpu_research.json` SHA-256 `b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8`; accepted smoke report `reports/m8b_cpu_adapter_smoke.json` SHA-256 `5b9ddeda9e47b59b88ce0d1d0d470b2fe15fd94f63b42857f1731b7b0d8db8d7`. Archived smoke report recorded earlier config hash `c35c425ba8fc22a5b33413b071d41c4c152c2ebe5d0a3611e34dfcfc3193a9ef`; current eight CPU candidate definitions and adapters were verified unchanged and fresh synthetic smoke reproduced accepted results (max correlation abs diff `1.110e-16`, tolerance `1e-12`).
- Adapter/source hashes verified; fresh synthetic smoke all 8 candidates PASS (`125` events / `15` censored rows; all finite, positive risk direction and target semantics checks passed).
- Target semantics verified: CatBoost Cox signed landmark-relative survival time (positive event, negative censored) native Cox margin; CatBoost SurvivalAft 2D target lower=time, upper=time for events and -1 for censoring with risk = negative predicted time; scikit-survival forests structured observed event/time with no censored progression-time imputation and native higher hazard risk. No censoring reinterpretation or censored time imputation occurred.
- K03 reference reconstruction exact: clean `0.649927529242`, worst frozen `0.642222758886` at `S05d_longitudinal_absent`, mean frozen `0.647185483631`.
- M9.1 W10 reference reconstruction exact: clean `0.651638516494`, worst frozen `0.643065124583`, mean frozen `0.648559823415`; T730 normalized clean `0.642519950438`. M9.2 fold artifacts verified; max array reconstruction diff `0.000e+00`, max fold score diff `0.000e+00` (tolerance `1e-12`); no TabICL retraining.

## 3. Stage B/C — Locked native candidates and frozen CV

Eight accepted M8B CPU candidates were fit once per candidate per outer fold on the complete outer-training partition with fold-local training-only preprocessing, fixed accepted hyperparameters and fixed 4-thread worker policy; each fitted state predicted training-reference, clean and all 20 stress validation cases in one concatenated adapter call and was then released.

| Standalone candidate | Kind | Representation | Clean primary | Worst frozen | Mean frozen |
|---|---|---|---:|---:|---:|
| `CPU_CATBOOST_COX_COMPACT` | catboost_cox | compact_encoded | 0.636307 | 0.629666 (K01_S_ECOG_DROPOUT) | 0.633805 |
| `CPU_CATBOOST_COX_TRANSFER` | catboost_cox | transfer_encoded | 0.619165 | 0.589852 (S05e_prior_history_absent) | 0.618185 |
| `CPU_CATBOOST_AFT_COMPACT` | catboost_survival_aft | compact_encoded | 0.643688 | 0.636505 (K01_S_ECOG_DROPOUT) | 0.640954 |
| `CPU_CATBOOST_AFT_TRANSFER` | catboost_survival_aft | transfer_encoded | 0.623864 | 0.596057 (S05e_prior_history_absent) | 0.622612 |
| `CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | random_survival_forest | compact_encoded | 0.636190 | 0.631202 (K01_S_ECOG_BASELINE_ONLY) | 0.635661 |
| `CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | random_survival_forest | transfer_encoded | 0.609043 | 0.575138 (S05e_prior_history_absent) | 0.608594 |
| `CPU_EXTRA_SURVIVAL_TREES_COMPACT` | extra_survival_trees | compact_encoded | 0.627953 | 0.622433 (K01_S_ECOG_BASELINE_ONLY) | 0.627559 |
| `CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | extra_survival_trees | transfer_encoded | 0.629774 | 0.615201 (S05e_prior_history_absent) | 0.628288 |

## 4. Stage D/E — Locked panel, clean repeated CV and paired uncertainty

**Locked panel (26 rows):** `REF_K03` (`K03`), `REF_M9_1_W10` (`0.90*K03 + 0.10*T730`), eight standalone `P_i` candidates, and for each `P_i`: `M9_3_A15_<P_i>` = `0.85*K03 + 0.15*P_i` and `M9_3_B15_<P_i>` = `0.75*K03 + 0.10*T730 + 0.15*P_i`. Each `P_i` is normalized by its own outer-training-only ECDF reference; no combined-score re-normalization.

| Candidate | Role | Clean primary | Δ K03 | Fold W/L/T K03 | Bootstrap Δ K03 [95% CI] | Δ M9.1 W10 | Bootstrap Δ W10 [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| `REF_K03` | reference | 0.649928 | +0.000000 | 0/0/15 | reference | -0.001711 | -0.001696 [-0.003335, -0.000120] |
| `REF_M9_1_W10` | reference | 0.651639 | +0.001711 | 12/3/0 | +0.001696 [+0.000120, +0.003335] | +0.000000 | reference |
| `CPU_CATBOOST_COX_COMPACT` | standalone_native_component | 0.636307 | -0.013620 | 5/10/0 | -0.013769 [-0.025174, -0.002345] | -0.015331 | -0.015465 [-0.026796, -0.004515] |
| `CPU_CATBOOST_COX_TRANSFER` | standalone_native_component | 0.619165 | -0.030762 | 1/14/0 | -0.030354 [-0.046505, -0.014304] | -0.032473 | -0.032050 [-0.048376, -0.016013] |
| `CPU_CATBOOST_AFT_COMPACT` | standalone_native_component | 0.643688 | -0.006240 | 4/11/0 | -0.006348 [-0.016411, +0.004016] | -0.007951 | -0.008044 [-0.017729, +0.001693] |
| `CPU_CATBOOST_AFT_TRANSFER` | standalone_native_component | 0.623864 | -0.026063 | 0/15/0 | -0.025936 [-0.041029, -0.011122] | -0.027774 | -0.027632 [-0.042928, -0.012254] |
| `CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | standalone_native_component | 0.636190 | -0.013737 | 2/13/0 | -0.013942 [-0.025469, -0.002749] | -0.015448 | -0.015638 [-0.026581, -0.004772] |
| `CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | standalone_native_component | 0.609043 | -0.040885 | 0/15/0 | -0.040621 [-0.060136, -0.021865] | -0.042596 | -0.042317 [-0.061961, -0.023765] |
| `CPU_EXTRA_SURVIVAL_TREES_COMPACT` | standalone_native_component | 0.627953 | -0.021975 | 2/13/0 | -0.022229 [-0.036981, -0.008339] | -0.023686 | -0.023925 [-0.038456, -0.010514] |
| `CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | standalone_native_component | 0.629774 | -0.020154 | 2/13/0 | -0.020059 [-0.033931, -0.006385] | -0.021865 | -0.021755 [-0.035788, -0.007847] |
| `M9_3_A15_CPU_CATBOOST_COX_COMPACT` | complementary_ensemble_candidate | 0.651007 | +0.001080 | 11/4/0 | +0.001057 [-0.001044, +0.003117] | -0.000631 | -0.000639 [-0.002734, +0.001422] |
| `M9_3_B15_CPU_CATBOOST_COX_COMPACT` | complementary_ensemble_candidate | 0.651883 | +0.001956 | 10/5/0 | +0.001931 [-0.001016, +0.004770] | +0.000245 | +0.000235 [-0.001791, +0.002268] |
| `M9_3_A15_CPU_CATBOOST_COX_TRANSFER` | complementary_ensemble_candidate | 0.649951 | +0.000023 | 4/11/0 | +0.000068 [-0.002556, +0.002643] | -0.001688 | -0.001628 [-0.004788, +0.001526] |
| `M9_3_B15_CPU_CATBOOST_COX_TRANSFER` | complementary_ensemble_candidate | 0.651182 | +0.001254 | 11/4/0 | +0.001310 [-0.001373, +0.003992] | -0.000457 | -0.000385 [-0.003123, +0.002237] |
| `M9_3_A15_CPU_CATBOOST_AFT_COMPACT` | complementary_ensemble_candidate | 0.650937 | +0.001009 | 11/4/0 | +0.000994 [-0.000933, +0.002900] | -0.000702 | -0.000702 [-0.002570, +0.001147] |
| `M9_3_B15_CPU_CATBOOST_AFT_COMPACT` | complementary_ensemble_candidate | 0.651566 | +0.001639 | 10/4/1 | +0.001619 [-0.001122, +0.004461] | -0.000072 | -0.000076 [-0.001882, +0.001833] |
| `M9_3_A15_CPU_CATBOOST_AFT_TRANSFER` | complementary_ensemble_candidate | 0.650185 | +0.000257 | 9/6/0 | +0.000274 [-0.002248, +0.002897] | -0.001454 | -0.001422 [-0.004470, +0.001805] |
| `M9_3_B15_CPU_CATBOOST_AFT_TRANSFER` | complementary_ensemble_candidate | 0.651683 | +0.001756 | 9/6/0 | +0.001763 [-0.000901, +0.004362] | +0.000045 | +0.000067 [-0.002524, +0.002678] |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | complementary_ensemble_candidate | 0.649607 | -0.000321 | 7/8/0 | -0.000363 [-0.002339, +0.001614] | -0.002032 | -0.002058 [-0.004143, -0.000074] |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | complementary_ensemble_candidate | 0.650533 | +0.000606 | 8/7/0 | +0.000564 [-0.002313, +0.003346] | -0.001105 | -0.001131 [-0.003281, +0.000897] |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | complementary_ensemble_candidate | 0.649298 | -0.000630 | 7/8/0 | -0.000603 [-0.003012, +0.001851] | -0.002341 | -0.002299 [-0.005242, +0.000767] |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | complementary_ensemble_candidate | 0.650865 | +0.000938 | 9/6/0 | +0.000955 [-0.001653, +0.003640] | -0.000773 | -0.000741 [-0.003232, +0.001895] |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | complementary_ensemble_candidate | 0.649447 | -0.000480 | 6/9/0 | -0.000514 [-0.003022, +0.002039] | -0.002191 | -0.002210 [-0.004792, +0.000309] |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | complementary_ensemble_candidate | 0.650725 | +0.000798 | 9/6/0 | +0.000765 [-0.002331, +0.003963] | -0.000913 | -0.000931 [-0.003503, +0.001599] |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | complementary_ensemble_candidate | 0.649703 | -0.000225 | 9/6/0 | -0.000213 [-0.002319, +0.001863] | -0.001936 | -0.001909 [-0.004529, +0.000784] |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | complementary_ensemble_candidate | 0.650878 | +0.000950 | 8/7/0 | +0.000966 [-0.001452, +0.003284] | -0.000761 | -0.000730 [-0.002895, +0.001476] |

Bootstrap B=2000, seed 3201, paired patient-level resampling with common weights across all 26 panel rows and repeats on fixed OOF predictions; frequencies are not posterior probabilities and zero-spanning intervals do not establish significance. Repeated outer folds overlap and development-set model-selection uncertainty is accumulated; these results are exploratory development evidence only.

### Matched ensemble-minus-standalone contribution (clean CV)

| Ensemble variant | Standalone component | Observed Δ | Bootstrap 95% CI |
|---|---|---:|---:|
| `M9_3_A15_CPU_CATBOOST_COX_COMPACT` | `CPU_CATBOOST_COX_COMPACT` | +0.014700 | [+0.004950, +0.024889] |
| `M9_3_A15_CPU_CATBOOST_COX_TRANSFER` | `CPU_CATBOOST_COX_TRANSFER` | +0.030785 | [+0.016555, +0.044122] |
| `M9_3_A15_CPU_CATBOOST_AFT_COMPACT` | `CPU_CATBOOST_AFT_COMPACT` | +0.007249 | [-0.001409, +0.016022] |
| `M9_3_A15_CPU_CATBOOST_AFT_TRANSFER` | `CPU_CATBOOST_AFT_TRANSFER` | +0.026321 | [+0.013454, +0.039168] |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | `CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | +0.013417 | [+0.003869, +0.023395] |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | `CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | +0.040255 | [+0.023243, +0.057375] |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | `CPU_EXTRA_SURVIVAL_TREES_COMPACT` | +0.021494 | [+0.009736, +0.034503] |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | `CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | +0.019929 | [+0.007668, +0.031878] |
| `M9_3_B15_CPU_CATBOOST_COX_COMPACT` | `CPU_CATBOOST_COX_COMPACT` | +0.015576 | [+0.006172, +0.025322] |
| `M9_3_B15_CPU_CATBOOST_COX_TRANSFER` | `CPU_CATBOOST_COX_TRANSFER` | +0.032016 | [+0.017690, +0.045737] |
| `M9_3_B15_CPU_CATBOOST_AFT_COMPACT` | `CPU_CATBOOST_AFT_COMPACT` | +0.007878 | [-0.000428, +0.016157] |
| `M9_3_B15_CPU_CATBOOST_AFT_TRANSFER` | `CPU_CATBOOST_AFT_TRANSFER` | +0.027819 | [+0.014838, +0.040878] |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | `CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | +0.014343 | [+0.005235, +0.023780] |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | `CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | +0.041823 | [+0.024971, +0.059314] |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | `CPU_EXTRA_SURVIVAL_TREES_COMPACT` | +0.022772 | [+0.011238, +0.035309] |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | `CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | +0.021104 | [+0.008875, +0.033378] |

## 5. Complementarity relative to K03

| Candidate | Within-fold Spearman | Pair disagreement fraction | Recovered equiv. pairs† | Lost equiv. pairs† | Net equiv. pairs† |
|---|---:|---:|---:|---:|---:|
| `REF_K03` | 1.0000 | 0.0000 | 0.00 | 0.00 | 0.00 |
| `REF_M9_1_W10` | 0.9979 | 0.0162 | 1629.50 | 1319.00 | 310.50 |
| `CPU_CATBOOST_COX_COMPACT` | 0.8507 | 0.1643 | 13714.50 | 16232.00 | -2517.50 |
| `CPU_CATBOOST_COX_TRANSFER` | 0.7740 | 0.1994 | 15356.00 | 20959.50 | -5603.50 |
| `CPU_CATBOOST_AFT_COMPACT` | 0.8986 | 0.1311 | 11309.50 | 12502.00 | -1192.50 |
| `CPU_CATBOOST_AFT_TRANSFER` | 0.7780 | 0.1938 | 15292.50 | 20076.00 | -4783.50 |
| `CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | 0.8910 | 0.1424 | 11686.00 | 14221.00 | -2535.00 |
| `CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | 0.7293 | 0.2246 | 16698.00 | 24190.50 | -7492.50 |
| `CPU_EXTRA_SURVIVAL_TREES_COMPACT` | 0.8268 | 0.1807 | 14423.00 | 18480.50 | -4057.50 |
| `CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | 0.8431 | 0.1673 | 13374.50 | 17096.00 | -3721.50 |
| `M9_3_A15_CPU_CATBOOST_COX_COMPACT` | 0.9956 | 0.0253 | 2410.50 | 2215.50 | 195.00 |
| `M9_3_B15_CPU_CATBOOST_COX_COMPACT` | 0.9921 | 0.0347 | 3348.50 | 2993.00 | 355.50 |
| `M9_3_A15_CPU_CATBOOST_COX_TRANSFER` | 0.9942 | 0.0294 | 2691.00 | 2681.00 | 10.00 |
| `M9_3_B15_CPU_CATBOOST_COX_TRANSFER` | 0.9932 | 0.0328 | 3119.50 | 2883.00 | 236.50 |
| `M9_3_A15_CPU_CATBOOST_AFT_COMPACT` | 0.9969 | 0.0201 | 1920.50 | 1742.00 | 178.50 |
| `M9_3_B15_CPU_CATBOOST_AFT_COMPACT` | 0.9934 | 0.0305 | 2933.50 | 2640.50 | 293.00 |
| `M9_3_A15_CPU_CATBOOST_AFT_TRANSFER` | 0.9943 | 0.0285 | 2626.50 | 2577.50 | 49.00 |
| `M9_3_B15_CPU_CATBOOST_AFT_TRANSFER` | 0.9933 | 0.0316 | 3056.00 | 2731.50 | 324.50 |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | 0.9970 | 0.0211 | 1890.00 | 1951.00 | -61.00 |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | 0.9934 | 0.0319 | 2968.00 | 2858.50 | 109.50 |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | 0.9959 | 0.0254 | 2258.00 | 2371.00 | -113.00 |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | 0.9947 | 0.0296 | 2793.00 | 2618.50 | 174.50 |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | 0.9952 | 0.0271 | 2428.50 | 2522.00 | -93.50 |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | 0.9916 | 0.0364 | 3396.00 | 3254.50 | 141.50 |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | 0.9967 | 0.0215 | 1940.00 | 1982.00 | -42.00 |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | 0.9955 | 0.0264 | 2499.50 | 2327.00 | 172.50 |

†Descriptive totals across 15 overlapping fold evaluations, not independent. Full complementarity vs M9.1 W10 and matched ensemble-vs-standalone complementarity are in `reports/m9_3_complementarity.json`.

## 6. Stage F — Robustness, schedule and pseudo-domain evaluation

| Candidate | Worst frozen (scenario) | Δ worst frozen K03 | Mean frozen | Δ mean frozen K03 | Worst schedule | Mean schedule | Mean eligible pseudo-domain | Δ pseudo K03 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `REF_K03` | 0.642223 (S05d_longitudinal_absent) | +0.000000 | 0.647185 | +0.000000 | 0.645895 | 0.648129 | 0.648555 | +0.000000 |
| `REF_M9_1_W10` | 0.643065 (S05d_longitudinal_absent) | +0.000842 | 0.648560 | +0.001374 | 0.647379 | 0.649536 | 0.650401 | +0.001847 |
| `CPU_CATBOOST_COX_COMPACT` | 0.629666 (K01_S_ECOG_DROPOUT) | -0.012557 | 0.633805 | -0.013380 | 0.634075 | 0.634917 | 0.634540 | -0.014014 |
| `CPU_CATBOOST_COX_TRANSFER` | 0.589852 (S05e_prior_history_absent) | -0.052370 | 0.618185 | -0.029001 | 0.615826 | 0.619454 | 0.612392 | -0.036163 |
| `CPU_CATBOOST_AFT_COMPACT` | 0.636505 (K01_S_ECOG_DROPOUT) | -0.005718 | 0.640954 | -0.006231 | 0.638609 | 0.641119 | 0.642589 | -0.005966 |
| `CPU_CATBOOST_AFT_TRANSFER` | 0.596057 (S05e_prior_history_absent) | -0.046165 | 0.622612 | -0.024573 | 0.620921 | 0.622832 | 0.618688 | -0.029866 |
| `CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | 0.631202 (K01_S_ECOG_BASELINE_ONLY) | -0.011020 | 0.635661 | -0.011525 | 0.634308 | 0.635007 | 0.633534 | -0.015021 |
| `CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | 0.575138 (S05e_prior_history_absent) | -0.067085 | 0.608594 | -0.038591 | 0.607275 | 0.610581 | 0.605912 | -0.042642 |
| `CPU_EXTRA_SURVIVAL_TREES_COMPACT` | 0.622433 (K01_S_ECOG_BASELINE_ONLY) | -0.019789 | 0.627559 | -0.019627 | 0.626043 | 0.627014 | 0.625675 | -0.022880 |
| `CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | 0.615201 (S05e_prior_history_absent) | -0.027022 | 0.628288 | -0.018898 | 0.627047 | 0.629460 | 0.626644 | -0.021910 |
| `M9_3_A15_CPU_CATBOOST_COX_COMPACT` | 0.643022 (S05d_longitudinal_absent) | +0.000800 | 0.648108 | +0.000923 | 0.647187 | 0.649266 | 0.650672 | +0.002117 |
| `M9_3_B15_CPU_CATBOOST_COX_COMPACT` | 0.643776 (S05d_longitudinal_absent) | +0.001553 | 0.649008 | +0.001823 | 0.648316 | 0.650117 | 0.651246 | +0.002692 |
| `M9_3_A15_CPU_CATBOOST_COX_TRANSFER` | 0.642784 (S05d_longitudinal_absent) | +0.000561 | 0.647037 | -0.000148 | 0.645992 | 0.648189 | 0.649154 | +0.000599 |
| `M9_3_B15_CPU_CATBOOST_COX_TRANSFER` | 0.643586 (S05d_longitudinal_absent) | +0.001364 | 0.648157 | +0.000971 | 0.647369 | 0.649310 | 0.650070 | +0.001515 |
| `M9_3_A15_CPU_CATBOOST_AFT_COMPACT` | 0.643113 (S05d_longitudinal_absent) | +0.000890 | 0.648018 | +0.000833 | 0.646940 | 0.648946 | 0.649904 | +0.001349 |
| `M9_3_B15_CPU_CATBOOST_AFT_COMPACT` | 0.643690 (S05d_longitudinal_absent) | +0.001467 | 0.648808 | +0.001623 | 0.647796 | 0.649793 | 0.650365 | +0.001811 |
| `M9_3_A15_CPU_CATBOOST_AFT_TRANSFER` | 0.642519 (S05d_longitudinal_absent) | +0.000296 | 0.647252 | +0.000066 | 0.646302 | 0.648345 | 0.648311 | -0.000244 |
| `M9_3_B15_CPU_CATBOOST_AFT_TRANSFER` | 0.643499 (S05d_longitudinal_absent) | +0.001276 | 0.648573 | +0.001388 | 0.647274 | 0.649633 | 0.649853 | +0.001298 |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | 0.643092 (S05d_longitudinal_absent) | +0.000869 | 0.647300 | +0.000115 | 0.645959 | 0.648121 | 0.647974 | -0.000580 |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | 0.643553 (S05d_longitudinal_absent) | +0.001331 | 0.648181 | +0.000995 | 0.647056 | 0.648815 | 0.649350 | +0.000796 |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | 0.642283 (S05d_longitudinal_absent) | +0.000060 | 0.646740 | -0.000445 | 0.645811 | 0.647890 | 0.647876 | -0.000679 |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | 0.643424 (S05d_longitudinal_absent) | +0.001201 | 0.648105 | +0.000919 | 0.646992 | 0.649033 | 0.649783 | +0.001229 |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | 0.643158 (S05d_longitudinal_absent) | +0.000936 | 0.647137 | -0.000048 | 0.645888 | 0.647977 | 0.648131 | -0.000423 |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | 0.643448 (S05d_longitudinal_absent) | +0.001226 | 0.648142 | +0.000956 | 0.647538 | 0.649130 | 0.649305 | +0.000750 |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | 0.642957 (S05d_longitudinal_absent) | +0.000734 | 0.647032 | -0.000154 | 0.645829 | 0.647991 | 0.648567 | +0.000013 |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | 0.643486 (S05d_longitudinal_absent) | +0.001263 | 0.648065 | +0.000880 | 0.646924 | 0.649198 | 0.649836 | +0.001281 |

### Frozen scenario primary concordance (references and ensemble candidates)

| Scenario | `REF_K03` | `REF_M9_1_W10` | `M9_3_A15_CPU_CATBOOST_COX_COMPACT` | `M9_3_B15_CPU_CATBOOST_COX_COMPACT` | `M9_3_A15_CPU_CATBOOST_COX_TRANSFER` | `M9_3_B15_CPU_CATBOOST_COX_TRANSFER` | `M9_3_A15_CPU_CATBOOST_AFT_COMPACT` | `M9_3_B15_CPU_CATBOOST_AFT_COMPACT` | `M9_3_A15_CPU_CATBOOST_AFT_TRANSFER` | `M9_3_B15_CPU_CATBOOST_AFT_TRANSFER` | `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S01` | 0.649928 | 0.651639 | 0.651007 | 0.651883 | 0.649951 | 0.651182 | 0.650937 | 0.651566 | 0.650185 | 0.651683 | 0.649607 | 0.650533 | 0.649298 | 0.650865 | 0.649447 | 0.650725 | 0.649703 | 0.650878 |
| `S02_75pct` | 0.643047 | 0.644889 | 0.644970 | 0.646115 | 0.643776 | 0.645078 | 0.644403 | 0.645565 | 0.644152 | 0.645390 | 0.643795 | 0.645164 | 0.644207 | 0.645397 | 0.643704 | 0.644935 | 0.643652 | 0.644925 |
| `S02_50pct` | 0.644059 | 0.645963 | 0.644867 | 0.646284 | 0.644157 | 0.645593 | 0.644753 | 0.646237 | 0.644881 | 0.646425 | 0.644645 | 0.646076 | 0.644796 | 0.646270 | 0.644579 | 0.645447 | 0.644426 | 0.645368 |
| `S04` | 0.649928 | 0.651639 | 0.651007 | 0.651883 | 0.649951 | 0.651182 | 0.650937 | 0.651566 | 0.650185 | 0.651683 | 0.649607 | 0.650533 | 0.649298 | 0.650865 | 0.649447 | 0.650725 | 0.649703 | 0.650878 |
| `S05a_ecg_absent` | 0.648782 | 0.650084 | 0.649900 | 0.650555 | 0.649002 | 0.650490 | 0.649633 | 0.650564 | 0.649822 | 0.651027 | 0.648999 | 0.649578 | 0.648615 | 0.650122 | 0.648780 | 0.649959 | 0.649280 | 0.650417 |
| `S05b_qol_absent` | 0.649363 | 0.650358 | 0.650717 | 0.651658 | 0.649341 | 0.650719 | 0.650306 | 0.651344 | 0.648980 | 0.650452 | 0.649415 | 0.649925 | 0.648929 | 0.649732 | 0.648853 | 0.650202 | 0.649054 | 0.649491 |
| `S05c_ecg_and_qol_absent` | 0.648635 | 0.649831 | 0.650076 | 0.650679 | 0.648856 | 0.650152 | 0.648981 | 0.650474 | 0.648942 | 0.650456 | 0.648488 | 0.649362 | 0.648031 | 0.649554 | 0.648333 | 0.649219 | 0.648504 | 0.649572 |
| `S05d_longitudinal_absent` | 0.642223 | 0.643065 | 0.643022 | 0.643776 | 0.642784 | 0.643586 | 0.643113 | 0.643690 | 0.642519 | 0.643499 | 0.643092 | 0.643553 | 0.642283 | 0.643424 | 0.643158 | 0.643448 | 0.642957 | 0.643486 |
| `S05e_prior_history_absent` | 0.646891 | 0.648942 | 0.648307 | 0.649948 | 0.644680 | 0.646061 | 0.648779 | 0.649905 | 0.644346 | 0.646299 | 0.647622 | 0.648965 | 0.644932 | 0.646959 | 0.646679 | 0.648096 | 0.645338 | 0.646961 |
| `S03_input_ablation` | 0.650311 | 0.651763 | 0.651225 | 0.651909 | 0.649973 | 0.651117 | 0.650991 | 0.651745 | 0.650260 | 0.651879 | 0.649848 | 0.650715 | 0.649636 | 0.651168 | 0.649740 | 0.650961 | 0.649899 | 0.651233 |
| `K01_S_ECOG_DROPOUT` | 0.645877 | 0.646271 | 0.645964 | 0.646291 | 0.645076 | 0.645557 | 0.645816 | 0.646216 | 0.645478 | 0.645967 | 0.645847 | 0.646384 | 0.644803 | 0.645549 | 0.645871 | 0.646427 | 0.645119 | 0.645962 |
| `K01_S_ECOG_BASELINE_ONLY` | 0.645710 | 0.646903 | 0.645727 | 0.646853 | 0.645633 | 0.646409 | 0.646390 | 0.646466 | 0.646024 | 0.647075 | 0.645133 | 0.645958 | 0.645264 | 0.646479 | 0.645038 | 0.646115 | 0.645931 | 0.646564 |
| `K01_S_ECOG_FOLLOWUP_ONLY` | 0.648657 | 0.649932 | 0.648618 | 0.649274 | 0.648310 | 0.648911 | 0.649197 | 0.649167 | 0.648496 | 0.649618 | 0.648808 | 0.649601 | 0.647529 | 0.648977 | 0.649158 | 0.649582 | 0.647848 | 0.649116 |

### Schedule scenario primary concordance (references and ensemble candidates)

| Scenario | `REF_K03` | `REF_M9_1_W10` | `M9_3_A15_CPU_CATBOOST_COX_COMPACT` | `M9_3_B15_CPU_CATBOOST_COX_COMPACT` | `M9_3_A15_CPU_CATBOOST_COX_TRANSFER` | `M9_3_B15_CPU_CATBOOST_COX_TRANSFER` | `M9_3_A15_CPU_CATBOOST_AFT_COMPACT` | `M9_3_B15_CPU_CATBOOST_AFT_COMPACT` | `M9_3_A15_CPU_CATBOOST_AFT_TRANSFER` | `M9_3_B15_CPU_CATBOOST_AFT_TRANSFER` | `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SCHED_28D_CADENCE` | 0.648766 | 0.650234 | 0.649786 | 0.650678 | 0.648313 | 0.649313 | 0.649491 | 0.650248 | 0.648772 | 0.650091 | 0.648575 | 0.649206 | 0.648078 | 0.649353 | 0.648309 | 0.649277 | 0.648520 | 0.649706 |
| `SCHED_56D_CADENCE` | 0.647970 | 0.649516 | 0.649272 | 0.649917 | 0.647761 | 0.648663 | 0.648895 | 0.649717 | 0.648094 | 0.649486 | 0.647858 | 0.648756 | 0.647575 | 0.648804 | 0.647772 | 0.648868 | 0.647972 | 0.649385 |
| `SCHED_EARLY_FOLLOWUP_RETAINED` | 0.645895 | 0.647379 | 0.647187 | 0.648316 | 0.645992 | 0.647369 | 0.646940 | 0.647796 | 0.646302 | 0.647274 | 0.645959 | 0.647056 | 0.645811 | 0.646992 | 0.645888 | 0.647538 | 0.645829 | 0.646924 |
| `SCHED_LATE_FOLLOWUP_RETAINED` | 0.648159 | 0.649404 | 0.649186 | 0.649861 | 0.648358 | 0.649275 | 0.649452 | 0.650215 | 0.648279 | 0.649195 | 0.648381 | 0.649201 | 0.647732 | 0.648824 | 0.648380 | 0.649363 | 0.648175 | 0.649578 |
| `SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY` | 0.648111 | 0.649610 | 0.649106 | 0.649913 | 0.648078 | 0.649574 | 0.648524 | 0.649375 | 0.648524 | 0.649622 | 0.648121 | 0.648627 | 0.647743 | 0.649346 | 0.648424 | 0.649075 | 0.648054 | 0.649688 |
| `SCHED_MISSING_LATE_FOLLOWUP` | 0.648643 | 0.650251 | 0.649612 | 0.650476 | 0.649479 | 0.650255 | 0.649012 | 0.649856 | 0.649467 | 0.651314 | 0.648541 | 0.648938 | 0.649362 | 0.650182 | 0.648213 | 0.649586 | 0.648332 | 0.649615 |
| `SCHED_COMPLETE_QOL_DROPOUT` | 0.649363 | 0.650358 | 0.650717 | 0.651658 | 0.649341 | 0.650719 | 0.650306 | 0.651344 | 0.648980 | 0.650452 | 0.649415 | 0.649925 | 0.648929 | 0.649732 | 0.648853 | 0.650202 | 0.649054 | 0.649491 |

- All stresses applied to validation features only; fitted candidate states, preprocessing, training outcomes, normalization references and ensemble weights unchanged; each candidate fit once per outer fold and reused across all scenarios; K03/M9.1 W10 reference stress reconstruction max diff `0.000e+00` vs M9.2 verified fold artifacts (tolerance `1e-12`).
- Clinical pseudo-domains are observable registry proxies, not measured clinical-trial populations/performance; full diagnostics embedded in `reports/m9_3_robustness_results.json`.

## 7. Screening assessment and decision

| Candidate | Clean Δ K03 | Worst frozen Δ K03 | Mean frozen Δ K03 | Mean schedule Δ K03 | Pseudo Δ K03 | Route A | Route B | Clean Δ M9.1 W10 | Recommended |
|---|---:|---:|---:|---:|---:|---|---|---:|---|
| `REF_K03` | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | False | False | -0.001711 | False |
| `REF_M9_1_W10` | +0.001711 | +0.000842 | +0.001374 | +0.001406 | +0.001847 | False | False | +0.000000 | False |
| `CPU_CATBOOST_COX_COMPACT` | -0.013620 | -0.012557 | -0.013380 | -0.013213 | -0.014014 | False | False | -0.015331 | False |
| `CPU_CATBOOST_COX_TRANSFER` | -0.030762 | -0.052370 | -0.029001 | -0.028675 | -0.036163 | False | False | -0.032473 | False |
| `CPU_CATBOOST_AFT_COMPACT` | -0.006240 | -0.005718 | -0.006231 | -0.007010 | -0.005966 | False | False | -0.007951 | False |
| `CPU_CATBOOST_AFT_TRANSFER` | -0.026063 | -0.046165 | -0.024573 | -0.025298 | -0.029866 | False | False | -0.027774 | False |
| `CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | -0.013737 | -0.011020 | -0.011525 | -0.013123 | -0.015021 | False | False | -0.015448 | False |
| `CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | -0.040885 | -0.067085 | -0.038591 | -0.037548 | -0.042642 | False | False | -0.042596 | False |
| `CPU_EXTRA_SURVIVAL_TREES_COMPACT` | -0.021975 | -0.019789 | -0.019627 | -0.021115 | -0.022880 | False | False | -0.023686 | False |
| `CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | -0.020154 | -0.027022 | -0.018898 | -0.018670 | -0.021910 | False | False | -0.021865 | False |
| `M9_3_A15_CPU_CATBOOST_COX_COMPACT` | +0.001080 | +0.000800 | +0.000923 | +0.001137 | +0.002117 | False | False | -0.000631 | False |
| `M9_3_B15_CPU_CATBOOST_COX_COMPACT` | +0.001956 | +0.001553 | +0.001823 | +0.001988 | +0.002692 | False | False | +0.000245 | False |
| `M9_3_A15_CPU_CATBOOST_COX_TRANSFER` | +0.000023 | +0.000561 | -0.000148 | +0.000059 | +0.000599 | False | False | -0.001688 | False |
| `M9_3_B15_CPU_CATBOOST_COX_TRANSFER` | +0.001254 | +0.001364 | +0.000971 | +0.001180 | +0.001515 | False | False | -0.000457 | False |
| `M9_3_A15_CPU_CATBOOST_AFT_COMPACT` | +0.001009 | +0.000890 | +0.000833 | +0.000816 | +0.001349 | False | False | -0.000702 | False |
| `M9_3_B15_CPU_CATBOOST_AFT_COMPACT` | +0.001639 | +0.001467 | +0.001623 | +0.001664 | +0.001811 | False | False | -0.000072 | False |
| `M9_3_A15_CPU_CATBOOST_AFT_TRANSFER` | +0.000257 | +0.000296 | +0.000066 | +0.000216 | -0.000244 | False | False | -0.001454 | False |
| `M9_3_B15_CPU_CATBOOST_AFT_TRANSFER` | +0.001756 | +0.001276 | +0.001388 | +0.001504 | +0.001298 | False | False | +0.000045 | False |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | -0.000321 | +0.000869 | +0.000115 | -0.000008 | -0.000580 | False | False | -0.002032 | False |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_COMPACT` | +0.000606 | +0.001331 | +0.000995 | +0.000686 | +0.000796 | False | False | -0.001105 | False |
| `M9_3_A15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | -0.000630 | +0.000060 | -0.000445 | -0.000240 | -0.000679 | False | False | -0.002341 | False |
| `M9_3_B15_CPU_RANDOM_SURVIVAL_FOREST_TRANSFER` | +0.000938 | +0.001201 | +0.000919 | +0.000904 | +0.001229 | False | False | -0.000773 | False |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | -0.000480 | +0.000936 | -0.000048 | -0.000152 | -0.000423 | False | False | -0.002191 | False |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_COMPACT` | +0.000798 | +0.001226 | +0.000956 | +0.001000 | +0.000750 | False | False | -0.000913 | False |
| `M9_3_A15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | -0.000225 | +0.000734 | -0.000154 | -0.000139 | +0.000013 | False | False | -0.001936 | False |
| `M9_3_B15_CPU_EXTRA_SURVIVAL_TREES_TRANSFER` | +0.000950 | +0.001263 | +0.000880 | +0.001069 | +0.001281 | False | False | -0.000761 | False |

- Predeclared Route A/B thresholds were retained unchanged from M9.1/M9.2; improvement relative to M9.1 W10 is reported separately for all rows.
- **Decision:** `RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE` — No locked M9.3 candidate meets either predeclared M9.1 route; K03 remains immutable reference deployment champion and the complementary native-model research branch is closed with a documented negative result. No automatic promotion, full-data refit, confirmation evaluation, M10 or further search is authorized.
- Only locked screening-eligible rows may be recommended; reference rows are context only. No automatic promotion, full-data refit, confirmation or M10 advancement is permitted.

## 8. Runtime, tests, artifacts and limitations

- Fold-level/candidate-level checkpoint persistence, deterministic cache invalidation and isolated-venv CPU worker execution (one fit per candidate/fold, concatenated query cases, bounded worker parallelism of 1 due fixed 4-thread model configs within 6-thread budget) are implemented in `src/novartis_pfs/m9_3/runner.py`, `cpu_worker.py`, `adapter_probe.py` and `scripts/run_m9_3_campaign.py`.
- Formal feasibility fold `(2027,0)` was measured before full scaling; actual runtime/peak-memory measurements are recorded in `reports/m9_3_runtime_resources.json`. No GPU execution occurred.
- Full regression suite and focused M9.3 test results are recorded in the milestone completion report; tests cover reference reproduction, native censoring-target semantics/risk direction, adapter compatibility, training-only preprocessing/normalization, validation-outcome isolation, clean-state reuse under stress, fixed ensemble arithmetic, alignment, checkpoint verification, confirmation protection and deterministic reports.
- All patient-level predictions and fitted states remain in ignored `artifacts/m9_3/`; committed reports contain aggregate results only.
- Registry development concordance is not the official combined trial/registry score and cannot establish clinical-trial performance.
- M9.3 results are exploratory development evidence on a development partition used in prior selection decisions; independent confirmation evaluation was not performed.
- Repeated outer folds overlap; bootstrap resamples fixed OOF predictions without refitting or selection uncertainty.
- Standalone native components are individual candidate rows; actual fixed-weight ensemble contribution is read from matched ensemble rows and comparisons.
- Frozen robustness and schedule stresses are registry proxy perturbations, not measured clinical-trial observation schedules; pseudo-domains are registry proxies, not trial populations.

## 9. Deliverables

- `configs/m9_3_complementary_survival.json`
- `reports/m9_3_adapter_verification.json`
- `reports/m9_3_cv_results.json`
- `reports/m9_3_paired_comparisons.json`
- `reports/m9_3_complementarity.json`
- `reports/m9_3_robustness_results.json`
- `reports/m9_3_schedule_robustness.json`
- `reports/m9_3_candidate_comparison.csv`
- `reports/m9_3_runtime_resources.json`
- `reports/M9_3_complementary_survival_models.md`

**Stop condition:** M9.3 complete locally; await Architect review and Owner authorization. No M9.3 extension, confirmation evaluation, M10, full-data refitting, notebook generation or submission performed.

# M8C.3 — Uncertainty-Aware Survival Ranking and Nonlinear Concordance Optimization

- **Status:** COMPLETE locally; run on local isolated CPU environment; awaiting Architect review and Owner authorization.
- **Starting accepted checkpoint:** `769f2439507a7997f4043acc1fd9da4299fa95bb`
- **Date:** 2026-12-24
- **Locked configuration:** `configs/m8c3_uncertainty_aware_ranking.json` (SHA-256 `3d4f29bc1b2fa1489919df2de2bdbb058c31fcc82cec5a39b3454b310932c720`)
- **Experiment fingerprint:** `124ded7d9636043fa5c358e2dc87c03962721496daedf692a2041b37e5ad0ede`
- **Deployment champion:** K03 `ENS_K02_XGBCOX_RANK` remains unchanged; no candidate is promoted and no M9/deployment weights are optimized.
- **Scope:** registry development partition (n=974) only across the 15 frozen M3 outer folds; 172-patient confirmation partition and hidden test data untouched.

## 1. Objective and reference

Investigate whether survival ranking models invariant or less sensitive to hypothetical uncertainty in recorded progression times improve clean ranking or hypothetical timing-stress robustness relative to matched exact-uniform comparable-pair ranking references, without claiming these stresses reproduce clinical-trial assessment schedules.

Methodological motivation only: Adamson et al., *Differential frequency in imaging-based outcome measurement*, Pharmacoepidemiol Drug Saf. 2022;31(1):46-54, https://pmc.ncbi.nlm.nih.gov/articles/PMC9290806/. The paper is not used as an estimate of measurement error in this dataset.

K03 immutable reference metrics (accepted local evidence):

| Reference | Clean primary | Same-fold 2027 | Worst stressed (13 scenarios) | Mean stressed |
|---|---:|---:|---:|---:|
| K03 `ENS_K02_XGBCOX_RANK` | 0.649927529242 | 0.656512461210 | 0.642222758886 (S05d_longitudinal_absent) | 0.647185483631 |

Owner-reported K03 public leaderboard 0.70 is recorded as supplementary external evidence only and was never used for tuning, selection or domain-score inference.

## 2. Locked design

- **Comparable pairs:** reuse `m6_models.build_comparable_pairs()` exact official Harrell convention: earlier patient must have an observed event; later event strictly later (event/event ties excluded); later censored at time >= earlier event remains comparable; two censored observations are not comparable; no fabricated pairs/dropping/conversion.
- **Uncertainty weight:** `w_ij = 0.25 + 0.75 * min(gap_ij / H, 1)` for `H = 14, 28, 56` days; exact uniform weights `w_ij = 1` as matched baseline. These are predeclared heuristic weights, not calibrated probabilities of correct ordering. For later censored partners the observed gap is a lower bound on true event-time gap and the pair retains a positive weight.
- **Normalized linear objective:** `L = sum(w_ij * softplus(r_j - r_i)) / sum(w_ij) + 0.5 * l2 * ||coef||^2`; linear `l2` grid `[1.0, 0.1]` selected on frozen inner folds only with stronger-regularization tie-break.
- **Custom XGBoost ranking:** exact comparable-pair logistic loss with per-patient gradient aggregation and a documented nonnegative diagonal Hessian approximation; fixed shallow budget (`max_depth=2`, `eta=0.05`, 100 rounds, `min_child_weight=0.01`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, CPU hist, seed 0, no early stopping), identical for uniform/weighted and across H.
- **Candidate panel (17 active = 3 references + 14 new):** 8 linear (compact/transfer uniform + H14/H28/H56) and 6 XGBoost custom ranking (compact uniform + H14/H28/H56; transfer uniform + H28). Optional Family C MLP was predeclared inactive.

Timing-uncertainty sensitivity scenarios (hypothetical, validation scoring only):

| Scenario | Kind | Apply to | Magnitude (days) | Seed | Min shifted time |
|---|---|---|---:|---:|---:|
| T01_event_jitter_7d | symmetric_uniform | observed_events | 7 | 6301 | 99.5 |
| T02_event_jitter_14d | symmetric_uniform | observed_events | 14 | 6302 | 99.5 |
| T03_event_jitter_28d | symmetric_uniform | observed_events | 28 | 6303 | 99.5 |
| T04_event_detection_delay_0_14d | nonnegative_delay | observed_events | 14 | 6304 | 99.5 |
| T05_all_recorded_time_jitter_7d | symmetric_uniform | all_recorded_times | 7 | 6305 | 99.5 |

Stage B progression rule (locked): Stage A/reference checks pass; all 14 new candidates complete all 5 repeat-2027 folds without failure; and at least one weighted candidate satisfies clean mean >= matched uniform mean - 0.005 AND (clean delta >= 0.0 OR mean timing-stress delta across T01-T05 >= +0.002). If unmet, Stage C must not be run.

## 3. Stage A verification

**Stage A status: PASS** (synthetic data only).

| Check | Key result | Passed |
|---|---|---|
| pair_conventions | exact pairs [(0, 1), (0, 3), (0, 4), (2, 1), (2, 3), (2, 4), (3, 4)] == expected; event/censor tie included; event/event and censor/censor excluded | True |
| uniform_weight_baseline | all weights equal 1: True | True |
| weighted_linear_gradient | max |analytic - finite diff| = 2.127e-10 | True |
| uniform_parity_with_accepted_m6 | objective diff 0.000e+00; gradient diff 0.000e+00; coefficient diff 0.000e+00 | True |
| xgb_custom_gradient_hessian | grad max err 1.371e-10; grad sum |.| 2.776e-17; hess min 4.050e-05 | True |
| finite_deterministic_predictions | repeat max diffs linear 0.000e+00, XGB 0.000e+00 | True |
| direction_metric_compatibility | timing scorer vs official fold C-index diff 0.000e+00; direct 0.803434, reverse+direct 1.000000 | True |
| pair_distance_stratified_bins | bin pair sum 4950 == total 4950 | True |
| timing_perturbation_invariants | deterministic=True; row-order invariant=True; events preserved=True; min shifted time 99.500001 | True |
| fold_isolation_guard | protected validation row rejected=True | True |
| pair_weight_diagnostics | n_pairs=4950; ESS=4701.803; weight range [0.250, 0.716]; composition fractions sum=1.000000 | True |

Reference reconstruction from accepted M7 checkpoints was checksum/split/ID verified: K03 clean primary, worst/mean 13-scenario stress, same-fold 2027, K02 fixed primary and worst stress matched accepted values; M7 uniform transfer ranking primary 0.629850836971 matched within 1e-9.

## 4. Stage B exploratory screening (repeat 2027)

K03 same-fold 2027 mean = 0.656512461210; all new candidates complete 5/5 = True; Stage A/reference checks = True.

| Candidate | Clean repeat-2027 mean | Delta vs K03 | Matched uniform clean delta | Mean timing stress | Timing stress delta vs uniform | Weighted qualifies |
|---|---:|---:|---:|---:|---:|---|
| REF_K03_THREE_FAMILY_ENSEMBLE | 0.656512 | +0.000000 | NA | 0.655671 | NA | NA |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.642550 | -0.013962 | NA | 0.641745 | NA | NA |
| REF_M7_RANK_TRANSFER_CLEAN | 0.639022 | -0.017491 | NA | 0.638207 | NA | NA |
| M8C3_COMPACT_RANK_UNIFORM | 0.633986 | -0.022527 | NA | 0.633065 | NA | NA |
| M8C3_COMPACT_RANK_WEIGHTED_H14 | 0.633936 | -0.022576 | -0.000049 | 0.633015 | -0.000049 | False |
| M8C3_COMPACT_RANK_WEIGHTED_H28 | 0.633939 | -0.022573 | -0.000047 | 0.632998 | -0.000066 | False |
| M8C3_COMPACT_RANK_WEIGHTED_H56 | 0.633771 | -0.022742 | -0.000215 | 0.632841 | -0.000223 | False |
| M8C3_TRANSFER_RANK_UNIFORM | 0.639022 | -0.017491 | NA | 0.638207 | NA | NA |
| M8C3_TRANSFER_RANK_WEIGHTED_H14 | 0.639019 | -0.017493 | -0.000002 | 0.638175 | -0.000032 | False |
| M8C3_TRANSFER_RANK_WEIGHTED_H28 | 0.637944 | -0.018569 | -0.001078 | 0.637176 | -0.001032 | False |
| M8C3_TRANSFER_RANK_WEIGHTED_H56 | 0.637631 | -0.018881 | -0.001390 | 0.636833 | -0.001374 | False |
| M8C3_COMPACT_XGBRANK_UNIFORM | 0.629034 | -0.027478 | NA | 0.628323 | NA | NA |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H14 | 0.629211 | -0.027302 | +0.000176 | 0.628505 | +0.000181 | True |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H28 | 0.629327 | -0.027185 | +0.000293 | 0.628629 | +0.000306 | True |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H56 | 0.629273 | -0.027240 | +0.000238 | 0.628580 | +0.000257 | True |
| M8C3_TRANSFER_XGBRANK_UNIFORM | 0.627913 | -0.028600 | NA | 0.627318 | NA | NA |
| M8C3_TRANSFER_XGBRANK_WEIGHTED_H28 | 0.627997 | -0.028515 | +0.000085 | 0.627356 | +0.000038 | True |

**Stage B proceed_to_stage_c: True**. Qualifying weighted candidates: ['M8C3_COMPACT_XGBRANK_WEIGHTED_H14', 'M8C3_COMPACT_XGBRANK_WEIGHTED_H28', 'M8C3_COMPACT_XGBRANK_WEIGHTED_H56', 'M8C3_TRANSFER_XGBRANK_WEIGHTED_H28'].

Matched weighted-vs-uniform repeat-2027 timing deltas (T01-T05):

| Weighted candidate | Uniform reference | Clean delta | T01_event_jitter_7d | T02_event_jitter_14d | T03_event_jitter_28d | T04_event_detection_delay_0_14d | T05_all_recorded_time_jitter_7d | Mean timing delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M8C3_COMPACT_RANK_WEIGHTED_H14 | M8C3_COMPACT_RANK_UNIFORM | -0.000049 | -0.000050 | -0.000050 | -0.000014 | -0.000050 | -0.000083 | -0.000049 |
| M8C3_COMPACT_RANK_WEIGHTED_H28 | M8C3_COMPACT_RANK_UNIFORM | -0.000047 | -0.000047 | -0.000063 | -0.000079 | -0.000063 | -0.000080 | -0.000066 |
| M8C3_COMPACT_RANK_WEIGHTED_H56 | M8C3_COMPACT_RANK_UNIFORM | -0.000215 | -0.000216 | -0.000233 | -0.000219 | -0.000232 | -0.000215 | -0.000223 |
| M8C3_TRANSFER_RANK_WEIGHTED_H14 | M8C3_TRANSFER_RANK_UNIFORM | -0.000002 | -0.000035 | -0.000035 | -0.000035 | -0.000019 | -0.000035 | -0.000032 |
| M8C3_TRANSFER_RANK_WEIGHTED_H28 | M8C3_TRANSFER_RANK_UNIFORM | -0.001078 | -0.001153 | -0.000770 | -0.001121 | -0.001157 | -0.000959 | -0.001032 |
| M8C3_TRANSFER_RANK_WEIGHTED_H56 | M8C3_TRANSFER_RANK_UNIFORM | -0.001390 | -0.001484 | -0.001055 | -0.001525 | -0.001506 | -0.001302 | -0.001374 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H14 | M8C3_COMPACT_XGBRANK_UNIFORM | +0.000176 | +0.000177 | +0.000146 | +0.000213 | +0.000178 | +0.000192 | +0.000181 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H28 | M8C3_COMPACT_XGBRANK_UNIFORM | +0.000293 | +0.000295 | +0.000315 | +0.000316 | +0.000296 | +0.000309 | +0.000306 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H56 | M8C3_COMPACT_XGBRANK_UNIFORM | +0.000238 | +0.000216 | +0.000236 | +0.000303 | +0.000282 | +0.000246 | +0.000257 |
| M8C3_TRANSFER_XGBRANK_WEIGHTED_H28 | M8C3_TRANSFER_XGBRANK_UNIFORM | +0.000085 | +0.000037 | -0.000027 | +0.000040 | +0.000057 | +0.000085 | +0.000038 |

## 5. Stage C repeated validation (all 15 folds)

All 17 active candidates completed all 15 frozen outer folds with finite deterministic predictions; no candidate was added or dropped by outcome-based shortlist selection.

| Candidate | Role | Clean primary | Same-fold 2027 | Delta vs K03 | 95% CI vs K03 | P(delta>0) | Worst stress | Worst scenario | Mean stress | Mean timing | Worst timing |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | reference | 0.649928 | 0.656512 | +0.000000 | NA | NA | 0.642223 | S05d_longitudinal_absent | 0.647185 | 0.649047 | 0.647090 |
| REF_K02_AFT_XGB_ECOG_FIXED | reference | 0.642866 | 0.642550 | -0.007061 | [-0.015705, +0.000821] | 0.038000 | 0.638227 | K01_S_ECOG_BASELINE_ONLY | 0.641170 | 0.642011 | 0.640378 |
| M8C3_TRANSFER_RANK_UNIFORM | candidate | 0.630177 | 0.639022 | -0.019750 | [-0.032693, -0.005941] | 0.001500 | 0.617247 | S05e_prior_history_absent | 0.626709 | 0.629585 | 0.627566 |
| M8C3_TRANSFER_RANK_WEIGHTED_H14 | candidate | 0.630131 | 0.639019 | -0.019796 | [-0.032694, -0.005960] | 0.001500 | 0.617150 | S05e_prior_history_absent | 0.626710 | 0.629542 | 0.627535 |
| REF_M7_RANK_TRANSFER_CLEAN | reference | 0.629851 | 0.639022 | -0.020077 | [-0.033265, -0.006300] | 0.001500 | 0.617140 | S05e_prior_history_absent | 0.626543 | 0.629200 | 0.627110 |
| M8C3_COMPACT_RANK_UNIFORM | candidate | 0.629808 | 0.633986 | -0.020120 | [-0.034226, -0.006134] | 0.004000 | 0.622744 | K01_S_ECOG_DROPOUT | 0.627394 | 0.628659 | 0.625699 |
| M8C3_COMPACT_RANK_WEIGHTED_H14 | candidate | 0.629800 | 0.633936 | -0.020128 | [-0.034207, -0.006090] | 0.004000 | 0.622752 | K01_S_ECOG_BASELINE_ONLY | 0.627372 | 0.628647 | 0.625691 |
| M8C3_TRANSFER_RANK_WEIGHTED_H28 | candidate | 0.629726 | 0.637944 | -0.020202 | [-0.033021, -0.006125] | 0.001500 | 0.616378 | S05e_prior_history_absent | 0.626264 | 0.629166 | 0.627137 |
| M8C3_COMPACT_RANK_WEIGHTED_H28 | candidate | 0.629712 | 0.633939 | -0.020216 | [-0.034240, -0.006278] | 0.004000 | 0.622649 | K01_S_ECOG_DROPOUT | 0.627283 | 0.628549 | 0.625561 |
| M8C3_COMPACT_RANK_WEIGHTED_H56 | candidate | 0.629654 | 0.633771 | -0.020274 | [-0.034266, -0.006274] | 0.004000 | 0.622595 | K01_S_ECOG_DROPOUT | 0.627236 | 0.628498 | 0.625507 |
| M8C3_TRANSFER_RANK_WEIGHTED_H56 | candidate | 0.629587 | 0.637631 | -0.020340 | [-0.033242, -0.006244] | 0.001500 | 0.616411 | S05e_prior_history_absent | 0.626245 | 0.629023 | 0.626974 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H14 | candidate | 0.627094 | 0.629211 | -0.022834 | [-0.038264, -0.008357] | 0.000500 | 0.624671 | K01_S_ECOG_BASELINE_ONLY | 0.626523 | 0.626456 | 0.624918 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H28 | candidate | 0.627082 | 0.629327 | -0.022845 | [-0.038435, -0.008398] | 0.000500 | 0.624566 | K01_S_ECOG_BASELINE_ONLY | 0.626447 | 0.626447 | 0.624883 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H56 | candidate | 0.626943 | 0.629273 | -0.022985 | [-0.038386, -0.008549] | 0.000500 | 0.624495 | K01_S_ECOG_BASELINE_ONLY | 0.626306 | 0.626282 | 0.624696 |
| M8C3_COMPACT_XGBRANK_UNIFORM | candidate | 0.626933 | 0.629034 | -0.022995 | [-0.038494, -0.008551] | 0.000500 | 0.624548 | K01_S_ECOG_BASELINE_ONLY | 0.626379 | 0.626309 | 0.624763 |
| M8C3_TRANSFER_XGBRANK_UNIFORM | candidate | 0.624304 | 0.627913 | -0.025623 | [-0.040660, -0.010176] | 0.000500 | 0.596194 | S05e_prior_history_absent | 0.622739 | 0.623665 | 0.622076 |
| M8C3_TRANSFER_XGBRANK_WEIGHTED_H28 | candidate | 0.624098 | 0.627997 | -0.025830 | [-0.040937, -0.010537] | 0.000500 | 0.595716 | S05e_prior_history_absent | 0.622460 | 0.623447 | 0.621888 |

Best new candidate by clean primary: **M8C3_TRANSFER_RANK_UNIFORM** = 0.630177424400 (delta vs K03 -0.019750; 95% CI [-0.032693, -0.005941]). Best new candidate by worst 13-scenario stress: M8C3_COMPACT_XGBRANK_WEIGHTED_H14 = 0.624671. K03 clean primary remains 0.649927529242, and K03 mean stressed remains 0.647185483631.
Best uncertainty-weighted candidate by clean primary: M8C3_TRANSFER_RANK_WEIGHTED_H14 = 0.630131; by mean timing stress: M8C3_TRANSFER_RANK_WEIGHTED_H14 = 0.629542.

## 6. Matched weighted-vs-uniform comparisons (Stage C, bootstrap B=2000, seed 3201)

| Weighted candidate | Uniform comparator | Clean delta | 95% CI clean | P(delta>0) | Timing mean delta vs uniform | Worst timing delta vs uniform |
|---|---|---:|---|---:|---:|---:|
| M8C3_COMPACT_RANK_WEIGHTED_H14 | M8C3_COMPACT_RANK_UNIFORM | -0.000008 | [-0.000226, +0.000218] | 0.483500 | -0.000012 | -0.000007 |
| M8C3_COMPACT_RANK_WEIGHTED_H28 | M8C3_COMPACT_RANK_UNIFORM | -0.000096 | [-0.000413, +0.000231] | 0.292500 | -0.000110 | -0.000138 |
| M8C3_COMPACT_RANK_WEIGHTED_H56 | M8C3_COMPACT_RANK_UNIFORM | -0.000154 | [-0.000533, +0.000251] | 0.238500 | -0.000161 | -0.000192 |
| M8C3_TRANSFER_RANK_WEIGHTED_H14 | M8C3_TRANSFER_RANK_UNIFORM | -0.000046 | [-0.000296, +0.000203] | 0.354500 | -0.000042 | -0.000030 |
| M8C3_TRANSFER_RANK_WEIGHTED_H28 | M8C3_TRANSFER_RANK_UNIFORM | -0.000452 | [-0.002227, +0.001368] | 0.301000 | -0.000418 | -0.000428 |
| M8C3_TRANSFER_RANK_WEIGHTED_H56 | M8C3_TRANSFER_RANK_UNIFORM | -0.000590 | [-0.002389, +0.001262] | 0.263000 | -0.000562 | -0.000592 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H14 | M8C3_COMPACT_XGBRANK_UNIFORM | +0.000161 | [-0.000139, +0.000498] | 0.835500 | +0.000146 | +0.000154 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H28 | M8C3_COMPACT_XGBRANK_UNIFORM | +0.000149 | [-0.000265, +0.000586] | 0.751500 | +0.000138 | +0.000120 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H56 | M8C3_COMPACT_XGBRANK_UNIFORM | +0.000010 | [-0.000597, +0.000611] | 0.508500 | -0.000027 | -0.000067 |
| M8C3_TRANSFER_XGBRANK_WEIGHTED_H28 | M8C3_TRANSFER_XGBRANK_UNIFORM | -0.000206 | [-0.000785, +0.000370] | 0.252000 | -0.000219 | -0.000188 |

## 7. Hypothetical timing-stress sensitivity (all 15 folds)

Official unmodified C-index remains primary. The table reports hypothetical perturbed-time sensitivity for the same clean-fitted pipelines and predictions:

| Candidate | Clean primary | T01_event_jitter_7d delta vs clean | T02_event_jitter_14d delta vs clean | T03_event_jitter_28d delta vs clean | T04_event_detection_delay_0_14d delta vs clean | T05_all_recorded_time_jitter_7d delta vs clean | Mean timing C | Mean timing delta vs K03 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | 0.649928 | -0.000315 | -0.000592 | -0.002838 | -0.000125 | -0.000531 | 0.649047 | +0.000000 |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.642866 | -0.000252 | -0.000648 | -0.002488 | -0.000326 | -0.000560 | 0.642011 | -0.007036 |
| M8C3_TRANSFER_RANK_UNIFORM | 0.630177 | +0.000080 | -0.000119 | -0.002612 | +0.000269 | -0.000582 | 0.629585 | -0.019463 |
| M8C3_TRANSFER_RANK_WEIGHTED_H14 | 0.630131 | +0.000085 | -0.000120 | -0.002596 | +0.000269 | -0.000583 | 0.629542 | -0.019505 |
| REF_M7_RANK_TRANSFER_CLEAN | 0.629851 | +0.000034 | -0.000220 | -0.002741 | +0.000228 | -0.000556 | 0.629200 | -0.019847 |
| M8C3_COMPACT_RANK_UNIFORM | 0.629808 | -0.000470 | -0.000409 | -0.004109 | -0.000366 | -0.000392 | 0.628659 | -0.020389 |
| M8C3_COMPACT_RANK_WEIGHTED_H14 | 0.629800 | -0.000480 | -0.000397 | -0.004109 | -0.000366 | -0.000414 | 0.628647 | -0.020401 |
| M8C3_TRANSFER_RANK_WEIGHTED_H28 | 0.629726 | +0.000082 | -0.000018 | -0.002589 | +0.000259 | -0.000532 | 0.629166 | -0.019881 |
| M8C3_COMPACT_RANK_WEIGHTED_H28 | 0.629712 | -0.000492 | -0.000387 | -0.004151 | -0.000372 | -0.000414 | 0.628549 | -0.020499 |
| M8C3_COMPACT_RANK_WEIGHTED_H56 | 0.629654 | -0.000487 | -0.000376 | -0.004147 | -0.000372 | -0.000397 | 0.628498 | -0.020549 |
| M8C3_TRANSFER_RANK_WEIGHTED_H56 | 0.629587 | +0.000080 | +0.000007 | -0.002614 | +0.000246 | -0.000542 | 0.629023 | -0.020024 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H14 | 0.627094 | -0.000315 | -0.000292 | -0.002176 | -0.000149 | -0.000257 | 0.626456 | -0.022591 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H28 | 0.627082 | -0.000304 | -0.000276 | -0.002199 | -0.000132 | -0.000263 | 0.626447 | -0.022600 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H56 | 0.626943 | -0.000333 | -0.000296 | -0.002247 | -0.000161 | -0.000266 | 0.626282 | -0.022765 |
| M8C3_COMPACT_XGBRANK_UNIFORM | 0.626933 | -0.000295 | -0.000267 | -0.002170 | -0.000134 | -0.000253 | 0.626309 | -0.022738 |
| M8C3_TRANSFER_XGBRANK_UNIFORM | 0.624304 | +0.000071 | -0.000258 | -0.002228 | -0.000215 | -0.000565 | 0.623665 | -0.025382 |
| M8C3_TRANSFER_XGBRANK_WEIGHTED_H28 | 0.624098 | +0.000076 | -0.000302 | -0.002210 | -0.000242 | -0.000579 | 0.623447 | -0.025601 |

Perturbation diagnostics aggregated over 15 folds:

| Scenario | Total changed observations | Total clamped at min time | Max clamped in a fold | Events preserved | All times > Day 99 |
|---|---:|---:|---:|---|---|
| T01_event_jitter_7d | 1545 | 6 | 2 | True | True |
| T02_event_jitter_14d | 1545 | 3 | 1 | True | True |
| T03_event_jitter_28d | 1545 | 3 | 1 | True | True |
| T04_event_detection_delay_0_14d | 1545 | 0 | 0 | True | True |
| T05_all_recorded_time_jitter_7d | 2922 | 0 | 0 | True | True |

**Limitations:** these perturbations are explicitly hypothetical sensitivity stressors, not empirical assessment-interval or measurement-error estimates. They preserve event indicators and censoring semantics, keep all shifted times strictly above the Day-99 landmark, and never refit preprocessing/models or use perturbed outcomes for fitting. They cannot recover true progression dates or reproduce clinical-trial imaging schedules.

## 8. Pair-distance-stratified concordance (clean official times)

| Candidate | 0_to_14d | over_14_to_28d | over_28_to_56d | over_56_to_180d | over_180d |
|---|---:|---:|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | 0.554784 (n=2606) | 0.573386 (n=2536) | 0.548995 (n=4911) | 0.560171 (n=20009) | 0.667733 (n=153474) |
| M8C3_TRANSFER_RANK_UNIFORM | 0.539809 (n=2606) | 0.550281 (n=2536) | 0.533242 (n=4911) | 0.553549 (n=20009) | 0.646102 (n=153474) |
| M8C3_TRANSFER_RANK_WEIGHTED_H14 | 0.539792 (n=2606) | 0.549546 (n=2536) | 0.533226 (n=4911) | 0.553641 (n=20009) | 0.646046 (n=153474) |

All candidates' bin-level repeated-fold summaries and fold counts are in `reports/m8c3_timing_robustness.json` (no pooled global OOF C-index).

## 9. Pair-weight diagnostics (training partitions only)

Pair weights are computed only on each authorized outer-training partition. Across-fold mean diagnostics below summarize comparable-pair counts, weight distribution, effective weighted sample size (ESS = (sum w)^2 / sum w^2), event/censor composition and patient-weight concentration (sum of incident pair weights per patient):

| Candidate | Weighting | Mean pairs/fold | Weight min-max across folds | Mean ESS fraction | Event-event weight share | Event-censored weight share | Mean Gini | Mean top-10% patient share | Mean max patient share |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| M8C3_COMPACT_RANK_UNIFORM | uniform (H=None) | 196398.5 | [1.000, 1.000] | 1.0000 | 0.4307 | 0.5693 | 0.2345 | 0.1504 | 0.0020 |
| M8C3_COMPACT_RANK_WEIGHTED_H14 | uncertainty_aware_gap_saturating (H=14.0) | 196398.5 | [0.250, 1.000] | 0.9974 | 0.4297 | 0.5703 | 0.2339 | 0.1498 | 0.0020 |
| M8C3_COMPACT_RANK_WEIGHTED_H28 | uncertainty_aware_gap_saturating (H=28.0) | 196398.5 | [0.250, 1.000] | 0.9948 | 0.4285 | 0.5715 | 0.2333 | 0.1493 | 0.0020 |
| M8C3_COMPACT_RANK_WEIGHTED_H56 | uncertainty_aware_gap_saturating (H=56.0) | 196398.5 | [0.250, 1.000] | 0.9896 | 0.4260 | 0.5740 | 0.2320 | 0.1484 | 0.0020 |
| M8C3_TRANSFER_RANK_UNIFORM | uniform (H=None) | 196398.5 | [1.000, 1.000] | 1.0000 | 0.4307 | 0.5693 | 0.2345 | 0.1504 | 0.0020 |
| M8C3_TRANSFER_RANK_WEIGHTED_H14 | uncertainty_aware_gap_saturating (H=14.0) | 196398.5 | [0.250, 1.000] | 0.9974 | 0.4297 | 0.5703 | 0.2339 | 0.1498 | 0.0020 |
| M8C3_TRANSFER_RANK_WEIGHTED_H28 | uncertainty_aware_gap_saturating (H=28.0) | 196398.5 | [0.250, 1.000] | 0.9948 | 0.4285 | 0.5715 | 0.2333 | 0.1493 | 0.0020 |
| M8C3_TRANSFER_RANK_WEIGHTED_H56 | uncertainty_aware_gap_saturating (H=56.0) | 196398.5 | [0.250, 1.000] | 0.9896 | 0.4260 | 0.5740 | 0.2320 | 0.1484 | 0.0020 |
| M8C3_COMPACT_XGBRANK_UNIFORM | uniform (H=None) | 196398.5 | [1.000, 1.000] | 1.0000 | 0.4307 | 0.5693 | 0.2345 | 0.1504 | 0.0020 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H14 | uncertainty_aware_gap_saturating (H=14.0) | 196398.5 | [0.250, 1.000] | 0.9974 | 0.4297 | 0.5703 | 0.2339 | 0.1498 | 0.0020 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H28 | uncertainty_aware_gap_saturating (H=28.0) | 196398.5 | [0.250, 1.000] | 0.9948 | 0.4285 | 0.5715 | 0.2333 | 0.1493 | 0.0020 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H56 | uncertainty_aware_gap_saturating (H=56.0) | 196398.5 | [0.250, 1.000] | 0.9896 | 0.4260 | 0.5740 | 0.2320 | 0.1484 | 0.0020 |
| M8C3_TRANSFER_XGBRANK_UNIFORM | uniform (H=None) | 196398.5 | [1.000, 1.000] | 1.0000 | 0.4307 | 0.5693 | 0.2345 | 0.1504 | 0.0020 |
| M8C3_TRANSFER_XGBRANK_WEIGHTED_H28 | uncertainty_aware_gap_saturating (H=28.0) | 196398.5 | [0.250, 1.000] | 0.9948 | 0.4285 | 0.5715 | 0.2333 | 0.1493 | 0.0020 |

Later censored partners contribute a lower bound on true event-time gap; their pairs remain comparable with strictly positive weight and are never converted to events. Full pair-weight distributions and per-fold diagnostics are in `reports/m8c3_cv_results.json`.

## 10. Thirteen frozen robustness scenarios

| Candidate | Clean primary | Worst stressed | Worst scenario | Worst stress delta | Mean stressed | Mean stress delta |
|---|---:|---:|---|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | 0.649928 | 0.642223 | S05d_longitudinal_absent | -0.007705 | 0.647185 | -0.002742 |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.642866 | 0.638227 | K01_S_ECOG_BASELINE_ONLY | -0.004639 | 0.641170 | -0.001696 |
| M8C3_TRANSFER_RANK_UNIFORM | 0.630177 | 0.617247 | S05e_prior_history_absent | -0.012931 | 0.626709 | -0.003469 |
| M8C3_TRANSFER_RANK_WEIGHTED_H14 | 0.630131 | 0.617150 | S05e_prior_history_absent | -0.012981 | 0.626710 | -0.003421 |
| REF_M7_RANK_TRANSFER_CLEAN | 0.629851 | 0.617140 | S05e_prior_history_absent | -0.012711 | 0.626543 | -0.003308 |
| M8C3_COMPACT_RANK_UNIFORM | 0.629808 | 0.622744 | K01_S_ECOG_DROPOUT | -0.007063 | 0.627394 | -0.002413 |
| M8C3_COMPACT_RANK_WEIGHTED_H14 | 0.629800 | 0.622752 | K01_S_ECOG_BASELINE_ONLY | -0.007048 | 0.627372 | -0.002428 |
| M8C3_TRANSFER_RANK_WEIGHTED_H28 | 0.629726 | 0.616378 | S05e_prior_history_absent | -0.013348 | 0.626264 | -0.003462 |
| M8C3_COMPACT_RANK_WEIGHTED_H28 | 0.629712 | 0.622649 | K01_S_ECOG_DROPOUT | -0.007062 | 0.627283 | -0.002429 |
| M8C3_COMPACT_RANK_WEIGHTED_H56 | 0.629654 | 0.622595 | K01_S_ECOG_DROPOUT | -0.007059 | 0.627236 | -0.002418 |
| M8C3_TRANSFER_RANK_WEIGHTED_H56 | 0.629587 | 0.616411 | S05e_prior_history_absent | -0.013176 | 0.626245 | -0.003343 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H14 | 0.627094 | 0.624671 | K01_S_ECOG_BASELINE_ONLY | -0.002423 | 0.626523 | -0.000570 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H28 | 0.627082 | 0.624566 | K01_S_ECOG_BASELINE_ONLY | -0.002516 | 0.626447 | -0.000635 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H56 | 0.626943 | 0.624495 | K01_S_ECOG_BASELINE_ONLY | -0.002448 | 0.626306 | -0.000637 |
| M8C3_COMPACT_XGBRANK_UNIFORM | 0.626933 | 0.624548 | K01_S_ECOG_BASELINE_ONLY | -0.002385 | 0.626379 | -0.000554 |
| M8C3_TRANSFER_XGBRANK_UNIFORM | 0.624304 | 0.596194 | S05e_prior_history_absent | -0.028110 | 0.622739 | -0.001565 |
| M8C3_TRANSFER_XGBRANK_WEIGHTED_H28 | 0.624098 | 0.595716 | S05e_prior_history_absent | -0.028382 | 0.622460 | -0.001638 |

The 13 scenarios are the accepted frozen M3/M7 evaluation-only input/outcome perturbations with clean-fitted pipelines reused unchanged; full per-scenario/per-fold details including S03, S06 subgroup diagnostics and paired scenario deltas are in `reports/m8c3_cv_results.json`.

## 11. Complementarity and M8C clinical pseudo-domain diagnostics

| Candidate | Mean within-fold Spearman vs K03 | Mean rank disagreement | Disagreement comparable pairs | Candidate concordance on disagreement pairs | K03 concordance on disagreement pairs | Mean eligible within-domain C |
|---|---:|---:|---:|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | 1.000000 | 0.000000 | 0 | NA | NA | 0.648555 |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.944766 | 0.055234 | 17701 | 0.462996 | 0.537145 | 0.639156 |
| M8C3_TRANSFER_RANK_UNIFORM | 0.854821 | 0.145179 | 29686 | 0.439163 | 0.560938 | 0.627057 |
| M8C3_TRANSFER_RANK_WEIGHTED_H14 | 0.854650 | 0.145350 | 29701 | 0.439042 | 0.561059 | 0.626914 |
| REF_M7_RANK_TRANSFER_CLEAN | 0.855372 | 0.144628 | 29527 | 0.437803 | 0.562299 | 0.626425 |
| M8C3_COMPACT_RANK_UNIFORM | 0.847767 | 0.152233 | 30928 | 0.440184 | 0.559816 | 0.629972 |
| M8C3_COMPACT_RANK_WEIGHTED_H14 | 0.847799 | 0.152201 | 30928 | 0.440184 | 0.559849 | 0.630115 |
| M8C3_TRANSFER_RANK_WEIGHTED_H28 | 0.851434 | 0.148566 | 29965 | 0.438378 | 0.561722 | 0.626685 |
| M8C3_COMPACT_RANK_WEIGHTED_H28 | 0.847923 | 0.152077 | 30927 | 0.439907 | 0.560093 | 0.630073 |
| M8C3_COMPACT_RANK_WEIGHTED_H56 | 0.847945 | 0.152055 | 30937 | 0.439732 | 0.560235 | 0.630023 |
| M8C3_TRANSFER_RANK_WEIGHTED_H56 | 0.851106 | 0.148894 | 30005 | 0.438027 | 0.562073 | 0.626440 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H14 | 0.823350 | 0.176650 | 33603 | 0.437565 | 0.563253 | 0.628471 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H28 | 0.823917 | 0.176083 | 33567 | 0.437468 | 0.563351 | 0.628392 |
| M8C3_COMPACT_XGBRANK_WEIGHTED_H56 | 0.824279 | 0.175721 | 33513 | 0.437054 | 0.563930 | 0.628287 |
| M8C3_COMPACT_XGBRANK_UNIFORM | 0.822548 | 0.177452 | 33657 | 0.437249 | 0.563568 | 0.628619 |
| M8C3_TRANSFER_XGBRANK_UNIFORM | 0.783938 | 0.216062 | 36060 | 0.435663 | 0.564531 | 0.618482 |
| M8C3_TRANSFER_XGBRANK_WEIGHTED_H28 | 0.783576 | 0.216424 | 36051 | 0.435106 | 0.565061 | 0.618485 |

Disagreement-pair concordance measures which model orders comparable pairs correctly when K03 and candidate assign different orders; a lower standalone C-index candidate can still be scientifically informative if stable and complementary, but no ensemble weights or M9 promotion are performed. M8C pseudo-domains are re-used descriptive registry diagnostics only; inadequate domains are reported explicitly in `reports/m8c3_cv_results.json`.

## 12. Optional Family C MLP

Status: **NOT_ACTIVATED_STAGE_B_RULE_NOT_MET** (MLP trained: False). Activation requires both clean Stage B delta >= 0.010 and timing-stress mean delta >= 0.005 for any weighted-vs-matched-uniform comparison; any candidate justifies: False.

## 13. Computational measurements, integrity and tests

- New candidate fit+13-scenario stress runtime from checkpoints: 288.81 s; timing evaluation runtime: 0.61 s.
- Stage C folds computed this run: 0; reused: 210.
- Initial fresh full CPU campaign observed (/usr/bin/time -v, all 14 new candidates across 5 Stage B + 15 Stage C folds generated from scratch): wall 336.71 s; max RSS 545632 KiB; user 625.13 s; system 16.88 s. Cached-checkpoint report regeneration reused all 210 Stage C fold checkpoints.
- Local regression tests: 241 passed, 0 failed, 0 skipped in 146.67 s (GNU wall 147.07 s; max RSS 388,912 KiB; CPU-only)
- Integrity checks: 19 raw CSVs, frozen M3 partitions/fingerprints, M1-M8C.2 and M8B artifacts/configs/notebooks preserved; confirmation partition and hidden test untouched; no synthetic hidden-trial patients, masked-code mapping, transductive pseudo-labeling, deployment weight optimization, notebook generation, GPU execution, submission or M9 advancement.
- Patient-level predictions/checkpoints remain only under ignored local `artifacts/m8c3/`; committed reports contain aggregate results only and no patient identifiers.

## 14. Interpretation and recommended next action

- K03 remains the immutable deployment champion. No uncertainty-weighted or custom nonlinear ranking candidate is promoted or automatically integrated into M9. The strongest new candidate by clean primary is M8C3_TRANSFER_RANK_UNIFORM (0.630177) versus K03 0.649927529242; see matched comparisons and CIs above for whether any weighting benefit is supported.
- Negative/neutral evidence for uncertainty weighting: all 14 new candidates remain well below K03 clean primary (new-candidate deltas vs K03 range -0.025830 to -0.019750). Across the 10 matched weighted-vs-uniform Stage C comparisons, the best clean delta is +0.000161 for M8C3_COMPACT_XGBRANK_WEIGHTED_H14 (bootstrap CI includes zero; tiny magnitude) and the best mean timing-stress delta is +0.000146 for M8C3_COMPACT_XGBRANK_WEIGHTED_H14; linear weighted variants are uniformly slightly negative relative to matched uniform and transfer/most compact XGB weighted deltas are also negative or negligible. Thus no uncertainty-weighted candidate demonstrates a meaningful clean or timing-stress improvement over its matched uniform comparator or over K03, and no candidate is promoted.
- Hypothetical timing-stress perturbations cause small degradations for all models (largest for T03 28-day jitter) and do not close the substantial K03 gap; these bounded perturbations are sensitivity checks, not empirical measurement-error estimates or clinical-trial assessment schedules.
- Optional Family C MLP was not activated because the locked Stage B activation thresholds were not met; no search expansion or deployment weighting was performed.
- Recommended next action: Architect review of the local evidence and Owner authorization decision; stop here and await review (subject to any independent Owner-authorized experimentation or Kaggle decisions).

Deliverables: `configs/m8c3_uncertainty_aware_ranking.json`, `src/novartis_pfs/modeling/m8c3_ranking.py`, `src/novartis_pfs/modeling/m8c3_timing.py`, `src/novartis_pfs/modeling/m8c3_runner.py`, `reports/m8c3_cv_results.json`, `reports/m8c3_timing_robustness.json`, `reports/m8c3_complementarity.json`, `reports/m8c3_candidate_comparison.csv`, `reports/M8C_3_uncertainty_aware_survival_ranking.md`.

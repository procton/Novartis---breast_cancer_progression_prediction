# M6 — Advanced Survival Modeling

Date: 2026-12-22
Status: **COMPLETE locally / awaiting Architect review and Owner authorization**
Starting accepted checkpoint: `da841f99e2139490eba547947e251fe305567180`

## 1. Scope, checkpoint and competition feedback

M6 investigated advanced censoring-aware survival objectives and compact nonlinear models on the frozen 974-patient development partition only. No confirmation-partition outcomes, synthetic test placeholders for model selection, Kaggle notebook generation, Kaggle execution, or submission occurred.

### Owner-reported K01 public leaderboard evidence (external; not used for tuning)
- K01 public score: **0.66**; public leaderboard rank: **2926**; best observed public score: **0.72**; gap to observed leader: **0.06**.
- These values are Owner-reported external evaluation evidence only. Combined leaderboard scores are not decomposed into individual trial/registry scores; no model was tuned against them.

- Experiment fingerprint: `3299f44ea21768cd32bc8e7feaac4a5a703db7d13295f81993d4220592aa4916`; config SHA-256 `69b7df8bd98a82866846ae664f9ea5c03ced05565bfd209f985f1f39529bf3bb`; M3 manifest SHA-256 `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`.
- Complete candidates: 19 / 19; 15/15 outer-fold valid for every complete candidate; failed/incomplete candidates: 0.
- K01 fixed-config benchmark reproduction: **PASS** (primary 0.628566167345 vs locked 0.628566167345; max fold diff 0.000e+00).

## 2. Predeclared validation and integrity

- Frozen 974-patient development partition, three repeat seeds (2027/2028/2029), five outer folds and three inner folds; every candidate evaluated on exactly 15 outer folds; all inner/outer preprocessing fitted fresh on training partitions only.
- M3 confirmation partition (172 patients) untouched; 19/19 raw CSVs and frozen M3 fingerprints preserved; official within-study Harrell C-index used for all reported metrics.
- Hyperparameters selected by inner CV only (tie tolerance 1e-12, stronger regularization/simpler model tie-break); fixed K01 reference has no tuning. Outer validation never used for selection.
- Pairwise ranking candidates use all exact oracle-comparable training pairs (earlier observed event vs strictly later event or equal/later censored observation; event/event ties excluded; censored/censored pairs never ordered).

## 3. Candidate results

| Candidate | Stage | Kind | Raw/Encoded | Primary C-index | Fold SD | Δ vs K01 | 95% bootstrap CI |
|---|---|---|---|---:|---:|---:|---|
| A_ECOG_ENHANCEMENTS | A | cox | 34-34/39-41 | 0.627131 | 0.021913 | -0.001435 | [-0.005123, +0.001990] |
| A_ECOG_PRIORMED | A | cox | 48-48/53-56 | 0.631483 | 0.023311 | +0.002917 | [-0.010337, +0.016390] |
| A_ECOG_PRIORMED_RAD | A | cox | 64-64/67-70 | 0.631046 | 0.021616 | +0.002480 | [-0.011490, +0.016838] |
| A_ECOG_PRIORRAD | A | cox | 46-46/50-53 | 0.628822 | 0.018312 | +0.000256 | [-0.009544, +0.009353] |
| A_ECOG_SPLINE_COX | A | spline_cox | 30-30/36-39 | 0.625456 | 0.022200 | -0.003111 | [-0.009727, +0.003739] |
| B_RANK_LINEAR_ECOG | B | pairwise_ranking | 30-30/36-39 | 0.629808 | 0.020894 | +0.001241 | [-0.004706, +0.006891] |
| B_RANK_LINEAR_TRANSFER | B | pairwise_ranking | 146-146/147-151 | 0.630177 | 0.020075 | +0.001611 | [-0.016060, +0.021082] |
| B_RANK_MLP_ECOG | B | pairwise_mlp | 30-30/36-39 | 0.628563 | 0.021567 | -0.000003 | [-0.006429, +0.006377] |
| B_RANK_SPLINE_ECOG | B | pairwise_ranking | 30-30/36-39 | 0.627220 | 0.021770 | -0.001346 | [-0.008572, +0.005260] |
| C1_AFT_LNORMAL_ECOG | C | lognormal_aft | 30-30/36-39 | 0.626983 | 0.022635 | -0.001583 | [-0.009389, +0.006631] |
| C1_AFT_XGB_ECOG | C | xgboost_aft | 30-30/36-39 | 0.639917 | 0.021682 | +0.011351 | [-0.004119, +0.026219] |
| C2_PWE_ECOG | C | piecewise_exponential | 30-30/36-39 | 0.624096 | 0.019521 | -0.004470 | [-0.010075, +0.001675] |
| C2_PWE_ECOG_TIMEVARY | C | piecewise_exponential | 30-30/36-39 | 0.624193 | 0.019769 | -0.004374 | [-0.010292, +0.002140] |
| C_SHARED_TRANSFER_V2 | A | cox | 146-146/147-151 | 0.627022 | 0.019554 | -0.001544 | [-0.019914, +0.018265] |
| D_SPLINE_COX_TRANSFER | D | spline_cox | 146-146/147-151 | 0.626807 | 0.020899 | -0.001759 | [-0.019672, +0.016942] |
| D_XGB_COX_ECOG_STRONG | D | xgboost_cox | 30-30/36-39 | 0.639484 | 0.018451 | +0.010917 | [-0.005019, +0.027087] |
| K01_ECOG_FIXED | A | cox | 30-30/36-39 | 0.628566 | 0.021745 | reference | - |
| REF_B01 | reference | cox | 23-23/29-32 | 0.615587 | 0.024703 | -0.012979 | [-0.025585, -0.000550] |
| REF_B02 | reference | cox | 68-68/110-113 | 0.622172 | 0.022443 | -0.006394 | [-0.021224, +0.009728] |

Full per-fold metrics, selected configs, convergence diagnostics, preprocessing manifests and resource values are in `reports/m6_cv_results.json` and `reports/m6_candidate_comparison.csv`.

### Stage findings
**Stage A:**
- A_ECOG_PRIORMED (cox): primary 0.631483; Δ vs K01 +0.002917 (CI [-0.010337, +0.016390]); encoded 53-56.
- A_ECOG_PRIORMED_RAD (cox): primary 0.631046; Δ vs K01 +0.002480 (CI [-0.011490, +0.016838]); encoded 67-70.
- A_ECOG_PRIORRAD (cox): primary 0.628822; Δ vs K01 +0.000256 (CI [-0.009544, +0.009353]); encoded 50-53.
- A_ECOG_ENHANCEMENTS (cox): primary 0.627131; Δ vs K01 -0.001435 (CI [-0.005123, +0.001990]); encoded 39-41.
**Stage B:**
- B_RANK_LINEAR_TRANSFER (pairwise_ranking): primary 0.630177; Δ vs K01 +0.001611 (CI [-0.016060, +0.021082]); encoded 147-151.
- B_RANK_LINEAR_ECOG (pairwise_ranking): primary 0.629808; Δ vs K01 +0.001241 (CI [-0.004706, +0.006891]); encoded 36-39.
- B_RANK_MLP_ECOG (pairwise_mlp): primary 0.628563; Δ vs K01 -0.000003 (CI [-0.006429, +0.006377]); encoded 36-39.
- B_RANK_SPLINE_ECOG (pairwise_ranking): primary 0.627220; Δ vs K01 -0.001346 (CI [-0.008572, +0.005260]); encoded 36-39.
**Stage C:**
- C1_AFT_XGB_ECOG (xgboost_aft): primary 0.639917; Δ vs K01 +0.011351 (CI [-0.004119, +0.026219]); encoded 36-39.
- C1_AFT_LNORMAL_ECOG (lognormal_aft): primary 0.626983; Δ vs K01 -0.001583 (CI [-0.009389, +0.006631]); encoded 36-39.
- C2_PWE_ECOG_TIMEVARY (piecewise_exponential): primary 0.624193; Δ vs K01 -0.004374 (CI [-0.010292, +0.002140]); encoded 36-39.
- C2_PWE_ECOG (piecewise_exponential): primary 0.624096; Δ vs K01 -0.004470 (CI [-0.010075, +0.001675]); encoded 36-39.
**Stage D:**
- D_XGB_COX_ECOG_STRONG (xgboost_cox): primary 0.639484; Δ vs K01 +0.010917 (CI [-0.005019, +0.027087]); encoded 36-39.
- D_SPLINE_COX_TRANSFER (spline_cox): primary 0.626807; Δ vs K01 -0.001759 (CI [-0.019672, +0.016942]); encoded 147-151.

### Per-model variability, complexity, convergence and runtime

| Candidate | Pair-weighted sensitivity | Repeat mean C-indices | Fold range | Encoded | Selected config counts | Convergence | Fit/selection runtime total/median/max (s) |
|---|---:|---|---:|---:|---|---|---|
| A_ECOG_ENHANCEMENTS | 0.627163 | 0.631930, 0.624399, 0.625065 | 0.6014-0.6743 | 39-41 | ridge_pen_0.1:9, ridge_pen_1.0:6 | converged | 13.98/0.91/1.08 |
| A_ECOG_PRIORMED | 0.631680 | 0.639770, 0.627410, 0.627271 | 0.5968-0.6671 | 53-56 | ridge_pen_0.1:4, ridge_pen_1.0:11 | converged | 17.47/1.15/1.32 |
| A_ECOG_PRIORMED_RAD | 0.631288 | 0.639016, 0.626985, 0.627137 | 0.5976-0.6707 | 67-70 | ridge_pen_0.1:5, ridge_pen_1.0:10 | converged | 22.08/1.45/1.60 |
| A_ECOG_PRIORRAD | 0.628874 | 0.634247, 0.625719, 0.626501 | 0.5999-0.6670 | 50-53 | ridge_pen_0.1:10, ridge_pen_1.0:5 | converged | 17.41/1.16/1.33 |
| A_ECOG_SPLINE_COX | 0.625529 | 0.628431, 0.627972, 0.619964 | 0.5906-0.6653 | 36-39 | ridge_pen_0.1:5, ridge_pen_1.0:10 | converged | 18.53/1.22/1.41 |
| B_RANK_LINEAR_ECOG | 0.629887 | 0.633986, 0.628176, 0.627261 | 0.6034-0.6729 | 36-39 | rank_l2_0.1:11, rank_l2_1.0:4 | converged | 24.03/1.56/1.91 |
| B_RANK_LINEAR_TRANSFER | 0.630372 | 0.639022, 0.631799, 0.619712 | 0.5906-0.6559 | 147-151 | rank_l2_0.1:1, rank_l2_1.0:14 | converged | 54.94/3.59/4.21 |
| B_RANK_MLP_ECOG | 0.628618 | 0.632906, 0.629082, 0.623703 | 0.5986-0.6727 | 36-39 | mlp_h6_l2_0.02:2, mlp_h6_l2_0.1:13 | converged | 90.88/5.89/9.06 |
| B_RANK_SPLINE_ECOG | 0.627365 | 0.632152, 0.627110, 0.622398 | 0.5885-0.6684 | 36-39 | rank_l2_0.1:6, rank_l2_1.0:9 | converged | 27.21/1.79/2.21 |
| C1_AFT_LNORMAL_ECOG | 0.626972 | 0.630421, 0.627336, 0.623193 | 0.5864-0.6697 | 36-39 | lognormal_pen_0.1:1, lognormal_pen_1.0:14 | converged | 20.55/1.35/1.58 |
| C1_AFT_XGB_ECOG | 0.640003 | 0.642679, 0.639638, 0.637433 | 0.6054-0.6832 | 36-39 | aft_d2_eta0.05_n100:10, aft_d3_eta0.05_n120:5 | completed_fixed_rounds | 12.35/0.79/0.97 |
| C2_PWE_ECOG | 0.624030 | 0.630094, 0.624065, 0.618130 | 0.5919-0.6636 | 36-39 | pwe_pen_0.1:1, pwe_pen_1.0:14 | converged | 19.05/1.25/1.51 |
| C2_PWE_ECOG_TIMEVARY | 0.624112 | 0.628621, 0.624391, 0.619566 | 0.5927-0.6636 | 36-39 | pwe_tv_pen_0.1:1, pwe_tv_pen_1.0:14 | converged | 22.12/1.47/1.64 |
| C_SHARED_TRANSFER_V2 | 0.627152 | 0.636681, 0.627271, 0.617114 | 0.5855-0.6588 | 147-151 | ridge_pen_1.0:15 | converged | 88.22/5.80/7.08 |
| D_SPLINE_COX_TRANSFER | 0.626961 | 0.633474, 0.629023, 0.617925 | 0.5913-0.6564 | 147-151 | ridge_pen_1.0:15 | converged | 80.02/5.30/5.68 |
| D_XGB_COX_ECOG_STRONG | 0.639578 | 0.643777, 0.640327, 0.634347 | 0.6118-0.6688 | 36-39 | xgb_d2_eta0.03_n80_reg5:3, xgb_d2_eta0.05_n100_reg10:12 | completed_fixed_rounds | 10.69/0.71/0.84 |
| K01_ECOG_FIXED | 0.628547 | 0.631878, 0.628684, 0.625137 | 0.6018-0.6758 | 36-39 | ridge_pen_0.1:15 | converged | 2.27/0.15/0.20 |
| REF_B01 | 0.615569 | 0.620805, 0.609626, 0.616330 | 0.5775-0.6659 | 29-32 | ridge_pen_0.01:1, ridge_pen_0.1:5, ridge_pen_1.0:9 | converged | 30.01/2.00/2.21 |
| REF_B02 | 0.622145 | 0.625256, 0.627649, 0.613613 | 0.5930-0.6709 | 110-113 | ridge_pen_0.1:9, ridge_pen_1.0:6 | converged | 99.82/6.60/7.08 |

Runtime values cover fold-local inner-CV selection plus outer fit/predict/score as recorded per fold; all fits use CPU with BLAS/OpenMP/model thread caps. Selected config and full per-fold diagnostics are recorded in `reports/m6_cv_results.json`.

### Stage C3 — Survival random forest blocker
- Not evaluated: `sksurv` and `scikit-learn` are not installed in the frozen local environment (installed versions: sksurv=None, scikit-learn=None). No network installation or environment destabilization was attempted; remaining campaign preserved.

## 4. Paired comparisons and bootstrap

All complete candidates were paired against K01, B01, B02 and C_SHARED_TRANSFER_V2 where distinct. Paired patient-level bootstrap: B=2000, valid=2000, seed=3201; common patient weights across all models/repeats; fixed OOF predictions only (no refit/selection resampling). Frequencies are not posterior probabilities.

## 5. Robustness and S06 subgroup diagnostics

Robustness shortlist: K01_ECOG_FIXED, A_ECOG_PRIORMED, B_RANK_LINEAR_TRANSFER, C1_AFT_XGB_ECOG, D_XGB_COX_ECOG_STRONG. Evaluated scenarios: S01, S02_75pct, S02_50pct, S04, S05a_ecg_absent, S05b_qol_absent, S05c_ecg_and_qol_absent, S05d_longitudinal_absent, S05e_prior_history_absent, S03_input_ablation, K01_S_ECOG_DROPOUT, K01_S_ECOG_BASELINE_ONLY, K01_S_ECOG_FOLLOWUP_ONLY. Clean-fitted outer-training preprocessing/model reused on held-out validation perturbations; outcomes unchanged; no stressed preprocessing refit.

| Candidate | Clean primary | Worst stress scenario | Worst stress delta | Worst stressed primary |
|---|---:|---|---:|---:|
| A_ECOG_PRIORMED | 0.631483 | S05e_prior_history_absent | -0.009877 | 0.621606 |
| B_RANK_LINEAR_TRANSFER | 0.630177 | S05e_prior_history_absent | -0.012931 | 0.617247 |
| C1_AFT_XGB_ECOG | 0.639917 | S05d_longitudinal_absent | -0.003903 | 0.636014 |
| D_XGB_COX_ECOG_STRONG | 0.639484 | K01_S_ECOG_BASELINE_ONLY | -0.005178 | 0.634306 |
| K01_ECOG_FIXED | 0.628566 | K01_S_ECOG_BASELINE_ONLY | -0.007634 | 0.620933 |

S06 development-only subgroup support: 22 definitions; 17 eligible; 5 descriptive-only (age_group_1, menopausal_missing, initial_stage_missing, baseline_stage_below_IV_sparse, metastatic_no_sparse). Within-fold subgroup metrics for all complete models are in `reports/m6_robustness_results.json` under `S06.model_metrics`; registry proxies only.

Shortlisted-model eligible subgroup ranges (within-fold repeat-mean C-indices; all registry proxies only):
- K01_ECOG_FIXED: min menopausal_pre_peri 0.5614; max age_group_5 0.6772; 17 eligible subgroup values in JSON.
- A_ECOG_PRIORMED: min baseline_ecog_missing_or_ambiguous 0.5727; max age_group_5 0.6943; 17 eligible subgroup values in JSON.
- B_RANK_LINEAR_TRANSFER: min initial_stage_IV 0.5676; max age_group_5 0.7113; 17 eligible subgroup values in JSON.
- C1_AFT_XGB_ECOG: min baseline_ecog_missing_or_ambiguous 0.5900; max age_group_3 0.6668; 17 eligible subgroup values in JSON.
- D_XGB_COX_ECOG_STRONG: min menopausal_pre_peri 0.5875; max prior_surgery_record_present 0.6593; 17 eligible subgroup values in JSON.

## 6. OOF complementarity

Within-fold rank correlations among leading models (no pooled global C-index, no cross-fold raw-risk pooling):

| Model A | Model B | Mean within-fold Spearman | Mean disagreement | Folds < 0.9 |
|---|---|---:|---:|---:|
| C1_AFT_XGB_ECOG | B_RANK_LINEAR_TRANSFER | 0.6759 | 0.3241 | 1.00 |
| D_XGB_COX_ECOG_STRONG | B_RANK_LINEAR_TRANSFER | 0.6844 | 0.3156 | 1.00 |
| B_RANK_LINEAR_TRANSFER | K01_ECOG_FIXED | 0.7104 | 0.2896 | 1.00 |
| B_RANK_LINEAR_TRANSFER | B_RANK_LINEAR_ECOG | 0.7211 | 0.2789 | 1.00 |
| C1_AFT_XGB_ECOG | A_ECOG_PRIORMED_RAD | 0.7554 | 0.2446 | 1.00 |
| D_XGB_COX_ECOG_STRONG | A_ECOG_PRIORMED_RAD | 0.7567 | 0.2433 | 1.00 |
| B_RANK_LINEAR_TRANSFER | A_ECOG_PRIORRAD | 0.7632 | 0.2368 | 1.00 |
| C1_AFT_XGB_ECOG | A_ECOG_PRIORMED | 0.7745 | 0.2255 | 1.00 |
| D_XGB_COX_ECOG_STRONG | A_ECOG_PRIORMED | 0.7765 | 0.2235 | 1.00 |
| C1_AFT_XGB_ECOG | A_ECOG_PRIORRAD | 0.7804 | 0.2196 | 1.00 |

## 7. Recommendations for M7/M9 and K02 assessment

- **best_overall_candidate**: {"candidate_id": "C1_AFT_XGB_ECOG", "ci95_delta_vs_k01": [-0.0041194930097716905, 0.026219422526450056], "delta_vs_k01": 0.011350812892000017, "model_kind": "xgboost_aft", "primary_mean_outer_fold_c_index": 0.639916980237, "stage": "C", "worst_stress_delta": -0.003903172340425476, "worst_stress_scenario": "S05d_longitudinal_absent"}
- **best_novel_candidate**: {"candidate_id": "C1_AFT_XGB_ECOG", "ci95_delta_vs_k01": [-0.0041194930097716905, 0.026219422526450056], "delta_vs_k01": 0.011350812892000017, "model_kind": "xgboost_aft", "primary_mean_outer_fold_c_index": 0.639916980237, "stage": "C", "worst_stress_delta": -0.003903172340425476, "worst_stress_scenario": "S05d_longitudinal_absent"}
- **best_compact_candidate**: {"candidate_id": "A_ECOG_PRIORMED", "ci95_delta_vs_k01": [-0.010336839169719305, 0.016390358444782104], "delta_vs_k01": 0.0029173231179999703, "model_kind": "cox", "primary_mean_outer_fold_c_index": 0.631483490463, "stage": "A", "worst_stress_delta": -0.009877477218876773, "worst_stress_scenario": "S05e_prior_history_absent"}
- **best_alternative_objective_candidate**: {"candidate_id": "C1_AFT_XGB_ECOG", "ci95_delta_vs_k01": [-0.0041194930097716905, 0.026219422526450056], "delta_vs_k01": 0.011350812892000017, "model_kind": "xgboost_aft", "primary_mean_outer_fold_c_index": 0.639916980237, "stage": "C", "worst_stress_delta": -0.003903172340425476, "worst_stress_scenario": "S05d_longitudinal_absent"}
- **best_stage_d_candidate**: {"candidate_id": "D_XGB_COX_ECOG_STRONG", "ci95_delta_vs_k01": [-0.005018825533783919, 0.027086664759054163], "delta_vs_k01": 0.010917431189999993, "model_kind": "xgboost_cox", "primary_mean_outer_fold_c_index": 0.639483598535, "stage": "D", "worst_stress_delta": -0.005177589946576799, "worst_stress_scenario": "K01_S_ECOG_BASELINE_ONLY"}
- **most_robust_candidate**: {"candidate_id": "C1_AFT_XGB_ECOG", "clean_primary": 0.639916980237364, "worst_stress_delta": -0.003903172340425476, "worst_stress_primary": 0.6360138078969385, "worst_stress_scenario": "S05d_longitudinal_absent"}
- **most_complementary_to_k01**: {"candidate_id": "B_RANK_LINEAR_TRANSFER", "clean_primary": 0.6301774244, "delta_vs_k01": 0.0016112570549999816, "mean_rank_disagreement_with_k01": 0.28956855346587185, "mean_within_fold_spearman_with_k01": 0.7104314465341282}

- **K02 assessment:** recommend_exploratory_K02_pending_Architect_review — C1_AFT_XGB_ECOG shows +0.011351 vs K01 (CI lower -0.004119); worth investigating per ~0.005 guideline but not sufficient for automatic promotion; Architect/Owner should decide whether an exploratory K02 is justified.
- K01 remains the deployment champion pending Architect review. No candidate is automatically promoted; improvements of ~0.005 are worth investigating, >=0.010 encouraging, but neither is sufficient alone.

## 8. Failed, neutral or blocked hypotheses

- All declared candidate configurations completed all 15 outer folds with no failed candidate.
- C3 survival random forest: blocked by missing compatible implementation; documented, not run.
- Stages B/C/D alternatives are not assumed superior; only paired fold/bootstrap evidence and robustness support any shortlist claim. M6 does not select a deployment replacement.

## 9. Engineering, dependencies, resources and evidence

- Python 3.13.7; numpy 2.5.5; pandas 2.3.3; scipy 1.18.1; lifelines 0.30.3 (local metric/evidence only); xgboost-cpu 3.5.0.
- Wall this run: 457.54 s; user 1668.24 s; sys 0.94 s; max RSS 322688 KiB; folds computed 152, reused M5 27, reused local M6 106.
- Evidence files: `reports/M6_advanced_survival_modeling.md`, `reports/m6_cv_results.json`, `reports/m6_paired_comparisons.json`, `reports/m6_robustness_results.json`, `reports/m6_complementarity.json`, `reports/m6_candidate_comparison.csv`, `reports/m6_recommended_shortlist.json`, `reports/m6_dependency_report.json`, `reports/m6_experiment_registry.json`; local ignored artifacts under `artifacts/m6/`.
- No patient identifiers are present in committed M6 reports; patient-level OOF predictions/checkpoints remain in ignored local `artifacts/m6/`.

## 10. Statistical and scientific limitations

- Registry development-only repeated CV; no labeled trial outcomes locally; no trial performance or official combined score is claimed.
- Paired bootstrap resamples fixed OOF predictions only; it excludes refitting, inner-selection variability and model-selection uncertainty.
- Repeated folds are dependent; bootstrap frequencies are not posterior probabilities.
- Stress scenarios and subgroup diagnostics are registry robustness proxies, not trial transportability estimates.
- Prior-treatment-history representations may be collection-dependent; acquisition-sensitive signals are not treated as transferable clinical signal.
- Pairwise ranking optimizes a differentiable concordance surrogate; surrogate optimization does not guarantee empirical C-index gain.
- Small dataset (974 development patients/515 events) limits complex nonlinear model reliability; all nonlinear candidates are intentionally constrained and regularized.


## 11. Final verification, integrity and tests

- Final test command: `.venv/bin/python -m pytest -q` → **136 passed, 0 failed, 0 skipped** in 38.98 s pytest time (GNU time wall 39.32 s; max RSS 230,756 KiB). This includes all prior M1–M5/K01 regressions plus M6 model/gradient/orientation/contract tests, config predeclaration tests and aggregate evidence/integrity tests.
- Raw data integrity: all 19 supplied CSV files under `data/` match the frozen M3 manifest raw-data SHA-256 fingerprints (19/19 unchanged).
- Frozen validation integrity: M3 manifest SHA-256 `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210` and M3 configuration SHA-256 `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502` unchanged; 974-patient development split regenerated identically; 172-patient confirmation partition not accessed for fitting/selection/evaluation.
- K01 reproducibility chain unchanged: notebook SHA-256 `7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f`; config SHA-256 `3c86388f0f9255187c39737cbbe47a77556acb8638ccf935d02916dc6ab5b950`; fixed-config benchmark reproduced exactly (primary `0.628566167345`, max fold absolute difference `0.000e+00`).
- Privacy and scope checks: no patient identifiers from `train.csv`/`test.csv` appear in any of the nine M6 report artifacts or M6 documentation updates; patient-level OOF predictions and checkpoints remain only under ignored `artifacts/m6/m6-3299f44ea21768cd/`; no Kaggle notebook, notebook regeneration, Kaggle execution or submission was generated in M6.
- Full campaign resource observation (GNU time external wrapper): wall 458.50 s, max RSS 322,688 KiB, local CPU-first execution; runner-reported internal process wall 457.54 s, user 1668.24 s, sys 0.94 s, folds computed 152, M5 checkpoints reused 27, local M6 checkpoints reused 106 across the interrupted/resumed invocation. All 19 candidates completed 15/15 outer folds; failed candidates: 0.
- Scope limitations remain as listed in Section 10: registry development evidence only; no labeled trial outcomes or official combined 50/50 score locally; K01 remains deployment champion pending Architect review; K02 is recommended only as an exploratory, separately authorized campaign subject to review.

# M7 — Domain Generalization and Robust Survival Learning

Date: 2026-12-23
Status: **COMPLETE locally — awaiting Architect review and Owner authorization**
Starting accepted checkpoint: `d8ed4d57c1fc77e34542edf9cc8ea5bb0f1c79d7`

## 1. Scope, governance and external feedback

M7 evaluated observation-availability and domain-shift robustness on the frozen 974-patient development partition with the same 15 frozen M3 outer folds and training-only inner validation. The 172-patient confirmation partition was untouched; M1–M6 evidence, K01/K02 notebooks/configs and all 19 raw CSVs were preserved. No Kaggle notebook/execution/submission or M8 advance occurred.

- **Owner-reported Kaggle public results (supplementary external evidence only):** K01 B_ECOG 0.66; K02 C1_AFT_XGB_ECOG 0.66. No improvement is visible at reported precision. Values were not used for tuning, individual registry/trial scores are not inferred, and domain shift is not claimed as the proven cause.
- Local fixed references: K01 0.628566167345, K02 0.642866029254; K01 worst stress 0.620932570469, K02 worst stress 0.638227332969.
- M7 experiment fingerprint `33d263d3d59c027dbdb6e7a5fbdfab517ceeae0d5851f2de7a85a1807dbe2fb5`; config SHA-256 `97c0b02f2e11fced0f992d560adb9c31f9ecaf08ab122ff3ecad512c7d33a697`.
- Complete primary candidates: 17 / 17; failed candidates: 0; each complete candidate has exactly 15 valid outer folds.

## 2. Stage A — Domain-shift intelligence

Audit evidence: `reports/m7_domain_shift_audit.json`, `reports/m7_feature_audit.csv`. Feature spaces and M6 shortlisted candidates were reviewed from documented M5 feature semantics, acquisition-proxy tags, source tables and outcome-independent ECOG availability.
- Development ECOG availability (n=974; no outcomes used): baseline rows 856 patients, follow-up rows 796 patients, both 761, baseline-only 95, follow-up-only 35, no rows 83.
- Clinical baseline/enhancement values are the most collection-stable semantics; ECOG, vitals, QoL and ECG longitudinal summaries depend on observation timing/availability; prior-history summaries depend on record presence. Explicit acquisition proxies are excluded from restricted spaces; masked codes are never mapped; prior absence is not confirmed absence.
- M6 shortlist audit summary (accepted aggregate M6 references):
  - `K01_ECOG_FIXED`: clean 0.628566167345; worst stress 0.6209325704686913 (K01_S_ECOG_BASELINE_ONLY); CUSTOM:clinical_baseline+ecog / cox.
  - `C1_AFT_XGB_ECOG`: clean 0.639916980237; worst stress 0.6360138078969385 (S05d_longitudinal_absent); CUSTOM:clinical_baseline+ecog / xgboost_aft.
  - `D_XGB_COX_ECOG_STRONG`: clean 0.639483598535; worst stress 0.6343060085881367 (K01_S_ECOG_BASELINE_ONLY); CUSTOM:clinical_baseline+ecog / xgboost_cox.
  - `B_RANK_LINEAR_TRANSFER`: clean 0.6301774244; worst stress 0.6172467948227106 (S05e_prior_history_absent); F_SHARED_TRANSFER_V2 / pairwise_ranking.
  - `A_ECOG_PRIORMED`: clean 0.631483490463; worst stress 0.6216060132444429 (S05e_prior_history_absent); CUSTOM:clinical_baseline+ecog+prior_med / cox.

## 3. Stage B — Deterministic training-side augmentation framework

Implemented `src/novartis_pfs/modeling/m7_augmentation.py` (version `m7-augmentation-v1`). All augmentation is applied to raw training-partition sources before feature engineering; outcomes are never changed, patient IDs remain grouped, no measurements are fabricated, and validation/confirmation patients are never augmented or fitted.
- Atomic policies cover deterministic longitudinal thinning (75%/50%), complete ECOG dropout, ECOG baseline-only, ECOG follow-up-only, deterministic per-patient ECOG availability mixture, prior-history absence (PriorMED/PriorRAD/PriorSUR) and combined thinning + baseline-only ECOG + prior-history absence.
- Plans: clean (original only); moderate (original + thin75 + per-patient ECOG availability mix + prior-history absence); strong (original + thin50 + ECOG dropout + baseline-only + follow-up-only + prior-history absence + combined).
- Weighting: AFT weighted-stack views assign each row weight 1/n_views and verify every patient aggregate weight equals 1.0; Cox partial-likelihood and pairwise ranking use independently fitted single-view replicas averaged after training-reference ECDF normalization, never duplicated-row risk-set fitting.

## 4. Stage C — Primary repeated-CV candidate results

Evidence: `reports/m7_cv_results.json`. Each complete candidate has 15/15 outer folds on the frozen development partition; all preprocessing, augmentation and model fitting were training-only. Primary metric = mean over 3 repeats of per-repeat mean outer-fold registry C-index; no pooled OOF C-index.

| Candidate | Role | Plan/Mode | Clean primary | Worst stress | Mean stressed | Δ clean vs K01 | Δ clean vs K02 | Pareto novel |
|---|---|---|---:|---:|---:|---:|---:|---|
| M7_AFT_ECOG_MOD | candidate | moderate/weighted_stack | 0.643278 | 0.638074 | 0.641606 | +0.014712 | +0.000412 | True |
| REF_K02_AFT_ECOG_CLEAN | reference | clean/clean | 0.642866 | 0.638227 | 0.641170 | +0.014300 | reference | False |
| M7_XGBCOX_ECOG_STRONG | candidate | strong/replica_average | 0.642492 | 0.637618 | 0.640994 | +0.013925 | -0.000374 | False |
| M7_XGBCOX_ECOG_MOD | candidate | moderate/replica_average | 0.641443 | 0.636076 | 0.639513 | +0.012877 | -0.001423 | False |
| M7_XGBCOX_ECOG_CLEAN | candidate | clean/clean | 0.641138 | 0.635798 | 0.639173 | +0.012572 | -0.001728 | False |
| M7_AFT_ECOG_STRONG | candidate | strong/weighted_stack | 0.640784 | 0.637331 | 0.639706 | +0.012218 | -0.002082 | False |
| M7_COX_PRIORMED_STRONG | candidate | strong/replica_average | 0.633628 | 0.622097 | 0.631057 | +0.005061 | -0.009238 | False |
| M7_COX_PRIORMED_MOD | candidate | moderate/replica_average | 0.632511 | 0.621789 | 0.630205 | +0.003944 | -0.010355 | False |
| M7_COX_PRIORMED_CLEAN | candidate | clean/clean | 0.631875 | 0.621224 | 0.629597 | +0.003309 | -0.010991 | False |
| M7_RANK_TRANSFER_MOD | candidate | moderate/replica_average | 0.631273 | 0.618840 | 0.628263 | +0.002707 | -0.011593 | False |
| M7_RANK_TRANSFER_STRONG | candidate | strong/replica_average | 0.631240 | 0.617721 | 0.628795 | +0.002674 | -0.011626 | False |
| M7_RANK_TRANSFER_CLEAN | candidate | clean/clean | 0.629851 | 0.617140 | 0.626543 | +0.001285 | -0.013015 | False |
| REF_K01_ECOG_CLEAN | reference | clean/clean | 0.628566 | 0.620933 | 0.626055 | reference | reference | False |
| M7_RIDGE_ECOG_MOD | candidate | moderate/replica_average | 0.627763 | 0.620423 | 0.625475 | -0.000803 | -0.015103 | False |
| M7_RIDGE_ECOG_STRONG | candidate | strong/replica_average | 0.626220 | 0.620431 | 0.624611 | -0.002346 | -0.016646 | False |
| M7_AFT_TRANSFER_CLEAN | candidate | clean/clean | 0.622264 | 0.590555 | 0.620076 | -0.006302 | -0.020602 | False |
| M7_AFT_TRANSFER_MOD | candidate | moderate/weighted_stack | 0.616241 | 0.595517 | 0.614959 | -0.012325 | -0.026625 | False |

All candidates are fixed, predeclared configurations; no M7 outer-validation tuning or automatic promotion was performed. Full per-fold metrics, preprocessing manifests, view metadata and diagnostics are in `m7_cv_results.json`; paired comparisons/bootstrap are in `m7_paired_comparisons.json`.

## 5. Robustness, S03/S06 and paired comparisons

All 13 frozen M7/K02 scenarios were evaluated for every complete candidate (17 candidates × 15 folds) with unchanged clean-fitted (and augmented-training) pipelines, outcomes unchanged and no stressed preprocessing refit. Evidence: `reports/m7_robustness_results.json`.

| Candidate | Clean primary | Worst stress scenario | Worst stressed | Worst delta | Mean stressed | Mean delta |
|---|---:|---|---:|---:|---:|---:|
| M7_AFT_ECOG_MOD | 0.643278 | K01_S_ECOG_BASELINE_ONLY | 0.638074 | -0.005204 | 0.641606 | -0.001672 |
| M7_AFT_ECOG_STRONG | 0.640784 | K01_S_ECOG_DROPOUT | 0.637331 | -0.003453 | 0.639706 | -0.001078 |
| M7_AFT_TRANSFER_CLEAN | 0.622264 | S05e_prior_history_absent | 0.590555 | -0.031709 | 0.620076 | -0.002188 |
| M7_AFT_TRANSFER_MOD | 0.616241 | S05e_prior_history_absent | 0.595517 | -0.020724 | 0.614959 | -0.001282 |
| M7_COX_PRIORMED_CLEAN | 0.631875 | S05e_prior_history_absent | 0.621224 | -0.010651 | 0.629597 | -0.002278 |
| M7_COX_PRIORMED_MOD | 0.632511 | S05e_prior_history_absent | 0.621789 | -0.010722 | 0.630205 | -0.002305 |
| M7_COX_PRIORMED_STRONG | 0.633628 | S05e_prior_history_absent | 0.622097 | -0.011531 | 0.631057 | -0.002570 |
| M7_RANK_TRANSFER_CLEAN | 0.629851 | S05e_prior_history_absent | 0.617140 | -0.012711 | 0.626543 | -0.003308 |
| M7_RANK_TRANSFER_MOD | 0.631273 | S05e_prior_history_absent | 0.618840 | -0.012433 | 0.628263 | -0.003010 |
| M7_RANK_TRANSFER_STRONG | 0.631240 | S05e_prior_history_absent | 0.617721 | -0.013520 | 0.628795 | -0.002446 |
| M7_RIDGE_ECOG_MOD | 0.627763 | K01_S_ECOG_BASELINE_ONLY | 0.620423 | -0.007340 | 0.625475 | -0.002289 |
| M7_RIDGE_ECOG_STRONG | 0.626220 | K01_S_ECOG_BASELINE_ONLY | 0.620431 | -0.005789 | 0.624611 | -0.001609 |
| M7_XGBCOX_ECOG_CLEAN | 0.641138 | K01_S_ECOG_BASELINE_ONLY | 0.635798 | -0.005340 | 0.639173 | -0.001965 |
| M7_XGBCOX_ECOG_MOD | 0.641443 | K01_S_ECOG_BASELINE_ONLY | 0.636076 | -0.005367 | 0.639513 | -0.001930 |
| M7_XGBCOX_ECOG_STRONG | 0.642492 | K01_S_ECOG_BASELINE_ONLY | 0.637618 | -0.004874 | 0.640994 | -0.001497 |
| REF_K01_ECOG_CLEAN | 0.628566 | K01_S_ECOG_BASELINE_ONLY | 0.620933 | -0.007634 | 0.626055 | -0.002511 |
| REF_K02_AFT_ECOG_CLEAN | 0.642866 | K01_S_ECOG_BASELINE_ONLY | 0.638227 | -0.004639 | 0.641170 | -0.001696 |

Paired patient-level bootstrap (B=2000, valid=2000, seed=3201, fixed OOF, common weights across models/repeats; frequencies are not posterior probabilities) and paired fold deltas compare every candidate against fixed K01 and K02, with K02 versus K01 as context. Full CIs are in `reports/m7_paired_comparisons.json`.
- `M7_AFT_ECOG_MOD` vs `REF_K01_ECOG_CLEAN`: delta +0.014712 (bootstrap 95% CI [-0.000237, +0.029059], P(Δ>0)=0.9735).
- `M7_AFT_ECOG_MOD` vs `REF_K02_AFT_ECOG_CLEAN`: delta +0.000412 (bootstrap 95% CI [-0.003598, +0.004415], P(Δ>0)=0.5925).
- `M7_AFT_ECOG_STRONG` vs `REF_K01_ECOG_CLEAN`: delta +0.012218 (bootstrap 95% CI [-0.003709, +0.027430], P(Δ>0)=0.9380).
- `M7_AFT_ECOG_STRONG` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.002082 (bootstrap 95% CI [-0.007454, +0.002968], P(Δ>0)=0.2090).
- `M7_AFT_TRANSFER_CLEAN` vs `REF_K01_ECOG_CLEAN`: delta -0.006302 (bootstrap 95% CI [-0.028946, +0.015649], P(Δ>0)=0.2900).
- `M7_AFT_TRANSFER_CLEAN` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.020602 (bootstrap 95% CI [-0.038007, -0.002594], P(Δ>0)=0.0125).
- `M7_AFT_TRANSFER_MOD` vs `REF_K01_ECOG_CLEAN`: delta -0.012325 (bootstrap 95% CI [-0.033213, +0.007816], P(Δ>0)=0.1175).
- `M7_AFT_TRANSFER_MOD` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.026625 (bootstrap 95% CI [-0.042448, -0.009843], P(Δ>0)=0.0005).
- `M7_RIDGE_ECOG_MOD` vs `REF_K01_ECOG_CLEAN`: delta -0.000803 (bootstrap 95% CI [-0.002167, +0.000644], P(Δ>0)=0.1365).
- `M7_RIDGE_ECOG_MOD` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.015103 (bootstrap 95% CI [-0.029724, +0.000271], P(Δ>0)=0.0265).
- `M7_RIDGE_ECOG_STRONG` vs `REF_K01_ECOG_CLEAN`: delta -0.002346 (bootstrap 95% CI [-0.007903, +0.003169], P(Δ>0)=0.2030).
- `M7_RIDGE_ECOG_STRONG` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.016646 (bootstrap 95% CI [-0.031946, -0.001084], P(Δ>0)=0.0165).
- `M7_XGBCOX_ECOG_CLEAN` vs `REF_K01_ECOG_CLEAN`: delta +0.012572 (bootstrap 95% CI [-0.003110, +0.028513], P(Δ>0)=0.9385).
- `M7_XGBCOX_ECOG_CLEAN` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.001728 (bootstrap 95% CI [-0.009957, +0.007280], P(Δ>0)=0.3380).
- `M7_XGBCOX_ECOG_MOD` vs `REF_K01_ECOG_CLEAN`: delta +0.012877 (bootstrap 95% CI [-0.003015, +0.029534], P(Δ>0)=0.9415).
- `M7_XGBCOX_ECOG_MOD` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.001423 (bootstrap 95% CI [-0.010115, +0.008109], P(Δ>0)=0.3625).
- `M7_XGBCOX_ECOG_STRONG` vs `REF_K01_ECOG_CLEAN`: delta +0.013925 (bootstrap 95% CI [-0.002862, +0.031247], P(Δ>0)=0.9430).
- `M7_XGBCOX_ECOG_STRONG` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.000374 (bootstrap 95% CI [-0.009768, +0.009889], P(Δ>0)=0.4595).
- `M7_RANK_TRANSFER_CLEAN` vs `REF_K01_ECOG_CLEAN`: delta +0.001285 (bootstrap 95% CI [-0.017028, +0.021358], P(Δ>0)=0.5570).
- `M7_RANK_TRANSFER_CLEAN` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.013015 (bootstrap 95% CI [-0.032072, +0.006957], P(Δ>0)=0.1080).
- `M7_RANK_TRANSFER_MOD` vs `REF_K01_ECOG_CLEAN`: delta +0.002707 (bootstrap 95% CI [-0.014615, +0.021583], P(Δ>0)=0.6270).
- `M7_RANK_TRANSFER_MOD` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.011593 (bootstrap 95% CI [-0.030576, +0.007791], P(Δ>0)=0.1285).
- `M7_RANK_TRANSFER_STRONG` vs `REF_K01_ECOG_CLEAN`: delta +0.002674 (bootstrap 95% CI [-0.015291, +0.022438], P(Δ>0)=0.6230).
- `M7_RANK_TRANSFER_STRONG` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.011626 (bootstrap 95% CI [-0.030525, +0.008066], P(Δ>0)=0.1285).
- `M7_COX_PRIORMED_CLEAN` vs `REF_K01_ECOG_CLEAN`: delta +0.003309 (bootstrap 95% CI [-0.010800, +0.017734], P(Δ>0)=0.6625).
- `M7_COX_PRIORMED_CLEAN` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.010991 (bootstrap 95% CI [-0.027661, +0.005582], P(Δ>0)=0.1030).
- `M7_COX_PRIORMED_MOD` vs `REF_K01_ECOG_CLEAN`: delta +0.003944 (bootstrap 95% CI [-0.007911, +0.016053], P(Δ>0)=0.7315).
- `M7_COX_PRIORMED_MOD` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.010355 (bootstrap 95% CI [-0.026260, +0.005385], P(Δ>0)=0.1125).
- `M7_COX_PRIORMED_STRONG` vs `REF_K01_ECOG_CLEAN`: delta +0.005061 (bootstrap 95% CI [-0.007331, +0.018292], P(Δ>0)=0.7800).
- `M7_COX_PRIORMED_STRONG` vs `REF_K02_AFT_ECOG_CLEAN`: delta -0.009238 (bootstrap 95% CI [-0.024759, +0.006651], P(Δ>0)=0.1350).
- `REF_K02_AFT_ECOG_CLEAN` vs `REF_K01_ECOG_CLEAN`: delta +0.014300 (bootstrap 95% CI [-0.000558, +0.028736], P(Δ>0)=0.9705).

- **S03 acquisition sensitivity:** 12/17 candidates invariant with zero acquisition-sensitive encoded columns and zero input-ablation delta; all M7 representations are restricted clinical-value spaces with no explicit acquisition proxies.
- **S06 subgroup diagnostics:** 22 definitions; 17 eligible; 5 descriptive-only; within-fold metrics for all candidates are in `reports/m7_robustness_results.json` (registry proxies only).
- **Complementarity:** evidence `reports/m7_complementarity.json`; within-fold rank correlation/disagreement among leading models and references is reported; no cross-fold raw-risk pooling.

## 6. Stage D — Pseudo-domain validation and transfer

Evidence: `reports/m7_pseudo_domain_results.json`. Pseudo-domains are predeclared outcome-independent registry proxies, never reconstructed clinical trial populations. Thresholds were fixed before evaluation; support/adequacy was checked on the frozen development partition.

| Domain | Axis | n | Events | Censored | Comparable pairs | Adequacy |
|---|---|---:|---:|---:|---:|---|
| longitudinal_high | longitudinal_availability | 730 | 391 | 339 | 176594 | eligible_for_pseudo_domain_diagnostic |
| longitudinal_low | longitudinal_availability | 244 | 124 | 120 | 17847 | eligible_for_pseudo_domain_diagnostic |
| ecog_baseline_only | ecog_availability | 95 | 47 | 48 | 2683 | eligible_for_pseudo_domain_diagnostic |
| ecog_followup_available | ecog_availability | 796 | 421 | 375 | 206728 | eligible_for_pseudo_domain_diagnostic |
| ecog_no_record | ecog_availability | 83 | 47 | 36 | 2227 | eligible_for_pseudo_domain_diagnostic |
| prior_history_record_present | prior_treatment_record_availability | 685 | 360 | 325 | 151485 | eligible_for_pseudo_domain_diagnostic |
| prior_history_record_absent | prior_treatment_record_availability | 289 | 155 | 134 | 27050 | eligible_for_pseudo_domain_diagnostic |
| initial_stage_IV | clinical_characteristic | 351 | 176 | 175 | 37153 | eligible_for_pseudo_domain_diagnostic |
| initial_stage_below_IV | clinical_characteristic | 574 | 322 | 252 | 112081 | eligible_for_pseudo_domain_diagnostic |

Within-domain OOF diagnostics were computed for all complete candidates and all eligible pseudo-domains; repeat/fold-level details are in the JSON. Source-to-target transfer refits (bounded to predeclared fixed K01/K02 reference clean configurations) are separate from primary CV:
- `REF_K01_ECOG_CLEAN` longitudinal_high → longitudinal_low: evaluated_on_eligible_folds; eligible folds 15; skipped 0; mean target C-index 0.590275; total target pairs 10641.
- `REF_K01_ECOG_CLEAN` ecog_followup_available → ecog_baseline_only: evaluated_on_eligible_folds; eligible folds 14; skipped 1; mean target C-index 0.638150; total target pairs 1535.
- `REF_K01_ECOG_CLEAN` prior_history_record_present → prior_history_record_absent: evaluated_on_eligible_folds; eligible folds 15; skipped 0; mean target C-index 0.594415; total target pairs 16109.
- `REF_K01_ECOG_CLEAN` prior_history_record_absent → prior_history_record_present: evaluated_on_eligible_folds; eligible folds 15; skipped 0; mean target C-index 0.569130; total target pairs 90648.
- `REF_K01_ECOG_CLEAN` initial_stage_IV → initial_stage_below_IV: evaluated_on_eligible_folds; eligible folds 15; skipped 0; mean target C-index 0.465191; total target pairs 67011.
- `REF_K02_AFT_ECOG_CLEAN` longitudinal_high → longitudinal_low: evaluated_on_eligible_folds; eligible folds 15; skipped 0; mean target C-index 0.605193; total target pairs 10641.
- `REF_K02_AFT_ECOG_CLEAN` ecog_followup_available → ecog_baseline_only: evaluated_on_eligible_folds; eligible folds 14; skipped 1; mean target C-index 0.662630; total target pairs 1535.
- `REF_K02_AFT_ECOG_CLEAN` prior_history_record_present → prior_history_record_absent: evaluated_on_eligible_folds; eligible folds 15; skipped 0; mean target C-index 0.581162; total target pairs 16109.
- `REF_K02_AFT_ECOG_CLEAN` prior_history_record_absent → prior_history_record_present: evaluated_on_eligible_folds; eligible folds 15; skipped 0; mean target C-index 0.598429; total target pairs 90648.
- `REF_K02_AFT_ECOG_CLEAN` initial_stage_IV → initial_stage_below_IV: evaluated_on_eligible_folds; eligible folds 15; skipped 0; mean target C-index 0.582356; total target pairs 67011.

## 7. Stage E — Limited complementary ensemble pilot

Evidence: `reports/m7_ensemble_pilot.json` (reported separately from future M9 research). Equal-weight bounded blends use training-fitted monotonic ECDF normalization against outer-training reference scores (formula `F(x) = (count(ref < x) + 0.5*count(ref == x))/n_ref`); no validation outcomes, test inputs or outer-validation weights were used.

| Ensemble | Components | Clean primary | Worst stressed | Mean stressed |
|---|---|---:|---:|---:|
| ENS_K01_K02 | REF_K01_ECOG_CLEAN, REF_K02_AFT_ECOG_CLEAN | 0.642423 | 0.636079 | 0.640356 |
| ENS_K02_RANK | REF_K02_AFT_ECOG_CLEAN, M7_RANK_TRANSFER_CLEAN | 0.647901 | 0.640576 | 0.645284 |
| ENS_K02_XGBCOX_RANK | REF_K02_AFT_ECOG_CLEAN, M7_XGBCOX_ECOG_CLEAN, M7_RANK_TRANSFER_CLEAN | 0.649928 | 0.642223 | 0.647185 |

## 8. Recommended shortlist, tradeoffs and next action

- **Pareto-optimal novel candidates (clean primary vs worst stressed primary):** M7_AFT_ECOG_MOD.
- **Best clean overall:** M7_AFT_ECOG_MOD (0.643278); **best clean novel:** M7_AFT_ECOG_MOD (0.643278).
- **Best worst-stressed primary:** REF_K02_AFT_ECOG_CLEAN (0.638227).
- **Clean degradation flags vs K02:** ['REF_K01_ECOG_CLEAN', 'M7_AFT_TRANSFER_CLEAN', 'M7_AFT_TRANSFER_MOD', 'M7_RIDGE_ECOG_MOD', 'M7_RIDGE_ECOG_STRONG', 'M7_RANK_TRANSFER_CLEAN', 'M7_RANK_TRANSFER_MOD', 'M7_RANK_TRANSFER_STRONG', 'M7_COX_PRIORMED_CLEAN', 'M7_COX_PRIORMED_MOD']; candidates with substantial clean degradation are not preferred solely for robustness.
- **Recommended shortlist for M8/M9 (research only):** REF_K01_ECOG_CLEAN, REF_K02_AFT_ECOG_CLEAN, M7_AFT_ECOG_MOD, M7_COX_PRIORMED_STRONG.
- **Kaggle/K03 assessment:** No new Kaggle campaign is proposed in M7. Keep K01 as verified deployment champion; treat M7 candidates and the ensemble pilot as research until Architect review and separate authorization. K02 public score 0.66 is recorded as supplementary external evidence only and is not tuned against.
- **K01 remains the verified deployment champion**; K02 public 0.66 is supplementary external evidence only. No automatic promotion. No new Kaggle notebook/execution/submission, and no M8 advance.

## 9. Failed/neutral hypotheses, resources and limitations

- No declared candidate failed; all complete primary candidates contain 15 valid outer folds.
- Neutral/negative hypotheses and robustness tradeoffs are retained in the tables and JSON rather than discarded; M7 does not assume augmentation improves every metric or that trial populations have more missingness than registry.
- Resources: wall 712.05 s; user 1057.04 s; sys 1.55 s; max RSS 537704 KiB; folds computed 255, reused 0; local CPU-only.
- Limitations: registry development-only evidence; no trial outcomes or target distributions; pseudo-domains and stress scenarios are proxies, not trial transportability; repeated folds dependent; bootstrap frequencies are not posterior probabilities; augmented views are artificial perturbations; confirmation partition and six synthetic test placeholders were not used for fitting/evaluation.

## 10. Evidence files and dependency notes

- Reports: `reports/M7_domain_generalization.md`, `m7_domain_shift_audit.json`, `m7_feature_audit.csv`, `m7_cv_results.json`, `m7_paired_comparisons.json`, `m7_robustness_results.json`, `m7_complementarity.json`, `m7_pseudo_domain_results.json`, `m7_ensemble_pilot.json`, `m7_recommended_shortlist.json`, `m7_candidate_comparison.csv`, `m7_experiment_registry.json`.
- Config: `configs/m7_domain_generalization.json`; code: `src/novartis_pfs/modeling/m7_*.py`; local patient-level checkpoints/OOF only under ignored `artifacts/m7/`.
- Dependency versions: Python 3.13.7; numpy 2.5.5; pandas 2.3.3; scipy 1.18.1; xgboost-cpu 3.5.0; lifelines 0.30.3 (local metric/evidence only).


## 11. Final verification and tests

- **Final test command:** `.venv/bin/python -m pytest -q` → **160 passed, 0 failed, 0 skipped** (pytest 47.80 s; GNU time wall 48.15 s; max RSS 248,244 KiB). Includes all M1–M6/K01/K02 regressions plus M7 augmentation determinism/patient grouping/weight control/leakage prevention, weighted AFT and training-reference ECDF tests, config predeclaration/audit/pseudo-domain/transfer/ensemble/shortlist evidence integrity, and privacy/preservation checks.
- **Frozen integrity:** 19/19 raw CSV SHA-256 fingerprints unchanged; M3 manifest `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210` and config `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502` unchanged; K01 notebook/config, K02 notebook/config and M6 evidence unchanged; confirmation partition untouched.
- **Scope/privacy:** no patient identifiers in any committed M7 aggregate report/CSV/JSON or doc update; patient-level augmented records, checkpoints, fitted models and OOF predictions remain only under ignored `artifacts/m7/`; no Kaggle notebook, execution or submission generated; no M8 advance.
- **Resources:** campaign GNU-time wall 713.09 s, max RSS 537,704 KiB, local CPU-only (runner internal wall 712.05 s, user 1057.04 s, sys 1.55 s; 255 folds computed, 0 reused); final full test suite wall 48.15 s, max RSS 248,244 KiB; all local execution CPU-only.

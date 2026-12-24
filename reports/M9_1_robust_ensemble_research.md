# M9.1 — Robust Foundation-Augmented Survival Ensemble Research

**Status:** COMPLETE locally — awaiting Architect review and Owner authorization.  
**Starting checkpoint:** `c305856b63b42f1f4d2a5a3a86435ebebf26d06a`  
**Configuration:** `configs/m9_ensemble_research.json` SHA-256 `1c78a554e059989dff8b347e7c3f1f2d4dadef93f2552b11383de70b12ce4de4`  
**Date:** 2026-12-24  
**Deployment effect:** none — K03 (`ENS_K02_XGBCOX_RANK`) remains immutable reference champion; no Kaggle notebook, GPU execution, submission, promotion, M9.2 or confirmation-partition access.

## 1. Scope and compliance

- Evaluated only the frozen 974-patient development partition; the 172-patient confirmation partition was untouched.
- Verified 14 protected reference/config/notebook/artifact hashes and 19 raw CSV files unchanged.
- Reused accepted M8A TabICLv2 RMST730 15-fold results and 5 accepted RMST1095 2027 folds after provenance/prediction verification; generated the 10 missing RMST1095 2028/2029 folds only in M9 private supplemental artifacts without modifying accepted M8A artifacts.
- No weight search, adaptive optimization, stacking, subgroup weights, public-leaderboard tuning, pseudo-labeling, transductive fitting, masked-code identification or deployment promotion.
- All patient-level predictions, normalization references and checkpoints remain exclusively in ignored `artifacts/m9_1/`; committed reports are aggregate only.

## 2. Stage A — Component reconstruction

- **K03 (`ENS_K02_XGBCOX_RANK`) reconstruction:** PASS. Components `REF_K02_AFT_ECOG_CLEAN`, `M7_XGBCOX_ECOG_CLEAN`, `M7_RANK_TRANSFER_CLEAN` each normalized by their accepted training-reference ECDF then averaged equally; no second normalization of the combined score.
  - Reconstructed clean primary: `0.649927529242` (accepted `0.649927529242`), same-fold 2027: `0.656512461210`.
  - Worst frozen stress: `0.642222758886` at `S05d_longitudinal_absent`; mean frozen stress: `0.647185483631`.
  - Max clean scenario fold difference vs accepted: `0.000e+00`; max scenario fold difference: `0.000e+00` (tolerance `1.0e-12`).
- **TabICLv2 RMST730 (`TABICL_V2_PSEUDO_RMST730_COMPACT`):** verified 15/15 accepted folds reused; clean primary `0.642490582653` (expected `0.642490582653`).
- **TabICLv2 RMST1095 (`TABICL_V2_PSEUDO_RMST1095_COMPACT`):** 5 accepted 2027 folds verified/reused (repeat mean `0.644358051269`, expected `0.644358051269`); 10 missing 2028/2029 folds generated in M9 supplemental extension; M9 supplemental 15-fold primary `0.640015201978`. This is a new M9 supplemental experiment, not a modification of accepted M8A config/reports.
- Checkpoint: `tabicl-regressor-v2-20260212.ckpt` SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`; CPU-only offline isolated M8A environment; raw risk = negative predicted pseudo-RMST (higher = greater risk); pseudo targets unclipped Kaplan-Meier jackknife RMST at fixed horizons 730/1095 with frozen support policy.

## 3. Stage B — Fold-safe cross-fitted normalization verification

- Method: `training_only_cross_fitted_inner_validation_empirical_cdf_midrank`. All checks passed: `True`.
- For each outer fold and horizon independently: M5 preprocessing fit on inner-training rows only; KM jackknife RMST pseudo targets from inner-training outcomes only; TabICLv2 fit on inner-training and predicts held-out inner-validation rows; exactly one cross-fitted prediction per outer-training patient collected; ECDF midrank `F(x)=(count(ref<x)+0.5*count(ref==x))/n_ref` fitted on those outer-training predictions only and applied unchanged to full outer-training-model validation and stress predictions.
- **Horizon 730:** 15/15 folds complete; reference size exactly outer-training size `774–782` per fold (one prediction per patient, no outer-validation or confirmation patients); self-target exposure prevented on all folds; exact reference tie fraction mean `0.000428` max `0.001292`; deterministic normalized-query tie-excess fraction mean `0.2058` max `0.2732` (stepwise ECDF quantization ties, handled tie-aware); mean inner/outer training context-size ratio `0.6667`; all normalized values finite in `[0,1]`, monotonic nondecreasing, numerical stability PASS.
- **Horizon 1095:** 15/15 folds complete; reference size exactly outer-training size `774–782` per fold (one prediction per patient, no outer-validation or confirmation patients); self-target exposure prevented on all folds; exact reference tie fraction mean `0.000515` max `0.002584`; deterministic normalized-query tie-excess fraction mean `0.2001` max `0.2396` (stepwise ECDF quantization ties, handled tie-aware); mean inner/outer training context-size ratio `0.6667`; all normalized values finite in `[0,1]`, monotonic nondecreasing, numerical stability PASS.
- Context-size sensitivity note: Inner-training models use approximately two-thirds of outer-training context size (~517 vs ~776 patients); normalization reference is cross-fitted within outer-training only. Potential scale differences between inner-context reference predictions and full outer-context validation predictions are documented; no validation distribution is used for normalization.
- Stepwise ECDF normalized-query ties can slightly shift concordance relative to raw component risk; normalized panel component clean primary is `0.642519950438` for `REF_TABICL730` and `0.640040188026` for `REF_TABICL1095`, compared with raw unnormalized M8A verified clean primaries `0.642490582653` and `0.640015201978`. Both are reported transparently; raw component verification and normalized panel performance are not conflated.
- Reference quantiles, tie frequencies, per-fold coverage, inner/outer context counts and stability verification are reported in `reports/m9_reference_normalization.json`.

## 4. Stage C/D — Locked panel clean repeated CV, paired uncertainty and complementarity

### Locked panel (frozen before candidate evaluation)

| Candidate | Formula | Role |
|---|---|---|
| `REF_K03` | K03 | reference |
| `REF_TABICL730` | T730 | reference |
| `REF_TABICL1095` | T1095 | reference |
| `M9_1_TABICL730_W10` | 0.90*K03 + 0.10*T730 | candidate |
| `M9_1_TABICL730_W20` | 0.80*K03 + 0.20*T730 | candidate |
| `M9_1_TABICL730_W33` | (2/3)*K03 + (1/3)*T730 | candidate |
| `M9_1_TABICL1095_W20` | 0.80*K03 + 0.20*T1095 | candidate |
| `M9_1_TABICLDUAL_W20` | 0.80*K03 + 0.20*TDUAL where TDUAL=(T730+T1095)/2 | candidate |

### Clean repeated CV results and paired deltas vs K03

| Candidate | Clean primary | Delta vs K03 | Fold W/L/T | Bootstrap delta mean [95% CI] | P(delta>0)* | Weighted sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| `REF_K03` | 0.649928 | +0.000000 | 0/0/15 | reference | NA | 0.650063 |
| `REF_TABICL730` | 0.642520 | -0.007408 | 4/11/0 | -0.007393 [-0.018919, +0.003875] | 0.104 | 0.642607 |
| `REF_TABICL1095` | 0.640040 | -0.009887 | 3/12/0 | -0.009880 [-0.021226, +0.000542] | 0.033 | 0.640032 |
| `M9_1_TABICL730_W10` | 0.651639 | +0.001711 | 12/3/0 | +0.001696 [+0.000120, +0.003335] | 0.982 | 0.651755 |
| `M9_1_TABICL730_W20` | 0.651685 | +0.001757 | 9/6/0 | +0.001749 [-0.001177, +0.004591] | 0.885 | 0.651807 |
| `M9_1_TABICL730_W33` | 0.651664 | +0.001737 | 9/6/0 | +0.001726 [-0.002832, +0.006085] | 0.784 | 0.651779 |
| `M9_1_TABICL1095_W20` | 0.650696 | +0.000769 | 9/6/0 | +0.000759 [-0.002008, +0.003424] | 0.725 | 0.650799 |
| `M9_1_TABICLDUAL_W20` | 0.651060 | +0.001132 | 9/6/0 | +0.001119 [-0.001663, +0.003942] | 0.793 | 0.651169 |

\*Bootstrap frequency is not a posterior probability or significance guarantee; intervals including zero do not establish statistical significance. Bootstrap B=2000, seed 3201, paired patient-level resampling with common weights across all panel candidates/repeats and fixed OOF predictions (no refitting); valid replicates reported in `reports/m9_paired_comparisons.json`.

### Complementarity relative to K03

| Candidate | Mean within-fold Spearman | Pair disagreement fraction | Recovered equiv. pairs† | Lost equiv. pairs† | Net equiv. pairs† |
|---|---:|---:|---:|---:|---:|
| `REF_K03` | 1.0000 | 0.0000 | 0.00 | 0.00 | 0.00 |
| `REF_TABICL730` | 0.8680 | 0.1509 | 13045.00 | 14413.50 | -1368.50 |
| `REF_TABICL1095` | 0.8881 | 0.1381 | 11638.50 | 13479.50 | -1841.00 |
| `M9_1_TABICL730_W10` | 0.9979 | 0.0162 | 1629.50 | 1319.00 | 310.50 |
| `M9_1_TABICL730_W20` | 0.9926 | 0.0321 | 3097.50 | 2777.50 | 320.00 |
| `M9_1_TABICL730_W33` | 0.9810 | 0.0527 | 4981.50 | 4666.50 | 315.00 |
| `M9_1_TABICL1095_W20` | 0.9936 | 0.0295 | 2765.50 | 2630.50 | 135.00 |
| `M9_1_TABICLDUAL_W20` | 0.9933 | 0.0304 | 2875.50 | 2672.50 | 203.00 |

†Totals across 15 fold evaluations are descriptive (repeated folds overlap, not independent). Pair score = 1 concordant, 0.5 tied, 0 discordant; recovered/lost = max difference in pair scores, net = recovered − lost. Individual `REF_TABICL*` rows show standalone component concordance; actual ensemble contribution is read from matched fixed-weight `M9_*` rows.

## 5. Stage E — Robustness, schedule stress and clinical pseudo-domain diagnostics

### Summary: clean, worst stressed and mean stressed

| Candidate | Clean | Worst frozen (scenario) | Δ worst frozen vs K03 | Mean frozen | Δ mean frozen vs K03 | Worst schedule (scenario) | Δ worst schedule | Mean schedule | Δ mean schedule vs K03 | Mean eligible pseudo-domain | Δ pseudo-domain vs K03 |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `REF_K03` | 0.649928 | 0.642223 (S05d_longitudinal_absent) | +0.000000 | 0.647185 | +0.000000 | 0.645895 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.000000 | 0.648129 | +0.000000 | 0.648555 | +0.000000 |
| `REF_TABICL730` | 0.642520 | 0.637988 (K01_S_ECOG_DROPOUT) | -0.004235 | 0.640974 | -0.006211 | 0.640071 (SCHED_LATE_FOLLOWUP_RETAINED) | -0.005824 | 0.641306 | -0.006823 | 0.640434 | -0.008121 |
| `REF_TABICL1095` | 0.640040 | 0.636257 (K01_S_ECOG_BASELINE_ONLY) | -0.005966 | 0.638902 | -0.008284 | 0.637541 (SCHED_LATE_FOLLOWUP_RETAINED) | -0.008353 | 0.638979 | -0.009151 | 0.638504 | -0.010051 |
| `M9_1_TABICL730_W10` | 0.651639 | 0.643065 (S05d_longitudinal_absent) | +0.000842 | 0.648560 | +0.001374 | 0.647379 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.001484 | 0.649536 | +0.001406 | 0.650401 | +0.001847 |
| `M9_1_TABICL730_W20` | 0.651685 | 0.643466 (S05d_longitudinal_absent) | +0.001243 | 0.648904 | +0.001719 | 0.647956 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.002061 | 0.649836 | +0.001706 | 0.650002 | +0.001448 |
| `M9_1_TABICL730_W33` | 0.651664 | 0.643874 (S05d_longitudinal_absent) | +0.001652 | 0.649122 | +0.001937 | 0.648629 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.002734 | 0.650194 | +0.002065 | 0.649780 | +0.001225 |
| `M9_1_TABICL1095_W20` | 0.650696 | 0.642748 (S05d_longitudinal_absent) | +0.000525 | 0.647997 | +0.000811 | 0.647204 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.001309 | 0.649044 | +0.000914 | 0.648769 | +0.000215 |
| `M9_1_TABICLDUAL_W20` | 0.651060 | 0.643183 (S05d_longitudinal_absent) | +0.000960 | 0.648362 | +0.001176 | 0.647681 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.001786 | 0.649540 | +0.001410 | 0.649414 | +0.000859 |

### Frozen M3/M6 robustness scenario primary concordance

| Scenario | REF_K03 | `REF_TABICL730` | `REF_TABICL1095` | `M9_1_TABICL730_W10` | `M9_1_TABICL730_W20` | `M9_1_TABICL730_W33` | `M9_1_TABICL1095_W20` | `M9_1_TABICLDUAL_W20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S01` | 0.649928 | 0.642520 | 0.640040 | 0.651639 | 0.651685 | 0.651664 | 0.650696 | 0.651060 |
| `S02_75pct` | 0.643047 | 0.639306 | 0.637005 | 0.644889 | 0.645673 | 0.646091 | 0.644986 | 0.645152 |
| `S02_50pct` | 0.644059 | 0.640132 | 0.639508 | 0.645963 | 0.646664 | 0.647434 | 0.645576 | 0.646156 |
| `S04` | 0.649928 | 0.642520 | 0.640040 | 0.651639 | 0.651685 | 0.651664 | 0.650696 | 0.651060 |
| `S05a_ecg_absent` | 0.648782 | 0.642520 | 0.640040 | 0.650084 | 0.650705 | 0.650687 | 0.649470 | 0.649966 |
| `S05b_qol_absent` | 0.649363 | 0.642520 | 0.640040 | 0.650358 | 0.651039 | 0.651553 | 0.650323 | 0.650535 |
| `S05c_ecg_and_qol_absent` | 0.648635 | 0.642520 | 0.640040 | 0.649831 | 0.650340 | 0.650673 | 0.649162 | 0.649770 |
| `S05d_longitudinal_absent` | 0.642223 | 0.637988 | 0.636340 | 0.643065 | 0.643466 | 0.643874 | 0.642748 | 0.643183 |
| `S05e_prior_history_absent` | 0.646891 | 0.642520 | 0.640040 | 0.648942 | 0.649814 | 0.650148 | 0.648705 | 0.649071 |
| `S03_input_ablation` | 0.650311 | 0.642520 | 0.640040 | 0.651763 | 0.651564 | 0.651812 | 0.650864 | 0.651092 |
| `K01_S_ECOG_DROPOUT` | 0.645877 | 0.637988 | 0.636340 | 0.646271 | 0.646408 | 0.646256 | 0.645696 | 0.645946 |
| `K01_S_ECOG_BASELINE_ONLY` | 0.645710 | 0.639341 | 0.636257 | 0.646903 | 0.647029 | 0.647131 | 0.645960 | 0.646286 |
| `K01_S_ECOG_FOLLOWUP_ONLY` | 0.648657 | 0.640272 | 0.639990 | 0.649932 | 0.649681 | 0.649598 | 0.649073 | 0.649425 |

- K03 reference verification: scenario primary max abs diff vs accepted `3.733e-13`; repeat mean max abs diff `4.725e-13`.
- TabICL730 accepted M8A robustness scalar reproduction (raw pre-normalization risk; accepted artifacts store aggregate scalars only, no stress prediction vectors): scenario primary max abs diff `5.515e-06`; repeat mean delta max abs diff `1.654e-05`; raw stress scalar sanity tolerance `1.0e-04` (clean refit reproduction exact at `0.0`; tiny stress differences are disclosed rank-level batching effects, not scientific score changes).
- All 13 scenarios applied only to validation features; clean-fitted preprocessing, training outcomes, training-derived normalization references and ensemble weights unchanged. TabICL stress predictions came from deterministic clean-pipeline refits with verified clean reproduction; K03 components refit deterministically and verified against accepted clean checkpoints before stress.

### M8C.4 schedule stress scenario primary concordance

| Scenario | REF_K03 | `REF_TABICL730` | `REF_TABICL1095` | `M9_1_TABICL730_W10` | `M9_1_TABICL730_W20` | `M9_1_TABICL730_W33` | `M9_1_TABICL1095_W20` | `M9_1_TABICLDUAL_W20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SCHED_28D_CADENCE` | 0.648766 | 0.641484 | 0.639015 | 0.650234 | 0.650071 | 0.650753 | 0.649318 | 0.649881 |
| `SCHED_56D_CADENCE` | 0.647970 | 0.641598 | 0.639461 | 0.649516 | 0.649938 | 0.650170 | 0.649147 | 0.649645 |
| `SCHED_EARLY_FOLLOWUP_RETAINED` | 0.645895 | 0.641245 | 0.639168 | 0.647379 | 0.647956 | 0.648629 | 0.647204 | 0.647681 |
| `SCHED_LATE_FOLLOWUP_RETAINED` | 0.648159 | 0.640071 | 0.637541 | 0.649404 | 0.649667 | 0.649998 | 0.648774 | 0.649296 |
| `SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY` | 0.648111 | 0.640293 | 0.637914 | 0.649610 | 0.649683 | 0.649597 | 0.649047 | 0.649528 |
| `SCHED_MISSING_LATE_FOLLOWUP` | 0.648643 | 0.641931 | 0.639709 | 0.650251 | 0.650495 | 0.650662 | 0.649492 | 0.650211 |
| `SCHED_COMPLETE_QOL_DROPOUT` | 0.649363 | 0.642520 | 0.640040 | 0.650358 | 0.651039 | 0.651553 | 0.650323 | 0.650535 |

- Schedule stresses are deterministic selection/removal of existing observations only; no observation shifted, no measurement invented, outcomes/main covariates unchanged. Clean pipeline reproduction max abs panel prediction diff vs clean CV: 0.000000000000. They are hypothetical stresses, not hidden clinical-trial schedule reconstruction.

### Clinical pseudo-domain diagnostics

- Clinical pseudo-domains are observable registry proxies (age, baseline ECOG, metastatic stage, histologic grade, documented therapy classes, etc.) assessed using all eligible domains under the accepted M8C adequacy rule; they are not clinical-trial populations or trial performance. Full per-domain results are in `reports/m9_robustness_results.json` (under the embedded pseudo-domain diagnostics block) and `reports/m9_complementarity.json`/CV evidence.

## 6. Assessment against predeclared research routes

| Candidate | Clean Δ | Worst frozen Δ | Mean frozen Δ | Mean schedule Δ | Pseudo-domain Δ | Route A | Route B | Recommended for Architect review |
|---|---:|---:|---:|---:|---:|---|---|---|
| `REF_K03` | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | False | False | False |
| `REF_TABICL730` | -0.007408 | -0.004235 | -0.006211 | -0.006823 | -0.008121 | False | False | False |
| `REF_TABICL1095` | -0.009887 | -0.005966 | -0.008284 | -0.009151 | -0.010051 | False | False | False |
| `M9_1_TABICL730_W10` | +0.001711 | +0.000842 | +0.001374 | +0.001406 | +0.001847 | False | False | False |
| `M9_1_TABICL730_W20` | +0.001757 | +0.001243 | +0.001719 | +0.001706 | +0.001448 | False | False | False |
| `M9_1_TABICL730_W33` | +0.001737 | +0.001652 | +0.001937 | +0.002065 | +0.001225 | False | False | False |
| `M9_1_TABICL1095_W20` | +0.000769 | +0.000525 | +0.000811 | +0.000914 | +0.000215 | False | False | False |
| `M9_1_TABICLDUAL_W20` | +0.001132 | +0.000960 | +0.001176 | +0.001410 | +0.000859 | False | False | False |

- Predeclared Route A: clean delta vs K03 ≥ +0.003 and worst/mean frozen stress degradation ≤ 0.002.
- Predeclared Route B: worst frozen stress delta ≥ +0.005, mean frozen stress delta ≥ 0.0, clean delta ≥ −0.002, mean schedule stress delta ≥ −0.002, mean eligible pseudo-domain delta ≥ −0.003.
- **Decision:** `RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE` — No locked M9_* ensemble candidate meets either predeclared route; K03 remains immutable reference deployment champion and this is documented as a negative research result.
- Only locked `M9_*` candidates may be recommended; `REF_*` rows are context only. Thresholds are engineering screening criteria, not statistical guarantees. Results are exploratory development evidence because the same 974-patient development partition supported previous model-selection decisions.

## 7. Runtime, memory, tests and artifacts

- Actual local CPU campaign wall/user/sys/max-RSS and worker resource measurements are recorded in `reports/m9_runtime_resources.json` (from the executed local campaign; sequential isolated CPU TabICL worker calls; no GPU execution).
- Focused and full regression test results are reported in the milestone completion report; tests cover exact K03 reconstruction, checkpoint/config verification, RMST horizon semantics, reference completeness, absence of self-target exposure, outer-validation outcome isolation, ECDF tie/finite behavior, fixed weight arithmetic, patient/fold alignment, stress guardrails, cache reuse, confirmation protection and deterministic evidence generation.
- All patient-level predictions, per-patient normalization reference arrays and fitted/checkpoint artifacts remain in ignored `artifacts/m9_1/`; committed JSON/CSV reports contain aggregate results only.

## 8. Limitations

- Registry development concordance is not the official combined trial/registry score and cannot establish clinical-trial performance.
- M9.1 results are exploratory development evidence on a development partition already used for prior model selection; no statistical significance is claimed when intervals include zero.
- Inner cross-fitted TabICL reference predictions come from smaller (~2/3) context sizes than full outer-training predictions; scale sensitivity is documented, not validation-fitted.
- KM jackknife RMST pseudo targets rely on non-informative censoring, inherited unchanged from M8A.
- Frozen robustness and schedule stresses are registry proxy perturbations, not measured clinical-trial observation schedules.
- Repeated outer folds overlap; bootstrap resamples fixed OOF predictions and does not include refitting/selection uncertainty.

## 9. Deliverables

- `configs/m9_ensemble_research.json`
- `reports/m9_component_registry.json`
- `reports/m9_reference_normalization.json`
- `reports/m9_ensemble_cv_results.json`
- `reports/m9_paired_comparisons.json`
- `reports/m9_robustness_results.json`
- `reports/m9_schedule_robustness.json`
- `reports/m9_complementarity.json`
- `reports/m9_candidate_comparison.csv`
- `reports/M9_1_robust_ensemble_research.md`

**Stop condition:** M9.1 complete locally; await Architect review and Owner authorization. No M9.2, confirmation access, deployment notebook, K03 change or Kaggle submission performed.

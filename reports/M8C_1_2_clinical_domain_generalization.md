# M8C.1-M8C.2 — Clinically Informed Domain Generalization and Prior-Regularized Survival Modeling

Date: 2026-12-24
Status: **COMPLETE LOCALLY — awaiting Architect review and Owner authorization**
Starting checkpoint: `7d6c5b72850b549ece7d34c1d95c3e39a71c585d`
Locked configuration: `configs/m8c_clinical_domain_generalization.json` SHA-256 `20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a`
K03 (`ENS_K02_XGBCOX_RANK`) remains the immutable reference deployment champion: development repeated CV `0.649927529242`, same-fold 2027 screening `0.656512461210`, worst stressed `0.642222758886`; Owner-reported public leaderboard `0.70` is supplementary external evidence only.
No Kaggle notebook generation, GPU campaign execution, submission, confirmation-partition access or M9 advancement occurred.

## 1. Scope, governance and references

- Objective: investigate whether weak clinical knowledge improves survival-model transportability and yields a scientifically complementary component for future M9 research, without deploying or promoting a model.
- All modeling used the frozen 974-patient M3 development partition and frozen 15 outer folds/inner folds; the 172-patient confirmation partition and hidden test inputs were untouched. Registry CV and pseudo-domain diagnostics are not official combined competition or measured trial performance.
- References E1–E7 were used only for methodological knowledge and clinically justified hypotheses; no patient-level external data were imported and no hidden cohort/patient/code mapping was attempted.

| ID | Reference | URL |
|---|---|---|
| E1 | RIBANNA observational study (Int J Cancer 2026; PMC13139987) | https://pmc.ncbi.nlm.nih.gov/articles/PMC13139987/ |
| E2 | Pfisterer et al. domain generalization for survival analysis (PMLR 174:32-47, 2022) | https://proceedings.mlr.press/v174/pfisterer22a.html |
| E3 | Multimodal ML prognostic factors for PFS in MONALEESA trials (medRxiv 2026.10.09.26364892v1) | https://www.medrxiv.org/content/10.64898/2026.10.09.26364892v1 |
| E4 | Differential frequency in imaging-based outcome measurement (Pharmacoepidemiol Drug Saf 2022; PMC9290806) | https://pmc.ncbi.nlm.nih.gov/articles/PMC9290806/ |
| E5 | Howard et al. ML prediction using real-world and NATALEE data (Clin Cancer Res 2025/2026; PMC12809111) | https://pmc.ncbi.nlm.nih.gov/articles/PMC12809111/ |
| E6 | Merzhevich et al. Survival prediction using RIBECCA and RIBANNA (AIME 2025) | https://www.novartis.com/sites/novartis_de/files/Merzhevich-ML-Prediction-of-OS-PFS-in-aBC-2025.pdf |
| E7 | NCT02278120 MONALEESA-7 official clinical trial protocol record | https://clinicaltrials.gov/study/NCT02278120 |

## 2. Clinical evidence registry (`reports/m8c_clinical_evidence_registry.json`)

The registry distinguishes supported clinical associations, weak hypotheses, uncertain/conflicting factors and non-identifiable masked slots. Published hazard ratios were not directly transferred. Masked METALOC slots, RECSTATUS slots and PriorMED classes were never mapped to anatomical sites, receptors or drugs; elapsed time since initial diagnosis was never interpreted as confirmed time to relapse.

| Factor | Direction/confidence | Integration eligibility | Claim status |
|---|---|---|---|
| Baseline ECOG performance status | +1 (higher ECOG grade -> higher progression risk) for baseline/latest/worst/change/worsened; -1 for improvement indicator as weak hypothesis.; low_to_moderate | `weak_prior_and_soft_direction_eligible` | `supported_clinical_association_with_uncertainty` |
| Early ECOG deterioration (baseline to follow-up) | +1 (ECOG worsening / positive change -> higher risk).; low | `weak_prior_and_soft_direction_eligible` | `clinically_justified_hypothesis` |
| Histological grade at diagnosis | +1 (higher grade -> higher risk).; moderate | `weak_prior_and_soft_direction_eligible` | `supported_clinical_association` |
| Recorded number of metastatic sites | +1 (higher recorded site count -> higher risk) weak hypothesis; zero-centered prior for all masked slot indicators because anatomical identity is unavailable.; low | `weak_prior_only_if_feature_retained; masked_slot_features_excluded_from_priors` | `hypothesis_with_supported_anatomical_association_not_mappable` |
| Initial metastatic stage (AJCC stage at initial diagnosis/baseline) | +1 (higher initial/baseline stage -> higher risk); zero prior for stage gap interaction because direction is not established.; low_to_moderate | `weak_prior_and_soft_direction_eligible` | `supported_clinical_association_with_limited_variation` |
| Time since initial diagnosis (elapsed prior history) | 0 (zero-centered prior; direction not defensible from available sources).; uncertain | `included_in_models_zero_prior_no_direction` | `uncertain_no_prior` |
| Documented treatment history and prior-therapy record availability | 0 for treatment-class indicators and prior-history availability; no defensible single direction.; uncertain | `included_in_models_zero_prior; used_only_as_outcome_independent_pseudo_domain_strata` | `supported_cohort_contrast_not_directional_prior` |
| Patient-reported functionality and symptom burden (EORTC QLQ-C30/QLQ-BR23) | -1 for global-health/function scales (higher better -> lower risk); +1 for symptom-burden/symptoms scales (higher worse -> higher risk); limited to weak low-confidence prior.; low | `weak_prior_and_soft_direction_eligible` | `clinically_justified_weak_association` |
| Age at diagnosis / age group | 0 (zero-centered prior; conflicting directions across sources).; uncertain | `included_in_models_zero_prior; used_in_pseudo_domains_only` | `conflicting_associations_uncertain_no_prior` |
| Menopausal status | 0 (zero-centered prior; population/confounding uncertainty).; uncertain | `included_in_models_zero_prior_no_direction` | `uncertain_no_prior` |
| Anatomic metastatic site (CNS/liver/lung vs bone/skin/lymph) | 0 for every masked slot indicator; no anatomical interpretation.; not_identifiable | `included_in_models_zero_prior_no_direction; forbidden_to_map_slots` | `literature_supported_in_principle_but_not_identifiable_locally` |
| Receptor-status slots and masked treatment classes | 0 for every masked slot/class indicator.; not_identifiable | `included_in_models_zero_prior_no_direction; prohibited_to_map_codes` | `masked_identity_not_identifiable` |

## 3. Existing-feature audit (`reports/m8c_clinical_feature_audit.json`)

- **Compact clinical representation** = `clinical_baseline + ecog` (30 raw features; matches K01/K02 representation for fair prior/no-prior matching).
- **Extended clinical representation** = `clinical_baseline + clinical_enhancements + ecog + qs1 + qs2` (59 raw features; encoded counts vary slightly by fold; adds patient-reported functionality/symptom burden and documented enhancements).
- No new feature was engineered: M5 already documents all defensibly available baseline, ECOG, QoL/symptom and treatment-history fields. Redundant derivations (e.g., sum/difference features dropped by deterministic fold-local linear-dependence filtering) were not expanded.
- **Missing/not-addable factors:** anatomical visceral metastasis indicator (masked METALOC), receptor subtype (masked RECSTATUS), individual prior drug class (masked PriorMED) and confirmed TFI/time-to-relapse (no confirmed relapse date) were not fabricated or mapped.
- **Shift vulnerability:** ECOG/QS1/QS2 summaries are availability/timing-dependent; prior-history features are collection-dependent; explicit acquisition/monitoring proxies remain excluded by restricted M5 spaces and S03 robustness.
- **Directional eligibility:** grade, stage, metastatic indicator/count, ECOG severity/change, and QoL symptom/function directions received weak priors/soft directions; age, menopausal status, ethnicity, elapsed diagnosis time, treatment-class indicators, masked slots/classes and derived interactions stayed zero-centered with no direction.

## 4. Prior-centered Ridge Cox and soft directional solver

- Implemented in `src/novartis_pfs/modeling/cox_prior_numpy.py` (`numpy-scipy-efron-prior-cox-v1`), preserving accepted `cox_numpy.py` byte-unchanged for K01 provenance, preserving exact Efron tie handling.
- Objective on fold-local training-standardized coefficients `beta_norm`:
  `minimize -partial_log_likelihood(beta_norm) + 0.5*n*penalizer*sum_j(w_j*(beta_j-mu_j)^2) + 0.5*n*direction_penalty*sum_j max(0,-sign_j*beta_j)^2`.
  Effective ridge lambda `0.5*n*penalizer` matches the accepted K01 solver convention for exact zero-prior parity.
- Weak priors: moderate confidence `mu_abs=0.05, w=1.0`; low confidence `mu_abs=0.025, w=0.5`; unsupported/uncertain zero-centered prior `mu=0, w=1.0`; sign-informed only, never transferred hazard ratios.
- Soft directional constraints penalize sign violations without prescribing magnitude. Optional hard monotonicity support exists but is disabled in the active panel because no factor met a-priori population-invariance justification.

### Stage A implementation verification

- Zero-prior solver parity vs accepted `fit_ridge_cox_numpy`: parameter max abs diff `0.0`, log-likelihood diff `0.0`, prediction max abs diff `0.0` (tolerance `1e-12`); synthetic censoring/ties included.
- Synthetic objective/gradient/Hessian finite-difference, tie/censoring, directional-penalty and fold-isolation tests are implemented in `tests/test_m8c_clinical_domain.py`.
- Accepted reference reconstruction from checksum-verified M7 checkpoints matched all expected values within tolerance:

| Reference | Clean primary | Worst stress scenario | Worst stressed | Mean stressed |
|---|---:|---|---:|---:|
| REF_K01_ECOG_FIXED | 0.628566 | K01_S_ECOG_BASELINE_ONLY | 0.620933 | NA |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.642866 | K01_S_ECOG_BASELINE_ONLY | 0.638227 | NA |
| REF_K03_THREE_FAMILY_ENSEMBLE | 0.649928 | S05d_longitudinal_absent | 0.642223 | 0.647185 |

## 5. Stage B — Exploratory 2027 screening and progression decision

- Stage B summary evidence: `reports/m8c_stage_b_screening.json` (also embedded in `m8c_cv_results.json`).
- All predeclared new candidates completed 5/5 folds: `True`; transfer Stage B completed: `True`.
- K03 same-fold reference mean: `0.656512`; predeclared practical margin: `0.03`.
- Candidates meeting non-inferiority/signal rule: `M8C_COMPACT_RIDGE_NO_PRIOR`, `M8C_COMPACT_RIDGE_LITERATURE_PRIOR`, `M8C_EXTENDED_SOFT_DIRECTION_COX`, `M8C_XGBCOX_EXTENDED_STRONG`.
- **Proceed to Stage C per predeclared rule:** `True`.

| Candidate | Stage B 2027 mean | Δ vs K03 | All 5 folds complete |
|---|---:|---:|---|
| REF_K01_ECOG_FIXED | 0.631878 | -0.024635 | True |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.642550 | -0.013962 | True |
| REF_K03_THREE_FAMILY_ENSEMBLE | 0.656512 | +0.000000 | True |
| M8C_COMPACT_RIDGE_NO_PRIOR | 0.631677 | -0.024835 | True |
| M8C_COMPACT_RIDGE_LITERATURE_PRIOR | 0.630128 | -0.026385 | True |
| M8C_EXTENDED_RIDGE_NO_PRIOR | 0.620032 | -0.036481 | True |
| M8C_EXTENDED_RIDGE_LITERATURE_PRIOR | 0.617097 | -0.039416 | True |
| M8C_EXTENDED_SOFT_DIRECTION_COX | 0.621419 | -0.035094 | True |
| M8C_XGBCOX_EXTENDED_STRONG | 0.633372 | -0.023140 | True |

## 6. Stage C — Primary repeated validation (15 frozen outer folds)

Evidence: `reports/m8c_cv_results.json`, `reports/m8c_candidate_comparison.csv`. Primary metric is mean over repeat seeds of per-repeat mean outer-fold registry C-index; no pooled global OOF C-index. Paired bootstrap uses `B=2000`, seed `3201`, fixed OOF predictions, common patient resampling across models/repeats; frequencies are not posterior probabilities.

| Candidate | Representation/prior | Clean primary | Same-fold 2027 | Δ vs K03 [95% CI] | Worst stressed (scenario) | Mean stressed |
|---|---|---:|---:|---|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | mixed_three_family / not_applicable | 0.649928 | 0.656512 | reference | 0.642223 (S05d_longitudinal_absent) | 0.647185 |
| REF_K02_AFT_XGB_ECOG_FIXED | compact_clinical / none | 0.642866 | 0.642550 | -0.007061 [-0.015705, +0.000821] | 0.638227 (K01_S_ECOG_BASELINE_ONLY) | 0.641170 |
| M8C_XGBCOX_EXTENDED_STRONG | extended_clinical / none | 0.630768 | 0.633372 | -0.019160 [-0.029825, -0.007768] | 0.626887 (K01_S_ECOG_BASELINE_ONLY) | 0.631531 |
| REF_K01_ECOG_FIXED | compact_clinical / none | 0.628566 | 0.631878 | -0.021361 [-0.035358, -0.007655] | 0.620933 (K01_S_ECOG_BASELINE_ONLY) | 0.626055 |
| M8C_COMPACT_RIDGE_LITERATURE_PRIOR | compact_clinical / literature | 0.626636 | 0.630128 | -0.023292 [-0.038614, -0.008374] | 0.618756 (K01_S_ECOG_BASELINE_ONLY) | 0.624502 |
| M8C_COMPACT_RIDGE_NO_PRIOR | compact_clinical / none | 0.626312 | 0.631677 | -0.023615 [-0.037850, -0.009156] | 0.619067 (K01_S_ECOG_BASELINE_ONLY) | 0.623837 |
| M8C_EXTENDED_SOFT_DIRECTION_COX | extended_clinical / none_direction_only | 0.622252 | 0.621419 | -0.027675 [-0.042366, -0.011839] | 0.617605 (K01_S_ECOG_BASELINE_ONLY) | 0.621763 |
| M8C_EXTENDED_RIDGE_NO_PRIOR | extended_clinical / none | 0.621137 | 0.620032 | -0.028791 [-0.043690, -0.013207] | 0.616279 (K01_S_ECOG_BASELINE_ONLY) | 0.621047 |
| M8C_EXTENDED_RIDGE_LITERATURE_PRIOR | extended_clinical / literature | 0.616041 | 0.617097 | -0.033886 [-0.049847, -0.016812] | 0.609354 (K01_S_ECOG_BASELINE_ONLY) | 0.616732 |

### Matched prior / direction comparisons

| Comparison | Δ clean primary | Bootstrap 95% CI | P(Δ>0) | Valid B |
|---|---:|---|---:|---:|
| M8C_COMPACT_RIDGE_LITERATURE_PRIOR vs M8C_COMPACT_RIDGE_NO_PRIOR | +0.000323 | [-0.004180, +0.004833] | 0.5605 | 2000 |
| M8C_EXTENDED_RIDGE_LITERATURE_PRIOR vs M8C_EXTENDED_RIDGE_NO_PRIOR | -0.005095 | [-0.009427, -0.000528] | 0.0125 | 2000 |
| M8C_EXTENDED_SOFT_DIRECTION_COX vs M8C_EXTENDED_RIDGE_NO_PRIOR | +0.001116 | [-0.001606, +0.003675] | 0.7955 | 2000 |

## 7. Robustness — all 13 frozen scenarios

Evidence: `reports/m8c_robustness_results.json`. All perturbations applied only to held-out validation inputs with outcomes unchanged and no stressed preprocessing refit; S03 input-ablation invariant for the restricted clinical spaces (accepted M7 K03 component behavior preserved separately); S06 subgroup diagnostics are registry proxies only.

| Candidate | Clean primary | Worst scenario | Worst stressed | Worst delta | Mean stressed | Mean delta |
|---|---:|---|---:|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | 0.649928 | S05d_longitudinal_absent | 0.642223 | -0.007705 | 0.647185 | -0.002742 |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.642866 | K01_S_ECOG_BASELINE_ONLY | 0.638227 | -0.004639 | 0.641170 | -0.001696 |
| M8C_XGBCOX_EXTENDED_STRONG | 0.630768 | K01_S_ECOG_BASELINE_ONLY | 0.626887 | -0.003881 | 0.631531 | +0.000763 |
| REF_K01_ECOG_FIXED | 0.628566 | K01_S_ECOG_BASELINE_ONLY | 0.620933 | -0.007634 | 0.626055 | -0.002511 |
| M8C_COMPACT_RIDGE_LITERATURE_PRIOR | 0.626636 | K01_S_ECOG_BASELINE_ONLY | 0.618756 | -0.007879 | 0.624502 | -0.002134 |
| M8C_COMPACT_RIDGE_NO_PRIOR | 0.626312 | K01_S_ECOG_BASELINE_ONLY | 0.619067 | -0.007245 | 0.623837 | -0.002475 |
| M8C_EXTENDED_SOFT_DIRECTION_COX | 0.622252 | K01_S_ECOG_BASELINE_ONLY | 0.617605 | -0.004648 | 0.621763 | -0.000489 |
| M8C_EXTENDED_RIDGE_NO_PRIOR | 0.621137 | K01_S_ECOG_BASELINE_ONLY | 0.616279 | -0.004858 | 0.621047 | -0.000089 |
| M8C_EXTENDED_RIDGE_LITERATURE_PRIOR | 0.616041 | K01_S_ECOG_BASELINE_ONLY | 0.609354 | -0.006688 | 0.616732 | +0.000691 |

## 8. Clinically motivated pseudo-domains and transfer experiments

Evidence: `reports/m8c_transfer_results.json`, protocol `reports/m8c_pseudo_domain_protocol.json`. Definitions are outcome-independent registry proxies; missing/unavailable documentation is excluded from both domains and reported, not treated as confirmed absence or healthy status. Transfer fits restrict training/preprocessing to source subset of outer-training partition, evaluate only target subset of outer validation, use predeclared fixed configs (no target tuning), and compare against deterministic sample-size-matched controls drawn without outcomes from full outer-training (same n as source subset).

| Domain | n | Events | Censored | Comparable pairs | Adequacy |
|---|---:|---:|---:|---:|---|
| age_under_70 | 601 | 353 | 248 | 130575 | `eligible_for_pseudo_domain_diagnostic` |
| age_70_or_older | 373 | 162 | 211 | 36051 | `eligible_for_pseudo_domain_diagnostic` |
| baseline_ecog_0_1 | 785 | 414 | 371 | 200864 | `eligible_for_pseudo_domain_diagnostic` |
| baseline_ecog_2_4 | 70 | 34 | 36 | 1397 | `eligible_for_pseudo_domain_diagnostic` |
| initial_stage_IV | 351 | 176 | 175 | 37153 | `eligible_for_pseudo_domain_diagnostic` |
| initial_stage_below_IV | 574 | 322 | 252 | 112081 | `eligible_for_pseudo_domain_diagnostic` |
| histologic_grade_high | 240 | 143 | 97 | 21126 | `eligible_for_pseudo_domain_diagnostic` |
| histologic_grade_low | 649 | 338 | 311 | 130435 | `eligible_for_pseudo_domain_diagnostic` |
| nsai_class_yes | 743 | 384 | 359 | 175476 | `eligible_for_pseudo_domain_diagnostic` |
| nsai_class_no | 231 | 131 | 100 | 18093 | `eligible_for_pseudo_domain_diagnostic` |
| serd_class_yes | 198 | 115 | 83 | 13586 | `eligible_for_pseudo_domain_diagnostic` |
| serd_class_no | 776 | 400 | 376 | 190813 | `eligible_for_pseudo_domain_diagnostic` |
| chemotherapy_class_yes | 14 | 5 | 9 | 51 | `inadequate_descriptive_only_skipped_for_transfer` |
| chemotherapy_class_no | 960 | 510 | 450 | 298597 | `eligible_for_pseudo_domain_diagnostic` |
| prior_history_record_present | 685 | 360 | 325 | 151485 | `eligible_for_pseudo_domain_diagnostic` |
| prior_history_record_absent | 289 | 155 | 134 | 27050 | `eligible_for_pseudo_domain_diagnostic` |

Missing/exclusion support notes: `{"missing_exclusions": {"age_at_diagnosis_missing": 0, "baseline_ecog_missing": 119, "histologic_grade_missing_or_unknown": 85, "initial_stage_missing": 49, "therapy_class_missing_counts": {"THERAPY1": 0, "THERAPY2": 0, "THERAPY4": 0}}, "note": "Missing/unavailable documentation is excluded from both domains of an axis and reported; it is never interpreted as confirmed absence or defaulted to a clinical value."}`.

### Transfer summary (Stage C all 15 folds, selected models)

Full per-fold source/control records for all predeclared pairs and models are in `reports/m8c_transfer_results.json`.

| Model | Pair | Eligible folds | Source target C | Control target C | Δ source−control |
|---|---|---:|---:|---:|---:|
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | age_under_70__to__age_70_or_older | 15 | 0.616466 | 0.621697 | -0.005232 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | age_70_or_older__to__age_under_70 | 15 | 0.552318 | 0.584289 | -0.031971 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | baseline_ecog_0_1__to__baseline_ecog_2_4 | 10 | 0.671750 | 0.658390 | +0.013359 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | baseline_ecog_2_4__to__baseline_ecog_0_1 | 15 | 0.595780 | 0.573992 | +0.021788 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | initial_stage_IV__to__initial_stage_below_IV | 15 | 0.465191 | 0.622316 | -0.157126 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | initial_stage_below_IV__to__initial_stage_IV | 15 | 0.578473 | 0.584691 | -0.006218 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | histologic_grade_high__to__histologic_grade_low | 15 | 0.577296 | 0.612198 | -0.034903 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | histologic_grade_low__to__histologic_grade_high | 15 | 0.589964 | 0.590012 | -0.000048 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | nsai_class_yes__to__nsai_class_no | 15 | 0.656573 | 0.660533 | -0.003960 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | nsai_class_no__to__nsai_class_yes | 15 | 0.606042 | 0.598588 | +0.007454 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | serd_class_yes__to__serd_class_no | 14 | 0.608826 | 0.577310 | +0.031516 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | serd_class_no__to__serd_class_yes | 15 | 0.654727 | 0.652237 | +0.002489 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | chemotherapy_class_yes__to__chemotherapy_class_no | 0 | NA | NA | NA |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | chemotherapy_class_no__to__chemotherapy_class_yes | 0 | NA | NA | NA |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | prior_history_record_present__to__prior_history_record_absent | 15 | 0.594415 | 0.590092 | +0.004323 |
| M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED | prior_history_record_absent__to__prior_history_record_present | 15 | 0.569130 | 0.616474 | -0.047344 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | age_under_70__to__age_70_or_older | 15 | 0.617118 | 0.623547 | -0.006430 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | age_70_or_older__to__age_under_70 | 15 | 0.551587 | 0.584968 | -0.033381 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | baseline_ecog_0_1__to__baseline_ecog_2_4 | 10 | 0.674944 | 0.644727 | +0.030216 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | baseline_ecog_2_4__to__baseline_ecog_0_1 | 15 | 0.597403 | 0.573336 | +0.024067 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | initial_stage_IV__to__initial_stage_below_IV | 15 | 0.466206 | 0.621876 | -0.155670 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | initial_stage_below_IV__to__initial_stage_IV | 15 | 0.580023 | 0.584871 | -0.004847 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | histologic_grade_high__to__histologic_grade_low | 15 | 0.577541 | 0.612184 | -0.034643 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | histologic_grade_low__to__histologic_grade_high | 15 | 0.591129 | 0.589617 | +0.001512 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | nsai_class_yes__to__nsai_class_no | 15 | 0.656374 | 0.660420 | -0.004046 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | nsai_class_no__to__nsai_class_yes | 15 | 0.607499 | 0.600097 | +0.007402 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | serd_class_yes__to__serd_class_no | 14 | 0.610284 | 0.579173 | +0.031111 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | serd_class_no__to__serd_class_yes | 15 | 0.653936 | 0.654620 | -0.000683 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | chemotherapy_class_yes__to__chemotherapy_class_no | 0 | NA | NA | NA |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | chemotherapy_class_no__to__chemotherapy_class_yes | 0 | NA | NA | NA |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | prior_history_record_present__to__prior_history_record_absent | 15 | 0.595252 | 0.592366 | +0.002887 |
| M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED | prior_history_record_absent__to__prior_history_record_present | 15 | 0.569849 | 0.617493 | -0.047644 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | age_under_70__to__age_70_or_older | 15 | 0.608307 | 0.613067 | -0.004759 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | age_70_or_older__to__age_under_70 | 15 | 0.543397 | 0.583628 | -0.040231 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | baseline_ecog_0_1__to__baseline_ecog_2_4 | 10 | 0.674166 | 0.656885 | +0.017281 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | baseline_ecog_2_4__to__baseline_ecog_0_1 | 15 | 0.581697 | 0.545774 | +0.035923 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | initial_stage_IV__to__initial_stage_below_IV | 15 | 0.459383 | 0.601465 | -0.142082 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | initial_stage_below_IV__to__initial_stage_IV | 15 | 0.579124 | 0.581617 | -0.002494 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | histologic_grade_high__to__histologic_grade_low | 15 | 0.577414 | 0.597248 | -0.019834 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | histologic_grade_low__to__histologic_grade_high | 15 | 0.578138 | 0.583928 | -0.005790 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | nsai_class_yes__to__nsai_class_no | 15 | 0.647139 | 0.648569 | -0.001431 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | nsai_class_no__to__nsai_class_yes | 15 | 0.598341 | 0.587187 | +0.011154 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | serd_class_yes__to__serd_class_no | 14 | 0.601766 | 0.573138 | +0.028627 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | serd_class_no__to__serd_class_yes | 15 | 0.643990 | 0.638749 | +0.005241 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | chemotherapy_class_yes__to__chemotherapy_class_no | 0 | NA | NA | NA |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | chemotherapy_class_no__to__chemotherapy_class_yes | 0 | NA | NA | NA |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | prior_history_record_present__to__prior_history_record_absent | 15 | 0.596935 | 0.600315 | -0.003380 |
| M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED | prior_history_record_absent__to__prior_history_record_present | 15 | 0.563819 | 0.600210 | -0.036391 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | age_under_70__to__age_70_or_older | 15 | 0.606425 | 0.613780 | -0.007355 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | age_70_or_older__to__age_under_70 | 15 | 0.541282 | 0.581861 | -0.040578 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | baseline_ecog_0_1__to__baseline_ecog_2_4 | 10 | 0.662698 | 0.656072 | +0.006625 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | baseline_ecog_2_4__to__baseline_ecog_0_1 | 15 | 0.571226 | 0.543494 | +0.027731 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | initial_stage_IV__to__initial_stage_below_IV | 15 | 0.459570 | 0.599047 | -0.139477 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | initial_stage_below_IV__to__initial_stage_IV | 15 | 0.580454 | 0.581394 | -0.000939 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | histologic_grade_high__to__histologic_grade_low | 15 | 0.576559 | 0.594031 | -0.017472 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | histologic_grade_low__to__histologic_grade_high | 15 | 0.579254 | 0.588115 | -0.008861 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | nsai_class_yes__to__nsai_class_no | 15 | 0.644542 | 0.649142 | -0.004600 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | nsai_class_no__to__nsai_class_yes | 15 | 0.597328 | 0.586125 | +0.011203 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | serd_class_yes__to__serd_class_no | 14 | 0.600303 | 0.572147 | +0.028156 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | serd_class_no__to__serd_class_yes | 15 | 0.644542 | 0.639408 | +0.005134 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | chemotherapy_class_yes__to__chemotherapy_class_no | 0 | NA | NA | NA |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | chemotherapy_class_no__to__chemotherapy_class_yes | 0 | NA | NA | NA |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | prior_history_record_present__to__prior_history_record_absent | 15 | 0.593859 | 0.598491 | -0.004632 |
| M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED | prior_history_record_absent__to__prior_history_record_present | 15 | 0.564724 | 0.598185 | -0.033462 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | age_under_70__to__age_70_or_older | 15 | 0.610220 | 0.614289 | -0.004069 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | age_70_or_older__to__age_under_70 | 15 | 0.544603 | 0.584067 | -0.039464 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | baseline_ecog_0_1__to__baseline_ecog_2_4 | 10 | 0.669294 | 0.654118 | +0.015176 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | baseline_ecog_2_4__to__baseline_ecog_0_1 | 15 | 0.586252 | 0.550610 | +0.035642 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | initial_stage_IV__to__initial_stage_below_IV | 15 | 0.458932 | 0.604523 | -0.145591 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | initial_stage_below_IV__to__initial_stage_IV | 15 | 0.578554 | 0.580973 | -0.002419 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | histologic_grade_high__to__histologic_grade_low | 15 | 0.578076 | 0.600175 | -0.022099 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | histologic_grade_low__to__histologic_grade_high | 15 | 0.579641 | 0.586176 | -0.006535 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | nsai_class_yes__to__nsai_class_no | 15 | 0.650304 | 0.650968 | -0.000663 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | nsai_class_no__to__nsai_class_yes | 15 | 0.599807 | 0.589395 | +0.010412 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | serd_class_yes__to__serd_class_no | 14 | 0.603406 | 0.574392 | +0.029014 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | serd_class_no__to__serd_class_yes | 15 | 0.647460 | 0.642755 | +0.004705 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | chemotherapy_class_yes__to__chemotherapy_class_no | 0 | NA | NA | NA |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | chemotherapy_class_no__to__chemotherapy_class_yes | 0 | NA | NA | NA |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | prior_history_record_present__to__prior_history_record_absent | 15 | 0.596607 | 0.599739 | -0.003131 |
| M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED | prior_history_record_absent__to__prior_history_record_present | 15 | 0.565918 | 0.602327 | -0.036409 |

### Within-domain OOF diagnostics

Within-domain OOF metrics for all complete candidates and eligible domains are in `reports/m8c_transfer_results.json` (`within_domain_oof`). Inadequate domains are reported descriptively and excluded from quantitative comparison; no claim is made that these pseudo-domains equal the hidden trial population.

## 9. Complementarity with K03

Evidence: `reports/m8c_complementarity.json`. Within-fold Spearman rank correlation, rank disagreement and pairwise comparable-pair performance on pairs where candidate and K03 disagree are reported. No ensemble weights were optimized.

| Candidate | Spearman vs K03 | Rank disagreement | Disagreement pairs | Cand concordance on disagreement | K03 concordance on disagreement |
|---|---:|---:|---:|---:|---:|
| REF_K03_THREE_FAMILY_ENSEMBLE | 1.000000 | 0.000000 | 0 | NA | NA |
| REF_K02_AFT_XGB_ECOG_FIXED | 0.944766 | 0.055234 | 17701 | 0.462996 | 0.537145 |
| M8C_XGBCOX_EXTENDED_STRONG | 0.883480 | 0.116520 | 26021 | 0.432516 | 0.567542 |
| REF_K01_ECOG_FIXED | 0.841764 | 0.158236 | 31208 | 0.436779 | 0.563253 |
| M8C_COMPACT_RIDGE_LITERATURE_PRIOR | 0.816409 | 0.183591 | 33863 | 0.436701 | 0.563447 |
| M8C_COMPACT_RIDGE_NO_PRIOR | 0.841192 | 0.158808 | 31327 | 0.430747 | 0.569317 |
| M8C_EXTENDED_SOFT_DIRECTION_COX | 0.815621 | 0.184379 | 33827 | 0.424838 | 0.575280 |
| M8C_EXTENDED_RIDGE_NO_PRIOR | 0.808300 | 0.191700 | 34571 | 0.423563 | 0.576495 |
| M8C_EXTENDED_RIDGE_LITERATURE_PRIOR | 0.779522 | 0.220478 | 37588 | 0.417128 | 0.582979 |

## 10. Hypothesis outcomes, failed/neutral findings and interpretation

- Best new M8C candidate by clean primary: `M8C_XGBCOX_EXTENDED_STRONG` `0.630768` vs K03 `0.649928` (Δ `-0.019160`).
- `M8C_COMPACT_RIDGE_LITERATURE_PRIOR` vs `M8C_COMPACT_RIDGE_NO_PRIOR`: Δ `+0.000323` (95% CI [-0.004180, +0.004833], P(Δ>0)=0.5605).
- `M8C_EXTENDED_RIDGE_LITERATURE_PRIOR` vs `M8C_EXTENDED_RIDGE_NO_PRIOR`: Δ `-0.005095` (95% CI [-0.009427, -0.000528], P(Δ>0)=0.0125).
- `M8C_EXTENDED_SOFT_DIRECTION_COX` vs `M8C_EXTENDED_RIDGE_NO_PRIOR`: Δ `+0.001116` (95% CI [-0.001606, +0.003675], P(Δ>0)=0.7955).
- **Stage B decision outcome:** proceeded to full Stage C repeated validation per predeclared rule.
- Prior-centered models were weak sign-informed regularizers, not direct HR transport; any near-zero/bootstrap-crossing differences are reported as neutral/uncertain rather than clinical proof.
- **Best new candidate vs K03:** `M8C_XGBCOX_EXTENDED_STRONG` Δ `-0.019160` (95% CI [-0.029825, -0.007768], P(Δ>0)=0.0005); all new clinical candidates remained below K03.
- **Compact literature prior vs zero prior:** Δ `+0.000323` (95% CI [-0.004180, +0.004833], P(Δ>0)=0.5605) — neutral/uncertain (CI includes 0).
- **Extended literature prior vs zero prior:** Δ `-0.005095` (95% CI [-0.009427, -0.000528], P(Δ>0)=0.0125) — negative/worse.
- **Extended soft direction vs zero prior:** Δ `+0.001116` (95% CI [-0.001606, +0.003675], P(Δ>0)=0.7955) — neutral/uncertain (CI includes 0).
- **Extended representation hypothesis:** all extended-clinical linear/XGBoost candidates had lower clean primary than K01/K02/K03; adding QoL/symptom summaries did not improve registry clean or worst-stress primary in this frozen protocol.
- **Transfer `M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED`:** mean source target C `0.596367` vs size-matched control `0.609950` (mean Δ `-0.013582` across 14 evaluated ordered pairs).
- **Transfer `M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED`:** mean source target C `0.587340` vs size-matched control `0.600092` (mean Δ `-0.012752` across 14 evaluated ordered pairs).
- **Transfer `M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED`:** mean source target C `0.590648` vs size-matched control `0.602465` (mean Δ `-0.011817` across 14 evaluated ordered pairs).
- **Transfer/population-shift hypothesis:** mean source-restricted transfer performance was below deterministic sample-size-matched controls across compact and extended clinical model families; benefits were inconsistent and did not establish superior transportability over the control. Clinical priors did not consistently improve target performance.
- **Complementarity hypothesis:** all new clinical candidates showed lower standalone clean C-index and lower candidate concordance than K03 on K03-disagreement comparable pairs; no M8C candidate met the predeclared scientific interest criterion for complementary correction of K03 errors. K02 showed the lowest rank correlation among existing references (Spearman 0.945) but also lower independent concordance on disagreement pairs.
- **Conclusion:** M8C clinical evidence, prior-centered solver and transfer framework are complete and reusable, but both the prior-regularized linear clinical candidates and extended/nonlinear comparator failed to beat existing references or demonstrate consistent transfer/complementarity advantages in this registry development study. K03 remains immutable deployment champion.

## 11. Resources, integrity and limitations

- Local CPU-only process; initial fresh full campaign run observed wall `646.33` s and max RSS `412332` KiB; final cached-checkpoint report regeneration wall `18.05` s, max RSS `409300` KiB; folds computed this run `0`, reused cached `90`; measured new-candidate fit+stress runtime from checkpoints `126.07` s; measured Stage C transfer source+control fit runtime `186.21` s.
- Local regression test verification: Full local regression suite: 231 passed, 0 failed, 0 skipped in 143.72 s (GNU wall 144.12 s; max RSS 271,968 KiB; CPU-only)..
- All 19 raw CSVs, M3 frozen development/confirmation partitions, M1–M8B evidence, K01–K03 configs/notebooks and the accepted M8B config/preflight artifacts were preserved; no confirmation or hidden test access; no Kaggle notebook/GPU campaign/submission; no M9 advancement.
- Patient-level checkpoints/OOF remain under ignored `artifacts/m8c/`; committed reports contain aggregate evidence only.
- Limitations: registry development evidence only; pseudo-domains/controls are proxies not hidden-trial populations; repeated folds dependent; bootstrap frequencies not posterior probabilities; weak priors rely on observational literature and are not causal; longitudinal/QoL availability shift remains; no clinical deployment or treatment recommendation is made.

## 12. Deliverables and recommended next action

- Config: `configs/m8c_clinical_domain_generalization.json`.
- Reports: `reports/m8c_clinical_evidence_registry.json`, `reports/m8c_clinical_feature_audit.json`, `reports/m8c_pseudo_domain_protocol.json`, `reports/m8c_cv_results.json`, `reports/m8c_transfer_results.json`, `reports/m8c_robustness_results.json`, `reports/m8c_complementarity.json`, `reports/m8c_candidate_comparison.csv`, `reports/M8C_1_2_clinical_domain_generalization.md`.
- Authoritative code: `src/novartis_pfs/modeling/m8c_clinical.py`, `src/novartis_pfs/modeling/m8c_runner.py`, new `src/novartis_pfs/modeling/cox_prior_numpy.py` (preserving `cox_numpy.py` unchanged); regression tests `tests/test_m8c_clinical_domain.py`.
- **Recommended next action:** Architect review of this M8C.1-M8C.2 commit and evidence; Owner authorization before any further research or deployment consideration. K03 remains immutable deployment champion and M9 remains not advanced.

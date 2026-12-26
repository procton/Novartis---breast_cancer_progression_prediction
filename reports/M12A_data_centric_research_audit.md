# M12A — Data-Centric Survival Learning: External Data and Augmentation Feasibility Audit

Date: 2026-12-26 | Milestone: M12A | Status: **COMPLETE locally (audit only)**

- Starting checkpoint: `3d6942743ef1307c76d3bbe40fc4460e42c27878`
- Config: `configs/m12a_data_centric_research.json` SHA-256 `ed9d5a5992616251aa9d31f0cc1f860598d6ce3014a038bce1d1a030877c02f4`
- Stop condition: **`PARTIAL_EXTERNAL_DATA_ELIGIBILITY_UNRESOLVED`**
- Scope: CPU-only documentation/metadata audit; no model training, synthetic-data execution, external patient-level download, confirmation/test access, GPU execution, Kaggle notebook generation/execution or submission.

## 1. Competitive context and immutable references

Owner-reported public leaderboard (2026-12-26, supplementary only): K01 0.66, K02 0.66, K03 0.70, K04.1a 0.70; best observed 0.82; nominal gap 0.12. The public leaderboard is not a tuning oracle; no leaderboard probing or hyperparameter search is authorized.

K03 (`ENS_K02_XGBCOX_RANK`) and K04.1a remain immutable reference deployment solutions. K04.1a was trained on all 1,146 labeled registry patients, including the former 172-patient confirmation partition; no independent confirmation partition remains. Historical M9.4B confirmation aggregate evidence is not independent for K04 and must not be rescored.

## 2. Stage A — Existing data and experiment opportunity audit

### 2.1 Available modalities

| Modality/table | Train rows | Patients (of 1,146) | Coverage | Content and clinical vs acquisition assessment |
|---|---:|---:|---:|---|
| `train.csv` main table | 1146 | 1146 | 100.0% | Baseline/tumor/treatment/main-table safety/medical-history/concomitant-medication columns plus targets; 293 non-target columns audited in M2 |
| `ECG.csv` (ECG/QTc) | 2324 | 930 | 0.8115 | longitudinal ECG intervals/category and heart rate; genuine clinical measurements; QRSINTERV/PRINTERV structurally absent in trial; assessment schedule acquisition-dependent |
| `ECOG.csv` (ECOG performance status) | 4311 | 1041 | 0.9084 | longitudinal ECOG grade 0-4; genuine clinician-reported functional status; assessment timing/frequency acquisition-dependent |
| `PriorMED.csv` (prior systemic medication history) | 1180 | 622 | 0.5428 | masked class 1-5, setting, response, reason, start/end days; genuine prior-treatment history values; record presence and masking (end>99 masked) are acquisition-sensitive; masked identities never inferred |
| `PriorRAD.csv` (prior radiotherapy history) | 738 | 600 | 0.5236 | masked location, setting, start/end days; genuine prior-treatment history; multi-location/duplicate visits and record presence acquisition-sensitive |
| `PriorSUR.csv` (prior surgery history) | 909 | 725 | 0.6326 | surgery day and residual-disease code; genuine prior-treatment history; record presence acquisition-sensitive |
| `QS1.csv` (EORTC QLQ-C30 patient-reported outcomes) | 1336 | 889 | 0.7757 | global health, function, symptom burden (0-100); genuine patient-reported outcomes; collection burden and schedule acquisition-dependent |
| `QS2.csv` (EORTC QLQ-BR23 patient-reported outcomes) | 1335 | 887 | 0.7740 | breast-cancer symptoms and function (0-100); genuine patient-reported outcomes; collection schedule acquisition-dependent |
| `VS.csv` (vital signs) | 4632 | 1120 | 0.9773 | longitudinal vital signs: heart rate, diastolic/systolic blood pressure, weight, height; practice-standard vitals; mostly genuine clinical measurements, observation frequency is acquisition-sensitive |

All feature days are ≤99 inclusive; Day 0 is included in baseline, negative days are prior history; no extrapolation. The six local test rows are synthetic schema fixtures excluded from all estimates. 1,146 registry training patients: 606 events / 540 censored; 974 development: 515/459; 172 confirmation: 91/81 (consumed).

### 2.2 Deployed K03/K04.1a architecture feature inventory

| Component | Family | Raw features | Production encoded | Blocks / space | Key source tables |
|---|---|---:|---:|---|---|
| `component_a_aft_ecog` (REF_K02_AFT_ECOG_CLEAN) | xgboost_aft | 30 | 39 | clinical_baseline, ecog | ECOG.csv (7), train.csv (23) |
| `component_b_xgbcox_ecog` (M7_XGBCOX_ECOG_CLEAN) | xgboost_cox | 30 | 39 | clinical_baseline, ecog | ECOG.csv (7), train.csv (23) |
| `component_c_rank_transfer` (M7_RANK_TRANSFER_CLEAN) | pairwise_ranking | 146 | 151 | F_SHARED_TRANSFER_V2 | ECG.csv (14), ECOG.csv (7), PriorMED.csv (18), PriorRAD.csv (16), PriorSUR.csv (6), QS1.csv (15), QS2.csv (10), VS.csv (33), train.csv (27) |

Components A/B use only `clinical_baseline + ecog` (30 raw features; clinical_value_focused). Component C uses `F_SHARED_TRANSFER_V2` (146 raw features: clinical_baseline, enhancements, ECOG, vitals, QLQ-C30/BR23, ECG, and aggregated prior medication/radiotherapy/surgery summaries; 40 of 146 features are `partial_record_dependent`). **Not deployed:** safety/SAE, medical-history, concomitant-medication blocks (20 features, all explicit acquisition proxies) and 45 explicit acquisition diagnostic features.

Deployed blocks: clinical_baseline, clinical_enhancements, ecog, vitals, qs1, qs2, ecg, prior_med, prior_rad, prior_sur.

### 2.3 Feature exclusions (and reasons)

- **zero-support raw columns** (60): No nonzero training support (57 constant-zero columns including THERAPY5 and 56 CMATC slots; 3 zero-or-missing SAEHLG slots); no guessing mappings.
- **QRSINTERV / PRINTERV** (2): Structurally absent in trial; excluded from shared spaces.
- **explicit acquisition proxies** (65): Documented acquisition-frequency/availability/missingness proxies; excluded from restricted transfer spaces and K03/K04 components (except none).
- **safety/medical-history/concomitant-medication aggregate blocks** (20): Tagged explicit acquisition proxies; not in deployed components; evaluated only in M5 compact linear ablations.
- **masked clinical code identity mappings** (n/a): Prohibited: masked receptor, metastatic-site, prior-treatment and ATC/SAE codes are never mapped to named identities; code slots remain opaque categorical/binary indicators.
- **grade >=3 adverse events** (n/a): Not derivable: schema lacks explicit CTCAE grade field; SAE/CTC SOC/HLG slots are masked coded details, not grade evidence. No grade-3+ feature was constructed.
- **patient identifiers/technical proxies** (4): USUBJID, STUDYTYPE, PROGRESS, PROGRESSDAY and row/order/file metadata forbidden as predictors.
- **prior-history record absence treated as confirmed absence** (n/a): Prohibited: PriorMED/PriorRAD/PriorSUR absence may reflect documentation, not confirmed clinical absence; partial_record_dependent features flagged and stress-tested (S05e).

M5 documents 211 unique features: 106 `none`, 65 `explicit_acquisition_proxy`, 40 `partial_record_dependent`. Acquisition-sensitive explicit features are excluded from all restricted transfer spaces; regression tests enforce zero acquisition-sensitive encoded columns under `clinical_value_focused`.

### 2.4 Underutilized clinical information assessment

**Serious adverse events (SAE) and adverse events (AE)**

- Available: SAECOUNT plus 17 SAESOC slots and 38 supported SAEHLG slots; schema has no temporal AE onset day and no explicit CTCAE grade; SAE details can be pruned/blank despite positive SAECOUNT.
- Evaluated: M5 safety block: 12 aggregate count/breadth/blank-detail indicators under compact Ridge Cox block ablation (B_SAFETY 0.618299 vs B01 0.615587; C_SAFETY_HISTORY_V1 0.615132); explicit acquisition-sensitive tag; never in nonlinear/sequence models or deployed ensemble.
- Clinical vs acquisition: Mixed: SAE occurrence could be clinically meaningful toxicity burden, but recorded detail breadth/count and missing coded slots strongly reflect documentation/pruning/monitoring frequency. Without onset day/grade, temporal relation to landmark and severity are unavailable.
- Opportunity/limitation: Only potentially genuine signal is coarse toxicity occurrence/burden; cannot resolve grade >=3, organ class identities, or timing; better representation likely limited without new schema information; must be treated as acquisition-risk unless external datasets provide dated CTCAE-graded AEs.
- Status: `LOW_PRIORITY_WITHIN_COMPETITION_DATA / external cohorts with graded dated AEs may inform auxiliary tasks; do not re-enter acquisition proxies silently.`

**Grade >=3 adverse events**

- Available: No explicit CTCAE grade field in competition schema; CTCHLG/slots and SAEHLG codes are masked high-level group details, not documented grade; CTCCOUNT/SAECOUNT have no grade stratification.
- Evaluated: Not evaluated; M5 correctly refused to infer grade >=3 or map masked HLG codes.
- Clinical vs acquisition: Cannot distinguish genuine severity from acquisition/coding; attempting derivation would fabricate semantics.
- Opportunity/limitation: Not recoverable from current schema without violating no-identity-inference governance. Potential external cohorts with CTCAE grades (if approved) could support auxiliary toxicity tasks, not direct feature transfer.
- Status: `NOT_RECOVERABLE_FROM_COMPETITION_SCHEMA; document as data limitation.`

**Medical history (MH)**

- Available: MHCOUNT, 24 MHSOC slots, 72 MHHLG slots; counts/breadth with blank/pruned details; no dates/onset.
- Evaluated: M5 medical-history block 6 aggregate features; B_MEDICAL_HISTORY 0.612146 (below baseline reference 0.615587), weak/negative under compact linear model; explicit acquisition-sensitive; not deployed.
- Clinical vs acquisition: Mostly acquisition/coding breadth proxy in current representation; comorbidity burden could be clinical but cannot distinguish true comorbidity from documentation intensity or map masked SOC/HLG identities.
- Opportunity/limitation: Nonlinear/ordinal structured representations of masked code occurrence patterns could be tested as sensitivity analyses, but risk of learning acquisition/site/registry coding differences is high; should be treated as exploratory with stress controls, not promoted by registry gain alone.
- Status: `LOW_PRIORITY_EXPLORATORY_ONLY_ACQUISITION_CONFOUNDED`

**Concomitant medication (CM)**

- Available: CMCOUNT and 70 CMATC slots (some zero-support, one schema-absent); binary ATC-slot indicators partially masked; no dose/duration/start-day.
- Evaluated: M5 concomitant-medication block with only 2 compact features (CMCOUNT and supported nonzero ATC slot count); B_CONCOMITANT_MED 0.619280, explicit acquisition-sensitive; not deployed.
- Clinical vs acquisition: Supportive-care/comedication burden could carry clinical meaning (e.g., toxicity management), but coarse count and code-slot presence largely reflects documentation/pharmacy recording and masked-class breadth; no timing/dose.
- Opportunity/limitation: Only coarse summary tested; masked ATC-slot pattern could be modeled as regularized multi-label representation, but identities cannot be inferred and acquisition confounding is severe; low translational priority unless combined with temporal/grade context.
- Status: `LOW_PRIORITY_ACQUISITION_CONFOUNDED`

**Prior treatment sequences**

- Available: PriorMED rows with masked class 1-5, setting (adjuvant/neoadjuvant/other), response (CR/PR/stable/progression), reason (progression-induced/other), start/end days; PriorRAD locations/settings/dates; PriorSUR day/residual code. Multiple rows per patient; duplicate keys/conflicts exist; end/response/reason masked if end>99.
- Evaluated: M5 prior-history aggregate features (PriorMED 18, PriorRAD 16, PriorSUR 6) used in compact linear block ablations and in component C; M6 A_ECOG_PRIORMED; M7 prior-medication strong Cox and transfer rank/AFT; prior history absent stress S05e (K03 -0.00304; M7 transfer much larger degradation). No ordered-line sequence model, no transition/response-to-next-therapy feature, no duration-weighted cumulative exposure, no interaction with current-line partner or masked class pattern ordering.
- Clinical vs acquisition: Prior treatment class/setting/response/reason/duration is genuine clinical history, but record presence, masking of ongoing/post-landmark fields, conflicting duplicate records and documentation completeness are acquisition-sensitive. Partial_record_dependent tag (40 features) is appropriate.
- Opportunity/limitation: High-value data-centric direction inside competition data: represent each patient's prior treatment history as an ordered sequence (using only days <=99 and no fabricated masked values), with missingness-aware encoder/regularized multi-task summary (class sequence, response/reason trajectory, treatment-free interval, sequence length, class duration/exposure) and stress tests for record absence/masking. Must remain acquisition-restricted, stress-tested, and evaluated under frozen folds; no masked identity inference.
- Status: `HIGH_PRIORITY_UNDERUTILIZED_GENUINE_CLINICAL_WITH_ACQUISITION_CAUTION`

**Longitudinal clinical measurements**

- Available: VS (4,632 rows/1,120 patients), ECOG (4,311/1,041), ECG (2,324/930), QS1 (1,336/889), QS2 (1,335/887), all feature days <=99; baseline <=0, latest <=99, change/slope/min/max summaries currently used; irregular visit timing, missing visits, schedule differences across study type are major sources of shift.
- Evaluated: M4 B02, M5 block ablations and missingness policies, M6/M7 AFT/Cox/ranking variants, M8C.4 fixed-window harmonization (48 features; ECOG/weight/HR/QoL windows), M8C.3 timing perturbations, M9.1/M9.2/M9.3 foundation/tree components using compact encoded features. Negative or mixed results for window harmonization and timing weighting; performance drops under longitudinal absence/thinning (K03 S05d -0.00770, S02 75% -0.00688, S02 50% -0.00587, ECOG dropout -0.00405).
- Clinical vs acquisition: Measurement values (ECOG, weight, BP, ECG intervals, QoL) are genuine clinical/PRO data; their availability, visit frequency and sampling schedule are acquisition/schedule-dependent. M5 distinguishes clinical value summaries from acquisition indicators; M8C4 temporal windows reduce schedule dependence conceptually but lost signal in practice due sparse windows and missingness.
- Opportunity/limitation: Not-yet-evaluated representations: irregular-time trajectory summaries (e.g., area-under-curve/slope with time-weighting, measurement variability, threshold crossings, joint ECOG-weight-QoL trajectories), clinically meaningful interaction/deterioration composite features, and survival-aware imputation/representation learning within folds. Must avoid acquisition-frequency/count proxies and evaluate under all schedule/robustness stresses; modest sample size (974) limits high-capacity sequence models.
- Status: `HIGH_SCIENTIFIC_VALUE_BUT_PRIOR_ATTEMPTS_WEAK; focus on clinically constrained, low-dimensional representations plus stress robustness`

**Clinical combinations/interactions not yet evaluated**

- Available: Rich baseline tumor burden/stage/receptor/grade/therapy classes plus ECOG/longitudinal trajectories and prior treatment history; limited labeled n=974 development; many variables masked/categorical.
- Evaluated: Single block ablations, a few compact combinations, regularized linear/GBM models, clinical prior regularization, fixed-window harmonization, pairwise ranking; minimal explicit interaction engineering (only age_group_x_metastatic in M5 enhancements; tree models learn interactions implicitly but on compact features in A/B; component C linear has no nonlinear interactions).
- Clinical vs acquisition: Clinical interactions (e.g., ECOG trajectory × prior-line burden × metastatic-site pattern × age/menopausal status) could be genuine but high-dimensional and overfit-prone; masked site/receptor slots prohibit named clinical interpretation; acquisition proxies must not enter.
- Opportunity/limitation: Low-dimensional predeclared clinical interaction hypotheses (e.g., baseline ECOG × weight change; prior-treatment line/response context × current-line early ECOG/weight/QoL change; visceral/bone metastatic burden only as masked slots/count without identity mapping) with strict regularization and stress tests; or tree/representation models over acquisition-restricted features only; avoid combinatorial search to prevent overfitting.
- Status: `MODERATE_PRIORITY_HYPOTHESIS_DRIVEN_SMALL_PANEL`

### 2.5 Feature families evaluated only in restricted model families

- **safety/medical-history/concomitant-medication blocks** — tested: M5 compact Ridge Cox block ablations only; not in nonlinear/tree/sequence or deployed models; limitation: Acquisition-confounded, schema lacks grade/time; restricted evaluation means genuine nonlinear signal cannot be ruled out but translational value is low and acquisition risk high.
- **prior treatment history sequences** — tested: Aggregate summary features tested in M5 Ridge Cox, M6 compact Cox, M7 Cox/AFT/ranking, component C linear pairwise ranking; no ordered sequence model; limitation: Only summary counts/classes/durations; ordering/transitions/exposure timing interactions untested.
- **longitudinal vitals/QoL/ECG trajectories** — tested: M5 Ridge Cox blocks, M6/M7 AFT/Cox/ranking variants, M8C4 fixed-window harmonization with AFT/XGBoost Cox, M8C3 timing-weighted ranking; no irregular-time representation learning or joint trajectory model; limitation: Only summary/change/slope/window statistics; important trajectory shapes and joint modality interactions remain under-tested; sample size limited.
- **categorical/masked code slot patterns (receptor/metastatic sites/therapy classes)** — tested: Dummy/indicator features in linear/tree models; component A/B trees and component C regularized linear; no explicit pattern-level clinical representation or interactions beyond age×metastatic; limitation: Masked identities cannot be inferred; slot co-occurrence patterns may be explored only as opaque categorical patterns with caution and no identity claims.
- **clinically constrained feature perturbation/interpolation/copula/representation augmentation** — tested: Not evaluated anywhere in accepted evidence; M7 tested only observation removal/thinning/dropout; limitation: M12B opportunity requiring separate authorization; do not confuse prior thinning with synthetic augmentation.
- **external clinical cohorts** — tested: None (no external data acquired or used in M1-M11/M12A); limitation: External transfer/pretraining untested; licensing/independence/endpoint harmonization unresolved.

### 2.6 Hypothesis / evidence register (rejected, weak, supported and incomplete)

| Hypothesis | Status | Key evidence | Implication |
|---|---|---|---|
| H01_baseline_clinical_signal: Static baseline clinical/tumor/treatment features carry the dominant progression-risk signal. | strongly_supported_in_registry_development | m10_grouped_permutation_mean_drop=0.11499056248526449; positive_folds=15/15; m5_B01_primary=0.61558673943; m4_B01_baseline=0.615587 | K03 components A/B rely on clinical_baseline+ECOG; component C adds longitudinal/prior blocks but baseline group dominates permutation sensitivity. |
| H02_ecog_adds_signal: ECOG performance-status summaries improve registry C-index over baseline clinical features alone. | supported_in_registry_development | m5_B_ECOG_primary=0.626551790741; m5_B01_primary=0.61558673943; k01_fixed_primary=0.628566167345; k02_fixed_primary=0.642866029254; m10_ecog_permutation_mean_drop=0.013750450500166244; positive_folds_ecog=14/15 | ECOG is present in all three K03 components and is the strongest non-baseline modality; external cohorts lacking ECOG have material feature-domain gap. |
| H03_longitudinal_values_add_incremental_signal: Routine longitudinal values (vitals, ECG, QoL) add reliable incremental signal beyond baseline+ECOG. | mixed_weak_high_stress_sensitivity | m5_B_VITALS=0.613907925644; m5_B_QS1=0.617129625048; m5_B_QS2=0.618694874977; m5_B_ECG=0.616773663865; m4_B02_vs_B01_primary=0.622172443966; m10_permutation_groups=vitals=0.0016855365328694923; quality_of_life=0.0014430802656249261; ecg=0.001939830081843845 | Longitudinal features contribute to component C and registry stress effects, but individual modality gains are small and observation-process/schedule sensitive; M8C.4 harmonized windows did not outperform legacy representations overall. |
| H04_prior_medication_radiotherapy_history_adds_signal: Prior medication/radiotherapy/surgery history adds robust incremental signal. | weak_nominal_signal_but_material_absence_stress | m5_B_PRIORMED=0.624399770382; m5_B_PRIORRAD=0.622294124233; m5_B_PRIORSUR=0.617302006139; m6_A_ECOG_PRIORMED=0.631483490463; m7_M7_COX_PRIORMED_STRONG=0.633627559413; m10_prior_medication_permutation_drop=0.0027298549258180584 | Prior-history summaries are in component C (40 partial-record-dependent features); individual procedure groups show small positive sensitivity except prior surgery, but record absence and masking materially affect performance. Only aggregate summaries were tested; ordered treatment sequences remain unexplored. |
| H05_safety_medical_history_concomitant_med_signal: Safety/SAE, medical-history and concomitant-medication coded summaries add transferable clinical signal. | not_supported_so_far_under_restricted_linear_evaluation_but_confounded | m5_B_SAFETY=0.61829875608; m5_B_MEDICAL_HISTORY=0.612146063683; m5_B_CONCOMITANT_MED=0.619279648068; m5_C_SAFETY_HISTORY_V1=0.61513224254; m5_B01_reference=0.61558673943; acquisition_proxy_tag=All safety/medical-history/concomitant-medication block features are tagged explicit_acquisition_proxy in M5 manifest and excluded from restricted transfer spaces. | Evaluated only with compact Ridge Cox block ablations in M5; counts/detail-slot breadth may reflect documentation/monitoring intensity rather than biology. Not in deployed K03/K04 components. Grade >=3 AE cannot be derived because the schema lacks explicit grade fields; SAE/CTC code slots are masked details and SAE totals can be positive with pruned/blank details. |
| H06_missingness_and_acquisition_proxies: Record availability/missingness indicators capture transferable signal. | nominal_signal_but_acquisition_confounded_excluded_from_deployment | m5_B02_m4_compatible=0.622172443966; m5_A_B02_clinical_value=0.616963391451; m5_A_B02_acquisition_aware=0.622106922032; m5_C_SHARED_TRANSFER_V2=0.627021732188; m5_C_ACQUISITION_EXTENDED_V1=0.62650718453; m5_C_ACQUISITION_EXTENDED_worst_stress_delta=-0.023572063813992388 | Generic missingness indicators inflate registry CV (~+0.005 between M4-style and value-focused B02) but are acquisition proxies and excluded from transfer spaces/deployed components A/B and restricted component C. |
| H07_foundation_model_transfer: Pretrained tabular/foundation models add transferable survival signal beyond K03. | negative_in_available_CPU_evidence | m8a_best_TABICL_V2_PSEUDO_RMST730_COMPACT=0.642490582653; m8a_best_delta_vs_k03=-0.007436946589; m8a_other_compact=SURVIVALPFN_V01_COMPACT=0.607937; SURVPFN_NR_PCA8_COMPACT=0.600203; COMP_DISCRETE_TIME_NN_COMPACT=0.618738; m9_best_component_normalized_TABICL730=0.642519950438; m9_best_ensemble_W10=0.651638516494; m9_1_route_assessment=No candidate met predeclared Route A/B; best clean delta +0.001711 (CI includes zero), modest robustness deltas; negative decision. | No foundation-model or ensemble candidate demonstrated credible improvement; M8B GPU foundation-model research notebooks remain unexecuted locally (no GPU claims); TabPFN-class blocked models were not used. |
| H08_clinical_prior_regularization_and_domain_transfer: Weak clinical priors and pseudo-domain transfer improve generalization. | neutral_to_negative | m8c_best_new=role=nonlinear_comparator; family=xgboost_cox; feature_representation=extended_clinical; clean_primary=0.630767821179; m8c_compact_prior_delta=0.000323; m8c_extended_prior_delta=-0.005095; m8c_soft_directional_delta=0.001116; m8c_transfer_vs_size_matched=compact_prior=-0.013582; extended_prior=-0.012752; soft_directional=-0.011817; m8c_complementarity=New candidates had low concordance on K03 disagreement pairs and did not beat K03 standalone; no M9 component established. | Weak directional priors did not improve K03; source-restricted transfer underperformed size-matched controls. |
| H09_uncertainty_aware_pair_weighting: Weighting comparable pairs by observed/time-gap heuristics improves ranking and timing robustness. | negligible_or_negative | m8c3_best_new=role=candidate; family=uncertainty_aware_linear_ranking; pair_weighting=uniform; clean_primary=0.6301774244; m8c3_matched_weighted_vs_uniform_clean_deltas=-0.000590 to +0.000161 (all CIs include zero per evidence); m8c3_matched_weighted_vs_uniform_timing_stress_mean_deltas=-0.000562 to +0.000146; m8c3_pair_weight_diagnostics=mean ESS fraction ~0.990-1.000; event-censored pair share ~57%; no material timing robustness gain. | Hypothetical timing-gap weighting added complexity without consistent gain. |
| H10_temporal_window_harmonization: Fixed-window temporal harmonization (W28/W56/W84) improves robustness over legacy baseline/latest/change/slope summaries. | mixed_negative_overall | m8c4_best_new_overall_M8C4_B_LEGACY_ECOG_AFT=0.642866029254; m8c4_best_harmonized_M8C4_C_HARMONIZED_ECOG_XGBCOX=0.637848233291; m8c4_matched_clean_deltas=ECOG_AFT=-0.005741; ECOG_XGBCOX=-0.00329; weight_AFT=-0.001145; weight_XGBCOX=-0.004056; m8c4_QoL_CI_note=QoL matched CIs included zero; combined representation mean schedule improvement +0.004936 below +0.005 and worst schedule delta -0.003206 under complete QoL dropout. | Windows did not consistently beat legacy features; QoL coverage is sparse (baseline 446, W28 68, W56 13, W84 499 among 974 development patients) and schedule sensitivity remains. |
| H11_observation_dropout_thinning_augmentation: Training-time observation removal/thinning/dropout augmentation improves robustness. | weak_or_negative | M7_AFT_ECOG_MOD=family=xgboost_aft; model_kind=xgboost_aft; augmentation_plan=moderate; training_mode=weighted_stack; M7_AFT_ECOG_STRONG=family=xgboost_aft; model_kind=xgboost_aft; augmentation_plan=strong; training_mode=weighted_stack; M7_AFT_TRANSFER_MOD=family=xgboost_aft; model_kind=xgboost_aft; augmentation_plan=moderate; training_mode=weighted_stack; M7_XGBCOX_ECOG_STRONG=family=xgboost_cox; model_kind=xgboost_cox; augmentation_plan=strong; training_mode=replica_average | No meaningful clean improvement and mixed stress effects; M12B should test genuinely new augmentation mechanisms rather than repeat thinning/dropout. |
| H12_variance_reduction_bagging_subsampling: Seed-averaging/bagging or subsample bagging reduces variance and improves C-index. | negative | m9_2_best_new=0.65037243403; m9_2_delta_vs_m9_1_w10=-0.001266082464; m9_2_seed16_clean=0.649282409904; m9_2_full16_clean=0.649446029131; m9_2_route_decision=No candidate met Route A/B; branch closed. | More bagging/subsampling seeds did not improve; avoid endless seed search. |

### 2.7 Unexplored interactions/representations and priorities

- Ordered prior treatment sequence encoder from masked classes/settings/responses/reasons/durations/intervals (no identity mapping).
- Predeclared low-dimensional clinical interactions among ECOG trajectory, weight/BMI change, QoL change, prior-treatment burden, baseline stage/site count and age/menopausal status; strict regularization and robustness evaluation.
- Irregular-time longitudinal representation (time-weighted area/variability/threshold crossing/joint modality change) without visit-count or observation-presence features.
- Self-supervised masked-feature reconstruction / low-rank representation learning on training folds only (method D in M12B proposal).
- Survival-aware synthetic augmentation: clinically constrained perturbation, local interpolation within same event status, conditional empirical/copula generators with explicit censoring (methods A-C in M12B proposal).
- External shared-feature pretraining/auxiliary-task learning only if an independent licensed cohort is approved (M12C provisional).
- Deep generative tabular methods (CTGAN/TVAE/diffusion) not evaluated; currently infeasible/unjustified under verified CPU runtime and dependency policy.

Highest-priority data-centric opportunities:
- Bounded survival-aware synthetic/constrained augmentation (M12B methods A-C) with rigorous fold-local generator fit and clinical constraints; distinct from failed M7 observation removal.
- Clinically structured representations of underused within-cohort information: ordered prior-treatment sequences and low-dimensional joint longitudinal trajectories/interactions, with acquisition-restricted controls.
- Self-supervised masked-feature representation learning (CPU/SciPy/NumPy) as auxiliary fold-local representation.
- Conditional on license/access resolution: shared-feature external pretraining/auxiliary tasks using E01/E02, and external validation; currently blocked.

Not to do / low priority:
- Further seed/bagging/ranking-weight/temporal-window/prior-regularization sweeps of same data (previously negative/negligible).
- Unconstrained deep generative synthetic models in current CPU/dependency sandbox.
- Safety/medical-history/CM coarse count proxies and missingness indicators as direct predictors.
- Any external controlled/overlap-prone trial IPD or public redistribution of external clinical data.

### 2.8 Permutation/importance context (M10 accepted aggregate evidence)

| Feature group | Mean clean−permuted C-index drop | Positive folds |
|---|---:|---:|
| clinical_baseline (Clinical baseline) | 0.114991 | 15/15 |
| ecg (ECG) | 0.001940 | 11/15 |
| ecog (ECOG) | 0.013750 | 14/15 |
| prior_medication (Prior medication) | 0.002730 | 11/15 |
| prior_radiotherapy (Prior radiotherapy) | 0.001393 | 11/15 |
| prior_surgery (Prior surgery) | -0.000424 | 7/15 |
| quality_of_life (Quality of life) | 0.001443 | 10/15 |
| vitals (Vital signs) | 0.001686 | 10/15 |

Permutation drops are predictive sensitivity, not causal or significance tests. Prior-history and longitudinal groups have small marginal permutation sensitivity relative to clinical baseline and ECOG, while longitudinal absence/thinning stresses cause material degradation; careful data-centric representations must address stability and acquisition/schedule confounding.

## 3. Stage B/C — External clinical data discovery, compliance and licensing

Search date: 2026-12-26. Method: Public web search, primary publications, data portals/APIs, data guides and license documents only; no patient-level downloads; no agreements accepted; no accounts created.

| Rank | Dataset | Classification | Verified size | Estimated/usable size | License/access blocker | Recommended use |
|---:|---|---|---:|---|---|---|
| 1 | MSK-CHORD (MSK, Nature 2024; cBioPortal study msk_chord_2024) | `REQUIRES_LICENSE_CLARIFICATION` | 5368 breast cancer patients in MSK-CHORD (verified_public_metadata_and_publication) | 2881 metastatic breast cancer patients (reported_in_public_manuscript_preprint_not_independently_reproduced_in_M12A); 1690 HR+/HER2- metastatic breast cancer patients treated with first-line CDK4/6 inhibitor (publication_abstract_only) | CC BY-NC-ND 4.0 non-commercial/no-derivatives ambiguity; exact release mismatch (pin commit/release); death-to-progression recoding in reference code must be removed | external_validation_only_conditional_on_license_approval; shared_feature_pretraining_conditional_on_license_approval; auxiliary_task_learning_conditional_on_license_approval; direct_survival_supervised_transfer_only_if_endpoint_and_license_approved |
| 2 | AACR Project GENIE BPC Breast Cancer (BrCa) v1.0-public | `RESTRICTED_ACCESS` | 1130 early-onset breast cancer patients in BPC BRCA v1.0-public (verified_public_dataset_page) | 818 metastatic breast cancer patients (public_abstract_only); unverified Day-99 landmark-eligible documented-progression cohort with shared features (unverified_requires_access) | controlled Synapse access and Terms of Use; no-redistribution and PRISSMM research-only license; competition prize/commercial use unresolved | external_validation_only_conditional_on_access_approval; shared_feature_pretraining_conditional_on_access_approval; unsuitable_for_direct_survival_transfer_without_feature_and_endpoint_harmonization |
| 3 | Open CDK4/6 inhibitor + endocrine therapy advanced breast cancer ctDNA/clinical dataset (Martinez-Saez et al. 2021; Figshare 13365521) | `ELIGIBLE_PENDING_ARCHITECT_APPROVAL` | 45 evaluable patients in the open public study record (verified_publication_and_figshare_metadata) | unverified Day-99 landmark-eligible documented-progression patients (unverified_estimated) | n=45 too small for meaningful independent validation or training; open spreadsheet content/columns unverified without downloading; publication PFS includes death; competition endpoint is documented progression only | external_validation_only_if_endpoint_harmonization_verified; unsuitable_for_survival_training_due_to_small_n |
| 4 | Project Data Sphere (PDS) breast cancer patient-level trial data platform | `RESTRICTED_ACCESS` | unverified qualifying modern CDK4/6 advanced breast cancer patients (not_identified_in_public_search) | unverified advanced breast cancer CDK4/6 cohort (unverified_estimated) | registration + platform agreement required; no modern CDK4/6 trial located; competition/prize/commercial use and Kaggle attachment unresolved | unsuitable_for_use_in_current_scope; consider_only_if_a_qualifying_trial_and_written_competition_use_permission_are_identified |
| 5 | Controlled sponsor/consortium CDK4/6 trial IPD platforms (e.g., Vivli, sponsor data-sharing portals) | `RESTRICTED_ACCESS` | unverified verified independent accessible patients (not_verified) | unverified unknown (unverified) | not freely publicly downloadable; application/data-use agreement; prize/commercial use unresolved | unsuitable_for_use_due_to_restricted_access_and_overlap_risk |
| 6 | METABRIC breast cancer cohort (cBioPortal brca_metabric) | `CLINICALLY_INCOMPATIBLE` | 2509 primary breast cancer patients (verified_public_metadata) | 0 competition-compatible Day-99 CDK4/6 landmark patients (inferred_from_cohort_design) | wrong disease setting (primary vs advanced/metastatic); no CDK4/6 treatment start or Day-99 landmark; endpoints OS/relapse not documented progression on therapy | unsuitable_for_use |
| 7 | TCGA Breast Invasive Carcinoma (PanCancer Atlas; cBioPortal brca_tcga_pan_can_atlas_2018) | `CLINICALLY_INCOMPATIBLE` | unverified breast cancer patients (public study) (public_metadata_general) | 0 competition-compatible Day-99 CDK4/6 landmark patients (inferred_from_cohort_design) | wrong disease setting and treatment era; no CDK4/6 treatment start or Day-99 landmark; endpoint mismatch | unsuitable_for_use |
| 8 | OPAL German real-world breast cancer registry (published palbociclib/ribociclib analyses) | `RESTRICTED_ACCESS` | 623 first-line HR+/HER2- metastatic breast cancer patients reported in publication (verified_publication_aggregate) | unverified publicly accessible patient-level Day-99 landmark cohort (not_available) | no public patient-level dataset located; no license/public availability; requires registry approval | not_usable_without_public_data_release_and_license; consider_for_future_prospective_collaboration_only |
| 9 | Zenodo record 18517072 'Breast Cancer Data' (unverified small dataset) | `REJECTED` | unverified verified usable patients (not_verified) | unverified unknown (not_verified) | no verified metadata/publication/cohort; license unverified; size too small to plausibly contain rich patient-level survival data | unsuitable_for_use |

Classification counts: CLINICALLY_INCOMPATIBLE: 2, ELIGIBLE_PENDING_ARCHITECT_APPROVAL: 1, REJECTED: 1, REQUIRES_LICENSE_CLARIFICATION: 1, RESTRICTED_ACCESS: 4

**Licensing and competition-compliance blockers:**
- E01 MSK-CHORD: CC BY-NC-ND 4.0 — non-commercial + no-derivatives conflict with prize-bearing competition, sponsor business use and derived data sharing; exact release (commit `c3b2da6168ae72c3b9ced75912d9c5d105c3f70a`, 2024-11-19 per mbc-pfs) differs from current cBioPortal release; no acquisition or license acceptance authorized.
- E02 GENIE BPC BRCA v1.0-public: Synapse controlled access, Terms of Use no-identification/no-redistribution, PRISSMM research-only notice; complete data restricted; possible overlap with E01 MSK patients; no access accepted.
- E04 Project Data Sphere / E05 controlled trial IPD platforms: registration/custom platform agreements, no redistribution; competition/prize use unresolved; no modern CDK4/6 advanced breast cancer dataset identified; overlap risk with hidden interventional trial for controlled/sponsor trial IPD.
- E03 Figshare 13365521: open spreadsheet is CC0 (verified via Figshare API), article CC BY 4.0; n=45 evaluable, PFS includes death, open file unverified without downloading; separate clinicopathological dataset restricted.
- E06 METABRIC/E07 TCGA: public but clinically incompatible; E08 OPAL no public patient-level data; E09 Zenodo unverified rejected.

Search queries and outcomes are recorded in `reports/m12a_external_dataset_registry.json` (`search_queries_log`, `unsuccessful_searches`).

## 4. Stage D — Clinical and survival harmonization feasibility

| Dataset | Classification | Treatment start identifiable | Day-99 landmark | Documented progression vs death/censoring | Shared feature compatibility | Recommended use |
|---|---|---|---|---|---|---|
| E01_MSK_CHORD_2024 | `REQUIRES_LICENSE_CLARIFICATION` | identifiable from treatment timeline START_DATE per regimen/line; mbc-pfs reconstructs metastatic lines | conditional_yes_requires_release_specific_derivation | yes_raw_timeline_PROGRESSION_Y/N; reference_code_recodes_death_to_event_must_remove; partial_documented_Y/N_and_censored_N_exist_with_assessment_missingness | moderate_low_for_exact_competition_model; sufficient_for_shared_feature_pretraining_or_auxiliary | external validation or shared-feature pretraining/auxiliary task only after license and endpoint approval |
| E02_GENIE_BPC_BRCA_V1 | `RESTRICTED_ACCESS` | regimen start/stop intervals relative to diagnosis; treatment line identifiable subject to curation | conditional_yes_requires_access_and_curation | PFS-I/PFS-M assessments include progressing/stable/responding; must separate death; partial_requires_PRISSMM_endpoint_audit | low_moderate_no_ECOG/vitals/ECG/QoL/labs_longitudinal_documented | external validation or shared-feature pretraining after written access/license approval; not direct transfer with restricted features |
| E03_FIGSHARE_CDK46_CTDNA | `ELIGIBLE_PENDING_ARCHITECT_APPROVAL` | CDK4/6i+ET treatment initiation identifiable by study design; per-patient dates unverified | unverified_likely_small_subset_of_45 | publication_PFS_progression_or_death_combined; per-patient open-file columns unverified; unverified_open_file; PFS_definition_combines_death | baseline_shared_only; ctDNA_external_only | external validation feasibility only if open-file endpoint/content verified; not for training |
| E04_PROJECT_DATA_SPHERE | `RESTRICTED_ACCESS` | trial-specific; no qualifying modern CDK4/6 dataset located | not_evaluated_no_qualifying_dataset | trial_specific; trial_specific | unknown | unsuitable_in_current_scope |
| E05_CONTROLLED_TRIAL_IPD_PLATFORMS | `RESTRICTED_ACCESS` | trial_specific | not_evaluated | trial_specific; trial_specific | unknown | unsuitable_due_to_restricted_access_and_overlap_risk |
| E06_METABRIC | `CLINICALLY_INCOMPATIBLE` | none_for_advanced_CDK4/6; primary diagnosis origin only | no | relapse/disease-free survival, not on-treatment progression timeline; for_primary_recurrence_only | baseline_only_not_sufficient_for_competition_landmark | unsuitable_for_use |
| E07_TCGA_BRCA | `CLINICALLY_INCOMPATIBLE` | none_for_advanced_CDK4/6 | no | primary OS/DFI/PFI not on-treatment progression; primary_survival_only | baseline_only_not_sufficient | unsuitable_for_use |
| E08_OPAL_REGISTRY | `RESTRICTED_ACCESS` | registry_theoretically_identifiable_but_no_data_access | unknown_no_public_data | publication_PFS_investigator/registry; per-patient unverified; unknown | unknown | not_usable_without_public_data_release_and_license |
| E09_ZENODO_18517072 | `REJECTED` | unknown | unknown | unknown; unknown | unverified | unsuitable_for_use |

- No candidate source has a verified Day-99 landmark-eligible documented-progression cohort count; all counts beyond published total cohorts are unestimated/unverified.
- Treatment start can in principle be defined for E01/E02/E03, but E01/E02 require access and release/curation review, and E03 per-patient timing is unverified.
- Progression vs death/censoring separation is incomplete in published endpoint definitions (E03 PFS includes death; E01 reference pipeline converts terminal death to PFS event; E02 PRISSMM PFS requires event-rule audit). Death must never be silently recoded as documented progression.
- Shared features are limited primarily to baseline clinical/subtype/stage/metastatic/site/treatment variables; ECOG is available in E01/per documented E03 baseline, not documented in E02 public guide; competition ECG/QoL/longitudinal-vitals/prior-history-detail/safety slots are not shared.
- Masked Novartis receptor, metastatic-site and prior-treatment identifiers must not be mapped to named external variables; harmonization uses documented shared semantics only.
- External dataset use cases are conditional: E01/E02 shared-feature pretraining/auxiliary tasks/external validation after written clearance; E03 external validation/feasibility only after endpoint verification; E04/E05/E08 unsuitable/restricted; E06/E07 clinically incompatible; E09 rejected.

Prospective canonical representation fields: treatment-start Day 0 origin, Day-99 eligibility flag, baseline covariates, Day-99 bounded features, documented progression flag/day, censoring/last-observation flag/day, event or censor time, treatment line/class/CDK4/6 exposure, source-domain indicator, feature missingness/endpoint-quality metadata. Full specification is in `reports/m12a_validation_protocol.json` and `reports/m12a_clinical_harmonization_matrix.csv`.

## 5. Stage E — Survival-aware synthetic data feasibility (design only; not executed)

Bounded ratio panel: [0, 1, 3] (0 = clean; 1x and 3x synthetic-to-real records within each outer-training partition). Higher ratios deferred unless 3x shows consistent benefit and quality diagnostics pass. No synthetic data were generated in M12A.

M7 prior augmentation was observation removal/thinning/dropout only (no synthetic values/records): M7_AFT_ECOG_MOD clean 0.643278 (+0.000412 vs K02, CI includes zero), M7_AFT_ECOG_STRONG 0.640784, transfer AFT worse (0.622264/0.616241, worst stress up to -0.0317), rank transfer ~0.631; no durable gain. M12B methods A-D are distinct new mechanisms.

| ID | Method | CPU feasibility | Dependencies | Role / assessment |
|---|---|---|---|---|
| A | clinically_constrained_feature_perturbation | True | python_stdlib, numpy, pandas, scipy | Within each outer-training partition, generate synthetic training copies by perturbing documented continuous/ordinal clinical measurements within clinically valid ranges and traini... |
| B | survival_aware_local_interpolation | True | python_stdlib, numpy, pandas, scipy | Create synthetic covariate records by convex interpolation between nearest training patients within the same outer-training fold only when event status/semantics are compatible: ev... |
| C | statistical_synthetic_cohort_generator | True | python_stdlib, numpy, pandas, scipy | Fit conditional empirical/mixed-variable generators strictly inside each outer-training partition: empirical categorical distributions, Gaussian-copula or latent-threshold mixed co... |
| D | self_supervised_representation_learning_augmentation | True | python_stdlib, numpy, pandas, scipy | Train a fold-local masked-feature reconstruction model (e.g., regularized low-rank/SVD or linear autoencoder implemented in NumPy/SciPy) on outer-training inputs only, using random... |
| E | deep_generative_alternatives_CTGAN_TVAE_diffusion | conditional_high_cost | external_deep_learning_packages_not_in_verified_kaggle_native_cpu_runtime | CTGAN, TVAE or tabular diffusion could generate mixed-type records but require deep-learning libraries not present in the verified Kaggle native CPU runtime (Python 3.13.18, numpy ... |

Recommended first-wave methods:
- A_clinically_constrained_feature_perturbation
- C_conditional_empirical_or_mixed_copula_with_explicit_censoring
- B_survival_aware_local_interpolation
- D_self_supervised_masked_representation
- Deferred: E_CTGAN_TVAE_diffusion: infeasible without dependency approval and unjustified before A-D

Bounded M12B candidate panel (7 predeclared candidates; locked K03 architecture for A-C; D fixed representation adapter; no hyperparameter search):
- `REF_K03_CLEAN`: method none, ratio 0 — Frozen K03 reconstruction with no augmentation; development reference.
- `M12B_CONSTRAINED_1X`: method A, ratio 1 — Clinically constrained feature perturbation; 1 synthetic copy per outer-training record; locked K03 architecture and locked preprocessing.
- `M12B_CONSTRAINED_3X`: method A, ratio 3 — Clinically constrained feature perturbation; 3 synthetic copies per outer-training record.
- `M12B_COPULA_1X`: method C, ratio 1 — Conditional mixed-copula/empirical synthetic cohort with explicit censoring/event generation; 1 synthetic record per outer-training record; locked K03 architecture.
- `M12B_COPULA_3X`: method C, ratio 3 — Conditional mixed-copula/empirical synthetic cohort; 3 synthetic records per outer-training record.
- `M12B_LOCAL_INTERP_1X`: method B, ratio 1 — Survival-aware local covariate interpolation within same-event-status comparable training pairs; 1 synthetic record per outer-training record; no invented event times.
- `M12B_MASKED_REPRESENTATION`: method D, ratio 0 — Self-supervised masked-feature low-rank/linear representation trained training-only without outcomes, fixed predeclared dimension; evaluated with locked K02 AFT/rank heads; no synthetic patient outcomes.

Mandatory synthetic quality/privacy guards: generator fit strictly outer-training-only; zero hard clinical-constraint violations; exact duplicate rejection; nearest-neighbor and real-vs-synthetic discriminator diagnostics; event fraction/KM/censoring comparison; synthetic flag; no validation/confirmation/test generation or inference use; per-patient weight normalization where supported.

## 6. Stage F — Validation and research design

- Frozen development population: 974 patients (515 events / 459 censored), 15 outer folds (5 folds × 3 repeat seeds 2027/2028/2029), 3 inner folds; M3 config SHA-256 `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502`; manifest SHA-256 `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`.
- Confirmation partition (172 patients, 91/81) is consumed and now in K04 training; **do not reopen or rescore**. All new development results are exploratory because development folds have been used extensively.
- Development reference: K03 clean 0.649927529242; worst frozen S05d 0.642222758886; mean frozen 0.647185483631; worst schedule 0.645894920163; mean schedule 0.648129485001; same-fold 2027 reference 0.656512461210. K04.1a production reference is immutable and cannot be evaluated on development folds in-sample.
- Metric: official within-study lifelines concordance; local primary registry repeat-averaged within-fold C-index; no pooled global OOF; paired bootstrap B=2000 seed=3201 fixed OOF; clinical-trial outcomes unavailable locally so official combined score cannot be claimed.
- M12B design: 7-candidate panel; Stage B repeat-2027 five-fold screen vs K03 same-fold; Stage C all 15 folds + 13 frozen robustness + 7 schedule stresses + pseudo-domain diagnostics + paired bootstrap; predeclared progression rules mirror accepted M9 Route A/B gates; no promotion from M12B alone and close branch if negative.
- M12C design (conditional on approval): shared-feature external validation/pretraining/auxiliary-task/unsupervised-representation panel only; explicit endpoint harmonization; no death-to-progression recoding; no masked-code mapping; no combining E01/E02 as independent; separate external validation required.

## 7. Decision report

### 7.1 Ranked external-dataset shortlist
1. **E01_MSK_CHORD_2024** — classification `REQUIRES_LICENSE_CLARIFICATION`; Scientifically the highest-value candidate (advanced/metastatic breast cancer, CDK4/6 treatment episodes, progression timeline, performance status and treatment histories), but CC BY-NC-ND 4.0 blocks presumed competition commercial/prize use and derivative sharing; exact release and endpoint harmonization also differ.
2. **E02_GENIE_BPC_BRCA_V1** — classification `RESTRICTED_ACCESS`; Clinically relevant real-world early-onset breast cancer cohort with treatment intervals and PRISSMM PFS/OS endpoints, but complete data are controlled via Synapse click-through terms, no-redistribution and PRISSMM research-use restrictions; competition/prize use and Kaggle attachment require written clarification.
3. **E03_FIGSHARE_CDK46_CTDNA** — classification `ELIGIBLE_PENDING_ARCHITECT_APPROVAL`; Open, free, CC0-licensed independent cohort directly in HR+/HER2- advanced breast cancer treated with CDK4/6i+ET; eligibility for a bounded external validation/feasibility review is not blocked by license, but sample size n=45, combined PFS including death, limited shared features and unverified open-file endpoint columns require Architect/Owner scope approval before any download or use.
4. **E04_PROJECT_DATA_SPHERE** — classification `RESTRICTED_ACCESS`; Registration-gated custom platform agreement restricts data use/redistribution, and public search did not identify a modern CDK4/6 advanced breast cancer dataset compatible with the competition landmark/ribociclib population.
5. **E05_CONTROLLED_TRIAL_IPD_PLATFORMS** — classification `RESTRICTED_ACCESS`; Controlled trial IPD platforms are not freely publicly available without application, have restrictive use/redistribution terms, and pose a potential unacceptable overlap with the competition interventional trial/sponsor; excluded from acquisition in current scope.
6. **E08_OPAL_REGISTRY** — classification `RESTRICTED_ACCESS`; Clinically relevant real-world CDK4/6 cohort but only aggregate publications were found; no public patient-level dataset or permissive data license; would require private registry access agreement.
7. **E06_METABRIC** — classification `CLINICALLY_INCOMPATIBLE`; Primary breast cancer cohort with OS/relapse endpoints and no CDK4/6 advanced treatment-start landmark, no documented progression timeline or compatible longitudinal clinical features; unsuitable for direct transfer despite public availability.
8. **E07_TCGA_BRCA** — classification `CLINICALLY_INCOMPATIBLE`; Primary treatment-naive/adjuvant breast cancer cohort with OS/DFS endpoints, no CDK4/6 advanced treatment timeline or Day-99 landmark, and missing competition longitudinal modalities; unsuitable.
9. **E09_ZENODO_18517072** — classification `REJECTED`; Unverified 64.7 kB Zenodo record with no documented clinical cohort, endpoints, provenance or verified license; cannot be considered an eligible external clinical dataset.

### 7.2 Verified versus estimated cohort sizes
- Verified from public metadata/publications only: E01 MSK-CHORD 5,368 breast cancer patients; E01 mbc-pfs derived metastatic cohort 2,881 patients / 8,791 lines (reported in public manuscript, not independently recomputed); E01 first-line CDK4/6 HR+/HER2- 1,690 (conference abstract only); E02 BPC BRCA v1.0-public 1,130 patients; E02 abstract 1,045 analyzed/818 metastatic (different release/analysis); E03 45 evaluable of 50 enrolled; E08 623 first-line published registry patients; E06 2,509 primary patients.
- **No verified Day-99 landmark-eligible documented-progression cohort count exists for any external source** because no patient-level data were downloaded or harmonized.

### 7.3 Licensing and compliance blockers
- No external source is cleared for acquisition/integration in M12A. E01 requires written CC BY-NC-ND/commercial/no-derivatives clarification; E02 requires written permission for no-redistribution/competition-use/PRISSMM terms; E03 is CC0 open but endpoint/content unverified and n=45; E04/E05/E08 restricted/no public IPD; E06/E07 incompatible; E09 rejected.
- Do not accept licenses/data-use agreements on Owner's behalf; do not download external patient-level data; do not create external Kaggle datasets; do not redistribute source material.

### 7.4 Clinical and survival compatibility summary
- E01 has the richest compatible advanced breast cancer treatment/progression/ECOG timeline but endpoint pipeline death recoding must be removed and release pinned; shared features limited vs full competition schema.
- E02 has treatment intervals and PRISSMM PFS/OS but limited shared features (no ECOG/QoL/vitals/ECG documented), controlled terms and possible MSK patient overlap with E01.
- E03 has baseline clinical/ECOG-type variables and ctDNA, but combined PFS including death, tiny n, single-center design and unverified open-file columns; external feasibility only if approved.
- Progression/censoring separation is not established for any candidate; all require explicit documented-progression derivation and no death-only recoding.

### 7.5 Recommended CPU-compatible augmentation methods
- First wave: A clinically constrained perturbation (with recomputed temporal features); C conditional empirical/mixed-copula synthetic cohorts with explicit event/censoring generation; B survival-aware local interpolation only within same-event-status comparable training pairs; D self-supervised masked-feature low-rank representation without held-out outcomes.
- Deferred: E CTGAN/TVAE/tabular diffusion (dependency/runtime/justification absent; not allowed without separate Architect approval).

### 7.6 Estimated implementation cost and computational resources
- **M12B_compute_estimate**: M7 full 17-candidate 15-fold campaign measured ~713 s wall CPU and K03 15-fold verification ~36 s; an 8-candidate Stage B/C panel with 1x/3x copies and component retraining is estimated at roughly 10-30 minutes CPU wall and <2 GiB process-tree RSS, to be measured and checkpointed in M12B. Estimate, not measured.
- **M12B_implementation**: ~1-2 engineering days for deterministic fold-local perturbation/copula/interpolation + diagnostics + tests; CPU-only; standard installed packages only.
- **M12C_implementation**: external licensing/legal review dominates (unknown weeks); if approved, harmonization/extraction/feature-audit code ~3-5 engineering days and CPU training <1 hour for bounded shared-feature experiments; external data must remain private/ignored and comply with license.
- **deep_generative**: not estimated because not authorized/recommended; would require new dependency approval and likely higher CPU/memory and validation cost.
- M12A local audit execution itself is lightweight CPU-only metadata/report generation; no model training; runtime and peak RSS measured in execution log.

### 7.7 Bounded experimental proposal for M12B and M12C
- M12B: 7-candidate 0/1x/3x augmentation panel on frozen development 15 folds; Stage B 2027 screen then Stage C full evaluation; strict fold-local generator fitting; synthetic quality diagnostics; no GPU/notebook/submission; close branch on negative.
- M12C: gated on written license/access/independence/data-handling clearance; bounded 4-use-case shared-feature external panel; private approved storage only; no acquisition until approved; separate external validation requirement.

### 7.8 Explicitly rejected/previously exhausted hypotheses
- H03_longitudinal_values_add_incremental_signal (mixed_weak_high_stress_sensitivity): Routine longitudinal values (vitals, ECG, QoL) add reliable incremental signal beyond baseline+ECOG.
- H04_prior_medication_radiotherapy_history_adds_signal (weak_nominal_signal_but_material_absence_stress): Prior medication/radiotherapy/surgery history adds robust incremental signal.
- H05_safety_medical_history_concomitant_med_signal (not_supported_so_far_under_restricted_linear_evaluation_but_confounded): Safety/SAE, medical-history and concomitant-medication coded summaries add transferable clinical signal.
- H07_foundation_model_transfer (negative_in_available_CPU_evidence): Pretrained tabular/foundation models add transferable survival signal beyond K03.
- H08_clinical_prior_regularization_and_domain_transfer (neutral_to_negative): Weak clinical priors and pseudo-domain transfer improve generalization.
- H09_uncertainty_aware_pair_weighting (negligible_or_negative): Weighting comparable pairs by observed/time-gap heuristics improves ranking and timing robustness.
- H10_temporal_window_harmonization (mixed_negative_overall): Fixed-window temporal harmonization (W28/W56/W84) improves robustness over legacy baseline/latest/change/slope summaries.
- H11_observation_dropout_thinning_augmentation (weak_or_negative): Training-time observation removal/thinning/dropout augmentation improves robustness.
- H12_variance_reduction_bagging_subsampling (negative): Seed-averaging/bagging or subsample bagging reduces variance and improves C-index.
- Observation thinning/dropout augmentation (M7) is exhausted; M12B must not repeat it.
- Foundation-model standalone/bagging/seed/complementary ablation branches (M8A/M9.x) closed negative; no arbitrary hyperparameter/seed sweeps.
- Missingness/acquisition proxies are rejected as transferable predictors; safety/MH/CM coarse counts low priority.

### 7.9 Integrity and preservation
- Protected tracked files verified by SHA-256: 476; raw competition CSVs: 19/19; M3 config and manifest hashes verified; K01-K04.1a configs/notebooks and M10/M11/M9.4B evidence preserved; no root `submission.csv`.
- Committed reports are aggregate-only; no patient identifiers; no external patient-level data downloaded or stored.

### 7.10 Deliverable hashes
- `reports/m12a_existing_data_opportunity_audit.json`: SHA-256 `072fcdd3cf73a04021ced27700231cde779dd9dc8f6b58f0b579317959b46412`
- `reports/m12a_external_dataset_registry.json`: SHA-256 `2207583369b226ea9a8c5b80a48e830853ca9c22f1fe1a145e774d1f5a4777bd`
- `reports/m12a_external_data_eligibility.csv`: SHA-256 `8af6625a8bb2c547fd51c0e16f596cbe4f2965eeebfac73280c8bb6fe076b9f5`
- `reports/m12a_clinical_harmonization_matrix.csv`: SHA-256 `bf72391cfd82c1a9f0ec433468dc32dc53aa7ff72c0f7048840147d55495f7e7`
- `reports/m12a_augmentation_feasibility.json`: SHA-256 `40fa87c854487f825ab2c6a044658b229718d9c73c6d54b276439879d7f7b857`
- `reports/m12a_validation_protocol.json`: SHA-256 `b86be56ac50f2c94f99cec18c7f1a6bd92a171456934c240f9f03023307ac531`
- `configs/m12a_data_centric_research.json`: SHA-256 `ed9d5a5992616251aa9d31f0cc1f860598d6ce3014a038bce1d1a030877c02f4`

## 8. Stop condition and next action

**PARTIAL_EXTERNAL_DATA_ELIGIBILITY_UNRESOLVED**

Complete M12A audit and await Architect review plus separate Owner authorization for M12B bounded in-competition synthetic/augmentation feasibility. External data acquisition is blocked: no candidate has resolved written clearance for competition/prize use, independence and data-handling. Do not acquire, download, attach or redistribute external patient-level data. M12C external transfer requires written license/clearance and approved data access first.

No external patient-level dataset acquisition, synthetic-data campaign, model training, GPU execution, notebook generation, Kaggle submission or autonomous milestone advancement occurred or is authorized in M12A. Commit/push this audit and await Architect review and separate Owner authorization.

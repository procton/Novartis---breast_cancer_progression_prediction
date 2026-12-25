# M10 — Selected Architecture Interpretability and Final Robustness Audit

## Status and scope

**COMPLETE locally (interpretation/audit only; awaiting Architect review and Owner authorization).** Locked architecture: K03 `ENS_K02_XGBCOX_RANK` with exact accepted three components `REF_K02_AFT_ECOG_CLEAN` (XGBoost AFT), `M7_XGBCOX_ECOG_CLEAN` (XGBoost Cox) and `M7_RANK_TRANSFER_CLEAN` (linear pairwise survival ranking transfer), equal 1/3 weights, training-reference ECDF midrank normalization and higher-prediction = higher-risk orientation.

- Starting checkpoint: `29e708925b1a69f3fd9306f67fc1739af69fdb73`. M10 configuration SHA-256: `0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852`.
- No model family, feature definition, hyperparameter, objective, weight, ensemble normalization or feature-removal decision was changed. No optimization, additional confirmation inference/scoring/subgroup exploration, full-data refit, Kaggle notebook generation, GPU execution or submission was performed.

## Stage A — Reference and integrity verification

| Reference | Verified value | Provenance |
|---|---:|---|
| Reconstructed K03 clean development repeated-CV C-index | 0.649927529242 | accepted M7 component checkpoints, accepted ECDFs, 15 frozen folds |
| Worst frozen stress (`S05d_longitudinal_absent`) | 0.642222758886 | Stage A reconstruction |
| Mean frozen stress | 0.647185483631 | Stage A reconstruction |
| Schedule worst stress (`SCHED_EARLY_FOLLOWUP_RETAINED`) | 0.645894920163 | accepted M9.3 schedule report |
| Schedule mean stress | 0.648129485001 | accepted M9.3 schedule report |
| Previously recorded confirmation K03 C-index | 0.605684210526 | committed M9.4B aggregate report only; no new confirmation access |
| Owner-reported public leaderboard score (rank 2068) | 0.70 | supplementary external evidence only |

All Stage A checks passed. Development repeated-CV, single held-out confirmation and public leaderboard metrics come from different populations/designs and are not interchangeable; registry-only outcomes cannot estimate `C_trial`, and the official combined score remains unmeasured locally.

## Stage B — Feature interpretation and component importance

The provenance-linked registry records source table/columns, locked semantics, temporal eligibility, missingness handling, support rules, raw-to-encoded lineage, acquisition-sensitivity classification and fold availability for all three components. All included features are in acquisition-restricted spaces; prior-history features are partial-record-dependent, and no masked-field identity is inferred.

- **component_a_aft_ecog** (`REF_K02_AFT_ECOG_CLEAN`, `xgboost_aft`): 30 raw features → 39 production encoded features; fold encoded-feature union 39; fold availability/refit parity passed for all 15 folds.
- **component_b_xgbcox_ecog** (`M7_XGBCOX_ECOG_CLEAN`, `xgboost_cox`): 30 raw features → 39 production encoded features; fold encoded-feature union 39; fold availability/refit parity passed for all 15 folds.
- **component_c_rank_transfer** (`M7_RANK_TRANSFER_CLEAN`, `pairwise_ranking`): 146 raw features → 151 production encoded features; fold encoded-feature union 152; fold availability/refit parity passed for all 15 folds.

### Top production raw-feature XGBoost importance (magnitude only; no direction)

**component_a_aft_ecog — top 8 raw features by production gain**

| Raw feature | Group | Production gain | Gain share |
|---|---|---:|---:|
| `metastatic_location_slot_5` | `clinical_baseline` | 303.837219 | 0.3610 |
| `histologic_grade_unknown` | `clinical_baseline` | 104.420189 | 0.1241 |
| `therapy_class_sai` | `clinical_baseline` | 92.214043 | 0.1096 |
| `metastatic_location_slot_2` | `clinical_baseline` | 65.550186 | 0.0779 |
| `age_group` | `clinical_baseline` | 42.082382 | 0.0500 |
| `receptor_status_slot_2` | `clinical_baseline` | 26.335684 | 0.0313 |
| `receptor_status_slot_3` | `clinical_baseline` | 23.345032 | 0.0277 |
| `time_since_initial_diagnosis_days` | `clinical_baseline` | 17.032293 | 0.0202 |

XGBoost native weight/gain/cover are split-usage magnitude measures only; no effect direction is inferred from these values.

**component_b_xgbcox_ecog — top 8 raw features by production gain**

| Raw feature | Group | Production gain | Gain share |
|---|---|---:|---:|
| `metastatic_location_slot_4` | `clinical_baseline` | 12.962946 | 0.1262 |
| `receptor_status_slot_3` | `clinical_baseline` | 8.805785 | 0.0857 |
| `histologic_grade_ordinal` | `clinical_baseline` | 7.718467 | 0.0751 |
| `receptor_status_slot_2` | `clinical_baseline` | 7.242552 | 0.0705 |
| `menopausal_status` | `clinical_baseline` | 7.079568 | 0.0689 |
| `age_group` | `clinical_baseline` | 5.783170 | 0.0563 |
| `time_since_initial_diagnosis_days` | `clinical_baseline` | 5.277550 | 0.0514 |
| `ecog_worst` | `ecog` | 5.259326 | 0.0512 |

XGBoost native weight/gain/cover are split-usage magnitude measures only; no effect direction is inferred from these values.

### Top production signed standardized linear-ranking coefficients (component C)

| Encoded feature | Group | Production coef | Fold mean ± SD | Sign agreement | Same nonzero sign all folds |
|---|---|---:|---:|---:|---|
| `metastatic_location_slot_4` | `clinical_baseline` | +0.101329 | +0.100831 ± 0.005428 | 1.000 | True |
| `histologic_grade_ordinal` | `clinical_baseline` | +0.056381 | +0.055769 ± 0.009708 | 1.000 | True |
| `metastatic_indicator` | `clinical_baseline` | +0.044087 | +0.043741 ± 0.003867 | 1.000 | True |
| `age_group` | `clinical_baseline` | -0.041253 | -0.041005 ± 0.006282 | 1.000 | True |
| `ecog_worst` | `ecog` | +0.037682 | +0.037285 ± 0.005465 | 1.000 | True |
| `priormed_setting_neoadjuvant` | `prior_medication` | +0.037095 | +0.036632 ± 0.008829 | 1.000 | True |
| `priorrad_days_since_earliest_known_start` | `prior_radiotherapy` | -0.035942 | -0.035813 ± 0.004418 | 1.000 | True |
| `priormed_reason_progression_induced` | `prior_medication` | +0.035618 | +0.035642 ± 0.008608 | 1.000 | True |
| `stage_baseline` | `clinical_baseline` | +0.034857 | +0.034812 ± 0.003498 | 1.000 | True |
| `priorrad_days_since_latest_known_end` | `prior_radiotherapy` | -0.033170 | -0.033300 ± 0.004493 | 1.000 | True |
| `ecog_worsened` | `ecog` | +0.031746 | +0.031714 ± 0.004998 | 1.000 | True |
| `stage_initial__missing` | `clinical_baseline` | -0.029293 | -0.028461 ± 0.006548 | 1.000 | True |

Positive coefficients contribute toward higher predicted ranking risk score under the accepted preprocessing/objective; these are associative weights, not causal effects or treatment recommendations.

## Stage C — Grouped coherent permutation importance

Design: 15 frozen development outer folds × 10 deterministic patient-level block permutations per eligible group/fold ({'clinical_baseline': 15, 'ecog': 15, 'vitals': 15, 'ecg': 15, 'quality_of_life': 15, 'prior_medication': 15, 'prior_radiotherapy': 15, 'prior_surgery': 15}), seeds frozen in `0110f064bad3...`; raw engineered group columns permuted coherently before fixed preprocessing, same patient permutation across affected components, no preprocessing/model/normalization refit, outcomes preserved. Positive drop = clean − permuted C-index.

| Group | Mean clean−permuted C-index | Mean delta (permuted−clean) | Fold mean drop ± SD | Positive-drop folds | Positive permuted replicates |
|---|---:|---:|---:|---:|---:|
| Clinical baseline (`clinical_baseline`) | +0.114991 | -0.114991 | +0.114991 ± 0.015958 | 15/15 | 150/150 |
| ECOG (`ecog`) | +0.013750 | -0.013750 | +0.013750 ± 0.008512 | 14/15 | 128/150 |
| Prior medication (`prior_medication`) | +0.002730 | -0.002730 | +0.002730 ± 0.004885 | 11/15 | 98/150 |
| ECG (`ecg`) | +0.001940 | -0.001940 | +0.001940 ± 0.002861 | 11/15 | 107/150 |
| Vital signs (`vitals`) | +0.001686 | -0.001686 | +0.001686 ± 0.003616 | 10/15 | 94/150 |
| Quality of life (`quality_of_life`) | +0.001443 | -0.001443 | +0.001443 ± 0.003034 | 10/15 | 99/150 |
| Prior radiotherapy (`prior_radiotherapy`) | +0.001393 | -0.001393 | +0.001393 ± 0.002192 | 11/15 | 104/150 |
| Prior surgery (`prior_surgery`) | -0.000424 | +0.000424 | -0.000424 ± 0.001856 | 7/15 | 64/150 |

All clean fold predictions/components were reproduced within tolerance; all permuted predictions were finite and normalized. Permutation importance is a bounded predictive sensitivity diagnostic, not causal evidence or a significance/posterior claim; no feature removal or model change is authorized.

## Stage D — Robustness and failure-mode audit

Reused accepted K03 development evidence (no new stress optimization): clean `0.649927529242`; frozen stress mean `0.647185483631` (worst `S05d_longitudinal_absent` = `0.642222758886`, delta `-0.007704770356`); schedule stress mean `0.648129485001` (worst `SCHED_EARLY_FOLLOWUP_RETAINED` = `0.645894920163`, delta `-0.004032609079`).

### Most consequential missing modalities (development frozen stress, ranked by clean − stressed C-index)

| Scenario | C-index | Delta vs clean | Description |
|---|---:|---:|---|
| `S05d_longitudinal_absent` | 0.642222758886 | -0.007704770356 | All follow-up longitudinal assessments absent (baseline-only longitudinal summaries). |
| `S02_75pct` | 0.643047287012 | -0.006880242230 | Longitudinal observations thinned to retain approximately 75% per table. |
| `S02_50pct` | 0.644059425221 | -0.005868104021 | Longitudinal observations thinned to retain approximately 50% per table. |
| `K01_S_ECOG_BASELINE_ONLY` | 0.645710441506 | -0.004217087736 | Only baseline ECOG retained; follow-up ECOG observations removed. |
| `K01_S_ECOG_DROPOUT` | 0.645877129028 | -0.004050400214 | ECOG observations dropped from validation features (ECOG availability stress). |

- **ECOG availability:** worst `K01_S_ECOG_BASELINE_ONLY` delta `-0.004217087736`; `K01_S_ECOG_DROPOUT` -0.004050400214, `K01_S_ECOG_BASELINE_ONLY` -0.004217087736, `K01_S_ECOG_FOLLOWUP_ONLY` -0.001270299864.
- **Prior-history availability:** `S05e_prior_history_absent` C-index `0.646890940681`, delta `-0.003036588561`; prior-history features remain partial-record-dependent, never confirmed absence.
- **Eligible clinical pseudo-domains (descriptive registry diagnostics only):** 15 eligible, mean within-domain C-index `0.648554532469`; best `baseline_ecog_2_4` `0.703314575159`, worst `initial_stage_IV` `0.601132680909`; 1 insufficient domain (`chemotherapy_class_yes`) descriptive only.
- **Previously committed confirmation aggregate context (no new access):** K03 confirmation C-index `0.605684210526`; confirmation frozen worst `S05d_longitudinal_absent` `0.590000000000` / mean `0.602230769231`; schedule worst `SCHED_EARLY_FOLLOWUP_RETAINED` `0.603473684211` / mean `0.606789473684`; all 10 confirmation subgroups inadequate/descriptive only.

### Structural study-shift risks and evidence boundaries

- **longitudinal_modality_absence** (empirical_registry_development_sensitivity): Loss of all follow-up longitudinal observations is the largest observed K03 development missing-modality degradation. Unsupported: Cannot assert a specific clinical-trial follow-up availability rate or C_trial impact from registry-only data.
- **prior_history_record_availability** (empirical_registry_development_sensitivity): Prior medication/radiotherapy/surgery history summaries are partial-record-dependent; missing history tables do not confirm absence. Unsupported: Trial prior-history documentation completeness is unknown; cannot claim trial performance preserved.
- **ecog_availability** (empirical_registry_development_sensitivity): ECOG baseline/follow-up recording availability affects performance, including dropout and baseline/follow-up-only patterns. Unsupported: Trial ECOG assessment cadence/completeness is not observed locally; transfer is a hypothesis only.
- **ecg_and_qol_availability** (empirical_registry_development_sensitivity): ECG and quality-of-life absence/modalities are tested individually and jointly as registry missingness sensitivity proxies. Unsupported: Does not establish clinical-trial ECG/QoL availability or outcomes.
- **observation_schedule_shift** (empirical_registry_development_hypothetical_schedule_stress): Follow-up assessment schedule selection/removal stresses show bounded sensitivity in the accepted registry development stress design. Unsupported: Schedule stresses are deterministic selection/removal proxies, not actual hidden clinical-trial schedules.
- **study_population_mix_and_trial_outcomes_unavailable** (structural_limitation_not_empirically_testable_locally): Training labels are registry STUDYTYPE=2 only; hidden evaluation includes clinical-trial subjects and no trial outcomes exist locally. Unsupported: C_trial and the official 0.5*C_trial + 0.5*C_registry score are unmeasured; no trial-generalization claim is supported.
- **subgroup_sparsity_and_pseudo_domain_scope** (empirical_registry_descriptive_pseudo_domain_diagnostics): Clinical pseudo-domain diagnostics are outcome-independent descriptive registry partitions, not trial subgroup evidence. Unsupported: Sparse or inadequate strata cannot support subgroup claims; labels and multiplicity are not a prospective subgroup analysis.
- **public_leaderboard_and_external_evidence** (supplementary_external_evidence_only): Owner-reported public leaderboard score 0.70 is supplementary external evidence on a mixed hidden population with unknown composition. Unsupported: Never a tuning oracle or proof of trial/registry component performance; public/private split uncertainty applies.
- **confirmation_non_independence_after_future_full_refit** (prospective_protocol_limitation_not_executed_in_m10): If a later authorized K04 fits all 1,146 labeled patients, the 172 confirmation patients enter training and are no longer an independent holdout. Unsupported: Previously reported confirmation C-index cannot be treated as unbiased for a full-data refit model; future validation requires separate design.

Empirical evidence is limited to registry development stresses/pseudo-domains and the single previously committed confirmation aggregate; clinical-trial performance, `C_trial`, the official combined score, causal effects and treatment recommendations are unsupported.

## Stage E — Future K04 production-readiness assessment

**Status:** `READY_FOR_SEPARATE_K04_FULL_DATA_REFIT_AUTHORIZATION_WITH_DOCUMENTED_LIMITATIONS`. Planned K04 training population verified from `data/train.csv`: **1146 labeled registry patients**, **606 observed events**, **540 right-censored** (= accepted 974/515/459 development + 172/91/81 confirmation aggregate).

Only training-population membership and consequently learned preprocessing parameters, model parameters and training-reference ECDF distributions may change in a separately authorized K04 refit. Allowed changes: Training population membership (all 1,146 labeled registry patients instead of the 974-patient development partition); Learned fold-local-equivalent preprocessing parameters fitted once on all 1,146 training patients (medians, bounds if any, categorical support, scaling statistics and retained encoded columns); Learned model parameters (XGBoost trees for components A and B; regularized linear ranking coefficients for component C); Training-reference raw score distributions and therefore training-reference empirical CDF midrank normalization references for each component. Forbidden changes include model families, feature definitions, feature spaces/blocks, hyperparameters, objectives, loss/regularization settings, component weights, risk direction, normalization method, tuning/feature selection and outer-fold averaging.

After full-data refit the 172 confirmation patients become training members and are **no longer independent**; the previously recorded confirmation C-index `0.605684210526` cannot be treated as an independent holdout estimate for the refitted model. A separate Architect review/Owner authorization and new protocol are required before any future validation claim.

**Dependencies/resources:** CPU-only sufficient, GPU not required; required pinned packages `{'numpy': '2.5.5', 'pandas': '2.3.3', 'scipy': '1.18.1', 'xgboost-cpu': '3.5.0'}` locally verified under Python `3.13.7`. Local measured M10 production 974-patient fit wall `4.294 s`; 15-fold audit refit sum `9.431 s` (max component refit `0.501 s`); session wall `125.132 s`; process peak RSS `260772 KiB`. These are local CPU measurements, not cloud or hidden-cohort guarantees. No Kaggle notebook is generated in M10; any future notebook must be regenerated from a separately authorized K04 commit/config under the human-readable architecture.

## Deliverables, integrity and stop condition

Integrity: 326 protected tracked files and 19 raw CSVs verified unchanged; M9.4B private artifact hashes verified if present (present locally: 4/4); no submission.csv, no new notebook, no confirmation access.

- `configs/m10_interpretability_audit.json` — SHA-256 `0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852`
- `reports/m10_feature_interpretation_registry.json` — SHA-256 `d4893663260937d56b7668d71311e9e15632d895ef941c651502ba30d955446c`
- `reports/m10_component_importance.json` — SHA-256 `8a35a1425da44db445aad8eaa7c698ac8566b612800505c6c6f299c85b7a61db`
- `reports/m10_grouped_permutation_importance.json` — SHA-256 `a06518abf6a7d5fed5bdc7c2f4346fa2aced286476cb11d0f771680969109322`
- `reports/m10_robustness_and_failure_modes.json` — SHA-256 `ad02216c9827d260e64c63bf8eff88815b6fd9eb85fc09bece89134488e3f2b6`
- `reports/m10_production_readiness.json` — SHA-256 `fdefc8ad72bb9cdb3dcf9dd551a9c79483e06eacfd14eb9f9231eaf6639cc68e`

**Stop condition:** M10 ends here. No additional confirmation inference, model selection, full-data refit, M11 advancement, Kaggle notebook generation or submission is authorized without separate Architect review and Owner authorization.

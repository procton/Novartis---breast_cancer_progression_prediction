# M28 — Knowledge Distillation for Cross-Study Survival Prediction

**Final scientific status:** `M28_NO_COMPETITIVE_CANDIDATE_IDENTIFIED` · Date 2026-12-29

- Starting checkpoint: `5f3321ca55b418a396e32f2ebc1107d14a4458e9`
- Config file SHA-256: `bbbd446066f2d3843976496ba20c2be5eeca9c5c5459a56fcbd1a28b33daee10` · Experiment fingerprint: `c2971dd673b5950ea9781016ab8316a17e488a090835638a20a50a6fab632269`
- Scope: CPU-only frozen M3 974-patient development partition (515 events / 459 censored), 15 frozen outer folds, existing 3 inner folds per outer fold; seven locked panel rows plus normalized teacher diagnostic; 44 locked stress scenarios; no confirmation/hidden-test access, external data/models, GPU, new dependencies, full-data refit, notebook generation/execution, submission, leaderboard probing, automatic promotion or M29 advancement.

## 1. Architect decisions recorded

- M27B accepted as completed negative competitive-priority result for its specific intervention; further dedicated ECOG correction research suspended; formal BIRS remains discontinued; M28 separately authorized competitive research campaign; K05 remains immutable; `REF_K05_P3` authoritative research comparator; no automatic release or promotion authorized; leaderboard scores never used in fitting, optimization, selection or parameter estimation.

## 2. Novelty, feasibility and feature contract

- Novelty classification: `NOVEL_COMPETITIVE_HYPOTHESIS_WITH_ADJACENT_METHODS`; direct prior knowledge-distillation implementation found `False`; direct previous cross-fitted teacher compact-student implementation found `False`.
- Distinctions recorded vs M15 stacking, M18 domain adaptation, M19 residual survival, M21 representation learning, M24B consistency regularization and M27B ECOG correction. M28 uses no STUDYTPE predictor, study-dependent routing, acquisition proxy or masked-code identity inference.
- Shared compact 30 feature contract: 30 raw features (age_group, menopausal_status, ethnicity, stage_initial, stage_baseline, time_since_initial_diagnosis_days, metastatic_indicator, locoregional_indicator, metastatic_location_slot_1, metastatic_location_slot_2, metastatic_location_slot_3, metastatic_location_slot_4, metastatic_location_slot_5, metastatic_location_slot_6, receptor_status_slot_1, receptor_status_slot_2, receptor_status_slot_3, histologic_grade_ordinal, histologic_grade_unknown, therapy_class_serd, therapy_class_nsai, therapy_class_sai, therapy_class_chemotherapy, ecog_baseline, ecog_latest, ecog_change, ecog_best, ecog_worst, ecog_improved, ecog_worsened); teacher uses shared compact 30 plus teacher-exclusive transfer-only 116 raw features (blocks {'clinical_enhancements': 4, 'ecg': 14, 'prior_med': 18, 'prior_rad': 16, 'prior_sur': 6, 'qs1': 15, 'qs2': 10, 'vitals': 33}), toxicity burden from 101 raw toxicity columns, and categorical baseline fields. Student exact-column validator rejects all teacher-exclusive/prohibited columns.
- Full per-feature inventory in `reports/m28_feature_contract.json` and `reports/m28_novelty_audit.json`.

## 3. Reference reconstruction and teacher cross-fitting

- `REF_K05_P3` clean primary reconstructed `0.6521840059161509` vs expected `0.6521840059161509`, abs diff `0.000e+00` (tolerance `1.0e-10`); max fold diff vs M27B `0.0`; M26 cache folds compared `15` max diff `0.0`; all 45 states predicted; status **PASS**.
- Teacher cross-fitting: 15/15 outer folds, 45/45 inner folds complete; one-to-one finite targets `True`; no self-target exposure `True`; M27B cache fingerprints found `15` all matched `True`; status **PASS**.
- Inner teacher context sizes and location/scale variation are documented in `reports/m28_teacher_crossfit.json`.

## 4. Locked seven-row clean comparison

| Row | Candidate | Role | Clean C | Repeat 2027 | Repeat 2028 | Repeat 2029 | Fold SD | Δ vs REF | W/L/T | Nonneg repeats |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `REF_K05_P3` | authoritative_unmodified_teacher_reference | 0.652184005916 | 0.657921752388 | 0.654120142525 | 0.644510122836 | 0.021759561059 | +0.000000000000 | 0/0/15 | 3/3 |
| 2 | `CTRL_COMPACT_SUPERVISED` | diagnostic_supervised_compact_control | 0.638181384317 | 0.640970194262 | 0.641805939006 | 0.631768019682 | 0.021167430119 | -0.014002621599 | 1/14/0 | 0/3 |
| 3 | `CTRL_CONVENTIONAL_ENSEMBLE` | diagnostic_conventional_teacher_plus_student_ensemble_control | 0.647856858541 | 0.652142425013 | 0.650409193818 | 0.641018956791 | 0.021807922826 | -0.004327147375 | 1/14/0 | 0/3 |
| 4 | `M28_D1_PURE_DISTILLATION` | eligible_research_candidate | 0.630129177128 | 0.636435314361 | 0.632048773301 | 0.621903443723 | 0.024879120369 | -0.022054828788 | 0/15/0 | 0/3 |
| 5 | `M28_D2_HYBRID_STUDENT` | eligible_research_candidate | 0.636821935970 | 0.641027423975 | 0.639821582133 | 0.629616801802 | 0.022745656977 | -0.015362069946 | 0/15/0 | 0/3 |
| 6 | `M28_D3_TEACHER_DISTILLED` | eligible_research_candidate | 0.644620569048 | 0.650416576157 | 0.646603269656 | 0.636841861332 | 0.023331916501 | -0.007563436868 | 0/15/0 | 0/3 |
| 7 | `M28_D4_TEACHER_HYBRID` | eligible_research_candidate | 0.647004729243 | 0.652472313049 | 0.648906315217 | 0.639635559463 | 0.021760870336 | -0.005179276673 | 0/15/0 | 0/3 |

- Normalized teacher diagnostic clean primary `0.652052546483` (diagnostic only, not an eighth selectable row). All individual folds/repeats and tie statistics are in `reports/m28_cv_results.json`.

## 5. Matched-control attribution and paired comparisons

| Comparison | Role | Clean Δ | 95% CI | Fold W/L/T | Nonneg repeats | Recovered/Lost eq | Net eq pairs | Disagreement frac |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `M28_D1_PURE_DISTILLATION` − `CTRL_COMPACT_SUPERVISED` | primary_matched_attribution | -0.008052207188 | [-0.018117552744, +0.001978423684] | 4/11/0 | 0/3 | 10899.5/12353.0 | -1453.5 | 0.129394 |
| `M28_D2_HYBRID_STUDENT` − `CTRL_COMPACT_SUPERVISED` | primary_matched_attribution | -0.001359448347 | [-0.006716272061, +0.004064111353] | 8/7/0 | 1/3 | 5666.5/5903.5 | -237.0 | 0.064586 |
| `M28_D3_TEACHER_DISTILLED` − `CTRL_CONVENTIONAL_ENSEMBLE` | primary_matched_attribution | -0.003236289492 | [-0.008533449396, +0.002325259928] | 7/8/0 | 0/3 | 5642.0/6226.0 | -584.0 | 0.065029 |
| `M28_D4_TEACHER_HYBRID` − `CTRL_CONVENTIONAL_ENSEMBLE` | primary_matched_attribution | -0.000852129298 | [-0.003609641336, +0.002038802511] | 6/9/0 | 1/3 | 2883.0/3036.5 | -153.5 | 0.032475 |
| `M28_D1_PURE_DISTILLATION` − `REF_K05_P3` | candidate_vs_REF | -0.022054828788 | [-0.032352629956, -0.011943239547] | 0/15/0 | 0/3 | 9650.5/13689.0 | -4038.5 | 0.128638 |
| `M28_D2_HYBRID_STUDENT` − `REF_K05_P3` | candidate_vs_REF | -0.015362069946 | [-0.023830174316, -0.006606400248] | 0/15/0 | 0/3 | 8451.5/11273.5 | -2822.0 | 0.107811 |
| `M28_D3_TEACHER_DISTILLED` − `REF_K05_P3` | candidate_vs_REF | -0.007563436868 | [-0.012879416934, -0.002280479629] | 0/15/0 | 0/3 | 5132.0/6512.0 | -1380.0 | 0.063590 |
| `M28_D4_TEACHER_HYBRID` − `REF_K05_P3` | candidate_vs_REF | -0.005179276673 | [-0.009602094637, -0.000578186234] | 0/15/0 | 0/3 | 4417.5/5367.0 | -949.5 | 0.053353 |
| `M28_D1_PURE_DISTILLATION` − `M28_D2_HYBRID_STUDENT` | additional_required_comparison | -0.006692758841 | [-0.011871242343, -0.001386521641] | 2/13/0 | 0/3 | 5233.0/6449.5 | -1216.5 | 0.065112 |
| `M28_D3_TEACHER_DISTILLED` − `M28_D4_TEACHER_HYBRID` | additional_required_comparison | -0.002384160195 | [-0.005284348622, +0.000529683642] | 5/9/1 | 0/3 | 2759.0/3189.5 | -430.5 | 0.032685 |
| `NORMALIZED_TEACHER_DIAGNOSTIC` − `REF_K05_P3` | additional_required_comparison | -0.000131459433 | [-0.000346783994, +0.000077113182] | 3/12/0 | 0/3 | 111.0/135.0 | -24.0 | 0.002678 |
| `CTRL_COMPACT_SUPERVISED` − `REF_K05_P3` | diagnostic_descriptive | -0.014002621599 | [-0.023362664981, -0.004704714718] | 1/14/0 | 0/3 | 9909.5/12494.5 | -2585.0 | 0.123738 |
| `CTRL_CONVENTIONAL_ENSEMBLE` − `REF_K05_P3` | diagnostic_descriptive | -0.004327147375 | [-0.009209642144, +0.000749019022] | 1/14/0 | 0/3 | 5195.5/5991.5 | -796.0 | 0.061115 |

- Bootstrap B=2000, seed=3201, valid 2000/2000, invalid/skipped 0, fixed OOF, common patient weights; frequencies are descriptive not posterior probabilities.

## 6. Robustness, transfer-proxy, representation no-ops

| Row | Clean C | Transfer mean | Transfer Δ vs REF | Transfer worst | Transfer worst Δ | Mean frozen Δ | Worst frozen Δ | Mean schedule Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `REF_K05_P3` | 0.652184005916 | 0.648423570046 | +0.000000000000 | 0.645394538535 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 |
| `CTRL_COMPACT_SUPERVISED` | 0.638181384317 | 0.636503818210 | -0.011919751836 | 0.634427632996 | -0.010966905539 | -0.012951167259 | -0.012367696972 | -0.013999623329 |
| `CTRL_CONVENTIONAL_ENSEMBLE` | 0.647856858541 | 0.645010840851 | -0.003412729195 | 0.642551903991 | -0.002842634544 | -0.003814095272 | -0.002519363428 | -0.004227739018 |
| `M28_D1_PURE_DISTILLATION` | 0.630129177128 | 0.627601151685 | -0.020822418361 | 0.624287928144 | -0.021106610391 | -0.021876548964 | -0.021106610391 | -0.022394695846 |
| `M28_D2_HYBRID_STUDENT` | 0.636821935970 | 0.634700837114 | -0.013722732933 | 0.632031446881 | -0.013363091654 | -0.014759971635 | -0.013696309740 | -0.015450246170 |
| `M28_D3_TEACHER_DISTILLED` | 0.644620569048 | 0.641133591080 | -0.007289978967 | 0.636694041133 | -0.008700497402 | -0.007720265147 | -0.008700497402 | -0.007700213599 |
| `M28_D4_TEACHER_HYBRID` | 0.647004729243 | 0.644207952247 | -0.004215617799 | 0.641013884785 | -0.004380653750 | -0.004822512749 | -0.004380653750 | -0.005101811466 |

- Representation exact-prediction no-op scenarios all rows: `['clean', 'S01', 'S04', 'S03_input_ablation', 'M12C_S_TOX_DETAIL_UNAVAILABLE', 'M12C_S_MH_DETAIL_ABSENT', 'M12C_S_CM_DETAIL_ABSENT', 'T01_CTC_DETAIL_ABSENT', 'T02_SAE_DETAIL_ABSENT', 'T03_SOC_ONLY', 'T04_HLG_ONLY', 'T05_RARE_DETAIL_PRUNED', 'T06_DETERMINISTIC_DETAIL_THINNING']`; per-row lists recorded in `reports/m28_robustness_results.json`.
- Locked eight transfer-proxy scenarios remain unchanged; duplicate-effective sensitivity excluding `M12C_S_PRIOR_MODALITIES_UNAVAILABLE` and `SCHED_COMPLETE_QOL_DROPOUT` reported descriptively.
- Complete teacher-exclusive modality loss where compact input equals clean: D1/D2 exact prediction invariance verified across all folds (`reports/m28_robustness_results.json` and per-fold checkpoints).
- All 44 scenarios use clean-fitted states only; no refit under stress; stresses are registry-transfer proxies not trial performance and not independent observations.

## 7. Teacher-student fidelity

- Primary pair normalized teacher T vs pure student D: Pearson mean 0.912440, Spearman mean 0.908643, Kendall tau-b mean 0.744036, standardized RMSE mean 0.412474, standardized MAE mean 0.306154, explained variance mean 0.823194.
- Risk-quartile exact agreement mean 0.688637; highest-risk quartile Jaccard mean 0.667278; lowest-risk quartile Jaccard mean 0.628099; comparable-pair T/D disagreement mean 0.129924.
- Outcome comparison: normalized teacher `0.652052546483`, pure D `0.630129177128`, D−T `-0.021923369354`; performance on teacher/student disagreement pairs in `reports/m28_student_fidelity.json`. Fidelity is descriptive and cannot qualify a candidate.
- Missing-modality T/D fidelity across locked transfer-proxy scenarios: mean Pearson range `0.9109`–`0.9261`.

## 8. M8C pseudo-domain diagnostics

- Eligible accepted M8C pseudo-domains: 15; inadequate domains descriptive-only: 1. Domain definitions are fixed/outcome-independent; no subgroup selection, domain-specific fitting or routing.
- `M28_D1_PURE_DISTILLATION` eligible-domain mean C `0.624546`, mean Δ vs REF `-0.021154`, worst domain Δ `-0.033750` (`histologic_grade_high`).
- `M28_D2_HYBRID_STUDENT` eligible-domain mean C `0.632280`, mean Δ vs REF `-0.013420`, worst domain Δ `-0.021711` (`histologic_grade_high`).
- `M28_D3_TEACHER_DISTILLED` eligible-domain mean C `0.638120`, mean Δ vs REF `-0.007580`, worst domain Δ `-0.015045` (`histologic_grade_high`).
- `M28_D4_TEACHER_HYBRID` eligible-domain mean C `0.641505`, mean Δ vs REF `-0.004195`, worst domain Δ `-0.009838` (`histologic_grade_high`).

## 9. Locked competitive qualification routes

- `M28_D1_PURE_DISTILLATION` (matched control `CTRL_COMPACT_SUPERVISED`): Route A **False**, Route B **False**; clean Δ REF -0.022054828788, clean Δ control -0.008052207188, transfer mean Δ REF -0.020822418361, transfer mean Δ control -0.008902666525, worst transfer Δ REF -0.021106610391, worst frozen Δ -0.021106610391, mean schedule Δ -0.022394695846, clean pair disagreement 0.128638.
  - Route A failed: `['clean_delta_vs_ref_min', 'positive_clean_repeat_deltas_min', 'mean_transfer_proxy_delta_vs_ref_min', 'worst_frozen_delta_vs_ref_min', 'mean_schedule_delta_vs_ref_min', 'positive_clean_delta_vs_matched_control']`; Route B failed: `['clean_delta_vs_ref_min', 'mean_transfer_proxy_delta_vs_ref_min', 'positive_mean_transfer_proxy_repeat_deltas_min', 'positive_transfer_proxy_scenario_delta_count_min', 'worst_transfer_proxy_delta_vs_ref_min', 'worst_frozen_delta_vs_ref_min', 'mean_schedule_delta_vs_ref_min', 'positive_mean_transfer_proxy_delta_vs_matched_control']`.
- `M28_D2_HYBRID_STUDENT` (matched control `CTRL_COMPACT_SUPERVISED`): Route A **False**, Route B **False**; clean Δ REF -0.015362069946, clean Δ control -0.001359448347, transfer mean Δ REF -0.013722732933, transfer mean Δ control -0.001802981096, worst transfer Δ REF -0.013363091654, worst frozen Δ -0.013696309740, mean schedule Δ -0.015450246170, clean pair disagreement 0.107811.
  - Route A failed: `['clean_delta_vs_ref_min', 'positive_clean_repeat_deltas_min', 'mean_transfer_proxy_delta_vs_ref_min', 'worst_frozen_delta_vs_ref_min', 'mean_schedule_delta_vs_ref_min', 'positive_clean_delta_vs_matched_control']`; Route B failed: `['clean_delta_vs_ref_min', 'mean_transfer_proxy_delta_vs_ref_min', 'positive_mean_transfer_proxy_repeat_deltas_min', 'positive_transfer_proxy_scenario_delta_count_min', 'worst_transfer_proxy_delta_vs_ref_min', 'worst_frozen_delta_vs_ref_min', 'mean_schedule_delta_vs_ref_min', 'positive_mean_transfer_proxy_delta_vs_matched_control']`.
- `M28_D3_TEACHER_DISTILLED` (matched control `CTRL_CONVENTIONAL_ENSEMBLE`): Route A **False**, Route B **False**; clean Δ REF -0.007563436868, clean Δ control -0.003236289492, transfer mean Δ REF -0.007289978967, transfer mean Δ control -0.003877249771, worst transfer Δ REF -0.008700497402, worst frozen Δ -0.008700497402, mean schedule Δ -0.007700213599, clean pair disagreement 0.063590.
  - Route A failed: `['clean_delta_vs_ref_min', 'positive_clean_repeat_deltas_min', 'mean_transfer_proxy_delta_vs_ref_min', 'worst_frozen_delta_vs_ref_min', 'mean_schedule_delta_vs_ref_min', 'positive_clean_delta_vs_matched_control']`; Route B failed: `['clean_delta_vs_ref_min', 'mean_transfer_proxy_delta_vs_ref_min', 'positive_mean_transfer_proxy_repeat_deltas_min', 'positive_transfer_proxy_scenario_delta_count_min', 'worst_transfer_proxy_delta_vs_ref_min', 'worst_frozen_delta_vs_ref_min', 'mean_schedule_delta_vs_ref_min', 'positive_mean_transfer_proxy_delta_vs_matched_control']`.
- `M28_D4_TEACHER_HYBRID` (matched control `CTRL_CONVENTIONAL_ENSEMBLE`): Route A **False**, Route B **False**; clean Δ REF -0.005179276673, clean Δ control -0.000852129298, transfer mean Δ REF -0.004215617799, transfer mean Δ control -0.000802888604, worst transfer Δ REF -0.004380653750, worst frozen Δ -0.004380653750, mean schedule Δ -0.005101811466, clean pair disagreement 0.053353.
  - Route A failed: `['clean_delta_vs_ref_min', 'positive_clean_repeat_deltas_min', 'mean_transfer_proxy_delta_vs_ref_min', 'worst_frozen_delta_vs_ref_min', 'mean_schedule_delta_vs_ref_min', 'positive_clean_delta_vs_matched_control']`; Route B failed: `['clean_delta_vs_ref_min', 'mean_transfer_proxy_delta_vs_ref_min', 'positive_mean_transfer_proxy_repeat_deltas_min', 'positive_transfer_proxy_scenario_delta_count_min', 'worst_transfer_proxy_delta_vs_ref_min', 'worst_frozen_delta_vs_ref_min', 'mean_schedule_delta_vs_ref_min', 'positive_mean_transfer_proxy_delta_vs_matched_control']`.
- Qualified any route: `[]`; Route A ranking: `[]`; Route B ranking: `[]`.
- Diagnostic controls: `{'CTRL_COMPACT_SUPERVISED': False, 'CTRL_CONVENTIONAL_ENSEMBLE': False}`; diagnostic controls are not eligible and not silently promoted.
- **Final scientific status: `M28_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`**. This is a valid competitive-qualification result; failure is not proof that the knowledge-distillation hypothesis is false. No automatic promotion, release or blending authorized.

## 10. Practical deployment implications and K06 review recommendation

- No eligible student warrants a K06 experimental release review under locked thresholds. No diagnostic control materially outperformed all eligible students.
- Feature blocks / teacher availability / student models: compact-only D1/D2 require only clinical_baseline+ECOG compact 30 and no teacher at inference; D3/D4 require full REF_K05_P3 teacher pipeline and more extended modalities. Fixed compact XGBoost models: max_depth=2, 150 rounds, nthread=1; CPU-only; inference on 974 patients is sub-second per model; training tens of seconds per fold including nested teacher. Teacher inference requires complete K05_P3 pipeline (3 components + projection) and ECDF references.
- Native runtime: Uses standard-library/NumPy/pandas/SciPy/XGBoost CPU APIs already present or permitted via Kaggle Native Runtime First registry; leave native base libraries untouched and Kaggle Install dependencies empty where native XGBoost is sufficient (verify against runtime registry before release). Notebook complexity: Compact-only D1/D2 deployment would require modest student source plus compact feature factory/preprocessing/ECDF (~small notebook); D3/D4 require embedding full REF_K05_P3 teacher source/provenance and are materially more complex. No K06 notebook generated in M28.

## 11. Runtime, memory, verification and limitations

- CPU-only campaign wall `294.01 s` (budget 3600 s), peak RSS `1021552` KiB (~`0.974 GiB`; target 2.0 GiB, hard ceiling 10.0 GiB). Stage timings in `reports/m28_runtime_resources.json`.
- Numerical verification 9 checks, failed `[]`, status **PASS**; reference verification **PASS**; teacher cross-fitting **PASS**.
- All committed reports aggregate-only with no patient identifiers; patient-level teacher targets/features/predictions/checkpoints only under ignored `artifacts/m28/`.
- Limitations: exploratory competitive-priority research; shared frozen development folds and historical reuse; fixed-prediction conditional bootstrap excludes refitting/selection uncertainty; registry-only evidence; trial transportability unknown; stresses are registry proxies not real trial outcomes; no clinical or trial performance claim. No K06 notebook generated; no Kaggle execution/submission; confirmation untouched; full 1,146-patient refit not performed. Stop immediately after M28 for Architect review and Owner decision.

# M3 — Censoring-aware evaluation, frozen validation and robustness framework

- Status: **COMPLETE** (awaiting Architect review and Owner authorization before M4)
- Date: 2026-12-22
- Starting accepted checkpoint: `0ece6a817ae3b5203dd169ba62199b5236e7b592` (M2)
- Scope: M3 evaluation infrastructure only. No predictive model was trained, no hyperparameter/feature selection was performed, no confirmation performance was measured, no Kaggle notebook was generated, and no submission was made.
- All evidence is aggregate metadata, synthetic metric verification data and deterministic fingerprints; no patient identifiers or patient-level split assignments are committed.

## 1. Environment and pinned dependencies

- Verified Python `3.13.7`; official metric library `lifelines==0.30.3`, `pandas==2.3.3`, `numpy==2.5.5`, `scipy==1.18.1`.
- Compatibility finding: installing `lifelines==0.30.3` required pandas <3 and resolved `pandas==2.3.3` (downgrade from M1/M2's 3.1.2), with `scipy==1.18.1` and pinned `numpy==2.5.5`; all M1/M2 regression tests remained green under this resolver set (ADR-013).
- Tested installation command in isolated `.venv` Python 3.13.7: `uv pip install --python .venv/bin/python -e ".[test]"` (also verified from a fresh temporary Python 3.13.7 venv: clean install + full suite `60 passed in 14.43 s`, total wall `20.20 s`, peak RSS `188,136 KiB`). No global Python changes were made; `pyproject.toml` pins direct dependencies (`lifelines==0.30.3`, `numpy==2.5.5`, `pandas==2.3.3`, test extra `pytest==9.2.0`).
- Local-First, GPU-Enabled governance remains in force and the validation modules are model-agnostic (CPU-first locally; configurable CPU/GPU model backends later).

## 2. Official competition metric and independent oracle

- Authoritative reference: `lifelines.utils.concordance_index(event_times=event_times, predicted_scores=-prediction, event_observed=event_observed)`.
- Direction: higher prediction means higher progression risk / earlier event (higher prediction = higher progression risk/earlier event; lifelines receives `-prediction`).
- Separate interfaces: `domain_stratified_competition_score` (official equal 50/50 trial+registry; fails explicitly if either stratum is missing or lacks comparable pairs), `registry_concordance_index`/`fold_registry_concordance` (registry-only/fold-level local), `within_study_concordance`, `pairwise_diagnostics`, `comparable_pair_count`, `align_predictions_by_id`, `summarize_repeated_cv`/`repeat_level_registry_summary` (repeat-level) and `paired_fold_deltas` (paired candidate-versus-champion).
- Deterministic verification cases: **21/21 passed**; tolerance `1e-12`.

| Deterministic case | Category | Result |
|---|---|---|
| two_events_different_times_concordant | core_pairs | PASS |
| two_events_different_times_discordant | core_pairs | PASS |
| earlier_event_later_censor | censoring | PASS |
| earlier_censor_later_event | censoring | PASS |
| equal_time_event_and_censor | ties | PASS |
| equal_time_events_excluded | ties | PASS |
| two_censored_observations | censoring | PASS |
| tied_predictions | ties | PASS |
| perfect_and_reversed_ranking | ranking | PASS |
| constant_prediction | ranking | PASS |
| prediction_direction_sign | direction | PASS |
| missing_study_stratum | domain_stratification | PASS |
| stratum_without_comparable_pairs | domain_stratification | PASS |
| invalid_event_indicators | input_validation | PASS |
| non_finite_and_boolean_inputs | input_validation | PASS |
| duplicate_and_mismatched_identifiers | identifier_alignment | PASS |
| patient_row_order_invariance | invariance | PASS |
| within_study_monotonic_transformation_invariance | invariance | PASS |
| equal_50_50_domain_weighting | domain_stratification | PASS |
| comparable_pair_diagnostics_known_example | pair_diagnostics | PASS |
| official_landmark_time_requirement | input_validation | PASS |

- Randomized differential tests: within-study 200/200 evaluated (no-comparable-pair cases=0, failures=0, max |Δ|=0.0); domain-stratified 64/80 evaluated (missing/no-pair cases=16, failures=0, max |Δ|=0.0).
- Edge conventions verified: event/event tied times excluded; event/censor same time comparable with censor as longer observation; censor-before-event not comparable; two censored or equal-event strata have zero admissible pairs and fail explicitly; tied predictions contribute 0.5; missing study stratum or zero-pair stratum fails combined scoring explicitly; constant prediction=0.5; row-order and within-study monotonic transformations invariant; equal 50/50 weighting despite unequal population sizes; invalid event indicators/non-finite/boolean inputs rejected; duplicate/mismatched IDs fail with ID-free messages.

## 3. Frozen confirmation partition (seed 2030, ~15%)

- **Confirmation:** 172 patients; **Development:** 974 patients; target=172 (actual fraction 15.0087%).
- Event/censoring counts: confirmation=91 events / 81 censored; development=515 events / 459 censored.
- Stratification: event_status_x_time_strata; fallback applied=False; comparable pairs confirmation=9500, development=306938.
- Confirmation partition fingerprint: `d91d2c9d56883419ff0a9f81347608498a57df15bb07ec946a118b62ed40dc5e` (SHA-256; membership itself is not committed).

| Event × time stratum | Total | Confirmation | Development | Confirmation fraction |
|---|---|---|---|---|
| event0_100-365 | 95 | 14 | 81 | 14.7368% |
| event0_366-730 | 67 | 10 | 57 | 14.9254% |
| event0_731-1095 | 53 | 8 | 45 | 15.0943% |
| event0_1096-1460 | 77 | 12 | 65 | 15.5844% |
| event0_1461+ | 248 | 37 | 211 | 14.9194% |
| event1_100-365 | 196 | 29 | 167 | 14.7959% |
| event1_366-730 | 186 | 28 | 158 | 15.0538% |
| event1_731-1095 | 119 | 18 | 101 | 15.1261% |
| event1_1096-1460 | 72 | 11 | 61 | 15.2778% |
| event1_1461+ | 33 | 5 | 28 | 15.1515% |

The confirmation partition is reserved before modeling. It was not used for fitting, selection, preprocessing, ensemble weights or routine comparison, and **no confirmation performance measurement has been generated in M3**. A later Architect-authorized locked candidate must be trained without confirmation patients; any final production refit on all 1,146 patients is a separate step and must be reported with its independence limitation.

## 4. Frozen repeated nested cross-validation (development partition only)

- Outer folds: 5 patient-level folds × repeat seeds [2027, 2028, 2029]; inner folds: 3 per outer-training partition; inner seeds derived deterministically by `int.from_bytes(sha256(f'{repeat_seed}:inner:{outer_fold_index}').digest()[:4], 'big')`.
- Stratification: event indicator × five observed-time strata (`>99–365`, `>365–730`, `>730–1,095`, `>1,095–1,460`, `>1,460` days; non-integer day support); fallback to event-only if a nonempty time-stratum cell is below fold count. Actual fallback applied: **False** for confirmation, outer and inner splits.
- Assignment rule: within each stratum, patients ranked by SHA-256 of template digest and assigned round-robin to folds; independent of row order and raw table ordering.

| Repeat seed | Outer fold | Validation n | Events | Censored | Comparable pairs | Cell min–max | Outer-train n | Inner n range | Outer fold fingerprint |
|---|---|---|---|---|---|---|---|---|---|
| 2027 | 0 | 200 | 106 | 94 | 12845 | 6–43 | 774 | 256–261 | `e1d85c95b41efbbc…` |
| 2027 | 1 | 196 | 104 | 92 | 12377 | 6–42 | 778 | 257–263 | `cff7b28abd7cdc07…` |
| 2027 | 2 | 194 | 103 | 91 | 12089 | 6–42 | 780 | 257–264 | `d917d4eb569f57cf…` |
| 2027 | 3 | 192 | 101 | 91 | 11948 | 5–42 | 782 | 257–265 | `f22a65b406ff2bb0…` |
| 2027 | 4 | 192 | 101 | 91 | 11907 | 5–42 | 782 | 257–265 | `35d685484f3995c8…` |
| 2028 | 0 | 200 | 106 | 94 | 12931 | 6–43 | 774 | 256–261 | `fb590502a9c70ae1…` |
| 2028 | 1 | 196 | 104 | 92 | 12452 | 6–42 | 778 | 257–263 | `b7d4eebbb0028388…` |
| 2028 | 2 | 194 | 103 | 91 | 12241 | 6–42 | 780 | 257–264 | `62bc9b1253146464…` |
| 2028 | 3 | 192 | 101 | 91 | 11768 | 5–42 | 782 | 257–265 | `c855b2b150bca848…` |
| 2028 | 4 | 192 | 101 | 91 | 11807 | 5–42 | 782 | 257–265 | `18acbe8d30dcfb24…` |
| 2029 | 0 | 200 | 106 | 94 | 12829 | 6–43 | 774 | 256–261 | `4814c9c6e890bc68…` |
| 2029 | 1 | 196 | 104 | 92 | 12440 | 6–42 | 778 | 257–263 | `2c30b785c62da550…` |
| 2029 | 2 | 194 | 103 | 91 | 12225 | 6–42 | 780 | 257–264 | `1be0b6b64d56e4cc…` |
| 2029 | 3 | 192 | 101 | 91 | 11812 | 5–42 | 782 | 257–265 | `3ee7e81cd592e15b…` |
| 2029 | 4 | 192 | 101 | 91 | 11865 | 5–42 | 782 | 257–265 | `3801041af3f4b4be…` |

- Inner validation folds (45 total across 3 repeats × 5 outer folds): n range 256–265, events range 135–140, comparable pairs range 20935–22665, minimum cell counts 7–8.
- Invariant checks verified and recorded in `m3_fold_manifest.json`: zero train/validation overlap; no confirmation patient in any development fold; every development patient appears exactly once as outer validation per repeat; inner folds partition outer-training patients exclusively and are disjoint from outer validation and confirmation; every outer and inner validation fold has positive comparable-pair support; all statuses are patient-level and linked longitudinal records follow the originating patient; deterministic row-order-invariant regeneration.

| Split component | SHA-256 prefix (full digest in manifest) |
|---|---|
| Confirmation partition | `d91d2c9d56883419ff0a9f81…` |
| Outer repeat seed 2027 | `da8be7afc47b49ed0d0d3fd5…` |
| Outer repeat seed 2028 | `2bd9243731b74d5c49e4bfc6…` |
| Outer repeat seed 2029 | `08aa667153b9ea60f92a1770…` |

All 15 outer-fold and 45 inner-fold fingerprints and full repeat fingerprints are frozen in `reports/m3_fold_manifest.json` and `reports/m3_fold_balance.csv`; raw-data SHA-256 fingerprints for all 19 source CSVs are embedded in the manifest. Patient-level membership is recomputed locally from `data/train.csv` and `configs/m3_validation.json` and is not committed.

## 5. Evaluation reporting methodology and fold isolation

- Primary local selection metric: **mean over repeats of the per-repeat mean of 5 outer validation fold registry C-indices** (`summarize_repeated_cv`). All 15 outer fold C-indices, repeat means, sample standard deviation, range, comparable pairs and pair-count-weighted within-fold sensitivity summary are reported. No global pooled OOF C-index is computed from independently fitted fold models with potentially incompatible risk scales.
- Paired candidate-versus-champion comparison: `paired_fold_deltas` requires matched `(repeat_seed, outer_fold)` keys and reports per-repeat and overall repeat-averaged paired deltas; no empirical improvement thresholds or margins are invented in M3.
- Uncertainty specification: repeated folds overlap and are not independent; appropriate paired patient-level bootstrap protocol predeclared in robustness protocol (stratified by event × time strata; paired identical resampled patient multisets for candidate/champion; duplicate copies clustered under patient IDs; degenerate no-pair replicates skipped and counted; B=2000, seed 3201; limitations documented).
- Fold-isolation infrastructure implemented in `src/novartis_pfs/validation/isolation.py`: partition/disjointness assertions, patient-record association checks, forbidden technical/target feature guard (`USUBJID`, `STUDYTYPE`, `PROGRESS`, `PROGRESSDAY`), outcome-column guard for patient-local aggregation, `FoldIsolationGuard` for fitting callables, and `FoldSafeTransformer` enforcing fit-only-on-training, feature-only inputs, deep-copied state on transform, and no outcome/ID access in transform. Contract tests cover adversarial leakage attempts for imputation, scaling, clipping, rare-category handling, support filtering, supervised selection, tuning/early stopping, representation weights and ensemble weights.

## 6. Refined feature-space governance

- Preserved M2 manifest: `reports/m2_feature_space_manifest.json` (version `m2-feature-manifest-v0.1`, SHA-256 `bb8ac051055134a99ee66b8c0b0c7cd14c3faa7cb47be01c915618a3feb5f979`); M2 registry is unchanged; refinement recorded in `reports/m3_feature_space_refinement.json`.
- **F_SHARED_CORE**: 57 candidate features, excluding explicit acquisition-frequency and record-presence proxies by default; excluded M2 shared proxy entries: prior_systemic_therapy_record_present, prior_radiotherapy_record_present, prior_surgery_record_present.
- **F_SHARED_EXTENDED**: 274 candidate entries = core + additional shared clinical variables + 209 supported main-table acquisition-proxy columns + longitudinal acquisition definitions; all acquisition information remains explicitly flagged.
- **F_REGISTRY**: 26 preserved registry-only candidates; **F_HARMONIZED**: 8 preserved clinically documented transformations.
- All spaces are candidate specifications only, not fitted matrices or demonstrated feature importance; no masked-code mappings inferred and no empirical trial invariance claimed.

## 7. Predeclared cross-domain robustness protocol (not evaluated in M3)

- Protocol status: `predeclared_not_evaluated_in_M3`; `reports/m3_robustness_protocol.json`. All scenarios are outcome-independent, reproducible, use the identical frozen patient-level folds and preserve outcomes/Day-99 boundary. Stress results are registry robustness proxies, never measured trial C-indices.

| Scenario | Title | Outcome use | Status |
|---|---|---|---|
| S01 | Structural ECG incompatibility | none (masking rule fixed by schema/documentation) | predeclared; not run in M3 |
| S02 | Reduced longitudinal availability (deterministic seeded observation removal) | none | predeclared; not run in M3 |
| S03 | Acquisition-proxy sensitivity | none | predeclared; not run in M3 |
| S04 | Unsupported feature and unseen-category handling | none (support discovered from training feature values only, from frozen M2 audit) | predeclared; not run in M3 |
| S05 | Modality dropout scenarios | none | predeclared; not run in M3 |
| S06 | Clinical subgroup robustness (predeclared registry diagnostics) | Only descriptive support counts (events/censored/comparable pairs) for feasibility; no model performance or subgroup selection based on outcomes. | predeclared; not run in M3 |

- **S01**: mask QRSINTERV/PRINTERV and all dependent features; registry training support snapshot QRS nonblank=2163 records/873 patients, PR nonblank=1995 records/815 patients; synthetic test placeholders not used as trial evidence.
- **S02**: deterministic seeded observation removal (seed 3101; retention levels [75, 50]%) on VS/ECG/ECOG/QS1/QS2 using canonical hash ranking; main outcomes untouched.
- **S03**: compare without vs with supported main-table acquisition-proxy columns (count=209) and longitudinal frequency/presence/missingness indicators.
- **S04**: exclude 60 zero-nonzero-support columns (57 complete constant-zero, 3 zero-or-missing slots: SAEHLG_10, SAEHLG_29, SAEHLG_37); treat unseen documented categories as missing/unseen, never mapped.
- **S05**: predeclared whole-modality dropout scenarios: S05a_ecg_absent drops ECG; S05b_qol_absent drops QS1, QS2; S05c_ecg_and_qol_absent drops ECG, QS1, QS2; S05d_longitudinal_absent drops VS, ECOG, ECG, QS1, QS2; S05e_prior_history_absent drops PriorMED, PriorRAD, PriorSUR.
- **S06**: 22 predeclared subgroup definitions (age, menopausal status, initial stage, prior record availability, baseline ECOG, sparse references); 18 meet predeclared support adequacy (n≥100, events≥30, censored≥30, positive comparable pairs) and 4 are descriptive-only/excluded from quantitative promotion criteria: menopausal_missing, initial_stage_missing, baseline_stage_below_IV_sparse, metastatic_no_sparse.

| Subgroup | Family | Patients | Events | Censored | Comparable pairs | Adequacy status |
|---|---|---|---|---|---|---|
| age_group_1 | age | 107 | 60 | 47 | 4001 | eligible_for_quantitative_diagnostic |
| age_group_2 | age | 257 | 159 | 98 | 24417 | eligible_for_quantitative_diagnostic |
| age_group_3 | age | 343 | 189 | 154 | 40475 | eligible_for_quantitative_diagnostic |
| age_group_4 | age | 315 | 151 | 164 | 28907 | eligible_for_quantitative_diagnostic |
| age_group_5 | age | 124 | 47 | 77 | 3335 | eligible_for_quantitative_diagnostic |
| menopausal_pre_peri | menopausal_status | 119 | 68 | 51 | 5212 | eligible_for_quantitative_diagnostic |
| menopausal_post | menopausal_status | 1016 | 532 | 484 | 327824 | eligible_for_quantitative_diagnostic |
| menopausal_missing | menopausal_status | 11 | 6 | 5 | 41 | descriptive_only_excluded_from_quantitative_promotion |
| initial_stage_IV | initial_stage | 393 | 198 | 195 | 46334 | eligible_for_quantitative_diagnostic |
| initial_stage_below_IV | initial_stage | 699 | 390 | 309 | 166630 | eligible_for_quantitative_diagnostic |
| initial_stage_missing | initial_stage | 54 | 18 | 36 | 673 | descriptive_only_excluded_from_quantitative_promotion |
| baseline_stage_below_IV_sparse | baseline_stage_reference | 23 | 2 | 21 | 32 | descriptive_only_excluded_from_quantitative_promotion |
| metastatic_no_sparse | metastatic_reference | 22 | 2 | 20 | 28 | descriptive_only_excluded_from_quantitative_promotion |
| prior_systemic_therapy_record_present | prior_treatment_availability | 622 | 356 | 266 | 135850 | eligible_for_quantitative_diagnostic |
| prior_systemic_therapy_record_absent | prior_treatment_availability | 524 | 250 | 274 | 79015 | eligible_for_quantitative_diagnostic |
| prior_radiotherapy_record_present | prior_treatment_availability | 600 | 332 | 268 | 124116 | eligible_for_quantitative_diagnostic |
| prior_radiotherapy_record_absent | prior_treatment_availability | 546 | 274 | 272 | 89098 | eligible_for_quantitative_diagnostic |
| prior_surgery_record_present | prior_treatment_availability | 725 | 384 | 341 | 172998 | eligible_for_quantitative_diagnostic |
| prior_surgery_record_absent | prior_treatment_availability | 421 | 222 | 199 | 55294 | eligible_for_quantitative_diagnostic |
| baseline_ecog_0 | baseline_ecog | 529 | 271 | 258 | 91501 | eligible_for_quantitative_diagnostic |
| baseline_ecog_ge_1 | baseline_ecog | 471 | 253 | 218 | 69555 | eligible_for_quantitative_diagnostic |
| baseline_ecog_missing_or_ambiguous | baseline_ecog | 146 | 82 | 64 | 7130 | eligible_for_quantitative_diagnostic |

Clean registry CV, stressed registry CV and local unavailable trial performance must be reported separately. No acquisition/domain-shift parameter was estimated from the six synthetic test placeholders.

## 8. Reproducibility commands and evidence paths

```bash
.venv/bin/novartis-pfs m3-freeze --data-root data --reports-dir reports --config configs/m3_validation.json --m2-manifest reports/m2_feature_space_manifest.json
.venv/bin/python scripts/run_m3_freeze.py
.venv/bin/python -m pytest -q
```

Evidence: `reports/M3_validation_framework.md`, `reports/m3_metric_verification.json`, `reports/m3_fold_manifest.json`, `reports/m3_fold_balance.csv`, `reports/m3_confirmation_partition_summary.json`, `reports/m3_robustness_protocol.json`, plus supporting `reports/m3_feature_space_refinement.json`. Config: `configs/m3_validation.json`. Code: `src/novartis_pfs/validation/`.

Measured execution evidence on local host: `m3-freeze` wall 2.57 s, peak RSS 161,800 KiB (artifact generation); full test suite 60 passed in 14.10 s (timed wall 14.50 s, peak RSS 190,208 KiB); fresh isolated clean install + 60 tests 14.43 s suite / 20.20 s total wall, peak RSS 188,136 KiB. All evidence files are deterministic across reruns and contain 0 patient identifiers.

Limitations: no predictive model trained, no OOF predictions or model performance measured, no confirmation access, no trial outcome validation (unavailable locally), no empirical improvement thresholds, no notebook/submission. Repeated folds are dependent; use predeclared paired patient-level resampling with documented limitations. Robustness scenarios remain predeclared and not evaluated until authorized M4+.

Next: await Architect review and Owner authorization before M4. Do not autonomously proceed.

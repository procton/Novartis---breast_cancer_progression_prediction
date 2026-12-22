# M4 — First competitive survival modeling campaign

- Status: **COMPLETE** (awaiting Architect review and Owner authorization before M5)
- Date: 2026-12-22
- Starting accepted checkpoint: `1946fa15e4712a9d0aa60c87bbd1848ccb58fa4a`
- Scope: M4 baseline campaign only. Confirmation partition was not accessed for fitting or performance evaluation; no Kaggle notebook or submission was generated; trial outcomes remain unavailable locally.
- M3 frozen fingerprints, raw-data hashes, split definitions and confirmation partition remain unchanged.

## 1. Environment, dependencies and reproducibility
- Python `3.13.7`, `lifelines==0.30.3`, `pandas==2.3.3`, `numpy==2.5.5`, `scipy==1.18.1`, `xgboost-cpu==3.5.0`.
- Additional modeling dependency pinned: `xgboost-cpu==3.5.0` (CPU build, no GPU/NCCL dependency; `build_info` USE_CUDA=False). Model backend is configurable so future GPU-capable research is not constrained by local CPU availability.
- XGBoost native `objective=survival:cox` verified against installed v3.5.0 and official documentation: positive labels = observed event times, negative labels = right-censored times; predictions are hazard-ratio scale exp(margin) (higher = greater progression risk). Synthetic directional tests verify label convention and risk direction.
- Cox backends: `lifelines.CoxPHFitter` with Efron partial likelihood for ties, Breslow baseline, Newton-Raphson convergence checks; ridge `l1_ratio=0` and Elastic Net `l1_ratio>0` with `penalizer>0`; failed/convergence-warning fits are rejected, not accepted as observations.
- Preprocessing: fresh training-only pipeline per inner config fit and outer final fit; median imputation for numeric missingness, categorical one-hot with training-observed levels and explicit missing indicator where training missing exists, deterministic unseen/missing handling, low-support/constant/duplicate/linearly-dependent filtering, and training mean/std scaling. No zero-fill of missing clinical measurements; no validation/test/confirmation fitting.
- Experiment fingerprint `b86bd9ceb06b28b2f0ee3f85735ecaefa8aa3105861028c932424bba459941bf`; M3 manifest SHA-256 `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`; folds computed this invocation=0, reused valid checkpoints=75; wall time this invocation=5.32 s; checkpoint-summed model fit runtime=698.56 s.
- External GNU time observation of first complete campaign: wall=826.79 s, max RSS=258976 KiB, CPU percent=151.
- Reproducible CLI: `.venv/bin/novartis-pfs m4-campaign --data-root data --reports-dir reports --config configs/m4_baselines.json`; wrapper `scripts/run_m4_campaign.py`; local patient-level OOF predictions and fold checkpoints live only under ignored `artifacts/m4/`.

## 2. Architectural review corrections (F01–F03)
- **F01 metric validation**: predictions reject Boolean values (including mixed/object-typed sequences whenever original scalar types are observable, pandas boolean/object Series and NumPy bool/object arrays) and reject complex values instead of discarding imaginary components; event times also reject complex/Boolean values. Regression tests preserve exact lifelines parity for valid numeric inputs.
- **F02 frozen evaluation completeness**: every model's result set is validated against the authoritative frozen `reports/m3_fold_manifest.json`: exactly 15 outer folds, repeat seeds 2027/2028/2029, fold identities 0–4, matching split fingerprints, sample/event/censor counts and comparable-pair counts; candidate-champion comparisons reject missing, extra or incompatible folds. Frozen split definitions are never regenerated or modified by the experiment runner.
- **F03 strict data separation**: `FeatureDataset` physically separates predictor matrix `X` from `SurvivalTargets`, `PatientAlignment` identifiers (alignment only) and `StudyMetadata` (routing only); model/preprocessing callables never receive an unrestricted raw patient table. `FoldIsolationGuard`/`FoldSafeTransformer` and `GuardedClinicalPreprocessor` enforce training-only fitting, protected outer-validation/confirmation IDs and immutable fitted state; adversarial regression tests cover leakage attempts.

## 3. Feature factory, preprocessing and fold-local implementation
- Raw deterministic features: **F_CLINICAL_BASELINE = 23**, **F_SHARED_CORE_V1 = 68** (23 baseline + 45 longitudinal baseline/latest/valid-change features); all definitions documented in `reports/m4_feature_manifest.json` (version `m4-features-v1`, schema `m4-feature-manifest-v1`).
- F_CLINICAL_BASELINE: age group, menopausal status, ethnicity categorical encoding, initial/baseline stage, time since initial diagnosis (`-STAGEINITDAY`), metastatic/locoregional indicators, masked metastatic-site slots, masked receptor-status categorical slots, histological grade ordinal + explicit unknown flag, supported therapy-class indicators (THERAPY1–4; THERAPY5 excluded zero support). No masked-code mapping inference.
- F_SHARED_CORE_V1 adds shared-core longitudinal ECOG, QS1/QS2, vital signs (including baseline height only), and supported shared ECG measurements; excludes QRSINTERV/PRINTERV and all explicit visit-frequency/table-presence/missingness acquisition proxies. Slopes, interactions, prior-treatment expansions and detailed safety/medical-history encodings deferred to M5.
- Aggregation rules verified: same-day continuous repeats median; conflicting same-day ordinal/categorical measurements ambiguous/missing (never row-order selected); baseline latest valid patient-day <=0 (Day 0 included); latest <=99; change = valid follow-up latest >0 minus baseline requiring both endpoints and distinct days; no extrapolation/future data; one row per patient preserving patients with empty/missing supplementary tables; raw row-order invariant.
- Actual outer-fold preprocessing manifests (feature names, counts, hashes, dropped raw/encoded columns) are recorded for all 75 model×fold fits in `reports/m4_feature_manifest.json`; fitted numeric parameters remain local and are not committed.

| Model | Feature space | Encoded feature min | Encoded feature max | All fits valid |
|---|---|---|---|---|
| B00 | — | 0 | 0 | True |
| B01 | F_CLINICAL_BASELINE | 29 | 32 | True |
| B02 | F_SHARED_CORE_V1 | 110 | 113 | True |
| B03 | F_SHARED_CORE_V1 | 110 | 113 | True |
| B04 | F_SHARED_CORE_V1 | 110 | 113 | True |

## 4. Nested training protocol and hyperparameter selection
- 974 development patients; frozen 5 outer folds × 3 repeats (seeds 2027/2028/2029); 3 inner folds per outer-training partition. Inner selection metric = mean inner-validation registry C-index; tie tolerance `1e-12`; tie-break = lowest simplicity rank (stronger regularization / simpler model first). Outer validation was never used to select a config.
- B00 constant risk has no hyperparameters and produced finite constant predictions on every fold; all 15 outer C-indices equal 0.5 within `1e-12`.

| Model | Description | Space | Library | Selected config counts (15 folds) | Convergence | Active coeff stats |
|---|---|---|---|---|---|---|
| B00 | Constant risk | none | local | {"constant_zero": 15} | ['not_applicable'] | None |
| B01 | Ridge Cox (F_CLINICAL_BASELINE) | F_CLINICAL_BASELINE | lifelines | {"ridge_pen_0.01": 1, "ridge_pen_0.1": 5, "ridge_pen_1.0": 9} | ['converged'] | {"max": 32, "median": 31.0, "min": 29} |
| B02 | Ridge Cox with shared clinical and longitudinal features (F_SHARED_CORE_V1) | F_SHARED_CORE_V1 | lifelines | {"ridge_pen_0.1": 9, "ridge_pen_1.0": 6} | ['converged'] | {"max": 113, "median": 112.0, "min": 110} |
| B03 | Elastic Net Cox (F_SHARED_CORE_V1) | F_SHARED_CORE_V1 | lifelines | {"enet_pen_0.01_l1_0.5": 1, "enet_pen_0.1_l1_0.1": 10, "enet_pen_0.1_l1_0.5": 4} | ['converged'] | {"max": 109, "median": 104.0, "min": 74} |
| B04 | Regularized nonlinear Boosted Cox (XGBoost native survival:cox) | F_SHARED_CORE_V1 | xgboost-cpu | {"xgb_d2_eta0.05_n100_mcw5": 6, "xgb_d2_eta0.1_n150_mcw3": 1, "xgb_d3_eta0.05_n100_mcw5": 8} | ['completed_fixed_rounds'] | None |

## 5. Comparative evaluation (clean registry development CV only)
- Primary metric: mean over repeats of per-repeat mean outer-fold registry C-index (higher better). Sensitivity: comparable-pair-count-weighted within-fold C-index. No global pooled OOF C-index is computed; repeated folds are dependent.

| Model | Space | Primary mean C-index | Pair-weighted sensitivity | Fold SD (ddof=1) | Fold range | Encoded count range | Selected configs | Convergence | Checkpoint fit runtime total (s) |
|---|---|---|---|---|---|---|---|---|---|
| B00 | — | 0.5000 | 0.5000 | 0.0 | 0.5000–0.5000 | 0–0 | {"constant_zero": 15} | not_applicable | 0.02 |
| B01 | F_CLINICAL_BASELINE | 0.6156 | 0.6156 | 0.0247 | 0.5775–0.6659 | 29–32 | {"ridge_pen_0.01": 1, "ridge_pen_0.1": 5, "ridge_pen_1.0": 9} | converged | 30.01 |
| B02 | F_SHARED_CORE_V1 | 0.6222 | 0.6221 | 0.0224 | 0.5930–0.6709 | 110–113 | {"ridge_pen_0.1": 9, "ridge_pen_1.0": 6} | converged | 99.82 |
| B03 | F_SHARED_CORE_V1 | 0.6167 | 0.6166 | 0.0237 | 0.5817–0.6700 | 110–113 | {"enet_pen_0.01_l1_0.5": 1, "enet_pen_0.1_l1_0.1": 10, "enet_pen_0.1_l1_0.5": 4} | converged | 485.50 |
| B04 | F_SHARED_CORE_V1 | 0.6075 | 0.6076 | 0.0260 | 0.5643–0.6444 | 110–113 | {"xgb_d2_eta0.05_n100_mcw5": 6, "xgb_d2_eta0.1_n150_mcw3": 1, "xgb_d3_eta0.05_n100_mcw5": 8} | completed_fixed_rounds | 83.22 |

**Per-repeat means (outer-fold registry C-index)**

| Model | Repeat 2027 | Repeat 2028 | Repeat 2029 |
|---|---|---|---|
| B00 | 0.5000 | 0.5000 | 0.5000 |
| B01 | 0.6208 | 0.6096 | 0.6163 |
| B02 | 0.6253 | 0.6276 | 0.6136 |
| B03 | 0.6187 | 0.6204 | 0.6111 |
| B04 | 0.6188 | 0.6138 | 0.5901 |

**All 15 outer-fold registry C-indices**

| Repeat seed | Outer fold | B00 | B01 | B02 | B03 | B04 |
|---|---|---|---|---|---|---|
| 2027 | 0 | 0.5000 | 0.5908 | 0.5930 | 0.5817 | 0.5984 |
| 2027 | 1 | 0.5000 | 0.6007 | 0.6185 | 0.6174 | 0.6399 |
| 2027 | 2 | 0.5000 | 0.6405 | 0.6709 | 0.6700 | 0.6444 |
| 2027 | 3 | 0.5000 | 0.6659 | 0.6435 | 0.6238 | 0.6385 |
| 2027 | 4 | 0.5000 | 0.6061 | 0.6004 | 0.6006 | 0.5726 |
| 2028 | 0 | 0.5000 | 0.5951 | 0.6116 | 0.6007 | 0.6262 |
| 2028 | 1 | 0.5000 | 0.6221 | 0.6544 | 0.6507 | 0.6302 |
| 2028 | 2 | 0.5000 | 0.6104 | 0.6347 | 0.6170 | 0.6026 |
| 2028 | 3 | 0.5000 | 0.6359 | 0.6211 | 0.6330 | 0.6127 |
| 2028 | 4 | 0.5000 | 0.5847 | 0.6165 | 0.6003 | 0.5973 |
| 2029 | 0 | 0.5000 | 0.6485 | 0.6400 | 0.6237 | 0.5848 |
| 2029 | 1 | 0.5000 | 0.6218 | 0.6067 | 0.6113 | 0.5734 |
| 2029 | 2 | 0.5000 | 0.6214 | 0.5987 | 0.5916 | 0.6232 |
| 2029 | 3 | 0.5000 | 0.5775 | 0.6012 | 0.5942 | 0.5643 |
| 2029 | 4 | 0.5000 | 0.6125 | 0.6216 | 0.6346 | 0.6046 |

## 6. Paired comparisons and patient-level paired bootstrap
- Paired folds require exact key/fingerprint/count matches (F02); no missing/extra/incompatible folds accepted.
- Bootstrap: stratified patient-level resampling within development (event × five time strata), B=2000, seed=3201, common resampled patient multisets across candidates/repeats, within-fold pair structure preserved, fixed OOF predictions only (no model refitting/selection uncertainty).

| Candidate vs champion | Observed paired delta | Bootstrap 95% CI | Bootstrap mean | P(delta>0) |
|---|---:|---|---:|---:|
| B01 vs B00 | 0.1156 | [0.0907, 0.1396] | 0.1157 | 1.000 |
| B02 vs B00 | 0.1222 | [0.0985, 0.1467] | 0.1225 | 1.000 |
| B02 vs B01 | 0.0066 | [-0.0104, 0.0237] | 0.0068 | 0.773 |
| B03 vs B00 | 0.1167 | [0.0932, 0.1397] | 0.1169 | 1.000 |
| B03 vs B01 | 0.0011 | [-0.0135, 0.0156] | 0.0012 | 0.571 |
| B03 vs B02 | -0.0055 | [-0.0140, 0.0030] | -0.0056 | 0.101 |
| B04 vs B00 | 0.1075 | [0.0842, 0.1310] | 0.1077 | 1.000 |
| B04 vs B01 | -0.0080 | [-0.0299, 0.0126] | -0.0080 | 0.234 |
| B04 vs B02 | -0.0146 | [-0.0323, 0.0014] | -0.0148 | 0.041 |

Bootstrap valid replicates=2000, skipped degenerate=0; fixed-OOF resampling excludes refitting/selection uncertainty and cannot remove repeated-fold dependence.

## 7. Robustness evaluation (registry proxies; not trial performance)
- S01/S02/S04/S05 evaluated for B01–B04 on held-out validation records using clean-fitted outer-training preprocessing/model; outcomes unchanged; no preprocessing refit on stressed validation. S03 acquisition-proxy modeling is deferred to M5/M7 and recorded as deferred (not claimed complete).
- No synthetic test placeholders were used for stress parameters or distributions.

| Model | Scenario | Clean primary | Stressed primary | Paired delta (stress–clean) | Fold delta SD | Identical predictions | Invariant required |
|---|---|---:|---:|---:|---:|---:|---|
| B01 | S01 | 0.6156 | 0.6156 | 0.0 | 0.0 | 15/15 | True |
| B01 | S04 | 0.6156 | 0.6156 | 0.0 | 0.0 | 15/15 | True |
| B01 | S02_75pct | 0.6156 | 0.6156 | 0.0 | 0.0 | 15/15 | False |
| B01 | S02_50pct | 0.6156 | 0.6156 | 0.0 | 0.0 | 15/15 | False |
| B01 | S05a_ecg_absent | 0.6156 | 0.6156 | 0.0 | 0.0 | 15/15 | False |
| B01 | S05b_qol_absent | 0.6156 | 0.6156 | 0.0 | 0.0 | 15/15 | False |
| B01 | S05c_ecg_and_qol_absent | 0.6156 | 0.6156 | 0.0 | 0.0 | 15/15 | False |
| B01 | S05d_longitudinal_absent | 0.6156 | 0.6156 | 0.0 | 0.0 | 15/15 | False |
| B01 | S05e_prior_history_absent | 0.6156 | 0.6156 | 0.0 | 0.0 | 15/15 | True |
| B02 | S01 | 0.6222 | 0.6222 | 0.0 | 0.0 | 15/15 | True |
| B02 | S04 | 0.6222 | 0.6222 | 0.0 | 0.0 | 15/15 | True |
| B02 | S02_75pct | 0.6222 | 0.6057 | -0.0164 | 0.0194 | 0/15 | False |
| B02 | S02_50pct | 0.6222 | 0.6062 | -0.0160 | 0.0197 | 0/15 | False |
| B02 | S05a_ecg_absent | 0.6222 | 0.6184 | -0.0037 | 0.0091 | 0/15 | False |
| B02 | S05b_qol_absent | 0.6222 | 0.6198 | -0.0024 | 0.0097 | 0/15 | False |
| B02 | S05c_ecg_and_qol_absent | 0.6222 | 0.6169 | -0.0053 | 0.0124 | 0/15 | False |
| B02 | S05d_longitudinal_absent | 0.6222 | 0.6180 | -0.0042 | 0.0191 | 0/15 | False |
| B02 | S05e_prior_history_absent | 0.6222 | 0.6222 | 0.0 | 0.0 | 15/15 | True |
| B03 | S01 | 0.6167 | 0.6167 | 0.0 | 0.0 | 15/15 | True |
| B03 | S04 | 0.6167 | 0.6167 | 0.0 | 0.0 | 15/15 | True |
| B03 | S02_75pct | 0.6167 | 0.6060 | -0.0107 | 0.0186 | 0/15 | False |
| B03 | S02_50pct | 0.6167 | 0.6088 | -0.0079 | 0.0196 | 0/15 | False |
| B03 | S05a_ecg_absent | 0.6167 | 0.6153 | -0.0014 | 0.0097 | 0/15 | False |
| B03 | S05b_qol_absent | 0.6167 | 0.6180 | 0.0013 | 0.0064 | 0/15 | False |
| B03 | S05c_ecg_and_qol_absent | 0.6167 | 0.6173 | 0.0006 | 0.0108 | 0/15 | False |
| B03 | S05d_longitudinal_absent | 0.6167 | 0.6201 | 0.0034 | 0.0201 | 0/15 | False |
| B03 | S05e_prior_history_absent | 0.6167 | 0.6167 | 0.0 | 0.0 | 15/15 | True |
| B04 | S01 | 0.6075 | 0.6075 | 0.0 | 0.0 | 15/15 | True |
| B04 | S04 | 0.6075 | 0.6075 | 0.0 | 0.0 | 15/15 | True |
| B04 | S02_75pct | 0.6075 | 0.6075 | -4.665e-05 | 0.0088 | 0/15 | False |
| B04 | S02_50pct | 0.6075 | 0.6154 | 0.0079 | 0.0152 | 0/15 | False |
| B04 | S05a_ecg_absent | 0.6075 | 0.6142 | 0.0066 | 0.0124 | 0/15 | False |
| B04 | S05b_qol_absent | 0.6075 | 0.6130 | 0.0055 | 0.0050 | 0/15 | False |
| B04 | S05c_ecg_and_qol_absent | 0.6075 | 0.6222 | 0.0147 | 0.0137 | 0/15 | False |
| B04 | S05d_longitudinal_absent | 0.6075 | 0.6316 | 0.0240 | 0.0220 | 0/15 | False |
| B04 | S05e_prior_history_absent | 0.6075 | 0.6075 | 0.0 | 0.0 | 15/15 | True |

- S01 (ECG QRS/PR structural mask) and S04 (zero-support/unseen handling) and S05e (prior-history tables unused by these feature spaces) are exact invariants across all models; the ECG structural variables were never ingested by the factory.
- B01 clinical baseline does not ingest supplementary tables; its stress scenarios are invariant by construction. B02–B04 show observed registry stress changes under seeded observation thinning and modality dropout; those are registry robustness proxies, not trial C-indices.

**S06 subgroup diagnostics (recalculated on development partition only: n=974):** 22 subgroups; 17 eligible; 5 descriptive-only (age_group_1, menopausal_missing, initial_stage_missing, baseline_stage_below_IV_sparse, metastatic_no_sparse).

| Subgroup | Family | Patients | Events | Censored | Comparable pairs | Adequacy status |
|---|---|---:|---:|---:|---:|---|
| age_group_1 | age | 94 | 52 | 42 | 3044 | descriptive_only_excluded_from_quantitative_promotion |
| age_group_2 | age | 223 | 141 | 82 | 18879 | eligible_for_quantitative_diagnostic |
| age_group_3 | age | 284 | 160 | 124 | 28295 | eligible_for_quantitative_diagnostic |
| age_group_4 | age | 265 | 123 | 142 | 19813 | eligible_for_quantitative_diagnostic |
| age_group_5 | age | 108 | 39 | 69 | 2382 | eligible_for_quantitative_diagnostic |
| menopausal_pre_peri | menopausal_status | 104 | 62 | 42 | 4076 | eligible_for_quantitative_diagnostic |
| menopausal_post | menopausal_status | 860 | 448 | 412 | 234243 | eligible_for_quantitative_diagnostic |
| menopausal_missing | menopausal_status | 10 | 5 | 5 | 31 | descriptive_only_excluded_from_quantitative_promotion |
| initial_stage_IV | initial_stage | 351 | 176 | 175 | 37153 | eligible_for_quantitative_diagnostic |
| initial_stage_below_IV | initial_stage | 574 | 322 | 252 | 112081 | eligible_for_quantitative_diagnostic |
| initial_stage_missing | initial_stage | 49 | 17 | 32 | 597 | descriptive_only_excluded_from_quantitative_promotion |
| baseline_stage_below_IV_sparse | baseline_stage_reference | 21 | 2 | 19 | 30 | descriptive_only_excluded_from_quantitative_promotion |
| metastatic_no_sparse | metastatic_reference | 20 | 2 | 18 | 26 | descriptive_only_excluded_from_quantitative_promotion |
| prior_systemic_therapy_record_present | prior_treatment_availability | 519 | 295 | 224 | 92782 | eligible_for_quantitative_diagnostic |
| prior_systemic_therapy_record_absent | prior_treatment_availability | 455 | 220 | 235 | 61418 | eligible_for_quantitative_diagnostic |
| prior_radiotherapy_record_present | prior_treatment_availability | 498 | 275 | 223 | 84609 | eligible_for_quantitative_diagnostic |
| prior_radiotherapy_record_absent | prior_treatment_availability | 476 | 240 | 236 | 68859 | eligible_for_quantitative_diagnostic |
| prior_surgery_record_present | prior_treatment_availability | 607 | 321 | 286 | 120660 | eligible_for_quantitative_diagnostic |
| prior_surgery_record_absent | prior_treatment_availability | 367 | 194 | 173 | 42504 | eligible_for_quantitative_diagnostic |
| baseline_ecog_0 | baseline_ecog | 452 | 236 | 216 | 68599 | eligible_for_quantitative_diagnostic |
| baseline_ecog_ge_1 | baseline_ecog | 403 | 212 | 191 | 49788 | eligible_for_quantitative_diagnostic |
| baseline_ecog_missing_or_ambiguous | baseline_ecog | 119 | 67 | 52 | 4618 | eligible_for_quantitative_diagnostic |

**Eligible subgroup within-fold C-index summaries (descriptive registry diagnostics only; no raw prediction pooling)**

| Subgroup | B01 | B02 | B03 | B04 |
|---|---|---|---|---|
| age_group_2 | 0.5575 | 0.5808 | 0.5687 | 0.5596 |
| age_group_3 | 0.6283 | 0.6230 | 0.6211 | 0.6082 |
| age_group_4 | 0.6117 | 0.6151 | 0.6076 | 0.5913 |
| age_group_5 | 0.6148 | 0.6760 | 0.6761 | 0.6925 |
| menopausal_pre_peri | 0.5428 | 0.5614 | 0.5374 | 0.5515 |
| menopausal_post | 0.6232 | 0.6276 | 0.6235 | 0.6108 |
| initial_stage_IV | 0.5600 | 0.5823 | 0.5638 | 0.5470 |
| initial_stage_below_IV | 0.6397 | 0.6371 | 0.6387 | 0.6320 |
| prior_systemic_therapy_record_present | 0.6377 | 0.6394 | 0.6421 | 0.6337 |
| prior_systemic_therapy_record_absent | 0.5803 | 0.5924 | 0.5777 | 0.5641 |
| prior_radiotherapy_record_present | 0.6398 | 0.6334 | 0.6360 | 0.6282 |
| prior_radiotherapy_record_absent | 0.5897 | 0.6116 | 0.5973 | 0.5824 |
| prior_surgery_record_present | 0.6324 | 0.6386 | 0.6363 | 0.6310 |
| prior_surgery_record_absent | 0.5896 | 0.5915 | 0.5791 | 0.5630 |
| baseline_ecog_0 | 0.6193 | 0.6325 | 0.6247 | 0.6175 |
| baseline_ecog_ge_1 | 0.6292 | 0.6244 | 0.6194 | 0.6115 |
| baseline_ecog_missing_or_ambiguous | 0.5675 | 0.5640 | 0.5699 | 0.5728 |

## 8. Initial local champion and provisional planning margins
- **Initial local champion: B01** (Ridge Cox (F_CLINICAL_BASELINE)).
- Status: initial_local_champion_selected_pending_architect_review.
- Selection basis: Predeclared cautionary rule: prioritize valid complete evaluation, clean registry primary, paired bootstrap evidence, stability, robustness and simplicity; do not promote a candidate solely for a negligible/unstable local CV improvement below the provisional practical margin or with paired bootstrap CI not supporting improvement. B01 selected as simpler invariant clinical baseline; B02 retained as longitudinal challenger.
- Highest nominal clean primary was B02 (0.622172) vs simpler B01 (0.615587); paired delta=0.006586, bootstrap 95% CI [-0.010358, 0.023669], P(delta>0)=0.7730, fold SD=0.022443, proposed practical margin=0.021259. Because the improvement is below the practical margin, smaller than fold variability, and its paired CI crosses/is near zero, it is not sufficient to promote solely on a negligible/unstable local CV gain.
- B03 clean primary=0.616718; paired delta vs B01=0.001131 (bootstrap 95% CI [-0.013548, 0.015600]); does not provide a clear stable improvement.
- B04 clean primary=0.607538; paired delta vs B01=-0.008048 (bootstrap 95% CI [-0.029871, 0.012647]); does not provide a clear stable improvement.
- B01 vs constant-risk B00: paired delta=0.115587, bootstrap 95% CI [0.090689, 0.139626], P(delta>0)=1.0000 (positive out-of-fold ranking signal).
- B01 uses 23 raw baseline clinical features with 29–32 encoded features, fold SD=0.024703, and is invariant (zero degradation) under all evaluated S01/S02/S04/S05 stress scenarios because it does not ingest supplementary longitudinal tables.
- B02 is retained as the primary longitudinal challenger: nominal primary 0.622172, but its worst evaluated stress delta is -0.016448 under S02_75pct.
- Empirical baseline variability: median fold SD across nonconstant models=0.0242; median paired bootstrap delta 95% CI width=0.0425.
- Proposed practical improvement margin for subsequent milestones=0.0213; proposed robustness tolerance=0.0242. Provisional planning guidance only for subsequent milestones; not an official competition threshold, not retroactive selection, and not a trial-performance claim.
- Confirmation partition was not accessed; no official competition score is claimed; no trial performance is claimed; no notebook or submission was generated.

## 9. Evidence paths and limitations
- Evidence: `reports/M4_baseline_campaign.md`, `reports/m4_model_comparison.csv`, `reports/m4_cv_results.json`, `reports/m4_paired_comparisons.json`, `reports/m4_robustness_results.json`, `reports/m4_feature_manifest.json`, `reports/m4_champion.json`; config `configs/m4_baselines.json`; code `src/novartis_pfs/features/`, `src/novartis_pfs/modeling/`, `scripts/run_m4_campaign.py`.
- Limitations: registry development-only repeated CV; repeated folds dependent; fixed-OOF bootstrap excludes model-refitting/selection uncertainty; no trial outcomes or trial domain-shift validation; S03 deferred; subgroup and stress results are descriptive registry proxies and do not establish clinical utility, causal effects or trial transportability; no empirical thresholds are official competition scores.

Next: await Architect review and Owner authorization before M5. Do not autonomously proceed.

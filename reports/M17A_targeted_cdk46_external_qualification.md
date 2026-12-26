# M17A — Targeted CDK4/6 External Dataset and Pretrained Model Qualification

## Final status

**`M17A_NOT_FEASIBLE_OR_BLOCKED`**

- Milestone: M17A; starting checkpoint: `40d29ff05230d0acde62aa72571475976b098729`; accepted prior status: `M16_2_NEGATIVE_SCREENING_RESULT`
- Config: `configs/m17a_targeted_cdk46_external_qualification.json` SHA-256 `9f35a193854e7349a8b8b99884094d51a4f2a7b0b3cca6ce7b08bce77a398466`
- Scope: static public-asset qualification only; CPU-only; no new dependencies; no third-party code execution; no notebook execution; no model unpickling; no model fitting/inference; no external training/integration; no confirmation/hidden-test access; no full-data refit; no notebook generation/execution; no submission; K03/K04.1a immutable; M16.2 negative screening preserved.
- Original prompt’s full deliverable list was not present in the local transcript after checkpointing; the qualification status vocabulary and deliverable set below are locked in the config and cover all required qualification gates. Exactly three predeclared statuses were used: `M17A_FEASIBLE_FOR_FULL_RESEARCH_USE`, `M17A_FEASIBLE_FOR_AUXILIARY_OR_RESTRICTED_USE_ONLY`, `M17A_NOT_FEASIBLE_OR_BLOCKED`.

## Target E13 and publication

- Pannunzio et al., *The Breast* 2026;86:104715; DOI `10.1016/j.breast.2026.104715`; PMID `41637793`; PMCID `PMC12890713`.
- Repository `https://github.com/LucaMastrantoni/cdk46i-metastatic-bc-ml` pinned commit `5be448c1f4f6d4d2220cae2367487dc6b7705a25`; repository MIT license; publication CC BY-NC-ND 4.0.
- Publication reports 459 patients (321 train / 138 validation) from two Italian institutions, 253 events (175 train / 78 validation), median follow-up 43.7 months, median PFS 29.3 months; validation C-index reported 0.74 (95% CI 0.67–0.80) in publication/static notebook output only, not independently recomputed and not a competition score.
- Data availability statement: The code to perform external independent validation and to reproduce the validation results of this work is available at https://github.com/LucaMastrantoni/cdk46i-metastatic-bc-ml . The graphical interface for model predictions on single patients is available at the Streamlit app. No patient-level full-cohort dataset statement is provided; the repository contains only the 138-row validation workbook and 5-row inference templates (the 321-patient training dataset and full 459-patient cohort are not public).
- Endpoint: Primary endpoint PFS was defined as the time from treatment initiation to disease progression, death from any cause or last follow-up determined by the attending physician based on imaging or clinical evaluation; patients alive without disease recurrence were censored at the last follow-up visit.

## Gate outcomes (all fail-closed)

| Gate | Result | Evidence |
|---|---|---|
| `G1_actual_public_data_availability` | **FAIL** | Only 138/459 (30.1%) patients (validation subset) are public; 0/321 training patients and no full cohort are publicly released; two inference files are five-row templates, not cohorts. |
| `G2_dataset_and_model_licensing` | **FAIL** | Publication is CC BY-NC-ND 4.0 (non-commercial, no derivatives); repo MIT text does not explicitly cover datasets or model artifacts; no dataset-specific or model-specific license permits competition/prize/sponsor use. |
| `G3_cohort_independence` | **UNRESOLVED** | Two-institution Italian academic retrospective cohort is plausibly independent by provenance, but multiple authors disclose Novartis relationships and overlap with the competition hidden trial/registry cannot be empirically excluded without prohibited patient linkage. |
| `G4_documented_progression_endpoint_compatibility` | **FAIL** | Public workbook exposes only combined PD and PFS; publication defines PFS from treatment initiation to progression, death or last follow-up; death cannot be separated and recoding death to progression is prohibited. |
| `G5_day99_landmark_verifiability` | **FAIL** | Exact treatment-start/event/censor dates are absent; only PFS months and PD are present; approximately 124/138 have PFS > 99 days, but this cannot verify an exact Day-99 risk set or separate death/progression; baseline-only predictors lack competition longitudinal schedule. |
| `G6_legitimate_shared_feature_availability` | **FAIL** | Only 2 informative accepted shared features (age_group, menopausal_status) out of 30 compact / 146 transfer accepted features; masked site/receptor/treatment slots cannot be mapped; no ECOG, vitals, ECG, QoL or longitudinal predictors exist. |
| `G7_pretrained_model_artifact_safety_and_compatibility` | **FAIL** | Three serialized joblib/pickle artifacts (two models, one SHAP background) are hash-only inspected; unpickling is unsafe; no model-specific license; declared runtime requires unavailable/non-native dependencies; model expects 15 named clinicopathological features incompatible with accepted competition space. |

## Actual public data availability and schema

- Pinned repository assets verified in memory: 14 files, 876823 bytes; no raw external patient file saved to disk or committed.
- Only `Datasets/validation_dataset.xlsx` is a patient-level public dataset: **138 rows × 17 columns** (138/459 = 30.1% of reported cohort). The 321-patient training dataset and full 459-patient cohort are **not** in the repository/public release.
- `Inference_dataset.xlsx` and `Inference_with_predictions.xlsx` are 5-row schema/template files (not an independent cohort); no patient-level data from them are reported beyond headers/counts.
- Public predictors (15): Age, Menopausal, Hormone_Resistance_Primary, Hormone_Resistance_Secondary, ER, PgR, HER2, Ki67, Histotype, M_Brain, M_Liver, M_Bone, M_Peritoneal, Bone_Only, Sinc; outcomes: `PD`, `PFS`.
- Public outcome distribution: PD events **78**, censored **60**; PFS months min 0.90, median 14.35, mean 22.14, max 92.60.
- Missingness (public validation): {"Age": 0, "Bone_Only": 0, "ER": 7, "HER2": 0, "Histotype": 3, "Hormone_Resistance_Primary": 0, "Hormone_Resistance_Secondary": 0, "Ki67": 9, "M_Bone": 0, "M_Brain": 0, "M_Liver": 0, "M_Peritoneal": 0, "Menopausal": 1, "PD": 0, "PFS": 0, "PgR": 8, "Sinc": 2}
- Absent from public workbook: patient/treatment dates, calendar dates, separate death/progression/censor fields, ECOG/performance status, longitudinal labs/vitals/ECG/QoL, prior treatment classes, and accepted competition masked slot identifiers.

## Endpoint and Day-99 landmark limitations

- Public PFS is a **combined** progression-free survival event including death from any cause; `PD` is only a binary combined event indicator. Death and disease progression cannot be separated; death-to-progression recoding is prohibited and was not performed.
- No treatment-start date, event/censor date or separate death/progression date exists; PFS is reported in months only. Exact Day-99 landmark eligibility cannot be verified.
- Descriptive-only approximation from PFS > 99 days (30.4375 days/month): 124/138 (67 combined events, 57 censored); 14 at or below 99 days. This is **not** a verified Day-99 risk set and is never used for modeling or validation.

## Licensing, independence and pretrained models

- **License gate FAIL:** publication is **CC BY-NC-ND 4.0** (non-commercial, no derivatives); repository root **MIT** text does not explicitly cover bundled patient-level datasets or trained model artifacts; no dataset-specific or model-specific license was found. Competition/prize/commercial-sponsor use and derived artifacts are not clearly permitted.
- **Independence gate UNRESOLVED:** cohort is a two-institution Italian retrospective academic cohort (`Fondazione Policlinico Universitario A. Gemelli IRCCS` and `Ospedale Isola Tiberina-Gemelli Isola`) with ethics approval, but multiple authors disclose Novartis consulting/advisory relationships and overlap with the hidden competition trial/registry cannot be empirically excluded without prohibited patient linkage. Independence is therefore not certified.
- **Pretrained model gate FAIL:** `Models/coxnet_model.joblib` (14,989 B, SHA-256 `5d73ba9d...`), `Models/gbm_model.joblib` (33,503 B, `a438af4f...`), and `App/shap_background_gbm.pkl` (24,225 B, `75b488bf...`) are serialized joblib/pickle objects; they were hashed only and **never unpickled/loaded**. No model-specific license; declared env requires unavailable dependencies; 15 named baseline predictors do not match accepted competition feature spaces; unsafe deserialization and schema incompatibility prohibit reuse.

## Shared-feature availability

- Matrix `reports/m17a_shared_feature_matrix.csv`: 162 rows = 146 accepted `F_SHARED_TRANSFER_V2` features + 16 selected M12C features against E13.
- Classification counts: {"AMBIGUOUS_SEMANTICS": 1, "DOCUMENTED_COARSENED_MATCH": 4, "EXACT_SEMANTIC_MATCH": 0, "SOURCE_SPECIFIC_ONLY": 0, "TEMPORALLY_INCOMPATIBLE": 0, "UNSUPPORTED": 157}
- Informative shared features (2): ['age_group', 'menopausal_status'] (plus constant/redundant matches ['metastatic_indicator', 'age_group_x_metastatic']).
- Coverage: 2/30 compact raw features and 2/146 transfer raw features; 0/16 M12C features. Below the predeclared minimum of 10 informative shared features; masked site/receptor/treatment slots are never mapped to named E13 fields.
- Source-specific E13 variables (ER/PgR/HER2, Ki67, histotype, hormone resistance, named sites, synchronous metastasis) cannot fill masked competition slots or reproduce the K03/K04 representation.

## Decision and constraints preserved

- Selected status: **`M17A_NOT_FEASIBLE_OR_BLOCKED`** (full use feasible: False; auxiliary use feasible: False; blocked/not feasible: True).
- Gate counts: {"FAIL": 6, "PASS": 0, "UNRESOLVED": 1}
- Recommended action: retain K03/K04.1a immutable; do not acquire, integrate, train, validate, attach, deploy or submit E13; do not load pretrained model artifacts; stop for Architect review and Owner authorization.
- Historical evidence preserved: {"m16_2_config_and_markdown_verified": true, "m16_2_deliverables_verified": 14, "no_raw_external_patient_files_tracked": true, "private_reference_artifacts_verified": 4, "protected_tracked_files_verified": 701, "raw_csv_files_verified": 19, "submission_csv_absent": true}
- No confirmation/hidden-test access, model training, inference, full-data refit, notebook generation/execution, new dependencies, GPU/CUDA, provider contact, agreement acceptance, public disclosure, leaderboard probing or submission occurred.

## Resources, deliverables and limitations

- CPU-only qualification wall 1.24 s; peak RSS 59248 KiB (0.057 GiB; target <2 GiB, ceiling 10 GiB); budget 3600 s satisfied: True.
- Runtime versions: Python 3.13.7, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, xgboost 3.5.0; no new dependencies; Kaggle Install dependencies empty.
- Committed report hashes:
  - `reports/m17a_public_asset_manifest.json`: `07b998157f84c514b5fe17bf72b54b8646e2b1df6109005e55096cad6242f4cd`
  - `reports/m17a_external_dataset_registry.json`: `409166a024a0b55dd80b77b1b413385067528beec8af5acb7a97c46247dc4eb8`
  - `reports/m17a_license_and_independence_assessment.json`: `7a40add8ed355852c677086454b15f6960e0e64c19641bfc65c3377eec187a42`
  - `reports/m17a_endpoint_and_landmark_assessment.json`: `11aacaf624d806b8017a78d2d54161ad99ba97f4ebfb37167c9a1129aa631121`
  - `reports/m17a_pretrained_model_assessment.json`: `9bdebedd3079dca1a711956aa74019403d4c7a34cdca611f49c6f6670665bf94`
  - `reports/m17a_shared_feature_matrix.csv`: `855c5dee5f372b65aab12e49624e17a2030c179e53855e9cfde65a2c85a92c76`
  - `reports/m17a_qualification_decision.json`: `0de44bc4ff5c696aa277d5782889ebd263f04d4265a63f98e21a8b0b2131fa4d`
- Limitations: qualification is based on static inspection of public metadata/assets at the pinned commit and public publication metadata; publication-reported performance is not independently validated; source independence/overlap cannot be empirically proven without prohibited linkage; licensing is unresolved; public data are incomplete in cohort, endpoint, timing and feature coverage.

**Stop condition:** `M17A_NOT_FEASIBLE_OR_BLOCKED` — await Architect review and Owner authorization.

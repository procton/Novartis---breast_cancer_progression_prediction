# M17A.1 — Versioned Protocol Reconciliation (does not modify historical M17A files)

- **Date:** 2026-12-26
- **Milestone:** M18A / M17A.1 reconciliation
- **Status:** versioned correction only; historical M17A config, reports and decision are preserved byte-unchanged.

## 1. E13 preservation

E13 (Pannunzio et al. / `cdk46i-metastatic-bc-ml`, pinned commit `5be448c1f4f6d4d2220cae2367487dc6b7705a25`) remains **`M17A_NOT_FEASIBLE_OR_BLOCKED`** for the historical qualification decision and is not authorized for acquisition, integration, model reuse, training, validation, notebook or submission. The corrected record below does not alter that outcome.

E13 remains unqualified because of substantively unresolved, independent gates:

- **Endpoint:** publication/public files expose combined PFS including death or combined PD; death-to-progression recoding is prohibited and the documented-progression endpoint for the competition cannot be verified from the available public file.
- **Day-99 landmark:** date fields are absent in the public validation workbook; exact Day-99 landmark eligibility cannot be verified (descriptive PFS>99-day approximation is not a verified risk set).
- **Feature compatibility:** only two informative compatible shared predictor concepts were available under the project's current spaces (`age_group`, `menopausal_status`), below even the corrected minimum of five; all masked site/receptor/treatment slots and many modalities are unsupported and cannot be mapped.
- **Licensing/independence:** unresolved dataset/model-specific licensing and unexcluded overlap/independence concerns remain unresolved.

## 2. Corrected requirement and partial-availability interpretation

- The original Architect requirement was **at least five informative compatible predictor concepts**, not ten. The historical M17A configuration/report recorded a minimum of 10; that historical record is preserved, but the reconciliation supersedes it for future interpretation.
- Under the corrected minimum of 5, E13 would still fail the feature-compatibility gate because only 2 informative shared predictor concepts were found; the other failing gates independently prevent qualification.
- **Partial public cohort availability is not automatically disqualifying.** The historical M17A public validation workbook contained 138/459 reported patients (30.1%) and no separate training file; partial availability alone is not the reason E13 is blocked. The endpoint, landmark, feature-compatibility and licensing/independence failures are the substantive reasons.

## 3. Sources not assessed due to incomplete original prompt

The original M17A prompt body available in the local session was incomplete, causing E14 and E15 not to be assessed in M17A:

- **E14:** Zenodo record `10055012` — classification **`NOT_EVALUATED`**; adequate existing locally authorized metadata evidence was not available, no new external search or acquisition is performed in M18, and it remains outside authorized patient-level research scope.
- **E15:** Mendeley Data DOI `10.17632/6xhbthd425.1` — classification **`NOT_EVALUATED`**; adequate existing locally authorized metadata evidence was not available, no new external search or acquisition is performed in M18, and it remains outside authorized patient-level research scope.

No broad external-data search is launched; main M18 research is not delayed for these sources. No external patient-level data acquisition, provider contact, license acceptance or pretrained model execution is authorized.

## 4. Preservation

- Historical M17A config/report/Markdown/JSON/CSV files remain byte-unchanged.
- This reconciliation is recorded via `reports/M17A_1_protocol_reconciliation.md` and `reports/m18_strategic_audit.json`; it does not overwrite prior scientific decisions.
- Historical configuration: `configs/m17a_targeted_cdk46_external_qualification.json`; preserved historical reports: `reports/M17A_targeted_cdk46_external_qualification.md`, `reports/m17a_qualification_decision.json`, `reports/m17a_shared_feature_matrix.csv`.

# M23.1 Study-Domain and Observation-Process Audit

Status: **PASS_WITH_UNCERTAINTY_DOCUMENTED** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `c1115d3582020f7c74f61cb33ac10569e98217ccadae2ffaaaf927dd492f0e91` · Fingerprint `484bb7b07e39eaea925fd92917dc2e43b8878b82d50cdd758e6d9191d3e364d6`

## Scope
Structured comparison of observational registry vs interventional trial observation processes using existing official repository documentation, schema, governance, historical aggregate reports and M23.1 temporal audit. No new dataset, no study identity inference, no hidden/trial outcome access. Trial observation process is structurally unobserved locally; all shift directions not established locally are explicitly marked uncertain.

## Modality classifications
| Modality | Classification | Temporal status | Main interpretation |
|---|---|---|---|
| clinical_baseline | SHARED_CLINICAL_CORE | TEMPORALLY_VERIFIED (STAGEINITDAY bound needs defensive validation) | Mostly shared clinical core; distribution shift in case mix, stage, line/setting; direction partly uncertain; no trial labels or trial distributions available locally. |
| ecog | SHARED_BUT_DISTRIBUTION_SHIFTED | TEMPORALLY_VERIFIED (strict Day <=99 and blank rejection) | Expected shared clinical value with potential distribution shift in frequency/severity; direction uncertain locally. Structural availability likely better in trial but unverified. |
| weight_and_vitals | SHARED_BUT_DISTRIBUTION_SHIFTED | TEMPORALLY_VERIFIED | Shared clinical quantities with moderate distribution/cadence shift; direction uncertain. BMI/weight clipping and sensitivity may matter. |
| ecg | PROTOCOL_DEPENDENT_CLINICAL_INFORMATION | TEMPORALLY_VERIFIED (accepted columns); QRS/PR present raw but not loaded in accepted M5 ECG | QTc-related clinical values shared but frequency/protocol-driven; QRS/PR strictly registry-only structural gap, cannot be used by shared model; direction of QTc shift unknown. |
| quality_of_life | PROTOCOL_DEPENDENT_CLINICAL_INFORMATION | TEMPORALLY_VERIFIED (raw days <=99; blank day rejected; all-blank measurement rows ignored) | Cadence and completeness shift likely large; symptom-driven missingness possible; direction of score shift uncertain. |
| prior_therapy_history | REGISTRY_DOCUMENTATION_DEPENDENT | TEMPORALLY_AMBIGUOUS / REQUIRES_DEFENSIVE_VALIDATION (blank timing and associated fields) | Clinical content partly shared, but documentation intensity, class coding, prior-line granularity and timing completeness may shift; direction uncertain. Prior exposure is legitima |
| early_severe_toxicity_ctc | PROTOCOL_DEPENDENT_CLINICAL_INFORMATION | DOCUMENTED_OBSERVATION_WINDOW (aggregate without row-level onset timestamps) | Expected higher documentation completeness in trial but toxicity incidence depends on regimen; direction of count distribution uncertain. Aggregate count no individual timing verif |
| serious_adverse_events | PROTOCOL_DEPENDENT_CLINICAL_INFORMATION | DOCUMENTED_OBSERVATION_WINDOW | Trial may have more complete SAE capture (distribution shift upward) but regimen/severity-dependent; direction uncertain. |
| treatment_management_and_concomitant_history | REGISTRY_DOCUMENTATION_DEPENDENT | DOCUMENTED_OBSERVATION_WINDOW / TEMPORALLY_AMBIGUOUS (AEACNRIB action timing not explicit) | High risk of registry-documentation versus trial-protocol shift; non-clinical acquisition intensity confound; direction uncertain. |

## Clinical baseline and ECOG
Baseline clinical variables are the strongest stable shared signal (registry evidence). ECOG is a legitimate shared clinical longitudinal measurement with expected distribution/cadence shift. Neither requires inference of masked identities.

## ECG and the QRS/PR question
QTc is a shared clinical measurement (with documentation/cadence dependence). `QRSINTERV`/`PRINTERV` exist in raw registry ECG (['main train.csv', 'ECOG.csv', 'VS.csv', 'ECG.csv', 'QS1.csv', 'QS2.csv', 'PriorMED.csv', 'PriorRAD.csv', 'PriorSUR.csv']) but are structurally absent in trial schema/features and excluded from accepted shared spaces. They are genuine registry-only clinical quantities, not merely acquisition proxies. Their use is only defensible inside a separately authorized registry-specialist architecture with exact unchanged trial fallback, after routing compliance and temporal verification.

## Prior history and toxicity/SAE
Prior treatment history, early Grade >=3 toxicity and SAE are clinically meaningful but documentation/protocol dependent. Blank timing rows actually affect accepted development prior features; response/reason timing is ambiguous. CTC/SAE aggregates are organizer-documented observation-window counts without individual onset dates. M22 B02 documented total burden passed standalone mechanism gates with small uncertainty (CI included zero), but no ensemble deployment route passed. These remain promising but not deployment-proven.

## Revisiting acquisition-sensitive exclusions
Acquisition proxies (visit counts, day summaries, record presence, missingness indicators, arbitrary metadata) remain correctly excluded. Clinical quantities that were excluded with them are not all equally tainted: QRS/PR is the clearest legitimate registry-only loss; toxicity burden B02 has already been partially restored through a documented aggregate; prior detail needs temporal defensive validation first; broad MH/CM expansion was negative and remains excluded. A blanket restoration would re-admit documentation-intensity proxies and is not recommended.

## Deliverables
- `reports/m23_1_domain_shift_registry.json`
- `reports/m23_1_modality_transfer_assessment.csv`
- `reports/m23_1_observation_process_audit.md`

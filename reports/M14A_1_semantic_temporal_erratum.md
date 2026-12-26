# M14A.1 — Mandatory Semantic and Temporal Erratum for External E10 Transfer

Date: 2026-12-26 | Version: `m14b-m14a1-erratum-v1` | Milestone: M14B Stage A

This versioned correction report supersedes the relevant M14A proposed mappings and temporal conventions without modifying any historical M14A artifact, config, report or hash. M14A remains archived exactly as committed; all corrections below are applied only in M14B.

## A1. Treatment-start origin reconciliation and landmark recomputation

- E10 ADTTE investigator PFS `AVAL` is recorded in months on the randomization origin: `AVAL*30.4375 = ADT - RANDDT + 1` days to max abs difference **2.27e-13 days** across 590 randomized PFS records. It does NOT equal treatment-start-based duration (max abs difference 7 days because treatment start follows randomization by 0-6 days).
- M14B uses treatment-start origin `T0 = ADT - TRTSDT` (days) and landmark eligibility `T0 > 99`, with residual survival time `T0 - 99`. `T0` range -2.0 to 2185.0 days, median 380.5.
- Nonpositive treatment-start times: **13 randomized subjects** (`T0` values {'-2.0': 1, '-1.0': 6, '0.0': 6}); all were censored before/at first dose and are excluded before the Day-99 landmark. `T0 <= 99` total 59; eligible landmark `T0 > 99` = **531** subjects; residual `T0-99` min 1.0, median 344.0, max 2086.0 days.
- Membership verified rather than assumed: the treatment-start-origin and randomization-origin (`ADT - RANDDT + 1 > 99`) landmark sets are identical (symmetric difference 0) and contain 531 subjects. Residual times shift by 1.0-7.0 days relative to randomization origin; Cox/ranking models depend only on ordering/ties, but Day-99 landmark eligibility must use the treatment-start origin convention.
- Primary cutoff `20250530` and earlier cutoff `20240330` retained; the earlier cutoff is a same-population sensitivity analysis and NOT an independent external validation cohort.

## A2. Endpoint harmonization and censoring conventions

- **Primary endpoint:** documented investigator-assessed progression (`PARAMCD='PFS'`, `RSEVAL='INVESTIGATOR'`, `CNSR=0`, `EVNTDESC='疾病进展(PD)'`) after Day-99 treatment-start landmark. Death without documented progression is NEVER converted into a progression event.
- **Primary 20250530 counts:** landmark n=531; documented progression events 399; death without progression 3 (right-censored at death date `ADT` for the primary documented-progression endpoint); other censored 129. By arm: arm_0: n=270, events=173, death-censored=1, other-censored=96; arm_1: n=261, events=226, death-censored=2, other-censored=33.
- **Sensitivity cutoff 20240330:** landmark n=531; documented progression events 375; death without progression 2; other censored 154. By arm: arm_0: n=270, events=157, death-censored=0, other-censored=113; arm_1: n=261, events=218, death-censored=2, other-censored=41.
- **Last documented progression-free assessment sensitivity (primary cutoff):** censoring non-progression patients at the latest independently recorded progression-free assessment date on or before ADT (`ADSLRS` investigator F_CRDT/F_PRDT/F_SDDT/F_CRPRDT/L_PDELDT) retains 490/531 patients with 399 documented progression events and 91 censored; 41 non-progression patients lacked a valid assessment after Day 99. Because ADSLRS provides first-response dates and a pre-gap assessment date rather than a complete longitudinal assessment schedule, this sensitivity is exploratory and not the primary endpoint.
- **Separate auxiliary endpoints preserved (never mixed into primary):** composite PFS including death 20250530 events/censored = 402/129 and 20240330 = 377/154; OS landmark 20250530 n=582 deaths 182, 20240330 deaths 142.

## A3. Shared-feature mapping corrections

Classifications use `verified`, `conditional` or `rejected`; full machine-readable manifest and classifications are in `reports/m14b_shared_feature_manifest.json`.

| Mapping / concept | Classification | Correction decision |
|---|---|---|
| Age group (`AGE` -> documented bins) | verified | Admitted as `age_group_common`; registry group 5 (>=80) collapsed to 4; no extrapolation |
| Baseline ECOG (`BLECOG` vs `ecog_baseline`) | conditional | Admitted only as common-support binary `ecog_impaired_common` (0 vs >=1); grades 2-4 collapse to 1; target missing fold-local median |
| Histological grade (`MHTOPGR I/II/III`, unknown) | verified | Admitted as `grade_ordinal_common` (1-3; registry grade 4->3) plus explicit `grade_unknown_common` |
| Baseline BMI (`BLBMI` vs `vs_bmi_baseline`) | verified | Admitted as `bmi_common` kg/m^2; clipped to fixed E10 landmark bounds [15.06, 43.26]; missing fold-local median |
| Weight / height | verified but excluded | Exact units verified; excluded from primary strict four-concept representation (reserve only, not used) |
| THERAPY4 = prior adjuvant/neoadjuvant chemotherapy | **rejected** | E10 THERAPY4 is baseline combination chemotherapy; proposed equivalence rejected |
| TFIM / prior-treatment recency | **rejected** | Temporal semantics not identical to accepted prior-medication interval/recency; rejected |
| Recurrent disease = confirmed distant metastasis | **rejected** | Recurrent-or-metastatic trial eligibility is not confirmed distant metastatic disease |
| Baseline/initial stage harmonization | **rejected** | No independent staging date; baseline timing relative to Day-0/treatment start unverified |
| Metastatic site count (`VISMN` vs METALOC sum) | **rejected** | Different anatomical site coverage/taxonomy and range; not interchangeable; no masked code identity inference |
| Named site/receptor/medication/MedDRA/ATC identities to masked competition slots | **rejected** | No masked code identity inference or mapping; strict masked-code policy preserved |

## A4. Strict common representation and deterministic unsupported handling

`M14B_STRICT_COMMON_V1` uses exactly five numeric features in locked order: `age_group_common`, `ecog_impaired_common`, `grade_ordinal_common`, `grade_unknown_common`, `bmi_common`. No treatment-specific toxicity, current-treatment aliases, source-specific clinical variables or acquisition proxies are included. No missingness indicator is used as a predictor. All preprocessing is fitted on the current training partition only (fold-local outer-training for registry; training subset for external CV; final E10 training cohort for frozen external models).

Deterministic handling predeclared before fitting:
- age group 5 (>=80) -> collapse to 4; ECOG grades 2-4 -> impaired binary 1; grade 4 -> 3; BMI outside [15.06, 43.26] -> clip to bounds; missing numeric -> fold-local training median only.
- Documented unknown/unavailable grade -> `grade_unknown_common=1` with ordinal missing (imputed fold-local median), never treated as an ordinal grade.
- Extended stage/metastatic-burden representation: **not admitted** because semantic/temporal compatibility was not established before model evaluation.

Source versus target support quantification:
- Registry 974 development patients: age group 5 = 108; ECOG grades 2-4 = 70 (+ 119 missing); grade 4 = 4 (+ 85 missing/unknown); BMI below/above external bounds = 0/9 (+ 80 missing); patients with any unsupported/clipped category = 175; fully supported complete representation = 608/974.
- E10 531 landmark patients: age groups {'1': 200, '2': 233, '3': 83, '4': 15}, ages min/max 20.0/75.0; ECOG counts {'0': 286, '1': 245}; grade counts {'不详': 230, 'Ⅱ': 183, 'Ⅲ': 117, 'Ⅰ': 1}; BMI summary {'nonmissing': 531, 'missing': 0, 'min': 15.06, 'q25': 22.03, 'median': 24.02, 'q75': 26.56, 'max': 43.26, 'mean': 24.411487758945388}.

Limitations: E10 is a different population (HER2-positive Chinese trial receiving pyrotinib/placebo plus trastuzumab/docetaxel) with a different endpoint censoring process; support overlap does not establish transportability or clinical utility. Aggregate-only; no patient identifiers.

# M19R — Independent data-information audit

## 1. Scope and method

This audit used original documentation, raw schemas, accepted semantic corrections, feature factories/manifests, preprocessing source, historical aggregate evidence, and bounded aggregate diagnostics on the frozen 974 development patients only. No confirmation or hidden-test records were analyzed; no complete-1,146-patient diagnostic was run. M2 counts quoted below are historical aggregate context, not new full-data calculations.

New M19R outputs:

- `reports/m19r_development_diagnostic_results.json` — aggregate pair/normalization/coverage results.
- `reports/m19r_development_feature_coverage.csv` — 291 non-ID/non-routing/non-outcome main-table columns, with aggregate support only.
- `reports/m19r_feature_opportunity_matrix.csv` — prioritized opportunities and negative dispositions.

No outcome-driven individual-feature search was performed. Pair decomposition uses existing verified OOF predictions and is explicitly post-hoc exploratory evidence.

## 2. Information genuinely unavailable

The following must remain unavailable rather than reconstructed:

- exact age and exact dates beyond recorded day fields;
- masked identities for METALOC, RECSTATUS, PTMEDNAM, AEACNRIB, MedDRA SOC/HLG, and ATC categories;
- individual adverse-event grades, onset dates, or event linkage;
- PTMEDNAM class 6 and RADIOLOC category 5 effects, which are unobserved in training;
- THERAPY5 and unsupported CMATC/SAEHLG effects with no nonzero support;
- schema-absent SAEHLG 13/22 and CMATC 65;
- post-Day-99 predictors, temporally masked prior endpoints, or unrecorded response/reason;
- trial outcomes/distributions and external named-to-masked mappings.

M12A.1 corrections are preserved: CTCCOUNT/CTCSOC/CTCHLG **do contain observation-window CTCAE Grade >=3 totals/category counts**. Exact individual grades/onsets/category identities remain unavailable. RADIOLOC labels are explicitly documented (1 nodes, 2 breast, 3 brain, 4 thorax, 5 abdomen, 6 other), but these labels must not be transferred to METALOC or other masked variables. M14A.1 temporal/semantic corrections are also preserved.

## 3. Present but deliberately excluded information

- **QRSINTERV/PRINTERV:** available in registry ECG but documented structurally absent in trial. They are excluded from shared features; only a separately approved registry-specialist architecture could reconsider them.
- **Acquisition features:** table presence, row/day counts, spans, first/last days, record counts, conflict diagnostics, and generic missingness are intentionally isolated because they may encode monitoring rather than physiology.
- **Safety/MH/CM aggregates:** many are acquisition-sensitive and excluded from restricted transfer spaces. M12C later tested richer clinical content with mixed results.
- **AEACNRIB:** codes 1/2 remain anonymous; not used in compact clinical features.
- **QTcF extremes:** retained rather than silently corrected. M5 winsorization sensitivity did not improve the shared-transfer result.
- **Rich prior/toxicity/history coded slots:** implemented in M12C but not accepted into K03/K04 because gains were small, negative, or uncertain.

The distinction matters: these are not missing data; they are deliberate modeling choices that can be reconsidered under a material transfer/routing hypothesis.

## 4. Main-table information families

### Demographics and disease history

AGEGROUP, MENOSTAT, ETHNIC, initial/baseline stage, STAGEINITDAY, META/LOC, HISTGRAD, and AEACNRIB contain baseline prognosis and case-mix information. Current features use age bands, categorical menopausal/ethnicity, stage, metastatic/locoregional indicators, grade/unknown, and elapsed days since initial staging. Exact age is not inferred; elapsed time is not “time to relapse.”

Baseline clinical features dominate M10 grouped permutation sensitivity (mean C drop **0.114991**, positive in all 15 folds). Yet current linear representation is mostly independent slots. Development data contain **15 receptor, 37 metastatic, and 9 therapy joint patterns**, making anonymous joint-pattern encoding a credible underused representation.

### Metastatic sites and receptors

METALOC1–6 and RECSTATUS1–3 are anonymous categories. Current features use independent indicators/categorical slots and site count. No joint site/receptor pattern is explicit. M10 identifies metastatic slots among the largest component importances, so better representation of existing anonymous patterns is more plausible than recovering new fields.

### Current therapy

THERAPY1–4 are supported; THERAPY5 has no nonzero support. Current class indicators/count do not represent the full therapy combination jointly. Associations are prognostic/treatment-selection correlations, never causal treatment effects.

### Grade >=3 toxicity and serious adverse events

Development coverage confirms **317/974 CTCCOUNT-positive** and **149/974 SAECOUNT-positive** patients. All 43 CTC fields have some nonzero support, but many are sparse. Across CTCSOC/CTCHLG/SAESOC/SAEHLG, **35 columns have only 1–4 positive development patients** (1/9/3/22 respectively); four SAEHLG columns have no nonzero support.

Positive totals do not guarantee complete coded detail. Independent sparse slots mix clinical burden, coding breadth, pruning, and numerical instability. M12C coded toxicity showed a small positive but uncertain result (full-15-fold ΔK03 **+0.000470**; M19 B_TOX standalone +0.002275), supporting a prevalence-aware set representation rather than more independent slots.

### Medical history and concomitant medication

Development coverage shows 781/974 MHCOUNT-positive patients; many MH/CM columns are sparse or zero. Coarse M5 medical-history ablation was negative (0.612146), and broad M12C history-medication representation was substantially negative (ΔK03 −0.010078). This is repeated evidence against broader coarse expansion. No additional generic MH/CM slot campaign is recommended.

## 5. Longitudinal and prior tables

Development-only table coverage:

| Table | Rows | Patients | Coverage | Day range |
|---|---:|---:|---:|---|
| ECOG | 3,673 | 891 | 91.48% | 0 to 99 |
| VS | 3,944 | 953 | 97.84% | −75 to 99 |
| ECG | 1,984 | 793 | 81.42% | −236 to 99 |
| QS1 | 1,148 | 763 | 78.34% | −21 to 99 |
| QS2 | 1,147 | 761 | 78.13% | −35 to 99 |
| PriorMED | 984 | 519 | 53.29% | −13,078 to −20 (18 missing start days) |
| PriorRAD | 613 | 498 | 51.13% | −14,534.5 to 8 (20 missing) |
| PriorSUR | 755 | 607 | 62.32% | −16,574 to −5 (5 missing) |

No development supplementary row exceeds Day 99. Absence of a prior record is not confirmed clinical absence.

### ECOG

ECOG is the strongest longitudinal block: M5 B_ECOG 0.626552 versus B01 0.615587 and M10 grouped permutation drop 0.013750. Current features capture baseline/latest/change/best/worst/improved/worsened but not detailed trajectory shape. M8C.4 windows and M16/M16.1 latent models did not establish a survival improvement. Further work should be simpler and measurement-driven, not another generic latent model.

### Vital signs

Current 33 transfer features include levels, changes, slopes, medians, min/max, BMI, and pulse pressure. Many are redundant: development review found 67 feature pairs with |r|≥0.85; weight summaries often correlate >0.99 and weight-change/BMI-change at 0.9965. Compression and coherent same-day summaries are more credible than additional formulas. Mean arterial pressure/shock index/BSA are secondary only after compression.

### ECG

QTCF is approximately determined by QT and RR; QTINTERCAT exactly thresholds QTINTERV; RR and ECG heart rate are near reciprocal identities. Baseline/latest/change triplication does not create independent physiology. A compact cardiovascular representation should retain coherent variables and treat residual discrepancy as data quality, not new clinical signal. QRS/PR remain registry-only.

### QS1/QS2

QoL baseline/follow-up support is limited, especially early windows: M8C.4 SCORE1 baseline 446, W28 68, W56 13, W84 499, and baseline-paired W28 only about four patients. Early trajectory fitting would be driven by imputation and availability. Only a baseline+late-state composite with coherent visit timing and safe absence fallback is defensible. M8C.4 QoL XGB matched +0.006231 with CI [−0.002537,+0.015544] is inconclusive, not proof.

### PriorMED/PriorRAD/PriorSUR

M5 coarse prior medication/radiotherapy had nominal value (0.624400/0.622294 versus B01 0.615587); M10 prior-medication/radiotherapy drops were 0.002730/0.001393. Broad M12C ordered sequences and M19 prior residual correction were negative and absence-sensitive. A small latest documented response/reason/known-end recency interaction with current therapy and early ECOG remains distinct from broad sequence expansion. No treatment-line number, masked identity, or missing endpoint may be invented.

PriorRAD anatomical labels are usable only as documented. Brain and unobserved abdomen are too sparse for reliable separate effects. PriorSUR broad expansion is low priority because M10 permutation was slightly negative (−0.000424).

## 6. Information loss from preprocessing

### Imputation and missingness

Numeric features use training medians; categorical levels/missing indicators are fold-local. There is no blanket zero fill. `clinical_value_focused` retains baseline clinical missing indicators and explicit categorical missing/unseen levels but suppresses generic nonbaseline numeric indicators. Missingness suppression is therefore selective, not absolute. This is appropriate governance but can remove registry signal and does not prove trial robustness.

### Support thresholds

Raw numeric support is based on nonmissing count, not clinically positive count. A numeric count slot with many zeros and only 1–4 positive patients can survive. Encoded support applies to dummy/indicator columns, not arbitrary numeric counts. This creates unstable sparse-slot representations. The remedy is prevalence-aware pooling/set summaries, fitted training-only—not indiscriminate threshold tuning.

### Constant, duplicate, and linear filtering

Constant columns, exact duplicates, low-support indicators, and exact linear dependence are removed. Sequential Gram–Schmidt retains a deterministic order-dependent representative. It does not remove near-duplicates or clinical redundancy. Exact identities removed in production (site count, therapy count, pulse-pressure change) are correct, but many correlated transformations remain.

### Standardization and winsorization

Training mean/std scaling is correct and fold-local. Scaling does not change tree order but is needed for linear models. Winsorization was only a declared sensitivity and did not improve results; there is no basis for routine outlier correction.

### Temporal summarization

Baseline/latest/change rules are temporally valid but lossy:

- different channels can have different “latest” days;
- endpoint slopes do not represent nonlinear shapes;
- ECG and QoL have limited full-trajectory representation;
- min/max/best/worst/median transformations can be nearly duplicates;
- latest-value products would not necessarily describe a simultaneous health state.

M8C.4 fixed-window and M16 latent alternatives show that more elaborate temporal modeling is not automatically better. Compression and coherent alignment should precede any new trajectory model.

### Acquisition exclusion and feature-space restriction

Acquisition restriction protects against a known transfer failure mode but also discards potentially useful registry information. M5 B02 was 0.622172 with M4-compatible/missingness encoding versus 0.616963 clinical-value encoding, showing nominal acquisition-like signal. This is not evidence of physiology or trial transfer. A registry-only specialist would require separate routing/compliance approval; it should not be smuggled back into a shared model.

## 7. Case-mix and censoring information

M19R existing-OOF pair decomposition shows:

- K03 event/event concordance **0.60546**, event/censor **0.68359**;
- 0–180-day gap **0.55920**, >730-day gap **0.70730**;
- within initial stage IV **0.59939**, below IV **0.66587**, cross-stage **0.65079**.

These are material differences hidden by registry-wide C. They suggest that some model gains may reflect broad case-mix/censoring ordering rather than improved within-group prognosis. Future feature evaluation should report within/cross-group, event/censor, and time-gap concordance without turning these post-hoc findings into an unvalidated routing rule.

## 8. Strongest opportunities

1. **Compact anonymous joint baseline patterns** — new structure for the dominant information block; fold-local rare pooling and matched linear controls.
2. **Prevalence-aware masked-set toxicity representation** — addresses sparse independent slots while preserving Grade >=3 semantics and separating documentation.
3. **Case-mix/short-gap objective and diagnostics** — targets a measured weakness rather than another algorithm family.
4. **Longitudinal compression/coherence** — reduces redundancy before more complex temporal learning.
5. **Strict ECDF interpolation and reference sensitivity** — repairs quantified information loss with a small expected but clean effect.
6. **Isolated prior-response/health-state interactions** — narrow alternative to negative broad sequence expansion.
7. **Optional registry-only specialization** — potentially useful but requires explicit STUDYTYPE routing and competition-compliance approval.

## 9. What should not be pursued

- THERAPY5, zero-support CMATC/SAEHLG, PTMEDNAM6, RADIOLOC5, schema-absent slots, exact grades/onsets, or masked identities;
- broader coarse MH/CM counts or generic missingness predictors;
- more ordered prior-treatment sequence features;
- generic joint EB or another latent trajectory family without a measurement-qualified mechanism;
- more vital-sign formulas before redundancy compression;
- direct adoption of public-notebook masked mappings, temporal imputations, or cohort-dependent ranks.

## 10. Limitations

Development-only coverage does not establish trial support or transferability. Pair decomposition is post-hoc and derived from repeatedly analyzed development outcomes; it is not independent validation. Existing correlation/redundancy findings identify information loss, not guaranteed predictive gains. All proposed representations require matched controls, fold-local fitting, and explicit multiplicity discipline in a separately authorized milestone.

# M2 — Data intelligence and feature governance report

- Status: **COMPLETE** (awaiting Architect review and Owner authorization before M3)
- Date: 2026-12-22
- Starting accepted checkpoint: `beccc07bd55d94ee1570f5bb6b0f81c26c1faace`
- Scope: M2 only. No predictive model trained, no feature preprocessing fit, no Kaggle notebook generated, no submission made, no external assets adopted.
- Raw data integrity: 19/19 raw CSV files present with unchanged SHA-256/size manifest (`reports/m2_inventory.json` / `reports/m1_raw_data_manifest.json`); 19/19 hashes reverified unchanged pre/post M2 work.

All statistics below are aggregate training-registry summaries. The six synthetic test placeholder rows are used only for schema/edge-case checks and are excluded from distribution estimates. No individual patient IDs or patient-level derived features are included.

## 1. Computational governance update

**Local-First, GPU-Enabled Development** is integrated into `AGENTS.md`, `docs/ARCHITECTURE.md`, and `docs/DECISIONS.md` (ADR-011). Local CPU/memory limits apply to local execution only and do not preclude investigating advanced architectures that can execute on authorized Kaggle GPUs. CPU/GPU backends remain configurable; reduced-cost local configurations are for preliminary verification and full-capacity configurations are reserved for authorized Kaggle execution. The local repository remains the single source of truth; no Kaggle notebook was generated in M2.

## 2. M1 validation findings corrected and contracts reviewed

- **PROGRESSDAY defect fixed** in `src/novartis_pfs/data/inventory.py`: blank or whitespace-only `PROGRESSDAY` values now trigger `progressday_blank`; non-numeric/non-finite values trigger `progressday_non_numeric`; values <=99 trigger `progressday_le_99`. Every training subject therefore requires a finite numeric `PROGRESSDAY > 99`. Regression tests cover blank and whitespace-only cases.
- **Identifier contract**: nonempty/unique patient-table IDs, 16-character lowercase hex format checked in train/test/supplementary/submission; invalid-format count is 0 in all tables; no IDs are printed in error messages. **Cross-split identifier overlap**: `0` unique IDs (none; no patient-level linkage attempted).
- **Target contract**: train `PROGRESS` 0/1 valid only (606 events, 540 censored, invalid=0); `PROGRESSDAY` finite >99 (min=100.0, max=2515.0, <=99=0); test contains no `PROGRESS`/`PROGRESSDAY` columns.
- **Temporal contract**: all audited main/supplementary feature day columns <=99 inclusive (negative allowed); train feature day `STAGEINITDAY` max=-0.5 with >99 rows=0; no feature values fabricated.
- Inventory rerun: files 19/19, errors=0, warnings=5 (five duplicate-visit-key warnings investigated below).

## 3. Comprehensive patient-level feature audit (all 293 non-target columns)

Per-column audit metadata, semantics, counts, distribution summaries, range checks, support status, cross-domain notes and eligibility are in `reports/m2_feature_audit.csv` (293 rows).

- Missingness pattern counts: `{'complete_with_nonzero': 32, 'constant_zero_complete': 57, 'partial_missing_with_nonzero': 201, 'zero_or_missing': 3}`
- Constant status counts: `{'constant': 61, 'near_constant': 32, 'variable': 200}` (near-constant threshold: top nonmissing value share >= 0.99 and distinct > 1; 32 near-constant columns)
- Support status counts: `{'supported_nonzero': 233, 'unsupported_no_nonzero_support': 60}`
- Preliminary raw feature-space assignment counts: `{'F_REGISTRY': 209, 'F_SHARED;F_HARMONIZED': 22, 'excluded': 62}`
- All-missing columns: 0. Numeric audit: 292 numeric-like columns; non-numeric/non-finite nonblank tokens excluding identifier = 0/0; out-of-documented-range columns = `{}`.

**Zero-support / discrepancy findings**

- 60 columns have zero nonzero training support. They split into:
  - 57 genuinely complete constant-zero columns (no missing entries): `THERAPY5` and 56 `CMATC_*` slots.
  - 3 zero-or-missing columns: `SAEHLG_10, SAEHLG_29, SAEHLG_37` (each observed as blank or literal `0`; not constant-zero complete).
- No column is constant-missing (all-blank). `THERAPY5` is documented as GnRH analogue but has no nonzero training support; report discrepancy and exclude pending review rather than guessing aliases.
- Documented but unobserved training categories: `PTMEDNAM` class 6 and `RADIOLOC` site 5; classes/sites are reported as absent observations, not imputed.
- `CMATC_65` and masked slots `SAEHLG_13`, `SAEHLG_22` are structurally absent from the schema, not all-zero columns.
- `AEACNRIB` is a masked action category with uncertain semantics; deferred to registry-only pending review. `METALOC*` and `RECSTATUS*` are opaque masked slots with no mapping inferred.

Near-constant columns (32): `SAEHLG_2, SAEHLG_4, SAEHLG_8, SAEHLG_17, SAEHLG_19, SAEHLG_23, SAEHLG_32, SAEHLG_36, CTCSOC_13, CTCHLG_3, CTCHLG_17, CTCHLG_20, MHSOC_6, MHHLG_1, MHHLG_2, MHHLG_5, MHHLG_6, MHHLG_9, MHHLG_13, MHHLG_21, MHHLG_26, MHHLG_29, MHHLG_31, MHHLG_33, MHHLG_35, MHHLG_36, MHHLG_39, MHHLG_42, MHHLG_43, MHHLG_45, MHHLG_58, MHHLG_69`.

Clinical semantics and distribution details for each column are in the CSV; no feature was selected using survival outcomes and no association with outcomes was computed in M2.

## 4. Semantic missingness analysis

Aggregate structured audit: `reports/m2_missingness_audit.json`; full count/detail comparisons for `SAECOUNT`, `CTCCOUNT`, `MHCOUNT`, `CMCOUNT` are included there.

**Supplementary-table record coverage (missing whole-table records vs no recorded events)**

| Table | Rows | Patients with records | Patients without records | Coverage |
|---|---|---|---|---|
| VS | 4632 | 1120 | 26 | 97.73% |
| ECOG | 4311 | 1041 | 105 | 90.84% |
| ECG | 2324 | 930 | 216 | 81.15% |
| QS1 | 1336 | 889 | 257 | 77.57% |
| QS2 | 1335 | 887 | 259 | 77.40% |
| PriorMED | 1180 | 622 | 524 | 54.28% |
| PriorRAD | 738 | 600 | 546 | 52.36% |
| PriorSUR | 909 | 725 | 421 | 63.26% |

Absence of a supplementary-table record means no recorded event in that source table, not confirmed clinical absence; collection schedules and recording practices may differ by subject and domain.

**Explicit unknown / not-applicable codes**

- `ETHNIC`: code 97 unknown rows=7, code 98 other rows=30 (not ordinal).
- `HISTGRAD`: code 99 unknown rows=11, blank rows=86 (99 not ordinal).
- `SURGERYRESIDIS`: code 98 not-applicable rows=16, code 99 unknown rows=183, blank rows=11.
- Baseline structural blanks: MENOSTAT=11, STAGEINIT=54, STAGEBSL=10, META=8, LOC=4.

**Counts vs masked detail-slot consistency**

| Count | Positive patients | Positive & all details blank | Positive & no nonzero detail | Zero patients | Zero & any nonblank detail | Zero & any nonzero detail | Detail cols |
|---|---|---|---|---|---|---|---|
| SAECOUNT | 172 | 15 | 18 | 974 | 0 | 0 | 56 |
| CTCCOUNT | 371 | 0 | 1 | 775 | 0 | 0 | 42 |
| MHCOUNT | 918 | 0 | 1 | 228 | 0 | 0 | 96 |
| CMCOUNT | 1053 | 0 | 0 | 93 | 93 | 0 | 69 |

- `SAECOUNT`: positive count without SOC nonzero detail=18, without HLG nonzero detail=32, SOC detail cols=17, HLG detail cols=39.
- `CTCCOUNT`: positive count without SOC nonzero detail=1, without HLG nonzero detail=26, SOC detail cols=17, HLG detail cols=25.
- `MHCOUNT`: positive count without SOC nonzero detail=1, without HLG nonzero detail=26, SOC detail cols=24, HLG detail cols=72.
- `CMCOUNT`: detail cols=69; 93 zero-count patients carry literal `0` in all CMATC slots rather than blank; 56 CMATC slots have no nonzero training support.

**Why positive totals with unavailable coded details are not zero:** `SAECOUNT>0` occurs in 172 patients, but 18 have no nonzero SAE code detail slot and 15 have all SAE detail slots blank. This is consistent with pruned/unavailable coded details: the total count and coded detail availability are distinct missingness layers. Treating blank/zero detail slots as zero events would falsely convert unavailable information into proven absence; blanket zero imputation is prohibited. No pruned code is reconstructed.

**Structural absence / support**: no all-missing columns; 60 zero-only columns (57 complete constant-zero, 3 zero-or-missing); absent columns `SAEHLG_13`, `SAEHLG_22`, `CMATC_65`; documented trial-absent `QRSINTERV`/`PRINTERV`. The synthetic six-row test fixture is not used as evidence of trial support.

**Missing measurements within available records** (blank count/total and patients with table record but no valid measurement):

| Table | Measurement | Nonblank | Total rows | Blank | Blank rate | Patients any | Table patients w/o measure |
|---|---|---|---|---|---|---|---|
| VS | HRTRATE | 3782 | 4632 | 850 | 18.35% | 985 | 135 |
| VS | DIABP | 3742 | 4632 | 890 | 19.21% | 971 | 149 |
| VS | SYSBP | 3742 | 4632 | 890 | 19.21% | 971 | 149 |
| VS | WEIGHT | 4442 | 4632 | 190 | 4.10% | 1114 | 6 |
| VS | HEIGHT | 4491 | 4632 | 141 | 3.04% | 1074 | 46 |
| ECOG | ECOG | 4311 | 4311 | 0 | 0.00% | 1041 | 0 |
| ECG | QTCFTIME | 1680 | 2324 | 644 | 27.71% | 689 | 241 |
| ECG | QTINTERV | 2193 | 2324 | 131 | 5.64% | 883 | 47 |
| ECG | QTINTERCAT | 2193 | 2324 | 131 | 5.64% | 883 | 47 |
| ECG | QRSINTERV | 2163 | 2324 | 161 | 6.93% | 873 | 57 |
| ECG | PRINTERV | 1995 | 2324 | 329 | 14.16% | 815 | 115 |
| ECG | RRINTERV | 1686 | 2324 | 638 | 27.45% | 692 | 238 |
| ECG | EGHEARTRAT | 2258 | 2324 | 66 | 2.84% | 914 | 16 |
| QS1 | SCORE1 | 1308 | 1336 | 28 | 2.10% | 877 | 12 |
| QS1 | SCORE2 | 1336 | 1336 | 0 | 0.00% | 889 | 0 |
| QS1 | SCORE3 | 1335 | 1336 | 1 | 0.07% | 888 | 1 |
| QS2 | SCORE4 | 1333 | 1335 | 2 | 0.15% | 887 | 0 |
| QS2 | SCORE5 | 1327 | 1335 | 8 | 0.60% | 884 | 3 |

- **Temporally masked prior-treatment fields**: PriorMED end blank=54, BRESP blank=747, REAS blank=267, all three blank=30, any of three blank=797; PriorRAD start blank=25, end blank=44; PriorSUR day blank=6, residual blank=11. No future end dates, responses, or reasons are imputed.

## 5. Longitudinal data intelligence (VS, ECOG, ECG, QS1, QS2)

Full aggregate audit with per-measurement distributions, coverage, range checks and proposed policies: `reports/m2_longitudinal_audit.json`. Train registry only.

| Table | Rows | Patients | Coverage | Distinct days | Day range | Patients day<=0 | Patients 0<day<=99 | Patients >=2 days | Same-day extra rows |
|---|---|---|---|---|---|---|---|---|---|
| VS | 4632 | 1120 | 97.73% | 128 | -75.0 to 99.0 | 1088 | 995 | 988 | 0 |
| ECOG | 4311 | 1041 | 90.84% | 100 | 0.0 to 99.0 | 1001 | 930 | 917 | 1 |
| ECG | 2324 | 930 | 81.15% | 152 | -236.0 to 99.0 | 713 | 790 | 697 | 13 |
| QS1 | 1336 | 889 | 77.57% | 89 | -21.0 to 99.0 | 535 | 682 | 442 | 0 |
| QS2 | 1335 | 887 | 77.40% | 90 | -35.0 to 99.0 | 540 | 683 | 443 | 0 |

**Measurement-level availability and candidate aggregations**

| Table | Measurement | Any | Base<=0 | Follow-up | Both | >=2 days | Blank rate | Min | Max | Candidate aggs |
|---|---|---|---|---|---|---|---|---|---|---|
| VS | HRTRATE | 985 | 877 | 877 | 769 | 836 | 18.35% | 41.0 | 140.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| VS | DIABP | 971 | 856 | 876 | 761 | 836 | 19.21% | 42.0 | 136.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| VS | SYSBP | 971 | 856 | 876 | 761 | 836 | 19.21% | 80.0 | 227.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| VS | WEIGHT | 1114 | 1068 | 970 | 924 | 954 | 4.10% | 39.0 | 150.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| VS | HEIGHT | 1074 | 1066 | 954 | 946 | 954 | 3.04% | 142.0 | 198.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| ECOG | ECOG | 1041 | 1001 | 930 | 890 | 917 | 0.00% | 0.0 | 4.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| ECG | QTCFTIME | 689 | 497 | 593 | 401 | 498 | 27.71% | 330.2 | 952.9 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| ECG | QTINTERV | 883 | 660 | 756 | 533 | 660 | 5.64% | 266.0 | 534.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| ECG | QTINTERCAT | 883 | 660 | 756 | 533 | 660 | 5.64% | — | — | baseline_day_le_0, latest_through_day_99 |
| ECG | QRSINTERV | 873 | 649 | 750 | 526 | 649 | 6.93% | 7.0 | 456.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| ECG | PRINTERV | 815 | 599 | 695 | 479 | 597 | 14.16% | 50.0 | 882.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| ECG | RRINTERV | 692 | 497 | 596 | 401 | 498 | 27.45% | 105.0 | 1680.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| ECG | EGHEARTRAT | 914 | 687 | 774 | 547 | 670 | 2.84% | 42.0 | 146.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| QS1 | SCORE1 | 877 | 522 | 674 | 319 | 426 | 2.10% | 0.0 | 100.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| QS1 | SCORE2 | 889 | 535 | 682 | 328 | 442 | 0.00% | 0.0 | 100.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| QS1 | SCORE3 | 888 | 535 | 681 | 328 | 442 | 0.07% | 0.0 | 94.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| QS2 | SCORE4 | 887 | 539 | 683 | 335 | 441 | 0.15% | 0.0 | 85.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |
| QS2 | SCORE5 | 884 | 535 | 681 | 332 | 438 | 0.60% | 0.0 | 100.0 | baseline_day_le_0, latest_through_day_99, change_both_baseline_and_followup, slope_at_least_2_distinct_days |

**Extremes / inconsistencies retained (no correction or fabrication)**

- VS: records with `SYSBP < DIABP`=0; records missing SYSBP or DIABP=890; no nonpositive HRTRATE/DIABP/SYSBP/WEIGHT/HEIGHT values.
- ECG: QTCFTIME>500 ms=32, >600 ms=7; QTINTERV>500 ms=5; QRSINTERV>200 ms=3; PRINTERV>400 ms=2; RRINTERV<300 ms=8; extreme values retained.
- QTINTERCAT threshold alignment: mismatch vs QTCFTIME=66 rows, mismatch vs QTINTERV=0 rows (categories not forced to match documentation; discrepancy reported).
- ECOG: all observed grades within 0–4 (out-of-range=0). QoL SCORE1–SCORE5: all observed values within 0–100 (out-of-range=0).
- QRSINTERV/PRINTERV remain registry-only due documented trial structural absence; ECG QRS/PR nonblank records: 2163/1995.

**Proposed deterministic aggregation policy for later implementation**

- **patient_day_aggregation**: Aggregate repeated same-day records deterministically: median for continuous numeric measures; unique valid category for categorical measures, and missing/ambiguous with conflict flag if categorical values conflict. Never select by row order.
- **baseline_rule**: Baseline = patient-day aggregate on the latest distinct day <=0 (Day 0 included; negative days are prior history). Post-Day-0 observations are never labeled baseline.
- **latest_rule**: Latest = patient-day aggregate on the latest distinct day <=99; timing relative to Day 0 is retained so early post-start values are not confused with baseline.
- **change_rule**: Change = latest <=99 minus baseline <=0 only when both endpoints exist and are valid on distinct days; never impute a missing endpoint and never extrapolate beyond Day 99.
- **slope_rule**: Slope = ordinary least-squares slope over patient-day aggregates with >=2 distinct valid days; no slope when fewer than 2 distinct days; flag sparse support.
- **missingness_rule**: Keep blanks as missing at the data layer; no blanket zero imputation; any later preprocessing is fit inside training folds only.
- **duplicate_policy_reference**: See reports/m2_duplicate_key_audit.json.

## 6. Duplicate-candidate-key investigation

Full aggregate audit and per-table deterministic policies: `reports/m2_duplicate_key_audit.json`. Raw rows are immutable; no records discarded.

| Table | Rows | Duplicate key groups | Extra key rows | Conflicting groups | Exact full-row extra rows | Differing non-key columns (group counts) |
|---|---|---|---|---|---|---|
| ECG | 2324 | 13 | 13 | 13 | 0 | {'EGHEARTRAT': 7, 'PRINTERV': 6, 'QRSINTERV': 3, 'QTCFTIME': 5, 'QTINTERCAT': 2, 'QTINTERV': 8, 'RRINTERV': 3} |
| ECOG | 4311 | 1 | 1 | 1 | 0 | {'ECOG': 1} |
| PriorMED | 1180 | 2 | 2 | 2 | 0 | {'PTMEDENDDAY': 2} |
| PriorRAD | 738 | 78 | 83 | 78 | 0 | {'RADIOENDDAY': 5, 'RADIOLOC': 77, 'RADIOSET': 1} |
| PriorSUR | 909 | 8 | 8 | 8 | 0 | {'SURGERYRESIDIS': 8} |

- Total across five tables: 102 groups, 107 extra candidate-key rows, 0 exact full-row duplicate extra rows.
- **ECG (13 extra rows/13 groups)**: same-day repeated conflicting ECG measurements, no exact full-row duplicates; median for continuous patient-day aggregation, conflicting QTINTERCAT -> missing+flag.
- **ECOG (1 extra row/1 group)**: same-day conflicting ECOG grades (1 vs 2); conflicting patient-day grade -> missing+flag, no row-order pick.
- **PriorMED (2 extra rows/2 groups)**: conflicting PTMEDENDDAY within same patient/PTMEDNAM/PTMEDSTARTDAY; preserve rows, count candidate-key courses, mark ambiguous duration/end missing+flag, never choose by row order.
- **PriorRAD (83 extra rows/78 groups)**: 77 groups differ in RADIOLOC (72 location-only, 5 location+end-day), consistent with multiple anatomical locations/courses on same start day; 1 group differs only in RADIOSET (blank vs 3) and is ambiguous. Preserve multiple-location rows; never collapse by start day.
- **PriorSUR (8 extra rows/8 groups)**: conflicting SURGERYRESIDIS on same surgery day (0/1, binary/99, blank/0); preserve rows; residual indicator only when values agree, otherwise ambiguous/missing+flag.

## 7. Prior-treatment history analysis

Detailed aggregate audit: `reports/m2_prior_history_audit.json`.

| Table | Rows | Patients with records | Patients without records | Coverage | Median rows/patient | Max rows/patient |
|---|---|---|---|---|---|---|
| PriorMED | 1180 | 622 | 524 | 54.28% | 2.0 | 6.0 |
| PriorRAD | 738 | 600 | 546 | 52.36% | 1.0 | 4.0 |
| PriorSUR | 909 | 725 | 421 | 63.26% | 1.0 | 4.0 |

- **PriorMED**: rows=1180, patients=622; PTMEDNAM observed values=['1', '2', '3', '4', '5'] (documented 1–6; class 6 unobserved). PTMEDSET blank=69; PTMEDBRESP blank=747/known=433 rows (patients with known response=264); PTMEDREAS blank=267/known progression-induced code 1 rows=203 (patients=190).
- PriorMED chronology: start blank=25, end blank=54, both endpoints known=1120 rows, known durations=1120 rows (negative=6, zero=62, positive=1052, median=174.5); end<start=6 rows flagged; end>99=0, start>99=0. End/BRESP/REAS masking summary: {'end_day_blank_rows': 54, 'bresp_blank_rows': 747, 'reas_blank_rows': 267, 'end_blank_and_bresp_blank_rows': 45, 'end_blank_and_reas_blank_rows': 33, 'end_bresp_reas_all_blank_rows': 30, 'end_bresp_or_reas_any_blank_rows': 797}. No masked future end/response/reason reconstructed.
- **PriorRAD**: rows=738, patients=600; RADIOSET blank=18; RADIOLOC observed=['1', '2', '3', '4', '6'] (documented 1–6; 5 unobserved). Patients with multiple distinct start days=50, multiple locations=106. Start blank=25, end blank=44, both endpoints known=694 rows, known durations=694 rows (median=37.0), end<start=2 rows flagged; end>99=0.
- **PriorSUR**: rows=909, patients=725; SURGERYDAY blank=6, day range -16574.0 to -5.0; SURGERYRESIDIS rows={'0': 592, '1': 107, '98': 16, '99': 183, '<blank>': 11} (patients with binary residual 0/1=585, 98=16, 99=157, blank=10).
- Time-since-prior-treatment and durations are documented as available only where endpoints are recorded; ambiguous/negative chronology rows are flagged, never repaired or imputed.

## 8. Survival outcome audit and M3 feasibility

Full audit: `reports/m2_survival_audit.json`. All statistics are descriptive train registry summaries; trial outcomes unavailable; no progression probability calibration claim.

- Events: **606** (52.88%); censored: **540** (47.12%); n=1146.

| Distribution | Count | Min | p05 | Median | p95 | Max | Distinct times | Tied days | Extra at tied days |
|---|---|---|---|---|---|---|---|---|---|
| Observed event times | 606 | 100.0 | 123.0 | 553.5 | 1468.5 | 2035.0 | 480 | 104 | 126 |
| Censoring times | 540 | 100.0 | 138.95 | 1424.0 | 2181.05 | 2515.0 | 478 | 56 | 62 |

- Ties: event/event tied day values=104 (extra events=126); censored/censored tied day values=56 (extra censored=62); event/censor shared day values=118 with 286 patients.
- Landmark residual time (PROGRESSDAY-99): min=1.0, median=673.5, p95=1940.5, max=2416.0; all subjects >99 landmark.

**Feasible time strata (recommended five-strata scheme for M3 and descriptive six-strata sensitivity)**

_recommended_five_strata_for_m3 — minimum joint cell=33, min event cell=33, min censored cell=53_
| Stratum days | Patients | Events | Censored | Observed event fraction (descriptive) |
|---|---|---|---|---|
| 100-365 | 291 | 196 | 95 | 67.35% |
| 366-730 | 253 | 186 | 67 | 73.52% |
| 731-1095 | 172 | 119 | 53 | 69.19% |
| 1096-1460 | 149 | 72 | 77 | 48.32% |
| 1461+ | 281 | 33 | 248 | 11.74% |

_descriptive_six_strata — minimum joint cell=7, min event cell=7, min censored cell=53_
| Stratum days | Patients | Events | Censored | Observed event fraction (descriptive) |
|---|---|---|---|---|
| 100-365 | 291 | 196 | 95 | 67.35% |
| 366-730 | 253 | 186 | 67 | 73.52% |
| 731-1095 | 172 | 119 | 53 | 69.19% |
| 1096-1460 | 149 | 72 | 77 | 48.32% |
| 1461-1825 | 152 | 26 | 126 | 17.11% |
| 1826+ | 129 | 7 | 122 | 5.43% |

**M3 feasibility**: Five-fold repeated patient-level validation is feasible on the 1,146 registry subjects. Using five coarsened time strata crossed with event status yields minimum cell counts of 33 events and 53 censored subjects, sufficient to assign >=1 subject per cell per fold with deterministic shuffling and to keep fold sizes near 229. The six-strata descriptive split leaves only 7 events in the longest bin, which is too sparse to recommend as a primary stratification bin without coarsening. Expected per fold: ~229.2 patients, ~121.2 events, ~108.0 censored. Repeated 5-fold patient-level scheme with 3 predetermined seeds is feasible; no final folds created in M2.

**Subgroup stress-test support candidates (descriptive counts only, no model results or outcome-based selection)**

| Subgroup / definition | Patients | Events | Censored | Note |
|---|---|---|---|---|
| age_group_1_lt_50 | 107 | 60 | 47 |  |
| age_group_2_50_60 | 257 | 159 | 98 |  |
| age_group_3_60_70 | 343 | 189 | 154 |  |
| age_group_4_70_80 | 315 | 151 | 164 |  |
| age_group_5_ge_80 | 124 | 47 | 77 |  |
| menopausal_pre_peri | 119 | 68 | 51 |  |
| menopausal_post | 1016 | 532 | 484 |  |
| menopausal_missing | 11 | 6 | 5 |  |
| metastatic_yes | 1116 | 603 | 513 |  |
| metastatic_no | 22 | 2 | 20 | Schema-supported but very small comparison group; interpret support cautiously. |
| metastatic_missing | 8 | 1 | 7 |  |
| initial_stage_IV | 393 | 198 | 195 |  |
| initial_stage_below_IV | 699 | 390 | 309 |  |
| initial_stage_missing | 54 | 18 | 36 |  |
| baseline_stage_below_IV | 23 | 2 | 21 | Baseline stage <IV is very sparse; descriptive support only. |
| prior_systemic_therapy_record_present | 622 | 356 | 266 | Record presence vs absence in source table; absence is not confirmed clinical absence. |
| prior_systemic_therapy_record_absent | 524 | 250 | 274 | No source-table record; collection/missingness proxy, not confirmed absence. |
| prior_radiotherapy_record_present | 600 | 332 | 268 | Record presence vs absence in source table; absence is not confirmed clinical absence. |
| prior_radiotherapy_record_absent | 546 | 274 | 272 | No source-table record; collection/missingness proxy, not confirmed absence. |
| prior_surgery_record_present | 725 | 384 | 341 | Record presence vs absence in source table; absence is not confirmed clinical absence. |
| prior_surgery_record_absent | 421 | 222 | 199 | No source-table record; collection/missingness proxy, not confirmed absence. |
| baseline_ecog_0 | 529 | 271 | 258 | Baseline = latest distinct ECOG day <=0; ambiguous same-day conflicts excluded; descriptive support only. |
| baseline_ecog_ge_1 | 471 | 253 | 218 | Baseline = latest distinct ECOG day <=0; ambiguous same-day conflicts excluded; descriptive support only. |
| baseline_ecog_missing_or_ambiguous | 146 | 82 | 64 | No unambiguous baseline ECOG observation at Day <=0. |

Structural robustness stress definitions recommended for M3: mask QRSINTERV/PRINTERV; exclude unsupported zero-support fields; compare clinical baseline vs monitoring/missingness/additional count-code features; evaluate fixed missingness/availability scenarios; report paired fold/repeat deltas, never a measured trial C-index. Crude observed event fractions above are descriptive only and are not calibrated future progression probabilities.

## 9. Cross-domain feature governance

Preliminary registry: `reports/m2_feature_space_manifest.json`. All candidates are preliminary and unimplemented; no features were fitted, selected against outcomes or evaluated on test placeholders.

- Candidate feature entries: F_SHARED=60, F_REGISTRY=26, F_HARMONIZED=8.
- Raw-column space assignment: `{'F_REGISTRY': 209, 'F_SHARED;F_HARMONIZED': 22, 'excluded': 62}`.
- Structural incompatibilities: `QRSINTERV`/`PRINTERV` documented trial-absent (registry training support: QRSINTERV 2163 nonblank records/873 patients; PRINTERV 1995 records/815 patients); schema-absent `SAEHLG_13`, `SAEHLG_22`, `CMATC_65`; 60 zero-support columns excluded (THERAPY5 plus 59 other fields: 56 CMATC_* and 3 SAEHLG_*); synthetic test placeholders never used for trial distribution/performance.
- Acquisition-pattern proxies flagged: 268 main columns (counts, masked safety/medical/concomitant-medication code slots and AE action category) plus longitudinal observation-frequency/missingness indicators. Warning: Measurement-frequency, observation-span, missingness and medical-record count/code indicators may reflect acquisition/monitoring intensity rather than stable clinical risk; keep flagged, separate and stress-tested, never treat automatically as stable clinical predictors.
- Key uncertainties: no trial outcomes; trial collection schedules/missingness may differ structurally; masked codes remain opaque; QTINTERCAT alignment discrepancy reported without forcing; feature spaces require M3/M5 validation including structural masking and missingness sensitivity.

## 10. Reproducibility, commands, and limitations

Commands (tested in `.venv` Python 3.13.7):

```bash
.venv/bin/novartis-pfs audit-m2 --data-root data --reports-dir reports
.venv/bin/python scripts/run_m2_audit.py
.venv/bin/python -m pytest -q
```

Artifacts: `reports/M2_data_intelligence.md`, `reports/m2_feature_audit.csv`, `reports/m2_missingness_audit.json`, `reports/m2_longitudinal_audit.json`, `reports/m2_duplicate_key_audit.json`, `reports/m2_survival_audit.json`, `reports/m2_feature_space_manifest.json`, plus supporting `reports/m2_prior_history_audit.json` and `reports/m2_inventory.json`.

Limitations: M2 audits are aggregate and descriptive on the registry training split only; no predictive model, survival model, feature implementation/preprocessing fit, OOF validation, Kaggle notebook or submission was produced. Trial outcomes and trial population distributions are unavailable locally; trial performance remains unmeasured. Six test rows are synthetic schema fixtures only and were excluded from all distribution/performance estimates.

Next: await Architect review and Owner authorization before M3 (metric and validation infrastructure); do not autonomously proceed.

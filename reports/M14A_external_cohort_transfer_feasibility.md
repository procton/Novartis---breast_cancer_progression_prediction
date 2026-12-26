# M14A — Independent External Cohort Acquisition and Transfer Learning Feasibility

Date: 2026-12-26 | Milestone: M14A | Status: **COMPLETE locally — bounded private feasibility inspection only (no model training)**

- Starting checkpoint: `9d50c54144dda27fb528782b7bc2b97dc3fcbec6`
- Locked config: `configs/m14a_external_transfer_feasibility.json` SHA-256 `b6be53caf263ea25b6acfd8c68f279d2d494c282a9a00d9af17d22c56046aecf`
- Stop condition: **`M14A_DIRECT_TRANSFER_FEASIBLE`**
- CPU-only; no GPU/CUDA, no new dependencies, no predictive model training/evaluation, no confirmation or hidden-test access, no full-data refit, no notebook generation/execution, no submission, no provider/organizer contact, no public disclosure, no additional agreement accepted, no patient linkage/re-identification. K03 and K04.1a remain immutable.

## 1. Compliance, license, access and independence gates

All three Owner-authorized sources E10–E12 passed source-specific metadata/license/access/independence gates before any private feasibility file inspection; previously blocked M12A external sources were not revisited.

| Source | DOI/version | License | Access | File count / bytes | Gate |
|---|---|---|---|---:|---|
| `E10_PHILA_PYROTINIB_HER2_MBC` | `10.17632/62224ppy2z.1` v1 | CC BY 4.0 | public open, no account/agreement | 10 / 296058880 | PASS |
| `E11_TDXd_REAL_WORLD_HER2_MBC` | `10.17632/njtcwdd5px.1` v1 | CC BY 4.0 | public open, no account/agreement | 1 / 37156 | PASS |
| `E12_MARIBOR_EHR_RECURRENCE` | `10.5281/zenodo.20392055` v1 | CC BY 4.0 | public open, no account/agreement | 1 / 858779 | PASS |

- CC BY 4.0 permits sharing, adaptation and commercial use with attribution; attribution notices and competition disclosure/license obligations are recorded in `reports/m14a_license_and_independence_assessment.json` and `reports/m14a_external_dataset_registry.json`.
- Public APIs and file downloads required no login, click-wrap acceptance, provider contact or additional agreement; no raw patient-level external files are committed, only aggregate metadata/hashes.
- Source-level independence: E10 (Chinese PHILA phase III sponsor Jiangsu Hengrui; HER2+ MBC pyrotinib/trastuzumab/docetaxel), E11 (Zhejiang hospitals HER2+/HER2-low MBC T-DXd retrospective), E12 (Slovenian single-institution early breast cancer surgical EHR) are distinct from the Novartis competition registry/interventional trial; no patient-level linkage or hidden-cohort matching attempted.

## 2. Acquired assets and integrity verification

- Total verified private files: **12**; total bytes **296954815**; stored only under ignored `experiments/local/m14a/`.
- Publisher checksums (Mendeley SHA-256 for 11 files; Zenodo MD5 for `data.zip`) and local SHA-256/MD5 matched 100%; metadata snapshots retained locally only.
- E10: 10 SAS7BDAT files (ADSL, ADTTE 2024/2025, ADSLRS 2024/2025, ADAE 2024/2025, ADCM 2024/2025, ADEX); parsed with pandas 2.3.3 native SAS reader; no dependency blocker.
- E11: `data.xlsx` 37,156 B, 3 sheets (`All patients` 118×30, `Brain metastases` 43×5, `Liver metastases` 50×5); parsed with existing stdlib XLSX parser; subgroup IDs all overlap main cohort.
- E12: `data.zip` 858,779 B; 25 archive files including `data/data.csv` 2,064×39, README, notebooks and aggregate outputs; no dependency blocker.

## 3. Source-specific schema, temporal integrity and harmonization findings

### E10 — PHILA phase III randomized trial (highest priority; Category A direct)
- ADSL: 798 rows / 300 columns; 590 randomized full-analysis subjects (297 pyrotinib, 293 placebo) and 208 excluded non-randomized screen failures. ADTTE: 3,410 rows / 590 subjects (PFS, MPFS, OS, DOR across assessors); ADSLRS response table post-baseline/outcome-derived; ADAE/ADCM/ADEX treatment-period/post-outcome tables with baseline prior-history exceptions.
- Treatment start: per-patient TRTSDT verified 590/590; randomization STARTDT=RANDDT all 590; TRTSDT delay after randomization 0–6 days (325/246/14/4/1 for 0/1/2/3/6 days); ADT time formula matches AVAL*30.4375 to ~2e-13 days; treatment-start-relative Day-99 landmark computed directly from TRTSDT.
- Outcome separation verified: investigator PFS `EVNTDESC='疾病进展(PD)'` vs `'无疾病进展的死亡'` separately recorded; death is never recoded as progression. Censoring includes new anticancer therapy, missing assessments, ongoing follow-up and study termination. 2025 cutoff has more mature follow-up (399 vs 375 documented progression events in landmark; OS deaths 186 vs 146).
- Rejected as baseline predictors: all ADTTE outcomes; ADSLRS response/outcome dates (F_PDDT/F_CRDT/F_PRDT/F_SDDT/F_CRPRDT/F_ANTIDT/F_DUSTDT/L_PDELDT); ADSL end-of-study/death/treatment-stop fields; ADEX exposure; ADAE/ADCM post-Day99 and treatment-period fields. Ambiguous dates rejected: `RELRANTM` unit/negative value not equivalent to STAGEINITDAY; `RCULD` prior recurrence; `DXENDT` is docetaxel stop (post-baseline, not diagnosis).
- Shared pre-landmark harmonization (531 landmark): age group (531), ECOG baseline (531, exact), histologic grade known (301) + explicit unknown (230), baseline AJCC stage (528; stage I aggregate caveat), initial stage (517), metastatic site count (531; count only, no masked site identity mapping), weight/height/BMI (531 exact after height unit conversion), prior chemotherapy category (531; 256 yes), prior treatment-free interval TFIM (238). Prior endocrine captured only as free-text drugs without standardized SERD/NSAI/SAI class; prior radiotherapy/surgery history tables absent; repeat ECOG/vitals/labs/QoL/ECG absent. Early Grade≥3 AE count through Day99 available (429/531 subjects; 1,501 events) but treatment-specific and not a deployed K03/K04 shared feature.
- Source-specific treatment differences preserved: HER2-positive MBC, pyrotinib/trastuzumab/docetaxel vs competition ribociclib-based advanced breast cancer; no pooling/relabeling.

### E11 — T-DXd real-world observational cohort (Category C auxiliary representation/prognostic)
- Workbook: 118 mBC patients (61 HER2-positive/57 HER2-low), baseline age/ECOG (only 1–2)/HR/HER2/named sites/surgery/radiotherapy/prior anti-HER2 ADC/line/regimen; treatment-start T-DXd dates all 118; follow-up time all 118 (98 >Day99).
- Outcome integrity limitation: progression status recorded only 70/118 (68 documented progression yes, 2 explicit no, 48 blank = 40.68%); PFS/date only for 68 progressors; 7 progressions ≤Day99 days; 1 of 68 date-vs-PFS inconsistency (2.633 months); 48 blanks not assumed censored. Complete-status Day99 landmark = 63 (61 events, 2 censored), insufficient/fragile; illustrative only if blanks assumed censored gives 94 (61 events/33 censored), unverified and not used for qualification.
- Rejected as baseline: progression/PFS/dates, follow-up/last date, response measurements (brain/liver baseline/best response), T-DXd treatment duration, treatment-related AEs/ILD (post-baseline; mild/severe text not CTCAE Grade≥3 count). Named metastatic sites/receptors/treatments not mapped to masked competition codes.

### E12 — Maribor EHR recurrence dataset (Category C auxiliary representation/prognostic)
- 2,064 surgical breast cancer patients, 39 columns: 115 recurrent (5.6%) / 1,949 non-recurrent (94.4%); surgery years 2014–2025 only; exact dates/direct identifiers removed/generalized; README explicitly warns non-recurrent does not mean confirmed lifetime recurrence-free and prohibits re-identification.
- Endpoint/timing blocker: no recurrence time, no last-follow-up/censoring time, no treatment-start date, no death separation; binary recurrence cohort cannot be converted to survival event or artificial censoring time. Baseline pathology features exist (age group exact-bin coarsened match, grade G1–G3, named ER/PR/HER2, tumor size, nodes, therapy types, radiotherapy context, T/N/M mostly incomplete) but no ECOG/vitals/longitudinal data; useful only as Category C auxiliary representation/prognostic context.

## 4. Shared-feature matrix

- `reports/m14a_shared_feature_matrix.csv`: **486 rows** across all 146 accepted `F_SHARED_TRANSFER_V2` features (covers COMPACT 30 raw features too) plus 16 selected accepted M12C toxicity/prior/history representatives, for E10/E11/E12.
- Classification counts by source: `E10_PHILA_PYROTINIB_HER2_MBC`: AMBIGUOUS_SEMANTICS=2, DOCUMENTED_COARSENED_MATCH=18, EXACT_SEMANTIC_MATCH=4, SOURCE_SPECIFIC_ONLY=6, TEMPORALLY_INCOMPATIBLE=1, UNSUPPORTED=131; `E11_TDXd_REAL_WORLD_HER2_MBC`: AMBIGUOUS_SEMANTICS=3, DOCUMENTED_COARSENED_MATCH=3, EXACT_SEMANTIC_MATCH=1, SOURCE_SPECIFIC_ONLY=13, UNSUPPORTED=142; `E12_MARIBOR_EHR_RECURRENCE`: AMBIGUOUS_SEMANTICS=3, DOCUMENTED_COARSENED_MATCH=3, SOURCE_SPECIFIC_ONLY=7, TEMPORALLY_INCOMPATIBLE=12, UNSUPPORTED=137
- Masked competition METALOC/RECSTATUS/PriorMED/MedDRA/ATC codes are never mapped to named external variables; post-Day99 and outcome/response fields excluded from pre-landmark predictors; treatment/outcome semantics kept separate across sources.

## 5. Endpoint qualification and actual eligible counts

| Source | Primary qualification | Key eligible counts |
|---|---|---|
| E10 | **Category A direct landmark survival** (+ Category B auxiliary PFS/OS) | 798 ADSL → 590 randomized → 531 Day-99 landmark → **399 documented PD events** primary 20250530 (375 sensitivity 20240330); 132 censored for documented-progression endpoint incl 3 death-without-progression separate; composite PFS incl death 402 events/129 censored; 2024 cutoff 375/156 with 2 death separate. |
| E11 | Category C auxiliary representation/prognostic | 118 → 70 recorded status (68 PD/2 no) → 63 complete-status landmark (61 PD events/2 censored); 48 blank status (40.68%); conditional B only if publisher clarifies blank=censored; not primary survival training. |
| E12 | Category C auxiliary representation/prognostic | 2,064 (115 recurrent/1,949 non-recurrent); **0 patients with verified survival/censoring time**; no A/B qualification. |

- E10 landmark waterfall primary 20250530: excluded 59 before/on Day99 (28 documented PD, 3 death without PD, 28 censored); minimum treatment-start-relative landmark time 101 days. 7 randomized subjects with nonpositive treatment-start times were all early censored and excluded before landmark.
- Death-without-progression policy: preserved separately, censored for documented-progression endpoint; never recoded as progression; composite PFS retained only as distinct auxiliary Category B endpoint.

## 6. Proposed M14B transfer-learning protocol (prepared only; NOT executed)

- Proposal status: **`PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED`**; no model training/fine-tuning/evaluation occurred in M14A.
- Primary source E10 (20250530 documented progression; 20240330 sensitivity; composite PFS/OS separate auxiliary settings); optional E11/E12 Category C representation/prognostic branches only if separately authorized.
- Shared reduced representation: age_group, ecog_baseline, histologic_grade_ordinal/unknown, stage_baseline_iv_binary, metastatic_site_count, baseline weight/height/BMI, prior chemotherapy category, optional treatment-free interval; all mappings explicit and masked codes unmapped. Every transfer candidate has matched registry-only controls on the same reduced representation.
- Five proposed experimental families: external-source-only prognostic model; transfer score as auxiliary registry feature; prior-centered regularization; shared representation with source-specific separate outcome heads; auxiliary-task pretraining + registry-only adaptation. All evaluated on frozen 974-patient M3 development partition / 15 folds; confirmation 172 never reopened; paired bootstrap B=2000 seed=3201; no external metric treated as competition trial performance.
- Detailed protocol, candidate designs, gates, controls, source internal CV/site holdout and resource constraints in `reports/m14b_proposed_transfer_protocol.json`.

## 7. Resources, verification and decision

- Fresh CPU-only feasibility inspection wall `15.96 s` (within 7200 s budget), process peak RSS `920700 KiB` (~0.878 GiB; target 2 GiB/hard 10 GiB), no GPU/CUDA, no new dependencies; Python 3.13.7/numpy 2.5.5/pandas 2.3.3/scipy 1.18.1/xgboost 3.5.0.
- Protected historical evidence/raw CSVs verified unchanged; all external raw files remain ignored under `experiments/local/m14a/`; committed M14A reports are aggregate-only with no patient identifiers.
- **Stop condition: `M14A_DIRECT_TRANSFER_FEASIBLE`**
- Recommendation: Architect review of E10 direct feasibility and the proposed M14B protocol; separate Owner authorization required before any external-data training/pretraining. Do not automatically promote, generate notebook, refit full 1,146 patients, reopen confirmation or submit.

# M5 — Advanced Feature Engineering and Signal Discovery

- Status: **COMPLETE** (awaiting Architect review and Owner authorization before M6)
- Date: 2026-12-22
- Starting accepted M4 checkpoint: `a37a0e027be0d7fdf448bf13f5d154b6b1499699`
- Scope: M5 staged feature-engineering campaign only. No confirmation-partition access, no Kaggle notebook, no submission, no M6 progression, and no trial-performance claim.

## 1. Frozen contracts, data integrity and reproducibility
- Frozen M3 manifest SHA-256 `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`; development partition 974 patients; all complete candidates have exactly 15 valid outer folds (3 repeats × 5 outer folds × 3 inner folds).
- Reserved 172-patient confirmation partition untouched for fitting, preprocessing, selection and evaluation; no surrogate trial score is computed locally.
- Verified M4 reference checkpoints were reused only after checksum/fingerprint validation and deterministic outer refit reproduction (max prediction difference recorded per fold in `reports/m5_cv_results.json`); M4 artifacts remain unmodified.
- Python `3.13.7`, `lifelines==0.30.3`, `pandas==2.3.3`, `numpy==2.5.5`, `scipy==1.18.1`, `xgboost-cpu==3.5.0`; feature factory `m5-features-v1`, preprocessing `m5-preprocessing-v1`, runner `m5-experiment-v1`.
- Experiment fingerprint `58045279325209fba93e8b21fdcd45e8199f656de0d0cbb93933986d1a8691c6`; folds computed this run=0, M5 cached checkpoints reused=390, M4 reference folds materialized=0; wall this run=12.28 s; total process wall=25.58 s; ru_maxrss=370496 KiB; user=81.92 s; sys=0.37 s.
- Measured first complete 390-fold campaign resource observation (GNU time): wall=1479.83 s, user=3001.5 s, sys=2.66 s, CPU=203%, max RSS=389808 KiB; the invocation completed all folds/checkpoints and hit a fixed report-generation bug at final report writing (see resource observation provenance), after which cached checkpoint aggregation regenerated evidence without refitting.
- Reproducible CLI: `.venv/bin/novartis-pfs m5-campaign --data-root data --reports-dir reports --config configs/m5_feature_engineering.json`; wrapper `scripts/run_m5_campaign.py`; patient-level OOF predictions/checkpoints/fitted parameters remain only under ignored `artifacts/m5/`.

## 2. Missingness governance and preprocessing policies
- **m4_compatible**: Exact M4-compatible encoding unchanged for reproducibility of M4 B01/B02. Numeric indicators: all_raw_features_when_training_missing; categorical: M4-style __missing indicator created when training missing; unseen/missing map to indicator else reference. Derived acquisition columns: False.
- **clinical_value_focused**: Clinical-value-focused encoding without generic longitudinal missingness indicators. Numeric indicators: baseline_blocks_only (clinical_baseline, clinical_enhancements); categorical: Baseline categoricals use M4-style __missing indicator when training missing; non-baseline categoricals represent missing/unseen as a distinct fold-local categorical level __cat_MISSING_UNSEEN when developed in training. Derived acquisition columns: False.
- **acquisition_aware**: Explicit acquisition-aware encoding, separately identified from clinical-value policy. Numeric indicators: all_raw_features_when_training_missing; categorical: M4-style __missing indicator created when training missing; unseen/missing map to indicator else reference. Derived acquisition columns: True.
- Exact M4 reproducibility verified: `m4_compatible` preprocessing on exact legacy F_CLINICAL_BASELINE and F_SHARED_CORE_V1 spaces reproduces M4 encoded names, counts and numerical matrices (max absolute difference ≤1e-12; identity for B01); verified M4 B01/B02 checkpoints are reused without refitting.
- Restricted transfer spaces reject acquisition-sensitive raw features and, under clinical_value_focused, produce zero non-baseline numeric missingness indicators and zero acquisition-derived aggregate columns; regression tests enforce this. Non-baseline categorical missing/unseen values use an explicit documented fold-local categorical level rather than silently mapping to a clinical reference level; baseline clinical categoricals retain M4-style missing indicators.
- Fold-local preprocessing is freshly instantiated for every inner config fit and outer fit; numeric medians, categorical levels, optional 1%/99% training-quantile winsorization bounds (used only in the declared winsorization sensitivity candidate), support filters, duplicate/linear-dependence filters and mean/std scaling are training-only.

## 3. Modular feature factory and feature-space manifest
| Space | Blocks | Raw features | Acquisition restricted |
|---|---|---:|---|
| F_CLINICAL_BASELINE | clinical_baseline | 23 | True |
| F_SHARED_CORE_V1 | clinical_baseline, legacy_shared_longitudinal | 68 | True |
| F_CLINICAL_V2 | clinical_baseline, clinical_enhancements | 27 | True |
| F_LONGITUDINAL_VALUE_V2 | clinical_baseline, clinical_enhancements, ecog, vitals, qs1, qs2, ecg | 106 | True |
| F_PRIOR_HISTORY_V1 | clinical_baseline, clinical_enhancements, prior_med, prior_rad, prior_sur | 67 | True |
| F_SAFETY_HISTORY_V1 | clinical_baseline, clinical_enhancements, safety, medical_history, concomitant_med | 47 | False |
| F_SHARED_TRANSFER_V2 | clinical_baseline, clinical_enhancements, ecog, vitals, qs1, qs2, ecg, prior_med, prior_rad, prior_sur | 146 | True |
| F_ACQUISITION_EXTENDED_V1 | clinical_baseline, clinical_enhancements, ecog, vitals, qs1, qs2, ecg, prior_med, prior_rad, prior_sur, safety, medical_history, concomitant_med, acquisition | 211 | False |

- 211 unique documented features with per-feature source columns/table, temporal eligibility, clinical/operational meaning, missingness handling, support requirements, duplicate policy, cross-domain applicability, acquisition-proxy classification and version in `reports/m5_feature_space_manifest.json`.
- Excluded from all feature blocks: 60 training zero-support M2 columns (THERAPY5, 56 CMATC slots, 3 SAEHLG slots), QRSINTERV/PRINTERV structural trial-absent ECG fields, AEACNRIB (masked 1/2 codes lack documented clinical semantics; only an acquisition proxy would remain), and all masked-code mapping inference. No grade-3+ derivation is performed because schema has no explicit AE grade field.
- Prior history uses conflict-aware M2 policies: candidate-key end-date conflicts excluded from duration/recency; row-level PriorRAD durations retained with conflict flags; multi-site radiotherapy represented as location sets, not course counts; PriorSUR same-day residual conflicts excluded; negative durations excluded and flagged; masked future end/response/reason fields preserved as unavailable; counts are recorded-evidence counts, not confirmed course counts; absence of records is never treated as confirmed clinical absence.

## 4. Stage A — Missingness-policy comparison (B01 and B02)
| Candidate | Base | Policy | Space | Encoded range | Primary C-index | Fold SD | Δ vs B01 [95% CI] | Δ vs B02 [95% CI] |
|---|---|---|---|---|---:|---:|---|---|
| B01 | B01 | m4_compatible | F_CLINICAL_BASELINE | 29–32 | 0.6156 | 0.0247 | — | — |
| B02 | B02 | m4_compatible | F_SHARED_CORE_V1 | 110–113 | 0.6222 | 0.0224 | 0.0066 [-0.0104, 0.0237] | — |
| A_B01_CLINICAL_VALUE | B01 | clinical_value_focused | F_CLINICAL_BASELINE | 29–32 | 0.6156 | 0.0247 | 0.0 [0.0, 0.0] | -0.0066 [-0.0237, 0.0104] |
| A_B01_ACQUISITION_AWARE | B01 | acquisition_aware | F_CLINICAL_BASELINE | 30–33 | 0.6144 | 0.0243 | -0.0012 [-0.0035, 0.0010] | -0.0078 [-0.0253, 0.0089] |
| A_B02_CLINICAL_VALUE | B02 | clinical_value_focused | F_SHARED_CORE_V1 | 76–79 | 0.6170 | 0.0217 | 0.0014 [-0.0138, 0.0173] | -0.0052 [-0.0151, 0.0045] |
| A_B02_ACQUISITION_AWARE | B02 | acquisition_aware | F_SHARED_CORE_V1 | 111–114 | 0.6221 | 0.0224 | 0.0065 [-0.0104, 0.0236] | -6.552e-05 [-0.0002, 6.267e-05] |

Controlled B01 (clinical baseline) has no longitudinal raw features, so clinical_value_focused and M4-compatible encodings coincide; B01 acquisition_aware explicitly adds a missing-count acquisition column. B02 clinical_value_focused removes generic longitudinal missing indicators (encoded count falls markedly) while preserving baseline clinical encoding and explicit categorical missing level.
- **Stage A finding**: Missingness policy: B01 clinical_value_focused is identical to M4-compatible (primary 0.6156); B02 clinical_value_focused primary is 0.6170 vs B02 M4-compatible 0.6222 (paired delta -0.0052 [-0.0151, 0.0045]), showing the nominal B02 M4 edge partly depends on generic longitudinal missingness indicators; acquisition_aware B02 restores 0.6221.

## 5. Stage B — Independent feature-block ablations (clinical baseline common reference)
| Candidate | Block(s) added | Policy | Raw | Encoded range | Primary C-index | Fold SD | Repeats 2027/28/29 | Δ vs clinical-value reference [95% CI] |
|---|---|---|---:|---|---:|---:|---|---|
| B01 | clinical_baseline_reference | m4_compatible | 23 | 29–32 | 0.6156 | 0.0247 | 0.6208/0.6096/0.6163 | 0.0 [0.0, 0.0] |
| A_B01_CLINICAL_VALUE | clinical_baseline_reference | clinical_value_focused | 23 | 29–32 | 0.6156 | 0.0247 | 0.6208/0.6096/0.6163 | — |
| B_ECOG | ecog | clinical_value_focused | 30 | 36–39 | 0.6266 | 0.0228 | 0.6317/0.6232/0.6248 | 0.0110 [-0.0011, 0.0231] |
| B_VITALS | vitals | clinical_value_focused | 56 | 61–64 | 0.6139 | 0.0200 | 0.6175/0.6182/0.6060 | -0.0017 [-0.0141, 0.0110] |
| B_QS1 | qs1 | clinical_value_focused | 38 | 44–47 | 0.6171 | 0.0241 | 0.6176/0.6186/0.6151 | 0.0015 [-0.0088, 0.0126] |
| B_QS2 | qs2 | clinical_value_focused | 33 | 39–42 | 0.6187 | 0.0265 | 0.6215/0.6167/0.6178 | 0.0031 [-0.0077, 0.0144] |
| B_ECG | ecg | clinical_value_focused | 37 | 45–48 | 0.6168 | 0.0239 | 0.6178/0.6159/0.6167 | 0.0012 [-0.0088, 0.0116] |
| B_PRIORMED | prior_med | clinical_value_focused | 41 | 46–49 | 0.6244 | 0.0236 | 0.6297/0.6200/0.6235 | 0.0088 [-0.0038, 0.0221] |
| B_PRIORRAD | prior_rad | clinical_value_focused | 39 | 43–46 | 0.6223 | 0.0185 | 0.6277/0.6178/0.6213 | 0.0067 [-0.0043, 0.0172] |
| B_PRIORSUR | prior_sur | clinical_value_focused | 29 | 35–38 | 0.6173 | 0.0254 | 0.6223/0.6158/0.6137 | 0.0017 [-0.0047, 0.0078] |
| B_SAFETY | safety | clinical_value_focused | 35 | 41–44 | 0.6183 | 0.0283 | 0.6251/0.6159/0.6139 | 0.0027 [-0.0055, 0.0114] |
| B_MEDICAL_HISTORY | medical_history | clinical_value_focused | 29 | 35–38 | 0.6121 | 0.0261 | 0.6158/0.6088/0.6118 | -0.0034 [-0.0065, -0.0004] |
| B_CONCOMITANT_MED | concomitant_med | clinical_value_focused | 25 | 31–34 | 0.6193 | 0.0265 | 0.6229/0.6148/0.6202 | 0.0037 [-0.0041, 0.0111] |
| B_CLINICAL_ENHANCEMENTS | clinical_enhancements | clinical_value_focused | 27 | 32–34 | 0.6167 | 0.0234 | 0.6203/0.6123/0.6177 | 0.0011 [-0.0022, 0.0045] |

All Stage B blocks were predeclared and evaluated independently with compact Ridge Cox (predeclared 2-point penalizer grid `1.0/0.1` for M5 discovery blocks; Stage A policy comparisons retain the M4 3-point grid `1.0/0.1/0.01`; inner-CV selected with deterministic simpler/stronger-regularization tie-break). Unsuccessful blocks are reported and retained, not hidden.
- **Stage B finding**: Stage B strongest single blocks (clean primary): B_ECOG=0.6266, B_PRIORMED=0.6244, B_PRIORRAD=0.6223, B_CONCOMITANT_MED=0.6193. B_ECOG paired delta vs clinical-value reference 0.0110 [-0.0011, 0.0231]; B_MEDICAL_HISTORY was negative (-0.0034 [-0.0065, -0.0004]).

## 6. Stage C — Bounded clinically justified combinations and Stage D — limited nonlinear cross-check
| Candidate | Stage | Space | Policy | Raw | Encoded range | Primary C-index | Fold SD | Δ vs B01 [95% CI] | Δ vs B02 [95% CI] | Worst stress Δ (scenario) |
|---|---|---|---|---:|---|---:|---:|---|---|---|
| C_LONGITUDINAL_V2 | C | F_LONGITUDINAL_VALUE_V2 | clinical_value_focused | 106 | 111–114 | 0.6183 | 0.0172 | 0.0027 [-0.0158, 0.0211] | -0.0039 [-0.0142, 0.0069] | -0.0066 (S02_75pct) |
| C_PRIOR_HISTORY_V1 | C | F_PRIOR_HISTORY_V1 | clinical_value_focused | 67 | 68–71 | 0.6228 | 0.0223 | 0.0072 [-0.0079, 0.0226] | 0.0006 [-0.0206, 0.0213] | -0.0067 (S05e_prior_history_absent) |
| C_SHARED_TRANSFER_V2 | C | F_SHARED_TRANSFER_V2 | clinical_value_focused | 146 | 147–151 | 0.6270 | 0.0196 | 0.0114 [-0.0095, 0.0317] | 0.0048 [-0.0105, 0.0212] | -0.0131 (S05e_prior_history_absent) |
| C_SAFETY_HISTORY_V1 | C | F_SAFETY_HISTORY_V1 | acquisition_aware | 47 | 53–55 | 0.6151 | 0.0284 | -0.0005 [-0.0115, 0.0101] | -0.0070 [-0.0258, 0.0114] | 0.0 (S01) |
| C_ACQUISITION_EXTENDED_V1 | C | F_ACQUISITION_EXTENDED_V1 | acquisition_aware | 211 | 248–251 | 0.6265 | 0.0261 | 0.0109 [-0.0104, 0.0328] | 0.0043 [-0.0103, 0.0196] | -0.0236 (S05e_prior_history_absent) |
| C_SHARED_TRANSFER_WINSORIZED | C | F_SHARED_TRANSFER_V2 | clinical_value_focused | 146 | 150–153 | 0.6259 | 0.0197 | 0.0103 [-0.0107, 0.0305] | 0.0037 [-0.0122, 0.0203] | -0.0151 (S05e_prior_history_absent) |
| D_XGB_LONGITUDINAL_V2 | D | F_LONGITUDINAL_VALUE_V2 | clinical_value_focused | 106 | 111–114 | 0.6068 | 0.0203 | -0.0088 [-0.0312, 0.0130] | -0.0154 [-0.0341, 0.0025] | -0.0051 (S02_75pct) |
| D_XGB_SHARED_TRANSFER_V2 | D | F_SHARED_TRANSFER_V2 | clinical_value_focused | 146 | 147–151 | 0.6216 | 0.0267 | 0.0060 [-0.0166, 0.0287] | -0.0006 [-0.0216, 0.0196] | -0.0296 (S05e_prior_history_absent) |

Stage C candidates are predeclared bounded combinations; no unrestricted combinatorial search was performed. Stage D is a bounded two-config regularized XGBoost native `survival:cox` cross-check on the two principal transfer-oriented representations, not an extensive boosted-model search.
- **Stage C/D finding**: Stage C: C_SHARED_TRANSFER_V2 has highest clean primary 0.6270 (vs B01 0.0114 [-0.0095, 0.0317]; vs B02 0.0048 [-0.0105, 0.0212]). Confidence intervals cross zero, so this is a promising research signal, not proof of superiority.
- **Stage C/D finding**: Stage C acquisition/winsorization sensitivity: C_ACQUISITION_EXTENDED_V1 0.6265 (no clean gain over transfer representation) and C_SHARED_TRANSFER_WINSORIZED 0.6259 (no gain over unwinsorized transfer representation).
- **Stage C/D finding**: Stage D limited nonlinear cross-check: D_XGB_LONGITUDINAL_V2 0.6068; D_XGB_SHARED_TRANSFER_V2 0.6216; both below the corresponding Ridge representations; no evidence of nonlinear gain in this bounded check.

## 7. Paired comparisons and uncertainty (selected B01/B02 references)
- Paired patient-level bootstrap: B=2000, seed 3201, stratified within development by event × five time strata, common resampled patient weights across all candidates/repeats, within-fold pair structure preserved, fixed OOF predictions only (no refitting/selection uncertainty). Bootstrap frequencies are not posterior probabilities of true superiority.

| Candidate | Champion | Paired fold delta | Bootstrap 95% CI | P(Δ>0) |
|---|---|---:|---|---:|
| A_B01_CLINICAL_VALUE | B01 | 0.0 | [0.0, 0.0] | 0.0 |
| A_B01_CLINICAL_VALUE | B02 | -0.0066 | [-0.0237, 0.0104] | 0.227 |
| A_B01_ACQUISITION_AWARE | B01 | -0.0012 | [-0.0035, 0.0010] | 0.148 |
| A_B01_ACQUISITION_AWARE | B02 | -0.0078 | [-0.0253, 0.0089] | 0.195 |
| A_B02_CLINICAL_VALUE | B01 | 0.0014 | [-0.0138, 0.0173] | 0.586 |
| A_B02_CLINICAL_VALUE | B02 | -0.0052 | [-0.0151, 0.0045] | 0.156 |
| A_B02_ACQUISITION_AWARE | B01 | 0.0065 | [-0.0104, 0.0236] | 0.770 |
| A_B02_ACQUISITION_AWARE | B02 | -6.552e-05 | [-0.0002, 6.267e-05] | 0.143 |
| C_LONGITUDINAL_V2 | B01 | 0.0027 | [-0.0158, 0.0211] | 0.623 |
| C_LONGITUDINAL_V2 | B02 | -0.0039 | [-0.0142, 0.0069] | 0.239 |
| C_PRIOR_HISTORY_V1 | B01 | 0.0072 | [-0.0079, 0.0226] | 0.821 |
| C_PRIOR_HISTORY_V1 | B02 | 0.0006 | [-0.0206, 0.0213] | 0.506 |
| C_SHARED_TRANSFER_V2 | B01 | 0.0114 | [-0.0095, 0.0317] | 0.857 |
| C_SHARED_TRANSFER_V2 | B02 | 0.0048 | [-0.0105, 0.0212] | 0.715 |
| C_SAFETY_HISTORY_V1 | B01 | -0.0005 | [-0.0115, 0.0101] | 0.456 |
| C_SAFETY_HISTORY_V1 | B02 | -0.0070 | [-0.0258, 0.0114] | 0.221 |
| C_ACQUISITION_EXTENDED_V1 | B01 | 0.0109 | [-0.0104, 0.0328] | 0.842 |
| C_ACQUISITION_EXTENDED_V1 | B02 | 0.0043 | [-0.0103, 0.0196] | 0.700 |
| C_SHARED_TRANSFER_WINSORIZED | B01 | 0.0103 | [-0.0107, 0.0305] | 0.829 |
| C_SHARED_TRANSFER_WINSORIZED | B02 | 0.0037 | [-0.0122, 0.0203] | 0.669 |
| D_XGB_LONGITUDINAL_V2 | B01 | -0.0088 | [-0.0312, 0.0130] | 0.230 |
| D_XGB_LONGITUDINAL_V2 | B02 | -0.0154 | [-0.0341, 0.0025] | 0.045 |
| D_XGB_SHARED_TRANSFER_V2 | B01 | 0.0060 | [-0.0166, 0.0287] | 0.704 |
| D_XGB_SHARED_TRANSFER_V2 | B02 | -0.0006 | [-0.0216, 0.0196] | 0.481 |
- Bootstrap protocol valid replicates=2000, skipped degenerate=0; all full paired fold deltas/comparisons are in `reports/m5_paired_comparisons.json`.

## 8. Robustness, S03 acquisition sensitivity and S06 subgroup diagnostics
- S01/S02/S04/S05 stress was evaluated for reference models and all Stage C/D combined candidate representations on held-out validation records with outcomes unchanged and clean-fitted outer-training preprocessing/model reused; no preprocessing refit on stressed validation. Stage B independent block ablations were screened without full stress evaluation to keep local screening economical. Stress results are registry robustness proxies, not trial C-index measurements.

| Candidate | Worst stress scenario | Worst paired stress Δ | S03 input-ablation Δ | S03 input target columns (range) |
|---|---|---:|---:|---|
| B01 | S01 | 0.0 | 0.0 | 0–0 |
| B02 | S02_75pct | -0.0164 | -0.0038 | 35–36 |
| A_B01_CLINICAL_VALUE | S01 | 0.0 | 0.0 | 0–0 |
| A_B01_ACQUISITION_AWARE | S01 | 0.0 | 0.0014 | 1–1 |
| A_B02_CLINICAL_VALUE | S02_75pct | -0.0057 | 0.0014 | 2–2 |
| A_B02_ACQUISITION_AWARE | S02_75pct | -0.0164 | -0.0037 | 36–37 |
| C_LONGITUDINAL_V2 | S02_75pct | -0.0066 | 0.0010 | 2–2 |
| C_PRIOR_HISTORY_V1 | S05e_prior_history_absent | -0.0067 | 0.0 | 0–0 |
| C_SHARED_TRANSFER_V2 | S05e_prior_history_absent | -0.0131 | 0.0009 | 2–2 |
| C_SAFETY_HISTORY_V1 | S01 | 0.0 | 0.0048 | 20–21 |
| C_ACQUISITION_EXTENDED_V1 | S05e_prior_history_absent | -0.0236 | -0.0006 | 103–106 |
| C_SHARED_TRANSFER_WINSORIZED | S05e_prior_history_absent | -0.0151 | 0.0005 | 2–2 |
| D_XGB_LONGITUDINAL_V2 | S02_75pct | -0.0051 | -0.0001 | 2–2 |
| D_XGB_SHARED_TRANSFER_V2 | S05e_prior_history_absent | -0.0296 | -2.155e-05 | 2–2 |

### S03 acquisition-proxy sensitivity (two separate experiments)
- **Input ablation**: clean-fitted model/preprocessing; acquisition/availability-sensitive encoded columns (acquisition-tagged raw feature encodings, non-baseline missing indicators, derived acquisition aggregate columns) set to training mean (0 scaled) on held-out validation inputs. Recorded per model in the table above and in `reports/m5_robustness_results.json` under `S03.input_ablation`.
- **Retrained without acquisition features**: separate clean models compared with paired fold deltas (not input ablation):
  - A_B01_CLINICAL_VALUE minus A_B01_ACQUISITION_AWARE: paired delta=0.0012; bootstrap 95% CI [-0.0010, 0.0035], P(delta>0)=0.852; per-repeat deltas=[0.0015, 0.0008, 0.0013].
  - A_B02_CLINICAL_VALUE minus A_B02_ACQUISITION_AWARE: paired delta=-0.0051; bootstrap 95% CI [-0.0149, 0.0046], P(delta>0)=0.158; per-repeat deltas=[-0.0044, -0.0064, -0.0046].
  - C_SHARED_TRANSFER_V2 minus C_ACQUISITION_EXTENDED_V1: paired delta=0.0005; bootstrap 95% CI [-0.0105, 0.0121], P(delta>0)=0.516; per-repeat deltas=[0.0019, -0.0024, 0.0020].
- Acquisition-sensitive signal is not interpreted as transferable clinical signal; S03 diagnostics are registry robustness proxies.

### S06 subgroup diagnostics (development partition only, n=974)
- 22 predeclared subgroup definitions; 17 eligible; 5 descriptive-only (age_group_1, menopausal_missing, initial_stage_missing, baseline_stage_below_IV_sparse, metastatic_no_sparse). Inadequate subgroups are excluded from quantitative promotion criteria; all subgroup metrics are within-fold registry proxies with no raw-risk pooling.

| Subgroup | Family | Patients | Events | Censored | Comparable pairs | Adequacy |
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

Full model×eligible-subgroup fold-level summaries are in `reports/m5_robustness_results.json` under `S06.model_metrics`.

## 9. Recommended feature spaces for M6 and candidate retention
- **B01 remains incumbent champion** and **B02 remains primary longitudinal challenger** under M5 evidence unless Architect review supports replacement. M4 practical margin 0.021259 was NOT adopted as a mandatory promotion threshold; ~0.005 may represent a worthwhile research signal but not automatic proof of superiority; no proxy official 50/50 domain score was constructed.
- **Strongest M5 research challenger**: `C_SHARED_TRANSFER_V2` (F_SHARED_TRANSFER_V2 with clinical_value_focused) primary 0.6270; paired delta vs B01 0.0114 CI [-0.0095, 0.0317], and vs B02 0.0048. Intervals cross zero; retain as leading M6 research representation, not automatic replacement.
- **Strongest compact block challenger**: `B_ECOG` primary 0.6266; paired delta vs clinical baseline reference 0.0110 CI [-0.0011, 0.0231]; positive nominal across all three repeats. PriorMED/PriorRAD blocks also showed positive nominal block signals but remain partially record-dependent.
- Recommended primary transfer-oriented representation for M6: **F_SHARED_TRANSFER_V2** under **clinical_value_focused** policy (no explicit acquisition proxies or generic longitudinal missingness indicators), retaining clinical baseline/enhancements, value-focused ECOG/vitals/QS1/QS2/ECG and prior-history summaries. Consider compact ECOG-anchored and ECOG+prior-history ablations as predeclared M6 refinements; do not treat post-hoc combinations as independently confirmed.
- Retain **F_LONGITUDINAL_VALUE_V2** and **F_PRIOR_HISTORY_V1** as component representations and **F_ACQUISITION_EXTENDED_V1** strictly as an acquisition-sensitivity diagnostic, not as a transferable clinical representation; it showed no clean gain over F_SHARED_TRANSFER_V2 and larger prior-history dropout degradation. Do not use generic longitudinal missingness indicators or numeric winsorization by default (no clean gain observed).
- Retain strongest complementary candidates for future ensemble research: **B01, B02, B_ECOG, B_PRIORMED/B_PRIORRAD, C_PRIOR_HISTORY_V1, C_SHARED_TRANSFER_V2** (plus weak model-diverse D_XGB_SHARED_TRANSFER_V2 as a documented cross-check only). Do not promote acquisition-sensitive blocks, B_MEDICAL_HISTORY (negative delta), or winsorized variants on current evidence.
- Ranked transfer candidates by clean primary (descriptive only): C_SHARED_TRANSFER_V2, B_ECOG, C_SHARED_TRANSFER_WINSORIZED, B_PRIORMED, C_PRIOR_HISTORY_V1, B_PRIORRAD, D_XGB_SHARED_TRANSFER_V2, B_QS2.
- Full evidence for all candidates and recommendation metadata: `reports/m5_recommended_spaces.json` and `reports/m5_candidate_comparison.csv`.

## 10. Resource usage, tests and evidence paths
- Cached aggregation run: wall=12.28 s; checkpoint-summed historical fit runtime=1131.08 s; historical robustness runtime=476.63 s; process wall=25.58 s; ru_maxrss=370496 KiB; user=81.92 s; sys=0.37 s.
- First complete 390-fold computation (GNU time): wall=1479.83 s, user=3001.5 s, sys=2.66 s, CPU=203%, max RSS=389808 KiB.
- Evidence: `reports/M5_feature_engineering.md`, `reports/m5_feature_space_manifest.json`, `reports/m5_preprocessing_manifest.json`, `reports/m5_cv_results.json`, `reports/m5_paired_comparisons.json`, `reports/m5_robustness_results.json`, `reports/m5_candidate_comparison.csv`, `reports/m5_block_ablation_comparison.csv`, `reports/m5_missingness_policy_comparison.csv`, `reports/m5_recommended_spaces.json`; config `configs/m5_feature_engineering.json`; local ignored artifacts `artifacts/m5/`.
- Tests: see final handoff for exact pass/fail/skip counts; automated tests cover feature factory, policies/no-acquisition-leakage, fold-local preprocessing, M4 equivalence, S03/S06 contracts, evidence completeness and no patient IDs.

## 11. Limitations and failed/neutral hypotheses
- Registry development-only repeated CV; no trial outcomes locally; all stress and subgroup findings are descriptive registry proxies and cannot establish trial transportability, clinical utility or causality.
- Repeated folds are dependent; fixed-OOF paired bootstrap excludes model refitting/hyperparameter-selection/preprocessing uncertainty and is not a posterior superiority probability.
- Stage B/C block candidates with neutral or negative paired deltas are retained in the evidence tables as unsuccessful/neutral hypotheses; no feature block is promoted solely for feature count or complexity.
- Prior-history and acquisition features depend on collection/recording practice; S03 diagnostics distinguish input ablation from retrained-without-acquisition and do not prove trial invariance.
- Design-based choices (windows, temporal rules, threshold-free summaries) were predeclared; any future post-hoc combination or threshold change must be labeled exploratory and separately validated.

Next: await Architect review and Owner authorization. Do not autonomously proceed to M6, generate Kaggle notebooks, or submit.
